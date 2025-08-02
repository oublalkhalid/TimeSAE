"""
Chronos model implementation.
Adapted from: https://github.com/amazon-science/chronos-forecasting

Paper: Chronos: Learning the Language of Time Series
Authors: Ansari et al. (2024)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5ForConditionalGeneration, T5Tokenizer
import numpy as np
from typing import Optional, Tuple, Dict, List
import logging


class ChronosTokenizer:
    """Tokenizer for time series values using quantization."""
    
    def __init__(self, 
                 n_tokens: int = 4096,
                 value_range: Tuple[float, float] = (-15.0, 15.0)):
        self.n_tokens = n_tokens
        self.value_range = value_range
        self.token_map = torch.linspace(value_range[0], value_range[1], n_tokens)
        
        # Special tokens
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.mask_token_id = 2
        self.regular_tokens_start = 3
        
    def encode(self, values: torch.Tensor) -> torch.Tensor:
        """Encode time series values to tokens.
        
        Args:
            values: Time series values (batch_size, seq_len)
        Returns:
            torch.Tensor: Token IDs (batch_size, seq_len)
        """
        # Clamp values to range
        values = torch.clamp(values, self.value_range[0], self.value_range[1])
        
        # Find nearest token for each value
        distances = torch.abs(values.unsqueeze(-1) - self.token_map.unsqueeze(0).unsqueeze(0))
        token_ids = torch.argmin(distances, dim=-1) + self.regular_tokens_start
        
        return token_ids
    
    def decode(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Decode token IDs back to time series values.
        
        Args:
            token_ids: Token IDs (batch_size, seq_len)
        Returns:
            torch.Tensor: Time series values (batch_size, seq_len)
        """
        # Handle special tokens
        mask = token_ids >= self.regular_tokens_start
        adjusted_ids = token_ids - self.regular_tokens_start
        adjusted_ids = torch.clamp(adjusted_ids, 0, len(self.token_map) - 1)
        
        values = self.token_map[adjusted_ids]
        values = values * mask.float()  # Zero out special tokens
        
        return values


class ChronosModel(nn.Module):
    """Chronos time series foundation model.
    
    Based on T5 architecture with time series tokenization.
    Implementation adapted from Amazon Science Chronos.
    """
    
    def __init__(self,
                 model_size: str = "small",
                 context_length: int = 512,
                 prediction_length: int = 1,
                 n_tokens: int = 4096,
                 value_range: Tuple[float, float] = (-15.0, 15.0),
                 num_samples: int = 20,
                 temperature: float = 1.0,
                 top_k: int = 50,
                 top_p: float = 1.0):
        super().__init__()
        
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.num_samples = num_samples
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        
        # Model size configurations
        model_configs = {
            "tiny": "t5-small",      # 60M parameters
            "mini": "t5-base",       # 220M parameters  
            "small": "t5-large",     # 770M parameters
            "base": "t5-3b",         # 3B parameters
            "large": "google/t5-v1_1-xxl"  # 11B parameters (closest to 188B mentioned)
        }
        
        if model_size not in model_configs:
            raise ValueError(f"Unknown model size: {model_size}. Available: {list(model_configs.keys())}")
        
        self.model_name = model_configs[model_size]
        
        try:
            self.model = T5ForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )
        except Exception as e:
            logging.warning(f"Could not load pretrained model {self.model_name}: {e}")
            # Fallback to smaller model
            self.model = T5ForConditionalGeneration.from_pretrained("t5-small")
        
        # Resize token embeddings for time series tokens
        self.model.resize_token_embeddings(n_tokens + 10)  # +10 for special tokens
        
        self.tokenizer = ChronosTokenizer(n_tokens, value_range)
        
        # Classification head for TimeSAE experiments
        self.classifier = nn.Sequential(
            nn.Linear(self.model.config.d_model, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 10)  # Adjust based on number of classes
        )
        
        # Regression head
        self.regressor = nn.Sequential(
            nn.Linear(self.model.config.d_model, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
        
        self.task_type = 'classification'  # or 'regression'
    
    def set_task_type(self, task_type: str):
        """Set the task type for the model."""
        if task_type not in ['classification', 'regression']:
            raise ValueError("task_type must be 'classification' or 'regression'")
        self.task_type = task_type
    
    def _normalize_time_series(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalize time series using z-score normalization.
        
        Args:
            x: Time series data (batch_size, n_features, seq_len)
        Returns:
            Tuple of (normalized_x, mean, std)
        """
        # Compute statistics along the time dimension
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True) + 1e-8
        
        normalized_x = (x - mean) / std
        
        return normalized_x, mean, std
    
    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Prepare time series input for the T5 model.
        
        Args:
            x: Time series data (batch_size, n_features, seq_len)
        Returns:
            torch.Tensor: Token IDs for T5 input
        """
        batch_size, n_features, seq_len = x.shape
        
        # Normalize time series
        x_norm, _, _ = self._normalize_time_series(x)
        
        # Flatten multivariate series
        if n_features > 1:
            # Interleave features: [f1_t1, f2_t1, ..., fn_t1, f1_t2, f2_t2, ...]
            x_flat = x_norm.transpose(1, 2).reshape(batch_size, -1)
        else:
            x_flat = x_norm.squeeze(1)
        
        # Truncate or pad to context length
        if x_flat.size(1) > self.context_length:
            x_flat = x_flat[:, -self.context_length:]
        elif x_flat.size(1) < self.context_length:
            pad_length = self.context_length - x_flat.size(1)
            padding = torch.zeros(batch_size, pad_length, device=x.device, dtype=x.dtype)
            x_flat = torch.cat([padding, x_flat], dim=1)
        
        # Tokenize
        token_ids = self.tokenizer.encode(x_flat)
        
        return token_ids
    
    def _get_encoder_representation(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get encoder representation from T5 model.
        
        Args:
            input_ids: Token IDs (batch_size, seq_len)
        Returns:
            torch.Tensor: Encoder hidden states (batch_size, seq_len, hidden_size)
        """
        # Create attention mask
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        
        # Get encoder outputs
        encoder_outputs = self.model.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        return encoder_outputs.last_hidden_state
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for classification/regression tasks.
        
        Args:
            x: Time series data (batch_size, n_features, seq_len)
        Returns:
            torch.Tensor: Model predictions
        """
        # Prepare input tokens
        input_ids = self._prepare_input(x)
        
        # Get encoder representation
        hidden_states = self._get_encoder_representation(input_ids)
        
        # Pool over sequence length (mean pooling)
        attention_mask = (input_ids != self.tokenizer.pad_token_id).float()
        attention_mask = attention_mask.unsqueeze(-1)
        
        pooled_output = (hidden_states * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
        
        # Apply task-specific head
        if self.task_type == 'classification':
            output = self.classifier(pooled_output)
        else:  # regression
            output = self.regressor(pooled_output)
        
        return output
    
    def forecast(self, x: torch.Tensor, prediction_length: Optional[int] = None) -> torch.Tensor:
        """Generate forecasts using the Chronos model.
        
        Args:
            x: Time series context (batch_size, n_features, seq_len)
            prediction_length: Number of steps to forecast
        Returns:
            torch.Tensor: Forecasted values
        """
        if prediction_length is None:
            prediction_length = self.prediction_length
        
        batch_size = x.size(0)
        
        # Prepare context
        input_ids = self._prepare_input(x)
        
        # Create decoder input (start with EOS token)
        decoder_input_ids = torch.full(
            (batch_size, 1), 
            self.tokenizer.eos_token_id, 
            device=x.device,
            dtype=torch.long
        )
        
        # Generate forecasts autoregressively
        with torch.no_grad():
            for _ in range(prediction_length):
                outputs = self.model(
                    input_ids=input_ids,
                    decoder_input_ids=decoder_input_ids
                )
                
                # Get next token logits
                next_token_logits = outputs.logits[:, -1, :]
                
                # Apply temperature and sampling
                if self.temperature != 1.0:
                    next_token_logits = next_token_logits / self.temperature
                
                # Top-k and top-p sampling
                if self.top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(next_token_logits, self.top_k)
                    next_token_logits = torch.full_like(next_token_logits, float('-inf'))
                    next_token_logits.scatter_(1, top_k_indices, top_k_logits)
                
                if self.top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    sorted_indices_to_remove = cumulative_probs > self.top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # Sample next token
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Append to decoder input
                decoder_input_ids = torch.cat([decoder_input_ids, next_token], dim=1)
        
        # Decode generated tokens to values
        generated_tokens = decoder_input_ids[:, 1:]  # Remove initial EOS token
        forecasts = self.tokenizer.decode(generated_tokens)
        
        return forecasts
    
    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute training loss.
        
        Args:
            x: Input time series
            y: Target labels/values
        Returns:
            torch.Tensor: Loss value
        """
        predictions = self.forward(x)
        
        if self.task_type == 'classification':
            if y.dim() == 1:
                loss = F.cross_entropy(predictions, y)
            else:
                loss = F.cross_entropy(predictions, y.argmax(dim=-1))
        else:  # regression
            if y.dim() > 1:
                y = y.squeeze(-1)
            loss = F.mse_loss(predictions.squeeze(-1), y)
        
        return loss
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Get time series embeddings for analysis.
        
        Args:
            x: Time series data (batch_size, n_features, seq_len)
        Returns:
            torch.Tensor: Embeddings (batch_size, hidden_size)
        """
        input_ids = self._prepare_input(x)
        hidden_states = self._get_encoder_representation(input_ids)
        
        # Pool over sequence length
        attention_mask = (input_ids != self.tokenizer.pad_token_id).float()
        attention_mask = attention_mask.unsqueeze(-1)
        
        embeddings = (hidden_states * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
        
        return embeddings
    
    @classmethod
    def from_pretrained(cls, model_path: str, **kwargs):
        """Load a pretrained Chronos model.
        
        Args:
            model_path: Path to pretrained model
            **kwargs: Additional arguments
        Returns:
            ChronosModel: Loaded model
        """
        model = cls(**kwargs)
        
        try:
            state_dict = torch.load(model_path, map_location='cpu')
            model.load_state_dict(state_dict)
            logging.info(f"Loaded pretrained Chronos model from {model_path}")
        except Exception as e:
            logging.warning(f"Could not load pretrained weights: {e}")
        
        return model
    
    def save_pretrained(self, save_path: str):
        """Save the model.
        
        Args:
            save_path: Path to save the model
        """
        torch.save(self.state_dict(), save_path)
        logging.info(f"Saved Chronos model to {save_path}")


def create_chronos_model(model_size: str = "small", 
                        num_classes: int = 10,
                        task_type: str = 'classification',
                        **kwargs) -> ChronosModel:
    """Factory function to create Chronos model.
    
    Args:
        model_size: Size of the model
        num_classes: Number of output classes
        task_type: Type of task
        **kwargs: Additional arguments
    Returns:
        ChronosModel: Initialized model
    """
    model = ChronosModel(model_size=model_size, **kwargs)
    model.set_task_type(task_type)
    
    # Adjust output dimension
    if task_type == 'classification':
        model.classifier[-1] = nn.Linear(64, num_classes)
    
    return model