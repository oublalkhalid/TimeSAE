"""
TimeFM model implementation.
Adapted from: https://github.com/google-research/timesfm

Paper: A decoder-only foundation model for time-series forecasting
Authors: Das et al. (2024) - Google Research
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Dict, List
import logging
import warnings


class TimeFMTokenizer:
    """Tokenizer for TimeFM model."""
    
    def __init__(self, 
                 vocab_size: int = 32000,
                 max_length: int = 512,
                 quantization_buckets: int = 1024):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.quantization_buckets = quantization_buckets
        
        # Special tokens
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.sep_token_id = 3
        self.mask_token_id = 4
        
        # Value quantization range
        self.value_range = (-20.0, 20.0)
        
    def quantize_time_series(self, values: torch.Tensor) -> torch.Tensor:
        """Quantize time series values to discrete tokens."""
        # Clamp values to expected range
        values = torch.clamp(values, self.value_range[0], self.value_range[1])
        
        # Normalize to [0, 1]
        normalized = (values - self.value_range[0]) / (self.value_range[1] - self.value_range[0])
        
        # Quantize to buckets
        quantized = (normalized * (self.quantization_buckets - 1)).long()
        
        # Add offset for special tokens
        quantized = quantized + 10
        
        return quantized
    
    def dequantize_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Dequantize tokens back to time series values."""
        # Remove special token offset
        tokens = tokens - 10
        tokens = torch.clamp(tokens, 0, self.quantization_buckets - 1)
        
        # Denormalize
        normalized = tokens.float() / (self.quantization_buckets - 1)
        values = normalized * (self.value_range[1] - self.value_range[0]) + self.value_range[0]
        
        return values


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


class TimeFMRotaryEmbedding(nn.Module):
    """Rotary Position Embedding for TimeFM."""
    
    def __init__(self, dim: int, max_position_embeddings: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
    
    def forward(self, x: torch.Tensor, seq_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len is None:
            seq_len = x.shape[-2]
        
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        return cos, sin


class TimeFMAttention(nn.Module):
    """Multi-head attention for TimeFM."""
    
    def __init__(self, 
                 hidden_size: int,
                 num_attention_heads: int,
                 dropout: float = 0.0):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        
        if self.head_dim * num_attention_heads != self.hidden_size:
            raise ValueError(f"hidden_size must be divisible by num_attention_heads")
        
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        
        self.rotary_emb = TimeFMRotaryEmbedding(self.head_dim)
        self.dropout = nn.Dropout(dropout)
        
    def _apply_rotary_pos_emb(self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply rotary positional embedding."""
        q_embed = (q * cos) + (self._rotate_half(q) * sin)
        k_embed = (k * cos) + (self._rotate_half(k) * sin)
        return q_embed, k_embed
    
    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotates half the hidden dims of the input."""
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)
    
    def forward(self, 
                hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        
        batch_size, seq_len, _ = hidden_states.size()
        
        # Project to Q, K, V
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        query_states = query_states.view(batch_size, seq_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        
        # Apply rotary embeddings
        cos, sin = self.rotary_emb(value_states, seq_len=seq_len)
        query_states, key_states = self._apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        # Compute attention scores
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        # Apply softmax
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, value_states)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        
        return attn_output


class TimeFMDecoderLayer(nn.Module):
    """TimeFM decoder layer."""
    
    def __init__(self,
                 hidden_size: int,
                 num_attention_heads: int,
                 intermediate_size: int,
                 dropout: float = 0.0):
        super().__init__()
        
        self.hidden_size = hidden_size
        
        self.self_attn = TimeFMAttention(hidden_size, num_attention_heads, dropout)
        
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.SiLU(),  # Swish activation
            nn.Linear(intermediate_size, hidden_size)
        )
        
        self.input_layernorm = RMSNorm(hidden_size)
        self.post_attention_layernorm = RMSNorm(hidden_size)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self,
                hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        # Self attention
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids
        )
        hidden_states = self.dropout(hidden_states)
        hidden_states = residual + hidden_states
        
        # MLP
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states


class TimeFMModel(nn.Module):
    """TimeFM: A decoder-only foundation model for time-series forecasting.
    
    Local implementation approximating Google's TimeFM architecture.
    For production use, consider using the official TimeFM checkpoint.
    """
    
    def __init__(self,
                 vocab_size: int = 32000,
                 hidden_size: int = 1024,
                 num_hidden_layers: int = 24,
                 num_attention_heads: int = 16,
                 intermediate_size: int = 4096,
                 max_position_embeddings: int = 2048,
                 dropout: float = 0.0,
                 context_length: int = 512,
                 prediction_length: int = 96,
                 num_classes: int = 10,
                 task_type: str = 'forecasting',
                 use_pretrained: bool = True):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.num_classes = num_classes
        self.task_type = task_type
        self.use_pretrained = use_pretrained
        
        # Tokenizer
        self.tokenizer = TimeFMTokenizer(vocab_size, context_length)
        
        # Embeddings
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        
        # Decoder layers
        self.layers = nn.ModuleList([
            TimeFMDecoderLayer(hidden_size, num_attention_heads, intermediate_size, dropout)
            for _ in range(num_hidden_layers)
        ])
        
        # Final layer norm
        self.norm = RMSNorm(hidden_size)
        
        # Language modeling head
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        
        # Task-specific heads
        if task_type == 'classification':
            self.classifier = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, num_classes)
            )
        elif task_type == 'regression':
            self.regressor = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, 1)
            )
        
        # Initialize weights
        self.apply(self._init_weights)
        
        if use_pretrained:
            self._load_pretrained_weights()
    
    def _init_weights(self, module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def _load_pretrained_weights(self):
        """Load pretrained weights (placeholder - would load from Google's checkpoint)."""
        logging.info("Using local TimeFM approximation (pretrained weights not available)")
        # In practice, you would load from Google's released checkpoint here
        pass
    
    def _prepare_time_series_input(self, x: torch.Tensor) -> torch.Tensor:
        """Prepare time series input for TimeFM."""
        batch_size, n_vars, seq_len = x.shape
        
        # Normalize time series
        x_norm = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-8)
        
        # Flatten multivariate series
        x_flat = x_norm.transpose(1, 2).reshape(batch_size, -1)
        
        # Truncate or pad to context length
        if x_flat.size(1) > self.context_length - 2:
            x_flat = x_flat[:, -(self.context_length - 2):]
        elif x_flat.size(1) < self.context_length - 2:
            pad_length = self.context_length - 2 - x_flat.size(1)
            padding = torch.zeros(batch_size, pad_length, device=x.device, dtype=x.dtype)
            x_flat = torch.cat([padding, x_flat], dim=1)
        
        # Tokenize
        input_ids = self.tokenizer.quantize_time_series(x_flat)
        
        # Add BOS and EOS tokens
        bos_tokens = torch.full((batch_size, 1), self.tokenizer.bos_token_id, 
                               device=x.device, dtype=input_ids.dtype)
        eos_tokens = torch.full((batch_size, 1), self.tokenizer.eos_token_id,
                               device=x.device, dtype=input_ids.dtype)
        
        input_ids = torch.cat([bos_tokens, input_ids, eos_tokens], dim=1)
        
        return input_ids
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for classification/regression tasks."""
        # Prepare input
        input_ids = self._prepare_time_series_input(x)
        batch_size, seq_len = input_ids.shape
        
        # Embeddings
        hidden_states = self.embed_tokens(input_ids)
        
        # Create causal attention mask
        attention_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        attention_mask = attention_mask.unsqueeze(0).unsqueeze(0).to(x.device)
        attention_mask = attention_mask.expand(batch_size, 1, seq_len, seq_len)
        attention_mask = attention_mask.masked_fill(attention_mask, float('-inf'))
        
        # Pass through decoder layers
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                attention_mask=attention_mask
            )
        
        hidden_states = self.norm(hidden_states)
        
        # Pool over sequence (use last token representation)
        pooled_output = hidden_states[:, -1, :]  # (batch_size, hidden_size)
        
        # Apply task-specific head
        if self.task_type == 'classification':
            output = self.classifier(pooled_output)
        elif self.task_type == 'regression':
            output = self.regressor(pooled_output)
        elif self.task_type == 'forecasting':
            # For forecasting, generate tokens autoregressively
            output = self.forecast(x)
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")
        
        return output
    
    def forecast(self, x: torch.Tensor, horizon: Optional[int] = None) -> torch.Tensor:
        """Generate forecasts using autoregressive generation."""
        if horizon is None:
            horizon = self.prediction_length
        
        batch_size = x.size(0)
        
        # Prepare input context
        input_ids = self._prepare_time_series_input(x)
        
        # Generate forecasts autoregressively
        generated_ids = input_ids.clone()
        
        with torch.no_grad():
            for _ in range(horizon):
                # Truncate if sequence is too long
                if generated_ids.size(1) > self.context_length:
                    generated_ids = generated_ids[:, -self.context_length:]
                
                # Forward pass
                hidden_states = self.embed_tokens(generated_ids)
                
                seq_len = hidden_states.size(1)
                attention_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
                attention_mask = attention_mask.unsqueeze(0).unsqueeze(0).to(x.device)
                attention_mask = attention_mask.expand(batch_size, 1, seq_len, seq_len)
                attention_mask = attention_mask.masked_fill(attention_mask, float('-inf'))
                
                for layer in self.layers:
                    hidden_states = layer(hidden_states, attention_mask)
                
                hidden_states = self.norm(hidden_states)
                
                # Get next token logits
                next_token_logits = self.lm_head(hidden_states[:, -1, :])
                
                # Sample next token (greedy decoding)
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                # Append to sequence
                generated_ids = torch.cat([generated_ids, next_token], dim=1)
        
        # Extract forecasted tokens and convert back to values
        forecast_tokens = generated_ids[:, -horizon:]
        forecasts = self.tokenizer.dequantize_tokens(forecast_tokens)
        
        # Reshape to (batch_size, n_vars, horizon)
        forecasts = forecasts.view(batch_size, x.size(1), -1)
        
        return forecasts
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Get embeddings for analysis."""
        input_ids = self._prepare_time_series_input(x)
        hidden_states = self.embed_tokens(input_ids)
        
        # Pass through a few layers for better representations
        for layer in self.layers[:self.num_hidden_layers // 2]:
            hidden_states = layer(hidden_states)
        
        # Pool over sequence
        embeddings = hidden_states.mean(dim=1)  # (batch_size, hidden_size)
        
        return embeddings
    
    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute training loss."""
        predictions = self.forward(x)
        
        if self.task_type == 'classification':
            if y.dim() == 1:
                loss = F.cross_entropy(predictions, y)
            else:
                loss = F.cross_entropy(predictions, y.argmax(dim=-1))
        elif self.task_type == 'regression':
            if y.dim() > 1:
                y = y.squeeze(-1)
            loss = F.mse_loss(predictions.squeeze(-1), y)
        elif self.task_type == 'forecasting':
            loss = F.mse_loss(predictions, y)
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")
        
        return loss


def create_timefm_model(num_classes: int = 10,
                       task_type: str = 'classification',
                       model_size: str = 'base',
                       use_pretrained: bool = True,
                       **kwargs) -> TimeFMModel:
    """Factory function to create TimeFM model.
    
    Args:
        num_classes: Number of output classes
        task_type: Type of task
        model_size: Size of the model
        use_pretrained: Whether to use pretrained weights
        **kwargs: Additional arguments
    Returns:
        TimeFMModel: Initialized model
    """
    model_configs = {
        'small': {
            'hidden_size': 512,
            'num_hidden_layers': 12,
            'num_attention_heads': 8,
            'intermediate_size': 2048
        },
        'base': {
            'hidden_size': 1024,
            'num_hidden_layers': 24,
            'num_attention_heads': 16,
            'intermediate_size': 4096
        },
        'large': {
            'hidden_size': 1536,
            'num_hidden_layers': 32,
            'num_attention_heads': 24,
            'intermediate_size': 6144
        }
    }
    
    if model_size not in model_configs:
        raise ValueError(f"Unknown model size: {model_size}")
    
    config = model_configs[model_size]
    config.update(kwargs)
    
    return TimeFMModel(
        num_classes=num_classes,
        task_type=task_type,
        use_pretrained=use_pretrained,
        **config
    )


def load_pretrained_timefm(checkpoint_path: Optional[str] = None,
                          model_size: str = 'base') -> TimeFMModel:
    """Load pretrained TimeFM model.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model_size: Size of the model
    Returns:
        TimeFMModel: Loaded model
    """
    model = create_timefm_model(
        task_type='forecasting',
        model_size=model_size,
        use_pretrained=True
    )
    
    if checkpoint_path:
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            model.load_state_dict(checkpoint, strict=False)
            logging.info(f"Loaded TimeFM checkpoint from {checkpoint_path}")
        except Exception as e:
            logging.warning(f"Failed to load checkpoint: {e}")
    
    return model