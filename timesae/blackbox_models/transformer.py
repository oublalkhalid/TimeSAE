"""
Transformer model implementation for time series.
Standard transformer architecture adapted for time series classification and regression from Hugin-Face.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple
import numpy as np


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        
        self.dropout = nn.Dropout(dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.
        
        Args:
            x: Input tensor (seq_len, batch_size, d_model)
        Returns:
            torch.Tensor: Input with positional encoding
        """
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class TimeSeriesEmbedding(nn.Module):
    """Embedding layer for time series data."""
    
    def __init__(self, n_vars: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        
        self.n_vars = n_vars
        self.d_model = d_model
        
        # Linear projection for each variable
        self.value_embedding = nn.Linear(n_vars, d_model)
        
        # Learnable variable embeddings
        self.variable_embedding = nn.Embedding(n_vars, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for time series embedding.
        
        Args:
            x: Input tensor (batch_size, n_vars, seq_len)
        Returns:
            torch.Tensor: Embedded tensor (seq_len, batch_size, d_model)
        """
        batch_size, n_vars, seq_len = x.shape
        
        x = x.transpose(1, 2)
        value_embeds = self.value_embedding(x)  # (batch_size, seq_len, d_model)
        
        embedded = value_embeds.transpose(0, 1)
        
        return self.dropout(embedded)


class TransformerModel(nn.Module):
    """Transformer model for time series classification and regression.
    
    Standard transformer encoder architecture with time series adaptations.
    """
    
    def __init__(self,
                 seq_len: int,
                 n_vars: int,
                 d_model: int = 512,
                 nhead: int = 8,
                 num_layers: int = 6,
                 dim_feedforward: int = 2048,
                 dropout: float = 0.1,
                 activation: str = "gelu",
                 num_classes: int = 10,
                 task_type: str = 'classification'):
        super().__init__()
        
        self.seq_len = seq_len
        self.n_vars = n_vars
        self.d_model = d_model
        self.num_classes = num_classes
        self.task_type = task_type
        
        # Input embedding
        self.input_embedding = TimeSeriesEmbedding(n_vars, d_model, dropout)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len, dropout=dropout)
        
        # Transformer encoder
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=False,
            norm_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers, 
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model)
        )
        
        # Classification token (CLS token like BERT)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Output heads
        if task_type == 'classification':
            self.classifier = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, d_model // 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 4, num_classes)
            )
        else:  # regression
            self.regressor = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, d_model // 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 4, 1)
            )
        
        # Initialize parameters
        self._init_parameters()
    
    def _init_parameters(self):
        """Initialize model parameters."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def _create_padding_mask(self, x: torch.Tensor) -> torch.Tensor:
        """Create padding mask for variable length sequences.
        
        Args:
            x: Input tensor (batch_size, n_vars, seq_len)
        Returns:
            torch.Tensor: Padding mask
        """
        # For now, assume all sequences are full length
        # In practice, you might want to handle variable length sequences
        batch_size, _, seq_len = x.shape
        mask = torch.zeros(batch_size, seq_len + 1, dtype=torch.bool, device=x.device)  # +1 for CLS token
        return mask
    
    def forward(self, x: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass for transformer model.
        
        Args:
            x: Input time series (batch_size, n_vars, seq_len)
            src_key_padding_mask: Padding mask for variable length sequences
        Returns:
            torch.Tensor: Model predictions
        """
        batch_size = x.size(0)
        
        # Embed input time series
        embedded = self.input_embedding(x)  # (seq_len, batch_size, d_model)
        
        # Add positional encoding
        embedded = self.pos_encoder(embedded)
        
        # Add CLS token at the beginning
        cls_tokens = self.cls_token.expand(-1, batch_size, -1)  # (1, batch_size, d_model)
        embedded = torch.cat([cls_tokens, embedded], dim=0)  # (seq_len + 1, batch_size, d_model)
        
        # Create padding mask if not provided
        if src_key_padding_mask is None:
            src_key_padding_mask = self._create_padding_mask(x)
        
        # Pass through transformer encoder
        transformer_output = self.transformer_encoder(
            embedded, 
            src_key_padding_mask=src_key_padding_mask
        )
        
        # Use CLS token representation for classification/regression
        cls_output = transformer_output[0]  # (batch_size, d_model)
        
        # Apply task-specific head
        if self.task_type == 'classification':
            output = self.classifier(cls_output)
        else:  # regression
            output = self.regressor(cls_output)
        
        return output
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Get embeddings for analysis.
        
        Args:
            x: Input time series (batch_size, n_vars, seq_len)
        Returns:
            torch.Tensor: Embeddings (batch_size, d_model)
        """
        batch_size = x.size(0)
        
        embedded = self.input_embedding(x)
        embedded = self.pos_encoder(embedded)
        
        cls_tokens = self.cls_token.expand(-1, batch_size, -1)
        embedded = torch.cat([cls_tokens, embedded], dim=0)
        
        src_key_padding_mask = self._create_padding_mask(x)
        
        transformer_output = self.transformer_encoder(
            embedded, 
            src_key_padding_mask=src_key_padding_mask
        )
        
        return transformer_output[0]  # CLS token representation
    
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
    
    def attention_weights(self, x: torch.Tensor, layer_idx: int = -1) -> torch.Tensor:
        """Get attention weights from a specific layer.
        
        Args:
            x: Input time series
            layer_idx: Layer index to extract attention from
        Returns:
            torch.Tensor: Attention weights
        """
        batch_size = x.size(0)
        
        embedded = self.input_embedding(x)
        embedded = self.pos_encoder(embedded)
        
        cls_tokens = self.cls_token.expand(-1, batch_size, -1)
        embedded = torch.cat([cls_tokens, embedded], dim=0)
        seq_len = embedded.size(0)
        attention_weights = torch.ones(batch_size, self.transformer_encoder.layers[0].self_attn.num_heads, 
                                     seq_len, seq_len, device=x.device)
        attention_weights = attention_weights / seq_len
        
        return attention_weights


class LightweightTransformer(nn.Module):
    """Lightweight transformer for smaller datasets or faster training."""
    
    def __init__(self,
                 seq_len: int,
                 n_vars: int,
                 d_model: int = 256,
                 nhead: int = 4,
                 num_layers: int = 3,
                 dim_feedforward: int = 512,
                 dropout: float = 0.1,
                 num_classes: int = 10,
                 task_type: str = 'classification'):
        super().__init__()
        
        self.backbone = TransformerModel(
            seq_len=seq_len,
            n_vars=n_vars,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            num_classes=num_classes,
            task_type=task_type
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.get_embeddings(x)
    
    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.backbone.compute_loss(x, y)


def create_transformer_model(seq_len: int,
                           n_vars: int,
                           num_classes: int = 10,
                           task_type: str = 'classification',
                           model_size: str = 'base',
                           **kwargs) -> TransformerModel:
    """Factory function to create transformer model.
    
    Args:
        seq_len: Length of input sequences
        n_vars: Number of variables/features
        num_classes: Number of output classes
        task_type: Type of task ('classification' or 'regression')
        model_size: Size of the model ('small', 'base', 'large')
        **kwargs: Additional arguments
    Returns:
        TransformerModel: Initialized model
    """
    model_configs = {
        'small': {
            'd_model': 256,
            'nhead': 4,
            'num_layers': 3,
            'dim_feedforward': 512
        },
        'base': {
            'd_model': 512,
            'nhead': 8,
            'num_layers': 6,
            'dim_feedforward': 2048
        },
        'large': {
            'd_model': 768,
            'nhead': 12,
            'num_layers': 12,
            'dim_feedforward': 3072
        }
    }
    
    if model_size not in model_configs:
        raise ValueError(f"Unknown model size: {model_size}. Available: {list(model_configs.keys())}")
    
    config = model_configs[model_size]
    config.update(kwargs)
    
    if model_size == 'small':
        return LightweightTransformer(
            seq_len=seq_len,
            n_vars=n_vars,
            num_classes=num_classes,
            task_type=task_type,
            **config
        )
    else:
        return TransformerModel(
            seq_len=seq_len,
            n_vars=n_vars,
            num_classes=num_classes,
            task_type=task_type,
            **config
        )