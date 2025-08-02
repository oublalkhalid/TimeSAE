import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List
import math
from itertools import combinations


class TemporalConvBlock(nn.Module):
    """Temporal Convolution Block for capturing time series dynamics."""
    
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int, 
                 kernel_size: int = 3,
                 dilation: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=(kernel_size - 1) * dilation // 2,
            dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            padding=(kernel_size - 1) * dilation // 2,
            dilation=dilation
        )
        
        self.norm1 = nn.LayerNorm(out_channels)
        self.norm2 = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through temporal convolution block.
        
        Args:
            x: (batch_size, channels, time_steps)
        Returns:
            torch.Tensor: (batch_size, out_channels, time_steps)
        """
        residual = self.residual(x)
        
        out = self.conv1(x)
        out = out.transpose(1, 2)
        out = self.norm1(out)
        out = out.transpose(1, 2)
        out = F.gelu(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = out.transpose(1, 2)
        out = self.norm2(out)
        out = out.transpose(1, 2)
        
        out = F.gelu(out + residual)
        
        return out


class TemporalEncoder(nn.Module):
    """Multi-layer temporal encoder with dilated convolutions."""
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int = 128,
                 num_layers: int = 4,
                 kernel_size: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        
        self.input_projection = nn.Conv1d(input_dim, hidden_dim, 1)
        
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            dilation = 2 ** i
            layer = TemporalConvBlock(
                hidden_dim, hidden_dim, kernel_size, dilation, dropout
            )
            self.layers.append(layer)
        
        self.output_projection = nn.Conv1d(hidden_dim, hidden_dim, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode temporal sequences with dilated convolutions.
        
        Args:
            x: (batch_size, features, time_steps)
        Returns:
            torch.Tensor: (batch_size, hidden_dim, time_steps)
        """
        x = self.input_projection(x)
        
        for layer in self.layers:
            x = layer(x)
        
        x = self.output_projection(x)
        
        return x


class JumpReLU(nn.Module):
    """JumpReLU activation function with learnable thresholds."""
    
    def __init__(self, d: int):
        super().__init__()
        self.phi = nn.Parameter(torch.rand(d) * 0.1 + 0.01)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply JumpReLU activation.
        
        Args:
            x: Input tensor
        Returns:
            torch.Tensor: Activated tensor
        """
        return F.relu(x - self.phi.unsqueeze(0))


class TopKActivation(nn.Module):
    """TopK activation with soft selection during training."""
    
    def __init__(self, k: int, gamma_start: float = 2.0, gamma_end: float = 1.0):
        super().__init__()
        self.k = k
        self.gamma_start = gamma_start
        self.gamma_end = gamma_end
        self.current_gamma = gamma_start
    
    def update_gamma(self, progress: float):
        """Update gamma based on training progress (0 to 1)."""
        self.current_gamma = self.gamma_start + progress * (self.gamma_end - self.gamma_start)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply TopK activation with soft selection.
        
        Args:
            x: Input tensor
        Returns:
            torch.Tensor: Sparse activated tensor
        """
        if self.training:
            k_soft = int(self.k * self.current_gamma)
            k_soft = min(k_soft, x.size(-1))
        else:
            k_soft = self.k
        
        topk_vals, topk_indices = torch.topk(x, k_soft, dim=-1)
        
        output = torch.zeros_like(x)
        output.scatter_(-1, topk_indices, topk_vals)
        
        return output


class TimeSAEEncoder(nn.Module):
    """Sparse Autoencoder Encoder for TimeSAE with temporal processing."""
    
    def __init__(self, 
                 input_shape: Tuple[int, int],
                 concept_dim: int, 
                 activation_type: str = "jumprelu",
                 k: Optional[int] = None,
                 use_temporal_conv: bool = True,
                 temporal_hidden_dim: int = 128):
        super().__init__()
        
        self.input_shape = input_shape
        self.D, self.T = input_shape
        self.concept_dim = concept_dim
        self.activation_type = activation_type
        self.use_temporal_conv = use_temporal_conv
        
        if use_temporal_conv:
            self.temporal_encoder = TemporalEncoder(
                self.D, temporal_hidden_dim, num_layers=4
            )
            self.input_dim = temporal_hidden_dim * self.T
        else:
            self.input_dim = self.D * self.T
        
        self.linear = nn.Linear(self.input_dim, concept_dim, bias=True)
        
        with torch.no_grad():
            self.linear.weight.data = F.normalize(self.linear.weight.data, p=2, dim=1)
        
        if activation_type == "jumprelu":
            self.activation = JumpReLU(concept_dim)
        elif activation_type == "topk":
            if k is None:
                k = max(1, concept_dim // 10)
            self.activation = TopKActivation(k)
        else:
            raise ValueError(f"Unknown activation type: {activation_type}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode time series to sparse concepts.
        
        Args:
            x: (batch_size, D, T)
        Returns:
            torch.Tensor: (batch_size, concept_dim)
        """
        batch_size = x.size(0)
        
        if self.use_temporal_conv:
            x_encoded = self.temporal_encoder(x)
            x_flat = x_encoded.view(batch_size, -1)
        else:
            x_flat = x.view(batch_size, -1)
        
        c = self.linear(x_flat)
        c = self.activation(c)
        
        return c


class CompleteANOVADecoder(nn.Module):
    """Complete functional ANOVA decomposition decoder for all orders 0 to D."""
    
    def __init__(self, 
                 concept_dim: int, 
                 output_shape: Tuple[int, int],
                 use_temporal_conv: bool = True,
                 temporal_hidden_dim: int = 128):
        super().__init__()
        
        self.concept_dim = concept_dim
        self.output_shape = output_shape
        self.D, self.T = output_shape
        self.use_temporal_conv = use_temporal_conv
        
        if use_temporal_conv:
            self.output_dim = temporal_hidden_dim * self.T
            self.temporal_decoder = TemporalEncoder(
                temporal_hidden_dim, self.D, num_layers=4
            )
        else:
            self.output_dim = self.D * self.T
        
        self.bias = nn.Parameter(torch.zeros(self.output_dim))
        
        self.anova_terms = nn.ModuleDict()
        self.sparsity_masks = nn.ParameterDict()
        
        for order in range(1, concept_dim + 1):
            num_combinations = math.comb(concept_dim, order)
            
            if num_combinations > 0:
                self.anova_terms[f'order_{order}'] = nn.Linear(
                    num_combinations, self.output_dim, bias=False
                )
                
                self.sparsity_masks[f'order_{order}'] = nn.Parameter(
                    torch.ones(num_combinations) * 0.5
                )
    
    def _generate_combinations(self, concepts: torch.Tensor, order: int) -> torch.Tensor:
        """Generate all combinations of concepts for given order.
        
        Args:
            concepts: (batch_size, concept_dim)
            order: Order of interactions
        Returns:
            torch.Tensor: (batch_size, num_combinations)
        """
        batch_size, concept_dim = concepts.shape
        combinations_list = list(combinations(range(concept_dim), order))
        
        if not combinations_list:
            return torch.empty(batch_size, 0, device=concepts.device)
        
        combo_features = []
        for combo in combinations_list:
            if order == 1:
                feature = concepts[:, combo[0]]
            else:
                feature = torch.prod(concepts[:, combo], dim=1)
            combo_features.append(feature)
        
        return torch.stack(combo_features, dim=1)
    
    def forward(self, concepts: torch.Tensor) -> torch.Tensor:
        """Decode concepts using complete ANOVA decomposition.
        
        Args:
            concepts: (batch_size, concept_dim)
        Returns:
            torch.Tensor: (batch_size, D, T)
        """
        batch_size = concepts.size(0)
        
        output = self.bias.unsqueeze(0).expand(batch_size, -1)
        
        for order in range(1, self.concept_dim + 1):
            order_key = f'order_{order}'
            
            if order_key in self.anova_terms:
                combo_features = self._generate_combinations(concepts, order)
                
                if combo_features.size(1) > 0:
                    mask = torch.bernoulli(torch.sigmoid(self.sparsity_masks[order_key]))
                    masked_features = combo_features * mask.unsqueeze(0)
                    
                    order_contribution = self.anova_terms[order_key](masked_features)
                    output += order_contribution
        
        if self.use_temporal_conv:
            output = output.view(batch_size, -1, self.T)
            output = self.temporal_decoder(output)
        else:
            output = output.view(batch_size, self.D, self.T)
        
        return output


class TimeSAE(nn.Module):
    """Complete TimeSAE framework for time series explanation."""
    
    def __init__(self,
                 input_shape: Tuple[int, int],
                 concept_dim: Optional[int] = None,
                 activation_type: str = "jumprelu",
                 k: Optional[int] = None,
                 r: float = 2.0,
                 use_temporal_conv: bool = True,
                 temporal_hidden_dim: int = 128):
        super().__init__()
        
        self.input_shape = input_shape
        D, T = input_shape
        
        if concept_dim is None:
            concept_dim = min(int(r * D * T), 1024)
        
        self.concept_dim = concept_dim
        self.activation_type = activation_type
        
        self.encoder = TimeSAEEncoder(
            input_shape, 
            concept_dim, 
            activation_type, 
            k,
            use_temporal_conv,
            temporal_hidden_dim
        )
        
        self.decoder = CompleteANOVADecoder(
            concept_dim, 
            input_shape,
            use_temporal_conv,
            temporal_hidden_dim
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning reconstructed input and concepts.
        
        Args:
            x: (batch_size, D, T)
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (x_reconstructed, concepts)
        """
        concepts = self.encoder(x)
        x_reconstructed = self.decoder(concepts)
        return x_reconstructed, concepts
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to concepts.
        
        Args:
            x: (batch_size, D, T)
        Returns:
            torch.Tensor: (batch_size, concept_dim)
        """
        return self.encoder(x)
    
    def decode(self, concepts: torch.Tensor) -> torch.Tensor:
        """Decode concepts to reconstructed input.
        
        Args:
            concepts: (batch_size, concept_dim)
        Returns:
            torch.Tensor: (batch_size, D, T)
        """
        return self.decoder(concepts)
    
    def get_concept_contributions(self, concepts: torch.Tensor) -> dict:
        """Get individual ANOVA term contributions.
        
        Args:
            concepts: (batch_size, concept_dim)
        Returns:
            dict: Contributions by order
        """
        batch_size = concepts.size(0)
        contributions = {}
        
        contributions['bias'] = self.decoder.bias.unsqueeze(0).expand(batch_size, -1)
        
        for order in range(1, self.concept_dim + 1):
            order_key = f'order_{order}'
            
            if order_key in self.decoder.anova_terms:
                combo_features = self.decoder._generate_combinations(concepts, order)
                
                if combo_features.size(1) > 0:
                    mask = torch.sigmoid(self.decoder.sparsity_masks[order_key])
                    masked_features = combo_features * mask.unsqueeze(0)
                    
                    order_contribution = self.decoder.anova_terms[order_key](masked_features)
                    contributions[f'order_{order}'] = order_contribution
        
        return contributions