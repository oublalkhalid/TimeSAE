"""
DLinear model implementation.
Adapted from: https://github.com/cure-lab/LTSF-Linear

Paper: Are Transformers Effective for Time Series Forecasting?
Authors: Zeng et al. (2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np


class MovingAverage(nn.Module):
    """Moving average block to highlight the trend of time series."""
    
    def __init__(self, kernel_size: int, stride: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply moving average.
        
        Args:
            x: Input tensor (batch_size, n_vars, seq_len)
        Returns:
            torch.Tensor: Moving averaged tensor
        """
        # Padding on the left and right to maintain sequence length
        padding = (self.kernel_size - 1) // 2
        
        # Replicate padding for edges
        x_padded = F.pad(x, (padding, padding), mode='replicate')
        
        # Apply average pooling
        x_avg = self.avg_pool(x_padded)
        
        return x_avg


class SeriesDecomposition(nn.Module):
    """Series decomposition block to separate trend and seasonal components."""
    
    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size, stride=1)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decompose series into trend and seasonal components.
        
        Args:
            x: Input time series (batch_size, n_vars, seq_len)
        Returns:
            Tuple of (seasonal, trend) components
        """
        # Extract trend using moving average
        trend = self.moving_avg(x)
        
        # Seasonal component is the residual
        seasonal = x - trend
        
        return seasonal, trend


class DLinear(nn.Module):
    """DLinear model for time series forecasting and classification.
    
    Decomposes the time series into trend and seasonal components,
    then applies separate linear layers to each component.
    """
    
    def __init__(self,
                 seq_len: int,
                 pred_len: int = 1,
                 n_vars: int = 1,
                 kernel_size: int = 25,
                 individual: bool = False,
                 num_classes: int = 10,
                 task_type: str = 'forecasting'):
        super().__init__()
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.individual = individual
        self.num_classes = num_classes
        self.task_type = task_type
        
        # Series decomposition
        self.decomposition = SeriesDecomposition(kernel_size)
        
        if individual:
            # Individual linear layers for each variable
            self.linear_seasonal = nn.ModuleList([
                nn.Linear(seq_len, pred_len) for _ in range(n_vars)
            ])
            self.linear_trend = nn.ModuleList([
                nn.Linear(seq_len, pred_len) for _ in range(n_vars)
            ])
        else:
            self.linear_seasonal = nn.Linear(seq_len, pred_len)
            self.linear_trend = nn.Linear(seq_len, pred_len)
    
        if task_type == 'classification':
            self.classifier = nn.Sequential(
                nn.Linear(n_vars * pred_len, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, num_classes)
            )
        elif task_type == 'regression':
            self.regressor = nn.Sequential(
                nn.Linear(n_vars * pred_len, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 1)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for DLinear model.
        
        Args:
            x: Input time series (batch_size, n_vars, seq_len)
        Returns:
            torch.Tensor: Model predictions
        """
        batch_size, n_vars, seq_len = x.shape
        
        # Decompose into seasonal and trend components
        seasonal, trend = self.decomposition(x)
        
        if self.individual:
            # Apply individual linear layers
            seasonal_output = torch.zeros(batch_size, n_vars, self.pred_len, device=x.device)
            trend_output = torch.zeros(batch_size, n_vars, self.pred_len, device=x.device)
            
            for i in range(n_vars):
                seasonal_output[:, i, :] = self.linear_seasonal[i](seasonal[:, i, :])
                trend_output[:, i, :] = self.linear_trend[i](trend[:, i, :])
        else:
            # Apply shared linear layers
            seasonal_output = self.linear_seasonal(seasonal)  # (batch_size, n_vars, pred_len)
            trend_output = self.linear_trend(trend)  # (batch_size, n_vars, pred_len)
        
        # Combine seasonal and trend predictions
        forecast = seasonal_output + trend_output
        
        # Apply task-specific processing
        if self.task_type == 'forecasting':
            return forecast
        elif self.task_type == 'classification':
            # Flatten and classify
            forecast_flat = forecast.view(batch_size, -1)
            return self.classifier(forecast_flat)
        elif self.task_type == 'regression':
            # Flatten and regress
            forecast_flat = forecast.view(batch_size, -1)
            return self.regressor(forecast_flat)
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")
    
    def forecast(self, x: torch.Tensor) -> torch.Tensor:
        """Generate forecasts.
        
        Args:
            x: Input time series (batch_size, n_vars, seq_len)
        Returns:
            torch.Tensor: Forecasted values (batch_size, n_vars, pred_len)
        """
        # Set task type to forecasting temporarily
        original_task = self.task_type
        self.task_type = 'forecasting'
        
        result = self.forward(x)
        
        # Restore original task type
        self.task_type = original_task
        
        return result
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Get embeddings for analysis.
        
        Args:
            x: Input time series (batch_size, n_vars, seq_len)
        Returns:
            torch.Tensor: Embeddings (batch_size, feature_dim)
        """
        # Generate forecast and use it as embedding
        forecast = self.forecast(x)
        
        # Flatten forecast as embedding
        embeddings = forecast.view(x.size(0), -1)
        
        return embeddings
    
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
        elif self.task_type == 'regression':
            if y.dim() > 1:
                y = y.squeeze(-1)
            loss = F.mse_loss(predictions.squeeze(-1), y)
        elif self.task_type == 'forecasting':
            # For forecasting, y should have shape (batch_size, n_vars, pred_len)
            loss = F.mse_loss(predictions, y)
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")
        
        return loss


class NLinear(nn.Module):
    """NLinear model - normalized version of linear model.
    
    Applies normalization before the linear transformation to handle
    distribution shift issues.
    """
    
    def __init__(self,
                 seq_len: int,
                 pred_len: int = 1,
                 n_vars: int = 1,
                 individual: bool = False,
                 num_classes: int = 10,
                 task_type: str = 'forecasting'):
        super().__init__()
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.individual = individual
        self.task_type = task_type
        self.num_classes = num_classes
        
        if individual:
            self.linear = nn.ModuleList([
                nn.Linear(seq_len, pred_len) for _ in range(n_vars)
            ])
        else:
            self.linear = nn.Linear(seq_len, pred_len)
        
        # Task-specific heads (same as DLinear)
        if task_type == 'classification':
            self.classifier = nn.Sequential(
                nn.Linear(n_vars * pred_len, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, num_classes)
            )
        elif task_type == 'regression':
            self.regressor = nn.Sequential(
                nn.Linear(n_vars * pred_len, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 1)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for NLinear model.
        
        Args:
            x: Input time series (batch_size, n_vars, seq_len)
        Returns:
            torch.Tensor: Model predictions
        """
        batch_size, n_vars, seq_len = x.shape
        
        # Normalization - subtract the last value
        last_values = x[:, :, -1:].detach()  # (batch_size, n_vars, 1)
        x_normalized = x - last_values
        
        if self.individual:
            # Apply individual linear layers
            output = torch.zeros(batch_size, n_vars, self.pred_len, device=x.device)
            for i in range(n_vars):
                output[:, i, :] = self.linear[i](x_normalized[:, i, :])
        else:
            # Apply shared linear layer
            output = self.linear(x_normalized)  # (batch_size, n_vars, pred_len)
        
        # Add back the last value
        output = output + last_values
        
        # Apply task-specific processing
        if self.task_type == 'forecasting':
            return output
        elif self.task_type == 'classification':
            output_flat = output.view(batch_size, -1)
            return self.classifier(output_flat)
        elif self.task_type == 'regression':
            output_flat = output.view(batch_size, -1)
            return self.regressor(output_flat)
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")
    
    def forecast(self, x: torch.Tensor) -> torch.Tensor:
        """Generate forecasts."""
        original_task = self.task_type
        self.task_type = 'forecasting'
        result = self.forward(x)
        self.task_type = original_task
        return result
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Get embeddings for analysis."""
        forecast = self.forecast(x)
        embeddings = forecast.view(x.size(0), -1)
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


class LinearModel(nn.Module):
    """Simple linear model baseline."""
    
    def __init__(self,
                 seq_len: int,
                 pred_len: int = 1,
                 n_vars: int = 1,
                 individual: bool = False,
                 num_classes: int = 10,
                 task_type: str = 'forecasting'):
        super().__init__()
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.individual = individual
        self.task_type = task_type
        self.num_classes = num_classes
        
        if individual:
            self.linear = nn.ModuleList([
                nn.Linear(seq_len, pred_len) for _ in range(n_vars)
            ])
        else:
            self.linear = nn.Linear(seq_len, pred_len)
        
        # Task-specific heads
        if task_type == 'classification':
            self.classifier = nn.Sequential(
                nn.Linear(n_vars * pred_len, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, num_classes)
            )
        elif task_type == 'regression':
            self.regressor = nn.Sequential(
                nn.Linear(n_vars * pred_len, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 1)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for linear model."""
        batch_size, n_vars, seq_len = x.shape
        
        if self.individual:
            output = torch.zeros(batch_size, n_vars, self.pred_len, device=x.device)
            for i in range(n_vars):
                output[:, i, :] = self.linear[i](x[:, i, :])
        else:
            output = self.linear(x)  # (batch_size, n_vars, pred_len)
        
        if self.task_type == 'forecasting':
            return output
        elif self.task_type == 'classification':
            output_flat = output.view(batch_size, -1)
            return self.classifier(output_flat)
        elif self.task_type == 'regression':
            output_flat = output.view(batch_size, -1)
            return self.regressor(output_flat)
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")
    
    def forecast(self, x: torch.Tensor) -> torch.Tensor:
        """Generate forecasts."""
        original_task = self.task_type
        self.task_type = 'forecasting'
        result = self.forward(x)
        self.task_type = original_task
        return result
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Get embeddings for analysis."""
        forecast = self.forecast(x)
        embeddings = forecast.view(x.size(0), -1)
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


def create_dlinear_model(seq_len: int,
                        n_vars: int,
                        pred_len: int = 1,
                        num_classes: int = 10,
                        task_type: str = 'classification',
                        model_variant: str = 'dlinear',
                        individual: bool = False,
                        kernel_size: int = 25,
                        **kwargs) -> nn.Module:
    """Factory function to create DLinear family models.
    
    Args:
        seq_len: Length of input sequences
        n_vars: Number of variables/features
        pred_len: Prediction length (for forecasting tasks)
        num_classes: Number of output classes
        task_type: Type of task ('classification', 'regression', 'forecasting')
        model_variant: Model variant ('dlinear', 'nlinear', 'linear')
        individual: Whether to use individual linear layers per variable
        kernel_size: Kernel size for moving average in DLinear
        **kwargs: Additional arguments
    Returns:
        nn.Module: Initialized model
    """
    if model_variant == 'dlinear':
        return DLinear(
            seq_len=seq_len,
            pred_len=pred_len,
            n_vars=n_vars,
            kernel_size=kernel_size,
            individual=individual,
            num_classes=num_classes,
            task_type=task_type,
            **kwargs
        )
    elif model_variant == 'nlinear':
        return NLinear(
            seq_len=seq_len,
            pred_len=pred_len,
            n_vars=n_vars,
            individual=individual,
            num_classes=num_classes,
            task_type=task_type,
            **kwargs
        )
    elif model_variant == 'linear':
        return LinearModel(
            seq_len=seq_len,
            pred_len=pred_len,
            n_vars=n_vars,
            individual=individual,
            num_classes=num_classes,
            task_type=task_type,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown model variant: {model_variant}. Available: ['dlinear', 'nlinear', 'linear']")



def analyze_decomposition(x: torch.Tensor, kernel_size: int = 25) -> dict:
    """Analyze time series decomposition components.
    
    Args:
        x: Input time series (batch_size, n_vars, seq_len)
        kernel_size: Kernel size for moving average
    Returns:
        dict: Analysis results
    """
    decomp = SeriesDecomposition(kernel_size)
    seasonal, trend = decomp(x)
    
    seasonal_var = torch.var(seasonal, dim=-1).mean().item()
    trend_var = torch.var(trend, dim=-1).mean().item()
    total_var = torch.var(x, dim=-1).mean().item()
    
    seasonal_ratio = seasonal_var / total_var
    trend_ratio = trend_var / total_var
    
    return {
        'seasonal_variance_ratio': seasonal_ratio,
        'trend_variance_ratio': trend_ratio,
        'seasonal_dominance': seasonal_ratio > trend_ratio,
        'decomposition_quality': seasonal_ratio + trend_ratio
    }