"""
DLinear trainer for time series tasks.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Optional
import argparse
from pathlib import Path

from .base_trainer import BaseBlackBoxTrainer
from blackbox_models.dlinear import create_dlinear_model, analyze_decomposition


class DLinearTrainer(BaseBlackBoxTrainer):
    """Trainer specifically for DLinear family models."""
    
    def __init__(self, 
                 model: nn.Module,
                 optimizer: optim.Optimizer,
                 scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
                 **kwargs):
        super().__init__(model, optimizer, scheduler, **kwargs)
        
        # Loss functions based on task type
        if hasattr(model, 'task_type'):
            if model.task_type == 'classification':
                self.criterion = nn.CrossEntropyLoss()
            elif model.task_type == 'regression':
                self.criterion = nn.MSELoss()
            elif model.task_type == 'forecasting':
                self.criterion = nn.MSELoss()
        else:
            self.criterion = nn.MSELoss()
    
    def compute_loss(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Compute loss for DLinear model."""
        x, y = batch
        
        predictions = self.model(x)
        
        if hasattr(self.model, 'task_type'):
            if self.model.task_type == 'classification':
                if y.dim() > 1 and y.size(-1) > 1:
                    y = y.argmax(dim=-1)
                loss = self.criterion(predictions, y)
            elif self.model.task_type == 'forecasting':
                # For forecasting, y should have shape (batch, n_vars, pred_len)
                loss = self.criterion(predictions, y)
            else:  # regression
                if y.dim() > 1:
                    y = y.squeeze(-1)
                if predictions.dim() > 1 and predictions.size(-1) == 1:
                    predictions = predictions.squeeze(-1)
                loss = self.criterion(predictions, y)
        else:
            loss = self.criterion(predictions, y)
        
        return loss
    
    def analyze_time_series_decomposition(self, dataloader, num_samples: int = 100):
        """Analyze time series decomposition for DLinear models."""
        if not hasattr(self.model, 'decomposition'):
            self.logger.warning("Model does not support decomposition analysis")
            return None
        
        self.model.eval()
        decomposition_stats = []
        
        with torch.no_grad():
            for batch_idx, (x, _) in enumerate(dataloader):
                if batch_idx * x.size(0) >= num_samples:
                    break
                
                x = x.to(self.device)
                
                # Analyze decomposition for this batch
                if hasattr(self.model, 'kernel_size'):
                    kernel_size = self.model.kernel_size
                else:
                    kernel_size = 25  # Default
                
                stats = analyze_decomposition(x, kernel_size)
                decomposition_stats.append(stats)
        
        # Average statistics
        avg_stats = {}
        for key in decomposition_stats[0].keys():
            avg_stats[key] = sum(stats[key] for stats in decomposition_stats) / len(decomposition_stats)
        
        self.logger.info("Time Series Decomposition Analysis:")
        for key, value in avg_stats.items():
            self.logger.info(f"  {key}: {value:.4f}")
        
        return avg_stats


def create_dlinear_trainer(args):
    """Create DLinear trainer from arguments."""
    
    # Create model
    model = create_dlinear_model(
        seq_len=args.seq_len,
        n_vars=args.n_vars,
        pred_len=args.pred_len,
        num_classes=args.num_classes,
        task_type=args.task_type,
        model_variant=args.model_variant,
        individual=args.individual,
        kernel_size=args.kernel_size
    )
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Create scheduler
    if args.use_scheduler:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.num_epochs,
            eta_min=args.learning_rate * 0.01
        )
    else:
        scheduler = None
    
    # Create trainer
    trainer = DLinearTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=args.device,
        save_dir=args.save_dir,
        log_interval=args.log_interval
    )
    
    return trainer


def main():
    """Main training function for DLinear models."""
    parser = argparse.ArgumentParser(description='Train DLinear for Time Series')
    
    # Model parameters
    parser.add_argument('--seq_len', type=int, default=96, help='Sequence length')
    parser.add_argument('--pred_len', type=int, default=24, help='Prediction length')
    parser.add_argument('--n_vars', type=int, default=7, help='Number of variables')
    parser.add_argument('--num_classes', type=int, default=10, help='Number of classes')
    parser.add_argument('--task_type', type=str, default='forecasting',
                       choices=['classification', 'regression', 'forecasting'], help='Task type')
    parser.add_argument('--model_variant', type=str, default='dlinear',
                       choices=['dlinear', 'nlinear', 'linear'], help='Model variant')
    parser.add_argument('--individual', action='store_true', help='Use individual linear layers')
    parser.add_argument('--kernel_size', type=int, default=25, help='Moving average kernel size')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--use_scheduler', action='store_true', help='Use learning rate scheduler')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--train_split', type=float, default=0.7, help='Train split ratio')
    parser.add_argument('--val_split', type=float, default=0.15, help='Validation split ratio')
    
    # System parameters
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--save_dir', type=str, default='checkpoints/dlinear', help='Save directory')
    parser.add_argument('--log_interval', type=int, default=100, help='Log interval')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # Analysis
    parser.add_argument('--analyze_decomposition', action='store_true', 
                       help='Analyze time series decomposition')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    
    # Create save directory
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    
    # Load data (example with synthetic data)
    from torch.utils.data import TensorDataset, DataLoader, random_split
    
    # Generate synthetic data based on task type
    if args.task_type == 'forecasting':
        # Input: (batch, n_vars, seq_len), Target: (batch, n_vars, pred_len)
        inputs = torch.randn(1000, args.n_vars, args.seq_len)
        targets = torch.randn(1000, args.n_vars, args.pred_len)
    elif args.task_type == 'classification':
        inputs = torch.randn(1000, args.n_vars, args.seq_len)
        targets = torch.randint(0, args.num_classes, (1000,))
    else:  # regression
        inputs = torch.randn(1000, args.n_vars, args.seq_len)
        targets = torch.randn(1000, 1)
    
    dataset = TensorDataset(inputs, targets)
    
    # Split dataset
    train_size = int(args.train_split * len(dataset))
    val_size = int(args.val_split * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create trainer
    trainer = create_dlinear_trainer(args)
    
    # Analyze decomposition before training
    if args.analyze_decomposition and args.model_variant == 'dlinear':
        print("Analyzing time series decomposition...")
        decomp_stats = trainer.analyze_time_series_decomposition(train_loader)
    
    # Train model
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        num_epochs=args.num_epochs,
        patience=args.patience
    )
    

    test_metrics = trainer.evaluate(test_loader)
    print(f"Test metrics: {test_metrics}")
    

    predictions, targets = trainer.predict(test_loader)
    

    if args.task_type == 'forecasting':
        mse = torch.mean((torch.tensor(predictions) - torch.tensor(targets)) ** 2)
        mae = torch.mean(torch.abs(torch.tensor(predictions) - torch.tensor(targets)))
        print(f"Test MSE: {mse:.6f}")
        print(f"Test MAE: {mae:.6f}")
    
    
    results = {
        'test_metrics': test_metrics,
        'predictions': predictions,
        'targets': targets,
        'args': vars(args)
    }
    
    results_path = Path(args.save_dir) / 'test_results.pt'
    torch.save(results, results_path)
    
    print(f"Results saved to {results_path}")


if __name__ == '__main__':
    main()