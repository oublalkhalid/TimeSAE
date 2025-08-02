"""
Transformer trainer for time series tasks.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Tuple, Optional
import argparse
from pathlib import Path

from .base_trainer import BaseBlackBoxTrainer
from blackbox_models.transformer import create_transformer_model


class TransformerTrainer(BaseBlackBoxTrainer):
    """Trainer specifically for Transformer models."""
    
    def __init__(self, 
                 model: nn.Module,
                 optimizer: optim.Optimizer,
                 scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
                 label_smoothing: float = 0.0,
                 **kwargs):
        super().__init__(model, optimizer, scheduler, **kwargs)
        
        self.label_smoothing = label_smoothing
        
        # Loss functions
        if hasattr(model, 'task_type'):
            if model.task_type == 'classification':
                self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
            else:  # regression
                self.criterion = nn.MSELoss()
        else:
            self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    def compute_loss(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Compute loss for transformer model."""
        x, y = batch
        
        predictions = self.model(x)
        
        if hasattr(self.model, 'task_type') and self.model.task_type == 'regression':
            if y.dim() > 1:
                y = y.squeeze(-1)
            if predictions.dim() > 1 and predictions.size(-1) == 1:
                predictions = predictions.squeeze(-1)
            loss = self.criterion(predictions, y)
        else:
            # Classification
            if y.dim() > 1 and y.size(-1) > 1:
                y = y.argmax(dim=-1)
            loss = self.criterion(predictions, y)
        
        return loss
    
    def get_attention_weights(self, x: torch.Tensor, layer_idx: int = -1) -> torch.Tensor:
        """Extract attention weights from transformer."""
        self.model.eval()
        
        with torch.no_grad():
            if hasattr(self.model, 'attention_weights'):
                attention_weights = self.model.attention_weights(x, layer_idx)
                return attention_weights
            else:
                self.logger.warning("Model does not support attention weight extraction")
                return None


def create_transformer_trainer(args):
    """Create transformer trainer from arguments."""
    
    # Create model
    model = create_transformer_model(
        seq_len=args.seq_len,
        n_vars=args.n_vars,
        num_classes=args.num_classes,
        task_type=args.task_type,
        model_size=args.model_size,
        dropout=args.dropout
    )
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999)
    )
    
    # Create scheduler
    if args.use_scheduler:
        if args.scheduler_type == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=args.num_epochs,
                eta_min=args.learning_rate * 0.01
            )
        elif args.scheduler_type == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                optimizer,
                step_size=args.step_size,
                gamma=args.gamma
            )
        else:
            scheduler = None
    else:
        scheduler = None
    
    # Create trainer
    trainer = TransformerTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=args.device,
        save_dir=args.save_dir,
        log_interval=args.log_interval,
        label_smoothing=args.label_smoothing
    )
    
    return trainer


def main():
    """Main training function for transformer models."""
    parser = argparse.ArgumentParser(description='Train Transformer for Time Series')
    
    # Model parameters
    parser.add_argument('--seq_len', type=int, default=100, help='Sequence length')
    parser.add_argument('--n_vars', type=int, default=1, help='Number of variables')
    parser.add_argument('--num_classes', type=int, default=10, help='Number of classes')
    parser.add_argument('--task_type', type=str, default='classification', 
                       choices=['classification', 'regression'], help='Task type')
    parser.add_argument('--model_size', type=str, default='base', 
                       choices=['small', 'base', 'large'], help='Model size')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--label_smoothing', type=float, default=0.0, help='Label smoothing')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    
    # Scheduler parameters
    parser.add_argument('--use_scheduler', action='store_true', help='Use learning rate scheduler')
    parser.add_argument('--scheduler_type', type=str, default='cosine', 
                       choices=['cosine', 'step'], help='Scheduler type')
    parser.add_argument('--step_size', type=int, default=30, help='Step size for StepLR')
    parser.add_argument('--gamma', type=float, default=0.1, help='Gamma for StepLR')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--train_split', type=float, default=0.7, help='Train split ratio')
    parser.add_argument('--val_split', type=float, default=0.15, help='Validation split ratio')
    
    # System parameters
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--save_dir', type=str, default='checkpoints/transformer', 
                       help='Save directory')
    parser.add_argument('--log_interval', type=int, default=100, help='Log interval')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # Resume training
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    
    # Create save directory
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    
    # Load data (placeholder - implement your data loading logic)
    from torch.utils.data import TensorDataset, random_split
    
    # Example synthetic data
    data = torch.randn(1000, args.n_vars, args.seq_len)
    if args.task_type == 'classification':
        labels = torch.randint(0, args.num_classes, (1000,))
    else:
        labels = torch.randn(1000, 1)
    
    dataset = TensorDataset(data, labels)
    
    # Split dataset
    train_size = int(args.train_split * len(dataset))
    val_size = int(args.val_split * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4
    )
    
    # Create trainer
    trainer = create_transformer_trainer(args)
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train model
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        num_epochs=args.num_epochs,
        patience=args.patience
    )
    
    # Evaluate on test set
    test_metrics = trainer.evaluate(test_loader)
    print(f"Test metrics: {test_metrics}")
    
    # Generate predictions
    predictions, targets = trainer.predict(test_loader)
    
    # Save final results
    results = {
        'test_metrics': test_metrics,
        'predictions': predictions,
        'targets': targets
    }
    
    results_path = Path(args.save_dir) / 'test_results.pt'
    torch.save(results, results_path)
    
    print(f"Results saved to {results_path}")


if __name__ == '__main__':
    main()