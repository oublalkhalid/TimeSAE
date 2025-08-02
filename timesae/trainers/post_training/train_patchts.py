"""
PatchTS trainer for time series tasks.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Optional
import argparse
from pathlib import Path

from .base_trainer import BaseBlackBoxTrainer
from blackbox_models.patchts import create_patchts_model


class PatchTSTrainer(BaseBlackBoxTrainer):
    """Trainer specifically for PatchTS models."""
    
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
        """Compute loss for PatchTS model."""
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
    
    def analyze_patch_attention(self, x: torch.Tensor) -> dict:
        """Analyze patch-level attention patterns."""
        self.model.eval()
        
        with torch.no_grad():
            # Get embeddings to analyze patch importance
            embeddings = self.model.get_embeddings(x)
            
            # Calculate patch statistics
            if hasattr(self.model, 'patch_len') and hasattr(self.model, 'stride'):
                patch_len = self.model.patch_len
                stride = self.model.stride
                seq_len = x.size(-1)
                
                num_patches = (seq_len - patch_len) // stride + 1
                
                analysis = {
                    'num_patches': num_patches,
                    'patch_length': patch_len,
                    'stride': stride,
                    'embedding_dim': embeddings.size(-1),
                    'embedding_norm': torch.norm(embeddings, dim=-1).mean().item()
                }
                
                return analysis
            else:
                return {'error': 'Model does not support patch analysis'}


def create_patchts_trainer(args):
    """Create PatchTS trainer from arguments."""
    
    # Create model
    model = create_patchts_model(
        seq_len=args.seq_len,
        n_vars=args.n_vars,
        num_classes=args.num_classes,
        task_type=args.task_type,
        patch_len=args.patch_len,
        stride=args.stride,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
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
        elif args.scheduler_type == 'warmup_cosine':
            # Warmup + Cosine scheduler
            from torch.optim.lr_scheduler import LambdaLR
            
            def lr_lambda(step):
                if step < args.warmup_steps:
                    return step / args.warmup_steps
                else:
                    progress = (step - args.warmup_steps) / (args.num_epochs * args.steps_per_epoch - args.warmup_steps)
                    return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))
            
            scheduler = LambdaLR(optimizer, lr_lambda)
        else:
            scheduler = None
    else:
        scheduler = None
    
    # Create trainer
    trainer = PatchTSTrainer(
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
    """Main training function for PatchTS models."""
    parser = argparse.ArgumentParser(description='Train PatchTS for Time Series')
    
    # Model parameters
    parser.add_argument('--seq_len', type=int, default=336, help='Sequence length')
    parser.add_argument('--n_vars', type=int, default=7, help='Number of variables')
    parser.add_argument('--num_classes', type=int, default=10, help='Number of classes')
    parser.add_argument('--task_type', type=str, default='classification',
                       choices=['classification', 'regression'], help='Task type')
    
    # PatchTS specific parameters
    parser.add_argument('--patch_len', type=int, default=16, help='Patch length')
    parser.add_argument('--stride', type=int, default=8, help='Patch stride')
    parser.add_argument('--d_model', type=int, default=128, help='Model dimension')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=3, help='Number of transformer layers')
    parser.add_argument('--dim_feedforward', type=int, default=256, help='Feedforward dimension')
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
                       choices=['cosine', 'warmup_cosine'], help='Scheduler type')
    parser.add_argument('--warmup_steps', type=int, default=1000, help='Warmup steps')
    parser.add_argument('--steps_per_epoch', type=int, default=None, help='Steps per epoch')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--train_split', type=float, default=0.7, help='Train split ratio')
    parser.add_argument('--val_split', type=float, default=0.15, help='Validation split ratio')
    
    # System parameters
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--save_dir', type=str, default='checkpoints/patchts', help='Save directory')
    parser.add_argument('--log_interval', type=int, default=100, help='Log interval')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # Analysis
    parser.add_argument('--analyze_patches', action='store_true', help='Analyze patch patterns')
    
    # Resume training
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    
    # Create save directory
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    
    # Load data (example with synthetic data)
    from torch.utils.data import TensorDataset, DataLoader, random_split
    
    # Generate synthetic data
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
    
    # Calculate steps per epoch for scheduler
    if args.steps_per_epoch is None:
        args.steps_per_epoch = len(train_dataset) // args.batch_size
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4,
        pin_memory=True
    )
    
    # Create trainer
    trainer = create_patchts_trainer(args)
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Analyze patch patterns before training
    if args.analyze_patches:
        print("Analyzing patch patterns...")
        sample_batch = next(iter(train_loader))[0][:5]  # First 5 samples
        sample_batch = sample_batch.to(trainer.device)
        
        patch_analysis = trainer.analyze_patch_attention(sample_batch)
        print("Patch Analysis Results:")
        for key, value in patch_analysis.items():
            print(f"  {key}: {value}")
    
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
    
    # Additional analysis for PatchTS
    if args.analyze_patches:
        print("\nPost-training patch analysis...")
        sample_batch = next(iter(test_loader))[0][:5]
        sample_batch = sample_batch.to(trainer.device)
        
        final_patch_analysis = trainer.analyze_patch_attention(sample_batch)
        print("Final Patch Analysis:")
        for key, value in final_patch_analysis.items():
            print(f"  {key}: {value}")
    
    # Compute task-specific metrics
    if args.task_type == 'classification':
        from sklearn.metrics import accuracy_score, classification_report
        
        if predictions.ndim > 1 and predictions.shape[1] > 1:
            pred_classes = predictions.argmax(axis=1)
        else:
            pred_classes = predictions.round()
        
        if targets.ndim > 1 and targets.shape[1] > 1:
            true_classes = targets.argmax(axis=1)
        else:
            true_classes = targets
        
        accuracy = accuracy_score(true_classes, pred_classes)
        print(f"Test Accuracy: {accuracy:.4f}")
        
        # Classification report
        report = classification_report(true_classes, pred_classes)
        print("Classification Report:")
        print(report)
    
    else:  # regression
        from sklearn.metrics import mean_squared_error, mean_absolute_error
        
        mse = mean_squared_error(targets, predictions)
        mae = mean_absolute_error(targets, predictions)
        
        print(f"Test MSE: {mse:.6f}")
        print(f"Test MAE: {mae:.6f}")
    
    # Save final results
    results = {
        'test_metrics': test_metrics,
        'predictions': predictions,
        'targets': targets,
        'model_config': {
            'seq_len': args.seq_len,
            'n_vars': args.n_vars,
            'patch_len': args.patch_len,
            'stride': args.stride,
            'd_model': args.d_model,
            'num_heads': args.num_heads,
            'num_layers': args.num_layers
        },
        'training_args': vars(args)
    }
    
    results_path = Path(args.save_dir) / 'test_results.pt'
    torch.save(results, results_path)
    
    print(f"Results saved to {results_path}")
    
    # Save model embeddings for analysis
    if args.analyze_patches:
        print("Extracting embeddings for further analysis...")
        all_embeddings = []
        all_labels = []
        
        trainer.model.eval()
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(trainer.device)
                embeddings = trainer.model.get_embeddings(batch_x)
                all_embeddings.append(embeddings.cpu())
                all_labels.append(batch_y)
        
        embeddings_data = {
            'embeddings': torch.cat(all_embeddings, dim=0),
            'labels': torch.cat(all_labels, dim=0)
        }
        
        embeddings_path = Path(args.save_dir) / 'embeddings.pt'
        torch.save(embeddings_data, embeddings_path)
        print(f"Embeddings saved to {embeddings_path}")


if __name__ == '__main__':
    main()