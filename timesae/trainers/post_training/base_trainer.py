"""
Base trainer class for black-box models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time
import logging
from pathlib import Path
from typing import Dict, Optional, Callable, Tuple
import numpy as np
from abc import ABC, abstractmethod


class BaseBlackBoxTrainer(ABC):
    """Base trainer for black-box models."""
    
    def __init__(self,
                 model: nn.Module,
                 optimizer: optim.Optimizer,
                 scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 save_dir: str = 'checkpoints',
                 log_interval: int = 100):
        
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_dir = Path(save_dir)
        self.log_interval = log_interval
        
        self.save_dir.mkdir(exist_ok=True)
        
        self.epoch = 0
        self.step = 0
        self.best_val_loss = float('inf')
        
        self.setup_logging()
    
    def setup_logging(self):
        """Setup logging."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
    
    @abstractmethod
    def compute_loss(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Compute loss for a batch. Must be implemented by subclasses."""
        pass
    
    def train_step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, float]:
        """Single training step."""
        self.model.train()
        
        x, y = batch
        x, y = x.to(self.device), y.to(self.device)
        
        self.optimizer.zero_grad()
        
        loss = self.compute_loss((x, y))
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        if self.scheduler:
            self.scheduler.step()
        
        self.step += 1
        
        return {'loss': loss.item()}
    
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate model on validation set."""
        self.model.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch in dataloader:
                x, y = batch
                x, y = x.to(self.device), y.to(self.device)
                
                loss = self.compute_loss((x, y))
                total_loss += loss.item()
                
                # Compute accuracy if classification task
                if hasattr(self.model, 'task_type') and self.model.task_type == 'classification':
                    predictions = self.model(x)
                    if predictions.dim() > 1 and predictions.size(1) > 1:
                        predicted = torch.argmax(predictions, dim=1)
                        if y.dim() > 1:
                            y = torch.argmax(y, dim=1)
                        total_correct += (predicted == y).sum().item()
                        total_samples += y.size(0)
        
        avg_loss = total_loss / len(dataloader)
        metrics = {'val_loss': avg_loss}
        
        if total_samples > 0:
            accuracy = total_correct / total_samples
            metrics['val_accuracy'] = accuracy
        
        return metrics
    
    def save_checkpoint(self, metrics: Dict[str, float], is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'step': self.step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'metrics': metrics,
            'best_val_loss': self.best_val_loss
        }
        
        # Save latest checkpoint
        latest_path = self.save_dir / 'latest.pt'
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.save_dir / 'best.pt'
            torch.save(checkpoint, best_path)
            self.logger.info(f"New best model saved with val_loss: {metrics.get('val_loss', 0):.6f}")
        
        # Save epoch checkpoint
        epoch_path = self.save_dir / f'epoch_{self.epoch}.pt'
        torch.save(checkpoint, epoch_path)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.epoch = checkpoint['epoch']
        self.step = checkpoint['step']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        self.logger.info(f"Loaded checkpoint from epoch {self.epoch}")
    
    def train(self,
              train_dataloader: DataLoader,
              val_dataloader: DataLoader,
              num_epochs: int,
              patience: int = 10):
        """Main training loop."""
        
        self.logger.info(f"Starting training for {num_epochs} epochs")
        
        patience_counter = 0
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            
            # Training phase
            epoch_start_time = time.time()
            epoch_loss = 0.0
            num_batches = 0
            
            for batch_idx, batch in enumerate(train_dataloader):
                metrics = self.train_step(batch)
                epoch_loss += metrics['loss']
                num_batches += 1
                
                if self.step % self.log_interval == 0:
                    self.logger.info(
                        f"Epoch {epoch}, Step {self.step}, "
                        f"Loss: {metrics['loss']:.6f}, "
                        f"LR: {self.optimizer.param_groups[0]['lr']:.6f}"
                    )
            
            avg_train_loss = epoch_loss / num_batches
            epoch_time = time.time() - epoch_start_time
            
            # Validation phase
            val_metrics = self.evaluate(val_dataloader)
            val_loss = val_metrics['val_loss']
            
            self.logger.info(
                f"Epoch {epoch}: "
                f"Train Loss: {avg_train_loss:.6f}, "
                f"Val Loss: {val_loss:.6f}, "
                f"Time: {epoch_time:.2f}s"
            )
            
            if 'val_accuracy' in val_metrics:
                self.logger.info(f"Val Accuracy: {val_metrics['val_accuracy']:.4f}")
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            self.save_checkpoint(val_metrics, is_best)
            
            # Early stopping
            if patience_counter >= patience:
                self.logger.info(f"Early stopping triggered after {patience} epochs without improvement")
                break
        
        self.logger.info("Training completed")
    
    def predict(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """Generate predictions on test set."""
        self.model.eval()
        
        predictions = []
        targets = []
        
        with torch.no_grad():
            for batch in dataloader:
                x, y = batch
                x = x.to(self.device)
                
                pred = self.model(x)
                
                predictions.append(pred.cpu().numpy())
                targets.append(y.numpy())
        
        predictions = np.concatenate(predictions, axis=0)
        targets = np.concatenate(targets, axis=0)
        
        return predictions, targets