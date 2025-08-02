import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import os
import time
from typing import Dict, Optional, Callable, Tuple
import logging
from pathlib import Path
import json

from models import TimeSAE
from loss import TimeSAELoss, CounterfactualGenerator, FaithfulnessEvaluator


class TimeSAETrainer:
    """Distributed trainer for TimeSAE on multiple A100 GPUs."""
    
    def __init__(self, 
                 model: TimeSAE,
                 loss_fn: TimeSAELoss,
                 optimizer: optim.Optimizer,
                 scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
                 device: str = 'cuda',
                 log_dir: str = 'logs',
                 checkpoint_dir: str = 'checkpoints',
                 log_interval: int = 100,
                 save_interval: int = 1000):
        
        self.device = device
        self.model = model.to(device)
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        
        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_interval = log_interval
        self.save_interval = save_interval
        
        self.log_dir.mkdir(exist_ok=True)
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        self.cf_generator = CounterfactualGenerator()
        self.faithfulness_evaluator = FaithfulnessEvaluator()
        
        self.rank = int(os.environ.get('RANK', 0))
        self.world_size = int(os.environ.get('WORLD_SIZE', 1))
        self.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        
        self.setup_logging()
        
        if self.world_size > 1:
            self.setup_distributed()
        
        self.step = 0
        self.epoch = 0
        
    def setup_logging(self):
        """Setup logging for distributed training."""
        logging.basicConfig(
            level=logging.INFO,
            format=f'[Rank {self.rank}] %(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.log_dir / f'train_rank_{self.rank}.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def setup_distributed(self):
        """Setup distributed training with DDP."""
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=self.world_size,
            rank=self.rank
        )
        
        torch.cuda.set_device(self.local_rank)
        self.device = f'cuda:{self.local_rank}'
        self.model = self.model.to(self.device)
        
        self.model = DDP(
            self.model,
            device_ids=[self.local_rank],
            output_device=self.local_rank,
            find_unused_parameters=True
        )
        
        self.logger.info(f"Initialized DDP on rank {self.rank}, local_rank {self.local_rank}")
    
    def save_checkpoint(self, epoch: int, step: int, metrics: Dict[str, float]):
        """Save model checkpoint."""
        if self.rank == 0:
            checkpoint = {
                'epoch': epoch,
                'step': step,
                'model_state_dict': self.model.module.state_dict() if hasattr(self.model, 'module') else self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                'metrics': metrics,
                'model_config': {
                    'input_shape': self.model.module.input_shape if hasattr(self.model, 'module') else self.model.input_shape,
                    'concept_dim': self.model.module.concept_dim if hasattr(self.model, 'module') else self.model.concept_dim,
                    'activation_type': self.model.module.activation_type if hasattr(self.model, 'module') else self.model.activation_type,
                }
            }
            
            checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}_step_{step}.pt'
            torch.save(checkpoint, checkpoint_path)
            
            latest_path = self.checkpoint_dir / 'latest.pt'
            torch.save(checkpoint, latest_path)
            
            self.logger.info(f"Saved checkpoint at epoch {epoch}, step {step}")
    
    def load_checkpoint(self, checkpoint_path: str) -> Dict[str, float]:
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        if hasattr(self.model, 'module'):
            self.model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.epoch = checkpoint['epoch']
        self.step = checkpoint['step']
        
        self.logger.info(f"Loaded checkpoint from epoch {self.epoch}, step {self.step}")
        
        return checkpoint['metrics']
    
    def train_step(self, 
                   batch: torch.Tensor, 
                   f_model: Optional[Callable] = None) -> Dict[str, float]:
        """Single training step with distributed support."""
        
        self.model.train()
        batch = batch.to(self.device)
        
        if hasattr(self.model, 'module'):
            model = self.model.module
        else:
            model = self.model
        
        if hasattr(model.encoder.activation, 'update_gamma'):
            progress = self.step / 100000.0
            model.encoder.activation.update_gamma(progress)
        
        x_recon, concepts = self.model(batch)
        
        f_outputs_anchor = None
        f_outputs_positive = None
        f_outputs_negative = None
        
        if f_model is not None:
            with torch.no_grad():
                f_outputs_anchor = f_model(batch)
            
            positive_outputs, negative_outputs = self.cf_generator.create_positive_negative_pairs(
                f_model, batch, model.decoder, concepts
            )
            
            f_outputs_positive = positive_outputs[:batch.size(0)]
            f_outputs_negative = negative_outputs[:batch.size(0)]
        
        losses = self.loss_fn(
            x=batch,
            x_recon=x_recon,
            concepts=concepts,
            encoder=model.encoder,
            decoder=model.decoder,
            activation_type=model.activation_type,
            f_model=f_model,
            f_outputs_anchor=f_outputs_anchor,
            f_outputs_positive=f_outputs_positive,
            f_outputs_negative=f_outputs_negative
        )
        
        self.optimizer.zero_grad()
        losses['total'].backward()
        
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        if self.scheduler:
            self.scheduler.step()
        
        self.step += 1
        
        return {k: v.item() for k, v in losses.items()}
    
    def evaluate(self, 
                 dataloader: DataLoader,
                 f_model: Optional[Callable] = None) -> Dict[str, float]:
        """Evaluate model on validation set."""
        
        self.model.eval()
        total_losses = {}
        num_batches = 0
        
        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(self.device)
                
                x_recon, concepts = self.model(batch)
                
                if hasattr(self.model, 'module'):
                    model = self.model.module
                else:
                    model = self.model
                
                losses = self.loss_fn(
                    x=batch,
                    x_recon=x_recon,
                    concepts=concepts,
                    encoder=model.encoder,
                    decoder=model.decoder,
                    activation_type=model.activation_type,
                    f_model=f_model
                )
                
                for k, v in losses.items():
                    if k not in total_losses:
                        total_losses[k] = 0
                    total_losses[k] += v.item()
                
                num_batches += 1
        
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        
        if self.world_size > 1:
            for k in avg_losses:
                tensor = torch.tensor(avg_losses[k]).to(self.device)
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                avg_losses[k] = tensor.item() / self.world_size
        
        return avg_losses
    
    def compute_faithfulness_metrics(self, 
                                   dataloader: DataLoader,
                                   f_model: Callable) -> Dict[str, float]:
        """Compute faithfulness metrics on evaluation set."""
        
        self.model.eval()
        faithfulness_scores = []
        
        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(self.device)
                
                concepts = self.model.module.encode(batch) if hasattr(self.model, 'module') else self.model.encode(batch)
                
                importance_scores = torch.abs(concepts)
                
                modified_concepts = self.faithfulness_evaluator.remove_top_concepts(
                    concepts, importance_scores, removal_ratio=0.1
                )
                
                x_modified = self.model.module.decode(modified_concepts) if hasattr(self.model, 'module') else self.model.decode(modified_concepts)
                
                faithfulness = self.faithfulness_evaluator.compute_faithfulness_score(
                    f_model, batch, x_modified
                )
                
                faithfulness_scores.append(faithfulness)
        
        all_scores = torch.cat(faithfulness_scores, dim=0)
        
        metrics = {
            'faithfulness_mean': all_scores.mean().item(),
            'faithfulness_std': all_scores.std().item(),
            'faithfulness_median': all_scores.median().item()
        }
        
        if self.world_size > 1:
            for k in metrics:
                tensor = torch.tensor(metrics[k]).to(self.device)
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                metrics[k] = tensor.item() / self.world_size
        
        return metrics
    
    def train(self, 
              train_dataloader: DataLoader,
              val_dataloader: DataLoader,
              num_epochs: int,
              f_model: Optional[Callable] = None):
        """Main training loop with distributed support."""
        
        self.logger.info(f"Starting training for {num_epochs} epochs")
        self.logger.info(f"Training on {self.world_size} GPUs")
        
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            
            if self.world_size > 1 and hasattr(train_dataloader.sampler, 'set_epoch'):
                train_dataloader.sampler.set_epoch(epoch)
            
            epoch_start_time = time.time()
            epoch_losses = {}
            num_batches = 0
            
            for batch_idx, batch in enumerate(train_dataloader):
                step_losses = self.train_step(batch, f_model)
                
                for k, v in step_losses.items():
                    if k not in epoch_losses:
                        epoch_losses[k] = 0
                    epoch_losses[k] += v
                
                num_batches += 1
                
                if self.step % self.log_interval == 0 and self.rank == 0:
                    avg_losses = {k: v / num_batches for k, v in epoch_losses.items()}
                    self.logger.info(
                        f"Epoch {epoch}, Step {self.step}, "
                        f"Total Loss: {avg_losses['total']:.6f}, "
                        f"Recon: {avg_losses['reconstruction']:.6f}, "
                        f"Sparsity: {avg_losses['sparsity']:.6f}"
                    )
                
                if self.step % self.save_interval == 0:
                    val_losses = self.evaluate(val_dataloader, f_model)
                    
                    if self.rank == 0:
                        self.logger.info(f"Validation losses: {val_losses}")
                        
                        if val_losses['total'] < best_val_loss:
                            best_val_loss = val_losses['total']
                            self.save_checkpoint(epoch, self.step, val_losses)
            
            epoch_time = time.time() - epoch_start_time
            
            if self.rank == 0:
                avg_epoch_losses = {k: v / num_batches for k, v in epoch_losses.items()}
                self.logger.info(
                    f"Epoch {epoch} completed in {epoch_time:.2f}s, "
                    f"Avg Loss: {avg_epoch_losses['total']:.6f}"
                )
            
            if f_model is not None and epoch % 5 == 0:
                faithfulness_metrics = self.compute_faithfulness_metrics(val_dataloader, f_model)
                if self.rank == 0:
                    self.logger.info(f"Faithfulness metrics: {faithfulness_metrics}")
        
        if self.world_size > 1:
            dist.destroy_process_group()
        
        self.logger.info("Training completed")
    
    def explain(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """Generate explanation for input time series."""
        self.model.eval()
        x = x.to(self.device)
        
        with torch.no_grad():
            if hasattr(self.model, 'module'):
                model = self.model.module
            else:
                model = self.model
            
            concepts = model.encode(x)
            x_recon = model.decode(concepts)
            
            contributions = model.get_concept_contributions(concepts)
        
        return concepts, x_recon, contributions


def create_distributed_dataloader(dataset, 
                                batch_size: int,
                                num_workers: int = 4,
                                shuffle: bool = True) -> DataLoader:
    """Create distributed dataloader for multi-GPU training."""
    
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    
    if world_size > 1:
        sampler = DistributedSampler(dataset, shuffle=shuffle)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True
        )
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True
        )
    
    return dataloader


def setup_model_and_optimizer(input_shape: Tuple[int, int],
                            concept_dim: Optional[int] = None,
                            learning_rate: float = 1e-3,
                            weight_decay: float = 1e-4) -> Tuple[TimeSAE, TimeSAELoss, optim.Optimizer, optim.lr_scheduler._LRScheduler]:
    """Setup model, loss, optimizer and scheduler."""
    
    model = TimeSAE(
        input_shape=input_shape,
        concept_dim=concept_dim,
        activation_type="jumprelu",
        use_temporal_conv=True,
        temporal_hidden_dim=128
    )
    
    loss_fn = TimeSAELoss(
        eta=0.1,
        alpha=0.5,
        lam=0.1,
        temperature=0.1,
        label_weight=1.0
    )
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.999)
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=100000,
        eta_min=1e-6
    )
    
    return model, loss_fn, optimizer, scheduler