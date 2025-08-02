import os
import torch
import torch.multiprocessing as mp
from torch.utils.data import TensorDataset
import argparse
import logging
from pathlib import Path

from models import TimeSAE
from loss import TimeSAELoss
from trainer import TimeSAETrainer, create_distributed_dataloader, setup_model_and_optimizer
from utils import DatasetProcessor, TimeSAEEvaluator, ConceptInterpreter, create_experiment_config, save_experiment_results


def setup_distributed_environment(rank: int, world_size: int, port: str = '12355'):
    """Setup distributed training environment."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = port
    os.environ['RANK'] = str(rank)
    os.environ['LOCAL_RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)


def create_sample_black_box_model(input_shape: tuple, num_classes: int = 5):
    """Create a sample black-box model for testing."""
    D, T = input_shape
    
    class BlackBoxModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv1d(D, 64, 3, padding=1)
            self.conv2 = torch.nn.Conv1d(64, 128, 3, padding=1)
            self.pool = torch.nn.AdaptiveAvgPool1d(1)
            self.fc = torch.nn.Linear(128, num_classes)
            self.dropout = torch.nn.Dropout(0.2)
        
        def forward(self, x):
            x = torch.relu(self.conv1(x))
            x = torch.relu(self.conv2(x))
            x = self.pool(x).squeeze(-1)
            x = self.dropout(x)
            x = self.fc(x)
            return x
    
    return BlackBoxModel()


def train_worker(rank: int, world_size: int, args):
    """Worker function for distributed training."""
    
    setup_distributed_environment(rank, world_size, args.port)
    
    device = f'cuda:{rank}'
    torch.cuda.set_device(rank)
    
    config = create_experiment_config(
        input_shape=(args.n_features, args.n_timesteps),
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs
    )
    
    processor = DatasetProcessor(normalize=True, standardize=False)
    
    if args.synthetic_data:
        train_data = processor.create_synthetic_data(
            n_samples=args.n_train_samples,
            n_features=args.n_features,
            n_timesteps=args.n_timesteps,
            noise_level=0.1
        )
        
        val_data = processor.create_synthetic_data(
            n_samples=args.n_val_samples,
            n_features=args.n_features,
            n_timesteps=args.n_timesteps,
            noise_level=0.1
        )
        
        train_labels = torch.randint(0, 5, (args.n_train_samples,))
        val_labels = torch.randint(0, 5, (args.n_val_samples,))
    else:
        raise NotImplementedError("Real data loading not implemented in this example")
    
    train_dataset = TensorDataset(train_data, train_labels)
    val_dataset = TensorDataset(val_data, val_labels)
    
    train_dataloader = create_distributed_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=4,
        shuffle=True
    )
    
    val_dataloader = create_distributed_dataloader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=4,
        shuffle=False
    )
    
    model, loss_fn, optimizer, scheduler = setup_model_and_optimizer(
        input_shape=(args.n_features, args.n_timesteps),
        concept_dim=args.concept_dim,
        learning_rate=args.learning_rate
    )
    
    if args.use_black_box:
        f_model = create_sample_black_box_model(
            (args.n_features, args.n_timesteps),
            num_classes=5
        ).to(device)
        
        f_optimizer = torch.optim.Adam(f_model.parameters(), lr=1e-3)
        
        if rank == 0:
            print("Pre-training black-box model...")
        
        f_model.train()
        for epoch in range(10):
            for batch, labels in train_dataloader:
                batch = batch.to(device)
                labels = labels.to(device)
                
                f_optimizer.zero_grad()
                outputs = f_model(batch)
                loss = torch.nn.CrossEntropyLoss()(outputs, labels)
                loss.backward()
                f_optimizer.step()
        
        f_model.eval()
    else:
        f_model = None
    
    trainer = TimeSAETrainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        log_dir=args.log_dir,
        checkpoint_dir=args.checkpoint_dir,
        log_interval=args.log_interval,
        save_interval=args.save_interval
    )
    
    if rank == 0:
        print(f"Starting training on {world_size} GPUs...")
        print(f"Model has {sum(p.numel() for p in model.parameters())} parameters")
    
    trainer.train(
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        num_epochs=args.num_epochs,
        f_model=f_model
    )
    
    if rank == 0:
        print("Training completed. Running evaluation...")
        
        evaluator = TimeSAEEvaluator()
        results = evaluator.comprehensive_evaluation(
            model=trainer.model,
            dataloader=val_dataloader,
            f_model=f_model,
            device=device
        )
        
        print("Evaluation Results:")
        for category, metrics in results.items():
            print(f"\n{category.upper()}:")
            for metric, value in metrics.items():
                print(f"  {metric}: {value:.6f}")
        
        save_experiment_results(results, config, args.output_dir)
        
        if args.generate_explanations:
            print("Generating sample explanations...")
            
            sample_batch = next(iter(val_dataloader))[0][:5].to(device)
            
            concepts, x_recon, contributions = trainer.explain(sample_batch)
            
            visualizer = evaluator.visualizer
            
            for i in range(min(3, sample_batch.size(0))):
                save_path = Path(args.output_dir) / f'explanation_sample_{i}.png'
                visualizer.plot_time_series_with_concepts(
                    sample_batch,
                    x_recon,
                    concepts,
                    contributions,
                    sample_idx=i,
                    save_path=str(save_path)
                )
            
            concept_save_path = Path(args.output_dir) / 'concept_heatmap.png'
            visualizer.plot_concept_heatmap(
                concepts,
                save_path=str(concept_save_path)
            )
            
            interpreter = ConceptInterpreter()
            concept_analysis = interpreter.analyze_concept_activations(concepts)
            interpreter.assign_concept_names(concept_analysis)
            
            concept_summary = interpreter.get_concept_summary()
            
            with open(Path(args.output_dir) / 'concept_summary.txt', 'w') as f:
                f.write("CONCEPT INTERPRETATION SUMMARY\n")
                f.write("=" * 50 + "\n\n")
                for name, description in concept_summary.items():
                    f.write(f"{name}: {description}\n")
            
            print(f"Explanations saved to {args.output_dir}")


def main():
    """Main function for distributed training."""
    
    parser = argparse.ArgumentParser(description='TimeSAE Distributed Training')
    
    parser.add_argument('--n_features', type=int, default=5, help='Number of time series features')
    parser.add_argument('--n_timesteps', type=int, default=100, help='Number of timesteps')
    parser.add_argument('--concept_dim', type=int, default=None, help='Concept dimension (auto if None)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size per GPU')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--num_epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--world_size', type=int, default=3, help='Number of GPUs (default: 3 A100s)')
    parser.add_argument('--port', type=str, default='12355', help='Port for distributed training')
    
    parser.add_argument('--synthetic_data', action='store_true', help='Use synthetic data')
    parser.add_argument('--n_train_samples', type=int, default=5000, help='Number of training samples')
    parser.add_argument('--n_val_samples', type=int, default=1000, help='Number of validation samples')
    parser.add_argument('--use_black_box', action='store_true', help='Use black-box model for faithfulness')
    
    parser.add_argument('--log_dir', type=str, default='logs', help='Logging directory')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--output_dir', type=str, default='results', help='Output directory')
    parser.add_argument('--log_interval', type=int, default=100, help='Logging interval')
    parser.add_argument('--save_interval', type=int, default=1000, help='Save interval')
    
    parser.add_argument('--generate_explanations', action='store_true', help='Generate explanation visualizations')
    parser.add_argument('--resume_from', type=str, default=None, help='Resume training from checkpoint')
    
    args = parser.parse_args()
    
    if args.concept_dim is None:
        args.concept_dim = int(2.0 * args.n_features * args.n_timesteps)
    
    Path(args.log_dir).mkdir(exist_ok=True)
    Path(args.checkpoint_dir).mkdir(exist_ok=True)
    Path(args.output_dir).mkdir(exist_ok=True)
    
    print(f"TimeSAE Training Configuration:")
    print(f"  Input shape: ({args.n_features}, {args.n_timesteps})")
    print(f"  Concept dimension: {args.concept_dim}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Number of epochs: {args.num_epochs}")
    print(f"  Number of GPUs: {args.world_size}")
    print(f"  Synthetic data: {args.synthetic_data}")
    print(f"  Use black-box model: {args.use_black_box}")
    
    if args.world_size == 1:
        train_worker(0, 1, args)
    else:
        mp.spawn(
            train_worker,
            args=(args.world_size, args),
            nprocs=args.world_size,
            join=True
        )


if __name__ == '__main__':
    main()