"""
Utility functions for loading pretrained TimeSAE and black-box model checkpoints.
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional, Any
from pathlib import Path
import logging

from models import TimeSAE
from blackbox_models import get_model


# Dataset configurations
DATASET_CONFIGS = {
    'freqshapes': {
        'input_shape': (5, 100),
        'num_classes': 5,
        'task_type': 'classification',
        'domain': 'synthetic'
    },
    'seqcomb': {
        'input_shape': (1, 150),
        'num_classes': 3,
        'task_type': 'classification',
        'domain': 'synthetic'
    },
    'ecg': {
        'input_shape': (1, 187),
        'num_classes': 5,
        'task_type': 'classification',
        'domain': 'medical'
    },
    'pam': {
        'input_shape': (17, 100),
        'num_classes': 12,
        'task_type': 'classification',
        'domain': 'activity'
    },
    'etth1': {
        'input_shape': (7, 96),
        'num_classes': 1,
        'task_type': 'regression',
        'domain': 'energy'
    },
    'etth2': {
        'input_shape': (7, 96),
        'num_classes': 1,
        'task_type': 'regression',
        'domain': 'energy'
    }
}


class CheckpointLoader:
    """Utility class for loading pretrained checkpoints."""
    
    def __init__(self, checkpoint_dir: str = 'checkpoints'):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.logger = logging.getLogger(__name__)
    
    def load_timesae_model(self, 
                          model_type: str, 
                          dataset: str, 
                          device: str = 'cuda') -> Tuple[TimeSAE, Dict[str, Any]]:
        """Load pretrained TimeSAE model.
        
        Args:
            model_type: Type of model TimeSAE explains ('transformer', 'chronos', etc.)
            dataset: Dataset name ('ecg', 'freqshapes', etc.)
            device: Device to load model on
        Returns:
            Tuple of (model, checkpoint_info)
        """
        
        if dataset not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset: {dataset}. Available: {list(DATASET_CONFIGS.keys())}")
        
        config = DATASET_CONFIGS[dataset]
        input_shape = config['input_shape']
        concept_dim = int(2.0 * input_shape[0] * input_shape[1])  # r=2.0 expansion ratio
        
        # Create TimeSAE model
        timesae = TimeSAE(
            input_shape=input_shape,
            concept_dim=concept_dim,
            activation_type='jumprelu',
            use_temporal_conv=True,
            temporal_hidden_dim=128
        )
        
        # Load checkpoint
        checkpoint_path = self.checkpoint_dir / f'timesae_{model_type}' / f'{dataset}_best.pt'
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}. "
                f"Download with: python scripts/download_checkpoints.py --model {model_type} --dataset {dataset}"
            )
        
        self.logger.info(f"Loading TimeSAE checkpoint: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        timesae.load_state_dict(checkpoint['model_state_dict'])
        
        timesae.to(device)
        timesae.eval()
        
        # Extract checkpoint info
        checkpoint_info = {
            'model_type': model_type,
            'dataset': dataset,
            'epoch': checkpoint.get('epoch', -1),
            'metrics': checkpoint.get('metrics', {}),
            'config': checkpoint.get('config', {}),
            'dataset_info': checkpoint.get('dataset_info', {})
        }
        
        self.logger.info(f"Loaded TimeSAE model - AUPRC: {checkpoint_info['metrics'].get('auprc', 'N/A'):.4f}")
        
        return timesae, checkpoint_info
    
    def load_blackbox_model(self, 
                           model_type: str, 
                           dataset: str, 
                           device: str = 'cuda') -> Tuple[nn.Module, Dict[str, Any]]:
        """Load pretrained black-box model.
        
        Args:
            model_type: Type of black-box model ('transformer', 'patchts', 'dlinear')
            dataset: Dataset name
            device: Device to load model on
        Returns:
            Tuple of (model, checkpoint_info)
        """
        
        if dataset not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset: {dataset}")
        
        config = DATASET_CONFIGS[dataset]
        
        # Create model based on type
        model_kwargs = {
            'seq_len': config['input_shape'][1],
            'n_vars': config['input_shape'][0],
            'num_classes': config['num_classes'],
            'task_type': config['task_type']
        }
        
        if model_type == 'transformer':
            model = get_model('transformer', **model_kwargs, model_size='base')
        elif model_type == 'patchts':
            model = get_model('patchts', **model_kwargs, patch_len=16, stride=8)
        elif model_type == 'dlinear':
            model = get_model('dlinear', **model_kwargs, pred_len=1 if config['task_type'] != 'forecasting' else 24)
        else:
            raise ValueError(f"Unknown black-box model type: {model_type}")
        
        # Load checkpoint
        checkpoint_path = self.checkpoint_dir / 'blackbox_models' / model_type / f'{dataset}_best.pt'
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Black-box checkpoint not found: {checkpoint_path}. "
                f"Download with: python scripts/download_checkpoints.py --blackbox {model_type} --dataset {dataset}"
            )
        
        self.logger.info(f"Loading black-box checkpoint: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        model.to(device)
        model.eval()
        
        # Extract checkpoint info
        checkpoint_info = {
            'model_type': model_type,
            'dataset': dataset,
            'epoch': checkpoint.get('epoch', -1),
            'metrics': checkpoint.get('metrics', {}),
            'accuracy': checkpoint.get('metrics', {}).get('val_accuracy', 'N/A')
        }
        
        self.logger.info(f"Loaded {model_type} model - Accuracy: {checkpoint_info['accuracy']}")
        
        return model, checkpoint_info
    
    def load_explanation_pipeline(self, 
                                 model_type: str, 
                                 dataset: str, 
                                 device: str = 'cuda') -> Tuple[TimeSAE, nn.Module, Dict[str, Any]]:
        """Load complete explanation pipeline (TimeSAE + black-box model).
        
        Args:
            model_type: Type of model to explain
            dataset: Dataset name
            device: Device to load models on
        Returns:
            Tuple of (timesae_model, blackbox_model, combined_info)
        """
        
        # Load TimeSAE model
        timesae, timesae_info = self.load_timesae_model(model_type, dataset, device)
        
        # Load black-box model (if available)
        blackbox_model = None
        blackbox_info = {}
        
        if model_type in ['transformer', 'patchts', 'dlinear']:
            try:
                blackbox_model, blackbox_info = self.load_blackbox_model(model_type, dataset, device)
            except FileNotFoundError:
                self.logger.warning(f"Black-box model not found for {model_type}. Using pretrained model.")
                # For pretrained models, create the model without loading checkpoint
                if model_type == 'chronos':
                    from blackbox_models import get_pretrained_model
                    blackbox_model = get_pretrained_model('chronos', model_size='small')
                elif model_type == 'timegpt':
                    from blackbox_models import create_timegpt_model
                    blackbox_model = create_timegpt_model(use_api=False)  # Local approximation
                elif model_type == 'timefm':
                    from blackbox_models import load_pretrained_timefm
                    blackbox_model = load_pretrained_timefm(model_size='base')
                
                if blackbox_model:
                    blackbox_model.to(device)
                    blackbox_model.eval()
        
        # Combine information
        combined_info = {
            'timesae': timesae_info,
            'blackbox': blackbox_info,
            'dataset_config': DATASET_CONFIGS[dataset]
        }
        
        return timesae, blackbox_model, combined_info
    
    def get_sample_data(self, dataset: str, num_samples: int = 5, device: str = 'cuda') -> torch.Tensor:
        """Generate sample data for testing models.
        
        Args:
            dataset: Dataset name
            num_samples: Number of samples to generate
            device: Device to create tensors on
        Returns:
            torch.Tensor: Sample data
        """
        
        if dataset not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset: {dataset}")
        
        config = DATASET_CONFIGS[dataset]
        input_shape = config['input_shape']
        
        # Generate synthetic data based on dataset characteristics
        if dataset == 'ecg':
            # ECG-like signal with QRS complexes
            sample_data = torch.randn(num_samples, input_shape[0], input_shape[1], device=device)
            # Add some characteristic ECG patterns
            for i in range(num_samples):
                # Add QRS complex-like spikes
                qrs_positions = torch.randint(20, input_shape[1]-20, (3,))
                for pos in qrs_positions:
                    sample_data[i, 0, pos-2:pos+3] += torch.tensor([-0.5, -1.0, 2.0, -1.0, -0.5], device=device)
        
        elif dataset == 'freqshapes':
            # Frequency-based patterns
            sample_data = torch.zeros(num_samples, input_shape[0], input_shape[1], device=device)
            for i in range(num_samples):
                for j in range(input_shape[0]):
                    freq = torch.rand(1, device=device) * 3 + 0.5  # 0.5 to 3.5 Hz
                    t = torch.linspace(0, 4*torch.pi, input_shape[1], device=device)
                    sample_data[i, j] = torch.sin(freq * t) + 0.1 * torch.randn(input_shape[1], device=device)
        
        elif dataset in ['etth1', 'etth2']:
            # Energy-like data with trends
            sample_data = torch.randn(num_samples, input_shape[0], input_shape[1], device=device)
            # Add trend and seasonality
            for i in range(num_samples):
                trend = torch.linspace(-1, 1, input_shape[1], device=device) * torch.rand(1, device=device)
                seasonal = torch.sin(torch.linspace(0, 4*torch.pi, input_shape[1], device=device))
                for j in range(input_shape[0]):
                    sample_data[i, j] += 0.5 * trend + 0.3 * seasonal
        
        else:
            # Default: Gaussian noise
            sample_data = torch.randn(num_samples, input_shape[0], input_shape[1], device=device)
        
        return sample_data
    
    def verify_models(self, model_type: str, dataset: str, device: str = 'cuda') -> Dict[str, bool]:
        """Verify that models can be loaded and run correctly.
        
        Args:
            model_type: Type of model to verify
            dataset: Dataset name
            device: Device to test on
        Returns:
            Dict[str, bool]: Verification results
        """
        
        results = {
            'timesae_load': False,
            'blackbox_load': False,
            'timesae_forward': False,
            'blackbox_forward': False,
            'explanation_generation': False
        }
        
        try:
            # Test TimeSAE loading
            timesae, _ = self.load_timesae_model(model_type, dataset, device)
            results['timesae_load'] = True
            
            # Test TimeSAE forward pass
            sample_data = self.get_sample_data(dataset, num_samples=2, device=device)
            with torch.no_grad():
                x_recon, concepts = timesae(sample_data)
                if x_recon.shape == sample_data.shape and concepts.shape[0] == sample_data.shape[0]:
                    results['timesae_forward'] = True
            
            # Test black-box model if available
            try:
                blackbox, _ = self.load_blackbox_model(model_type, dataset, device)
                results['blackbox_load'] = True
                
                # Test black-box forward pass
                with torch.no_grad():
                    predictions = blackbox(sample_data)
                    if predictions.shape[0] == sample_data.shape[0]:
                        results['blackbox_forward'] = True
                
                # Test explanation generation
                concepts, x_recon, contributions = timesae(sample_data)
                if len(contributions) > 0:
                    results['explanation_generation'] = True
                    
            except FileNotFoundError:
                self.logger.info(f"Black-box model not available for {model_type} - {dataset}")
        
        except Exception as e:
            self.logger.error(f"Verification failed: {e}")
        
        return results


# Convenience functions
def load_timesae(model_type: str, dataset: str, device: str = 'cuda') -> TimeSAE:
    """Convenience function to load TimeSAE model."""
    loader = CheckpointLoader()
    timesae, _ = loader.load_timesae_model(model_type, dataset, device)
    return timesae


def load_blackbox(model_type: str, dataset: str, device: str = 'cuda') -> nn.Module:
    """Convenience function to load black-box model."""
    loader = CheckpointLoader()
    blackbox, _ = loader.load_blackbox_model(model_type, dataset, device)
    return blackbox


def load_explanation_pipeline(model_type: str, dataset: str, device: str = 'cuda') -> Tuple[TimeSAE, nn.Module]:
    """Convenience function to load complete explanation pipeline."""
    loader = CheckpointLoader()
    timesae, blackbox, _ = loader.load_explanation_pipeline(model_type, dataset, device)
    return timesae, blackbox


def get_available_checkpoints(checkpoint_dir: str = 'checkpoints') -> Dict[str, List[str]]:
    """Get list of available checkpoints."""
    
    checkpoint_path = Path(checkpoint_dir)
    available = {}
    
    # Check TimeSAE models
    for model_type in ['transformer', 'patchts', 'chronos', 'timegpt', 'timefm', 'dlinear']:
        model_dir = checkpoint_path / f'timesae_{model_type}'
        if model_dir.exists():
            datasets = [f.stem.replace('_best', '') for f in model_dir.glob('*_best.pt')]
            if datasets:
                available[f'timesae_{model_type}'] = datasets
    
    # Check black-box models
    blackbox_dir = checkpoint_path / 'blackbox_models'
    if blackbox_dir.exists():
        for model_type in ['transformer', 'patchts', 'dlinear']:
            model_dir = blackbox_dir / model_type
            if model_dir.exists():
                datasets = [f.stem.replace('_best', '') for f in model_dir.glob('*_best.pt')]
                if datasets:
                    available[f'blackbox_{model_type}'] = datasets
    
    return available


# Example usage functions
def quick_explanation_demo(model_type: str = 'transformer', dataset: str = 'ecg'):
    """Quick demonstration of explanation generation."""
    
    print(f"Loading TimeSAE for {model_type} on {dataset} dataset...")
    
    try:
        # Load models
        loader = CheckpointLoader()
        timesae, blackbox, info = loader.load_explanation_pipeline(model_type, dataset)
        
        # Generate sample data
        sample_data = loader.get_sample_data(dataset, num_samples=3)
        
        print(f"Sample data shape: {sample_data.shape}")
        print(f"TimeSAE concept dimension: {timesae.concept_dim}")
        
        # Generate explanations
        with torch.no_grad():
            concepts, x_recon, contributions = timesae(sample_data)
            
            if blackbox:
                predictions = blackbox(sample_data)
                print(f"Black-box predictions shape: {predictions.shape}")
        
        print(f"Generated concepts shape: {concepts.shape}")
        print(f"Reconstruction MSE: {torch.mse_loss(x_recon, sample_data):.6f}")
        print(f"ANOVA contributions: {list(contributions.keys())}")
        
        # Analyze concept activations
        active_concepts = (concepts > 0).sum(dim=1).float().mean().item()
        max_activation = concepts.max().item()
        sparsity_ratio = active_concepts / timesae.concept_dim
        
        print(f"Average active concepts: {active_concepts:.1f} ({sparsity_ratio:.1%} sparsity)")
        print(f"Max concept activation: {max_activation:.4f}")
        
        return timesae, blackbox, sample_data, concepts, contributions
        
    except Exception as e:
        print(f"Demo failed: {e}")
        print("Make sure to download checkpoints first:")
        print(f"  python scripts/download_checkpoints.py --model {model_type} --dataset {dataset}")
        return None


def compare_models_on_dataset(dataset: str = 'ecg'):
    """Compare different TimeSAE models on the same dataset."""
    
    models = ['transformer', 'patchts', 'chronos', 'timegpt', 'timefm', 'dlinear']
    loader = CheckpointLoader()
    
    print(f"Comparing TimeSAE models on {dataset} dataset")
    print("=" * 60)
    
    sample_data = loader.get_sample_data(dataset, num_samples=5)
    
    results = {}
    
    for model_type in models:
        try:
            timesae, info = loader.load_timesae_model(model_type, dataset)
            
            with torch.no_grad():
                concepts, x_recon, contributions = timesae(sample_data)
            
            # Calculate metrics
            recon_mse = torch.mse_loss(x_recon, sample_data).item()
            sparsity = (concepts > 0).float().mean().item()
            max_activation = concepts.max().item()
            
            results[model_type] = {
                'auprc': info['metrics'].get('auprc', 'N/A'),
                'recon_mse': recon_mse,
                'sparsity': sparsity,
                'max_activation': max_activation,
                'concept_dim': timesae.concept_dim
            }
            
            print(f"{model_type:12} | AUPRC: {results[model_type]['auprc']:>6.3f} | "
                  f"MSE: {recon_mse:>8.6f} | Sparsity: {sparsity:>6.1%}")
            
        except Exception as e:
            print(f"{model_type:12} | Error: {str(e)[:40]}...")
            results[model_type] = None
    
    return results


def analyze_concept_contributions(model_type: str = 'transformer', dataset: str = 'ecg'):
    """Analyze ANOVA concept contributions in detail."""
    
    loader = CheckpointLoader()
    timesae, _ = loader.load_timesae_model(model_type, dataset)
    sample_data = loader.get_sample_data(dataset, num_samples=10)
    
    with torch.no_grad():
        concepts, x_recon, contributions = timesae(sample_data)
    
    print(f"ANOVA Contribution Analysis for {model_type} on {dataset}")
    print("=" * 60)
    
    total_contribution = 0
    order_contributions = {}
    
    for name, contrib in contributions.items():
        if name == 'bias':
            magnitude = torch.norm(contrib).item()
            print(f"Bias term magnitude: {magnitude:.6f}")
            continue
        
        # Extract order from name (e.g., 'order_1', 'order_2')
        if 'order_' in name:
            order = int(name.split('_')[1])
            magnitude = torch.norm(contrib).item()
            order_contributions[order] = magnitude
            total_contribution += magnitude
    
    print(f"\nContribution by interaction order:")
    for order in sorted(order_contributions.keys()):
        magnitude = order_contributions[order]
        percentage = (magnitude / total_contribution) * 100 if total_contribution > 0 else 0
        print(f"  Order {order:2d}: {magnitude:>10.6f} ({percentage:>5.1f}%)")
    
    print(f"\nTotal contribution magnitude: {total_contribution:.6f}")
    
    # Analyze concept activation patterns
    print(f"\nConcept Activation Analysis:")
    for i in range(min(5, sample_data.size(0))):
        active = (concepts[i] > 0).sum().item()
        max_val = concepts[i].max().item()
        top_concepts = torch.topk(concepts[i], k=3).indices.tolist()
        print(f"  Sample {i}: {active:3d} active concepts, max: {max_val:.4f}, top indices: {top_concepts}")
    
    return concepts, contributions


# Verification and testing functions
def test_all_available_models():
    """Test all available downloaded models."""
    
    available = get_available_checkpoints()
    loader = CheckpointLoader()
    
    print("Testing all available models...")
    print("=" * 60)
    
    total_tests = 0
    passed_tests = 0
    
    for model_key, datasets in available.items():
        if model_key.startswith('timesae_'):
            model_type = model_key.replace('timesae_', '')
            
            for dataset in datasets:
                total_tests += 1
                print(f"\nTesting {model_type} - {dataset}:")
                
                try:
                    results = loader.verify_models(model_type, dataset)
                    
                    all_passed = all(results.values())
                    if all_passed:
                        passed_tests += 1
                        print("  ✓ All tests passed")
                    else:
                        print("  ✗ Some tests failed:")
                        for test, result in results.items():
                            status = "✓" if result else "✗"
                            print(f"    {status} {test}")
                
                except Exception as e:
                    print(f"  ✗ Error: {e}")
    
    print(f"\nTest Summary: {passed_tests}/{total_tests} models passed all tests")
    
    return passed_tests == total_tests


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='TimeSAE checkpoint utilities')
    parser.add_argument('--demo', type=str, nargs=2, metavar=('MODEL', 'DATASET'),
                       help='Run quick demo (e.g., --demo transformer ecg)')
    parser.add_argument('--compare', type=str, metavar='DATASET',
                       help='Compare models on dataset')
    parser.add_argument('--analyze', type=str, nargs=2, metavar=('MODEL', 'DATASET'),
                       help='Analyze concept contributions')
    parser.add_argument('--test', action='store_true',
                       help='Test all available models')
    parser.add_argument('--list', action='store_true',
                       help='List available checkpoints')
    
    args = parser.parse_args()
    
    if args.demo:
        quick_explanation_demo(args.demo[0], args.demo[1])
    elif args.compare:
        compare_models_on_dataset(args.compare)
    elif args.analyze:
        analyze_concept_contributions(args.analyze[0], args.analyze[1])
    elif args.test:
        test_all_available_models()
    elif args.list:
        available = get_available_checkpoints()
        print("Available checkpoints:")
        for model_key, datasets in available.items():
            print(f"  {model_key}: {datasets}")
    else:
        print("Usage examples:")
        print("  python utils/checkpoint_loader.py --demo transformer ecg")
        print("  python utils/checkpoint_loader.py --compare ecg")
        print("  python utils/checkpoint_loader.py --analyze chronos freqshapes")
        print("  python utils/checkpoint_loader.py --test")
        print("  python utils/checkpoint_loader.py --list")