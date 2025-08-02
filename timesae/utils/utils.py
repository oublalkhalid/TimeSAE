import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, List, Dict, Optional
from sklearn.svm import SVR, SVC
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class ConceptActivationRegion:
    """Concept Activation Region (CAR) for concept alignment and interpretation."""
    
    def __init__(self, kernel: str = 'rbf', C: float = 1.0):
        self.kernel = kernel
        self.C = C
        self.svr = SVR(kernel=kernel, C=C)
        self.svc = SVC(kernel=kernel, C=C, probability=True)
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.task_type = None
    
    def fit(self, activations: np.ndarray, labels: np.ndarray, task_type: str = 'regression'):
        """Fit CAR to distinguish concept activations.
        
        Args:
            activations: Concept activations from the network (n_samples, n_concepts)
            labels: Binary labels (1 for target concept, 0 for random)
            task_type: 'regression' or 'classification'
        """
        self.task_type = task_type
        
        activations_scaled = self.scaler.fit_transform(activations)
        
        if task_type == 'regression':
            self.svr.fit(activations_scaled, labels)
        else:
            self.svc.fit(activations_scaled, labels)
        
        self.is_fitted = True
    
    def predict(self, activations: np.ndarray) -> np.ndarray:
        """Predict concept presence in new activations.
        
        Args:
            activations: New concept activations
        Returns:
            np.ndarray: Predictions or probabilities
        """
        if not self.is_fitted:
            raise ValueError("CAR must be fitted before prediction")
        
        activations_scaled = self.scaler.transform(activations)
        
        if self.task_type == 'regression':
            return self.svr.predict(activations_scaled)
        else:
            return self.svc.predict_proba(activations_scaled)[:, 1]
    
    def get_concept_importance(self, activations: np.ndarray) -> np.ndarray:
        """Get concept importance scores.
        
        Args:
            activations: Concept activations
        Returns:
            np.ndarray: Importance scores for each concept
        """
        if not self.is_fitted:
            raise ValueError("CAR must be fitted before getting importance")
        
        predictions = self.predict(activations)
        
        importance_scores = np.abs(predictions - 0.5) * 2
        
        return importance_scores


class TimeSeriesVisualizer:
    """Visualization utilities for TimeSAE explanations."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        plt.style.use('seaborn-v0_8')
    
    def plot_time_series_with_concepts(self, 
                                     x: torch.Tensor,
                                     x_recon: torch.Tensor,
                                     concepts: torch.Tensor,
                                     concept_contributions: Dict,
                                     sample_idx: int = 0,
                                     top_k_concepts: int = 5,
                                     save_path: Optional[str] = None):
        """Plot time series with concept contributions.
        
        Args:
            x: Original time series (batch_size, D, T)
            x_recon: Reconstructed time series
            concepts: Concept activations
            concept_contributions: Dictionary of ANOVA contributions
            sample_idx: Index of sample to visualize
            top_k_concepts: Number of top concepts to show
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(3, 1, figsize=self.figsize)
        
        x_sample = x[sample_idx].cpu().numpy()
        x_recon_sample = x_recon[sample_idx].cpu().numpy()
        concepts_sample = concepts[sample_idx].cpu().numpy()
        
        D, T = x_sample.shape
        time_steps = np.arange(T)
        
        for d in range(min(D, 3)):
            axes[0].plot(time_steps, x_sample[d], label=f'Original Dim {d}', alpha=0.7)
            axes[0].plot(time_steps, x_recon_sample[d], label=f'Reconstructed Dim {d}', linestyle='--', alpha=0.7)
        
        axes[0].set_title('Original vs Reconstructed Time Series')
        axes[0].set_xlabel('Time Steps')
        axes[0].set_ylabel('Values')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        top_concept_indices = np.argsort(np.abs(concepts_sample))[-top_k_concepts:]
        axes[1].bar(range(top_k_concepts), concepts_sample[top_concept_indices])
        axes[1].set_title(f'Top {top_k_concepts} Concept Activations')
        axes[1].set_xlabel('Concept Index')
        axes[1].set_ylabel('Activation Value')
        axes[1].grid(True, alpha=0.3)
        
        contribution_names = []
        contribution_magnitudes = []
        for name, contrib in concept_contributions.items():
            if name != 'bias':
                magnitude = torch.norm(contrib[sample_idx]).item()
                contribution_names.append(name)
                contribution_magnitudes.append(magnitude)
        
        if contribution_names:
            axes[2].bar(contribution_names, contribution_magnitudes)
            axes[2].set_title('ANOVA Term Contributions')
            axes[2].set_xlabel('ANOVA Order')
            axes[2].set_ylabel('Contribution Magnitude')
            axes[2].tick_params(axis='x', rotation=45)
            axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_concept_heatmap(self, 
                           concepts: torch.Tensor,
                           labels: Optional[torch.Tensor] = None,
                           save_path: Optional[str] = None):
        """Plot heatmap of concept activations.
        
        Args:
            concepts: Concept activations (batch_size, concept_dim)
            labels: Optional labels for samples
            save_path: Path to save the plot
        """
        concepts_np = concepts.cpu().numpy()
        
        plt.figure(figsize=self.figsize)
        
        if labels is not None:
            labels_np = labels.cpu().numpy()
            sorted_indices = np.argsort(labels_np)
            concepts_sorted = concepts_np[sorted_indices]
        else:
            concepts_sorted = concepts_np
        
        sns.heatmap(concepts_sorted.T, 
                   cmap='RdBu_r', 
                   center=0,
                   cbar_kws={'label': 'Concept Activation'},
                   xticklabels=False)
        
        plt.title('Concept Activation Heatmap')
        plt.xlabel('Samples')
        plt.ylabel('Concepts')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_faithfulness_analysis(self,
                                 faithfulness_scores: torch.Tensor,
                                 removal_ratios: List[float],
                                 save_path: Optional[str] = None):
        """Plot faithfulness scores vs concept removal ratios.
        
        Args:
            faithfulness_scores: Faithfulness scores for different removal ratios
            removal_ratios: List of concept removal ratios
            save_path: Path to save the plot
        """
        plt.figure(figsize=(10, 6))
        
        mean_scores = faithfulness_scores.mean(dim=0).cpu().numpy()
        std_scores = faithfulness_scores.std(dim=0).cpu().numpy()
        
        plt.plot(removal_ratios, mean_scores, 'o-', linewidth=2, markersize=8)
        plt.fill_between(removal_ratios, 
                        mean_scores - std_scores, 
                        mean_scores + std_scores, 
                        alpha=0.3)
        
        plt.title('Faithfulness vs Concept Removal Ratio')
        plt.xlabel('Concept Removal Ratio')
        plt.ylabel('Faithfulness Score')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


class TimeSAEEvaluator:
    """Comprehensive evaluation suite for TimeSAE."""
    
    def __init__(self):
        self.car = ConceptActivationRegion()
        self.visualizer = TimeSeriesVisualizer()
    
    def evaluate_reconstruction_quality(self, 
                                      x: torch.Tensor, 
                                      x_recon: torch.Tensor) -> Dict[str, float]:
        """Evaluate reconstruction quality metrics.
        
        Args:
            x: Original time series
            x_recon: Reconstructed time series
        Returns:
            Dict[str, float]: Reconstruction metrics
        """
        mse = torch.mean((x - x_recon) ** 2).item()
        mae = torch.mean(torch.abs(x - x_recon)).item()
        
        x_flat = x.view(x.size(0), -1)
        x_recon_flat = x_recon.view(x_recon.size(0), -1)
        
        correlation = torch.mean(torch.stack([
            torch.corrcoef(torch.stack([x_flat[i], x_recon_flat[i]]))[0, 1]
            for i in range(x.size(0))
        ])).item()
        
        snr = 10 * torch.log10(torch.var(x) / torch.var(x - x_recon)).item()
        
        return {
            'mse': mse,
            'mae': mae,
            'correlation': correlation,
            'snr_db': snr
        }
    
    def evaluate_sparsity(self, concepts: torch.Tensor) -> Dict[str, float]:
        """Evaluate concept sparsity metrics.
        
        Args:
            concepts: Concept activations
        Returns:
            Dict[str, float]: Sparsity metrics
        """
        l0_norm = torch.mean((concepts != 0).float().sum(dim=1)).item()
        l1_norm = torch.mean(torch.sum(torch.abs(concepts), dim=1)).item()
        
        activation_ratio = torch.mean((concepts > 0).float()).item()
        
        gini_coefficients = []
        for i in range(concepts.size(0)):
            sorted_concepts, _ = torch.sort(torch.abs(concepts[i]))
            n = len(sorted_concepts)
            index = torch.arange(1, n + 1, dtype=torch.float32)
            gini = (2 * torch.sum(index * sorted_concepts)) / (n * torch.sum(sorted_concepts)) - (n + 1) / n
            gini_coefficients.append(gini.item())
        
        avg_gini = np.mean(gini_coefficients)
        
        return {
            'l0_norm': l0_norm,
            'l1_norm': l1_norm,
            'activation_ratio': activation_ratio,
            'gini_coefficient': avg_gini
        }
    
    def evaluate_concept_diversity(self, concepts: torch.Tensor) -> Dict[str, float]:
        """Evaluate diversity of learned concepts.
        
        Args:
            concepts: Concept activations
        Returns:
            Dict[str, float]: Diversity metrics
        """
        concepts_normalized = F.normalize(concepts, p=2, dim=0)
        
        similarity_matrix = torch.matmul(concepts_normalized.T, concepts_normalized)
        
        upper_triangle = torch.triu(similarity_matrix, diagonal=1)
        avg_similarity = torch.mean(torch.abs(upper_triangle)).item()
        
        concept_variance = torch.var(concepts, dim=0)
        dead_concepts = torch.sum(concept_variance < 1e-6).item()
        dead_ratio = dead_concepts / concepts.size(1)
        
        entropy_per_concept = []
        for i in range(concepts.size(1)):
            concept_values = concepts[:, i]
            hist, _ = torch.histogram(concept_values, bins=50)
            hist = hist.float() + 1e-8
            prob = hist / torch.sum(hist)
            entropy = -torch.sum(prob * torch.log(prob)).item()
            entropy_per_concept.append(entropy)
        
        avg_entropy = np.mean(entropy_per_concept)
        
        return {
            'avg_concept_similarity': avg_similarity,
            'dead_concept_ratio': dead_ratio,
            'avg_concept_entropy': avg_entropy
        }
    
    def comprehensive_evaluation(self,
                               model: nn.Module,
                               dataloader: torch.utils.data.DataLoader,
                               f_model: Optional[torch.nn.Module] = None,
                               device: str = 'cuda') -> Dict[str, Dict[str, float]]:
        """Run comprehensive evaluation of TimeSAE model.
        
        Args:
            model: Trained TimeSAE model
            dataloader: Evaluation dataloader
            f_model: Optional black-box model for faithfulness evaluation
            device: Device to run evaluation on
        Returns:
            Dict[str, Dict[str, float]]: Comprehensive evaluation results
        """
        model.eval()
        
        all_x = []
        all_x_recon = []
        all_concepts = []
        all_faithfulness = []
        
        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(device)
                
                x_recon, concepts = model(batch)
                
                all_x.append(batch)
                all_x_recon.append(x_recon)
                all_concepts.append(concepts)
                
                if f_model is not None:
                    importance_scores = torch.abs(concepts)
                    
                    from loss import FaithfulnessEvaluator
                    faith_eval = FaithfulnessEvaluator()
                    
                    modified_concepts = faith_eval.remove_top_concepts(
                        concepts, importance_scores, removal_ratio=0.1
                    )
                    
                    x_modified = model.decode(modified_concepts)
                    
                    faithfulness = faith_eval.compute_faithfulness_score(
                        f_model, batch, x_modified
                    )
                    
                    all_faithfulness.append(faithfulness)
        
        all_x = torch.cat(all_x, dim=0)
        all_x_recon = torch.cat(all_x_recon, dim=0)
        all_concepts = torch.cat(all_concepts, dim=0)
        
        reconstruction_metrics = self.evaluate_reconstruction_quality(all_x, all_x_recon)
        sparsity_metrics = self.evaluate_sparsity(all_concepts)
        diversity_metrics = self.evaluate_concept_diversity(all_concepts)
        
        results = {
            'reconstruction': reconstruction_metrics,
            'sparsity': sparsity_metrics,
            'diversity': diversity_metrics
        }
        
        if all_faithfulness:
            all_faithfulness = torch.cat(all_faithfulness, dim=0)
            faithfulness_metrics = {
                'faithfulness_mean': all_faithfulness.mean().item(),
                'faithfulness_std': all_faithfulness.std().item(),
                'faithfulness_median': all_faithfulness.median().item()
            }
            results['faithfulness'] = faithfulness_metrics
        
        return results


class DatasetProcessor:
    """Process and prepare datasets for TimeSAE training."""
    
    def __init__(self, normalize: bool = True, standardize: bool = False):
        self.normalize = normalize
        self.standardize = standardize
        self.scaler = StandardScaler() if standardize else None
    
    def process_time_series(self, data: np.ndarray) -> torch.Tensor:
        """Process raw time series data.
        
        Args:
            data: Raw time series data (n_samples, n_features, n_timesteps)
        Returns:
            torch.Tensor: Processed time series
        """
        if self.standardize and self.scaler is not None:
            original_shape = data.shape
            data_reshaped = data.reshape(-1, original_shape[-1])
            data_scaled = self.scaler.fit_transform(data_reshaped.T).T
            data = data_scaled.reshape(original_shape)
        
        if self.normalize:
            data_min = np.min(data, axis=(1, 2), keepdims=True)
            data_max = np.max(data, axis=(1, 2), keepdims=True)
            data = (data - data_min) / (data_max - data_min + 1e-8)
        
        return torch.tensor(data, dtype=torch.float32)
    
    def create_synthetic_data(self, 
                            n_samples: int = 1000,
                            n_features: int = 5,
                            n_timesteps: int = 100,
                            noise_level: float = 0.1) -> torch.Tensor:
        """Create synthetic time series data for testing.
        
        Args:
            n_samples: Number of samples
            n_features: Number of features
            n_timesteps: Number of timesteps
            noise_level: Noise level
        Returns:
            torch.Tensor: Synthetic time series data
        """
        t = np.linspace(0, 4 * np.pi, n_timesteps)
        
        data = []
        for _ in range(n_samples):
            sample = np.zeros((n_features, n_timesteps))
            
            for f in range(n_features):
                frequency = np.random.uniform(0.5, 3.0)
                phase = np.random.uniform(0, 2 * np.pi)
                amplitude = np.random.uniform(0.5, 2.0)
                
                signal = amplitude * np.sin(frequency * t + phase)
                
                if f % 2 == 1:
                    signal += 0.5 * amplitude * np.sin(2 * frequency * t + phase)
                
                noise = np.random.normal(0, noise_level, n_timesteps)
                sample[f] = signal + noise
            
            data.append(sample)
        
        data = np.array(data)
        return self.process_time_series(data)
    
    def augment_time_series(self, 
                          data: torch.Tensor, 
                          augment_prob: float = 0.5) -> torch.Tensor:
        """Apply data augmentation to time series.
        
        Args:
            data: Time series data (batch_size, n_features, n_timesteps)
            augment_prob: Probability of applying each augmentation
        Returns:
            torch.Tensor: Augmented time series
        """
        augmented_data = data.clone()
        
        if torch.rand(1).item() < augment_prob:
            noise_std = 0.01 * torch.std(data)
            noise = torch.randn_like(data) * noise_std
            augmented_data += noise
        
        if torch.rand(1).item() < augment_prob:
            scale_factor = torch.uniform(0.9, 1.1, (data.size(0), data.size(1), 1))
            augmented_data *= scale_factor
        
        if torch.rand(1).item() < augment_prob:
            shift_amount = torch.randint(-5, 6, (data.size(0),))
            for i, shift in enumerate(shift_amount):
                if shift != 0:
                    augmented_data[i] = torch.roll(augmented_data[i], shift.item(), dims=-1)
        
        return augmented_data


class ConceptInterpreter:
    """Interpret and analyze learned concepts."""
    
    def __init__(self):
        self.concept_names = {}
        self.concept_descriptions = {}
    
    def analyze_concept_activations(self, 
                                  concepts: torch.Tensor,
                                  data_labels: Optional[torch.Tensor] = None) -> Dict[int, Dict]:
        """Analyze concept activation patterns.
        
        Args:
            concepts: Concept activations (n_samples, n_concepts)
            data_labels: Optional data labels for supervised analysis
        Returns:
            Dict[int, Dict]: Analysis results for each concept
        """
        n_concepts = concepts.size(1)
        analysis_results = {}
        
        for concept_idx in range(n_concepts):
            concept_activations = concepts[:, concept_idx]
            
            analysis = {
                'mean_activation': concept_activations.mean().item(),
                'std_activation': concept_activations.std().item(),
                'activation_frequency': (concept_activations > 0).float().mean().item(),
                'max_activation': concept_activations.max().item(),
                'min_activation': concept_activations.min().item()
            }
            
            if data_labels is not None:
                unique_labels = torch.unique(data_labels)
                label_activations = {}
                
                for label in unique_labels:
                    mask = data_labels == label
                    label_activations[label.item()] = {
                        'mean': concept_activations[mask].mean().item(),
                        'std': concept_activations[mask].std().item()
                    }
                
                analysis['label_activations'] = label_activations
            
            analysis_results[concept_idx] = analysis
        
        return analysis_results
    
    def find_representative_samples(self, 
                                  concepts: torch.Tensor,
                                  data: torch.Tensor,
                                  concept_idx: int,
                                  top_k: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
        """Find samples that most strongly activate a specific concept.
        
        Args:
            concepts: Concept activations
            data: Original time series data
            concept_idx: Index of concept to analyze
            top_k: Number of top samples to return
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Top samples and their activations
        """
        concept_activations = concepts[:, concept_idx]
        
        _, top_indices = torch.topk(concept_activations, top_k)
        
        top_samples = data[top_indices]
        top_activations = concept_activations[top_indices]
        
        return top_samples, top_activations
    
    def compare_concepts(self, 
                       concepts: torch.Tensor,
                       concept_idx1: int,
                       concept_idx2: int) -> Dict[str, float]:
        """Compare two concepts based on their activation patterns.
        
        Args:
            concepts: Concept activations
            concept_idx1: First concept index
            concept_idx2: Second concept index
        Returns:
            Dict[str, float]: Comparison metrics
        """
        concept1 = concepts[:, concept_idx1]
        concept2 = concepts[:, concept_idx2]
        
        correlation = torch.corrcoef(torch.stack([concept1, concept2]))[0, 1].item()
        
        cosine_sim = F.cosine_similarity(concept1.unsqueeze(0), concept2.unsqueeze(0)).item()
        
        mutual_activation = ((concept1 > 0) & (concept2 > 0)).float().mean().item()
        
        return {
            'correlation': correlation,
            'cosine_similarity': cosine_sim,
            'mutual_activation_rate': mutual_activation
        }
    
    def assign_concept_names(self, concept_analysis: Dict[int, Dict]):
        """Assign interpretable names to concepts based on their properties.
        
        Args:
            concept_analysis: Analysis results from analyze_concept_activations
        """
        for concept_idx, analysis in concept_analysis.items():
            activation_freq = analysis['activation_frequency']
            mean_activation = analysis['mean_activation']
            
            if activation_freq < 0.1:
                name = f"Rare_Pattern_{concept_idx}"
                description = "Rarely activated concept, may capture outlier patterns"
            elif activation_freq > 0.8:
                name = f"Common_Feature_{concept_idx}"
                description = "Frequently activated concept, captures common features"
            elif mean_activation > 1.0:
                name = f"Strong_Signal_{concept_idx}"
                description = "High-intensity concept, captures strong signals"
            else:
                name = f"Concept_{concept_idx}"
                description = "Standard concept with moderate activation"
            
            self.concept_names[concept_idx] = name
            self.concept_descriptions[concept_idx] = description
    
    def get_concept_summary(self) -> Dict[str, str]:
        """Get summary of all interpreted concepts.
        
        Returns:
            Dict[str, str]: Concept names and descriptions
        """
        summary = {}
        for idx in self.concept_names:
            summary[self.concept_names[idx]] = self.concept_descriptions[idx]
        return summary


def create_experiment_config(input_shape: Tuple[int, int],
                           batch_size: int = 32,
                           learning_rate: float = 1e-3,
                           num_epochs: int = 100) -> Dict:
    """Create experiment configuration dictionary.
    
    Args:
        input_shape: Shape of input time series (D, T)
        batch_size: Training batch size
        learning_rate: Learning rate
        num_epochs: Number of training epochs
    Returns:
        Dict: Complete experiment configuration
    """
    config = {
        'model': {
            'input_shape': input_shape,
            'concept_dim': int(2.0 * input_shape[0] * input_shape[1]),
            'activation_type': 'jumprelu',
            'use_temporal_conv': True,
            'temporal_hidden_dim': 128
        },
        'training': {
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'num_epochs': num_epochs,
            'weight_decay': 1e-4,
            'gradient_clip_norm': 1.0
        },
        'loss': {
            'eta': 0.1,  # Sparsity coefficient
            'alpha': 0.5,  # Consistency loss weight
            'lam': 0.1,  # Contrastive loss weight
            'temperature': 0.1,
            'label_weight': 1.0
        },
        'distributed': {
            'world_size': 3,  # 3 A100 GPUs
            'backend': 'nccl',
            'port': '12355'
        },
        'logging': {
            'log_interval': 100,
            'save_interval': 1000,
            'eval_interval': 5
        },
        'data': {
            'normalize': True,
            'standardize': False,
            'augment_prob': 0.3,
            'num_workers': 4
        }
    }
    
    return config


def save_experiment_results(results: Dict, 
                          config: Dict, 
                          save_dir: str):
    """Save experiment results and configuration.
    
    Args:
        results: Experiment results
        config: Experiment configuration
        save_dir: Directory to save results
    """
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True)
    
    import json
    
    with open(save_path / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    with open(save_path / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {save_path}")


def load_experiment_results(save_dir: str) -> Tuple[Dict, Dict]:
    """Load experiment results and configuration.
    
    Args:
        save_dir: Directory containing saved results
    Returns:
        Tuple[Dict, Dict]: (results, config)
    """
    save_path = Path(save_dir)
    
    import json
    
    with open(save_path / 'config.json', 'r') as f:
        config = json.load(f)
    
    with open(save_path / 'results.json', 'r') as f:
        results = json.load(f)
    
    return results, config