import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Callable


class TimeSAELoss(nn.Module):
    """Combined loss function for TimeSAE training with all components."""
    
    def __init__(self, 
                 eta: float = 0.1,
                 alpha: float = 0.5,
                 lam: float = 0.1,
                 temperature: float = 0.1,
                 label_weight: float = 1.0):
        super().__init__()
        
        self.eta = eta
        self.alpha = alpha
        self.lam = lam
        self.temperature = temperature
        self.label_weight = label_weight
    
    def sparsity_loss(self, concepts: torch.Tensor, activation_type: str) -> torch.Tensor:
        """Compute sparsity regularization loss.
        
        Args:
            concepts: (batch_size, concept_dim)
            activation_type: Type of activation function
        Returns:
            torch.Tensor: Sparsity loss
        """
        if activation_type == "jumprelu":
            return torch.mean(torch.sum(torch.abs(concepts), dim=1))
        elif activation_type == "topk":
            return torch.mean(torch.sum(concepts > 0, dim=1, dtype=torch.float32))
        else:
            return torch.tensor(0.0, device=concepts.device)
    
    def reconstruction_loss(self, x: torch.Tensor, x_recon: torch.Tensor) -> torch.Tensor:
        """Compute reconstruction fidelity loss.
        
        Args:
            x: Original input (batch_size, D, T)
            x_recon: Reconstructed input (batch_size, D, T)
        Returns:
            torch.Tensor: MSE reconstruction loss
        """
        return F.mse_loss(x_recon, x)
    
    def consistency_loss(self, encoder, decoder, concepts: torch.Tensor) -> torch.Tensor:
        """Compute compositional consistency loss for OOD generalization.
        
        Args:
            encoder: Encoder module
            decoder: Decoder module
            concepts: Original concepts (batch_size, concept_dim)
        Returns:
            torch.Tensor: Consistency loss
        """
        batch_size = concepts.size(0)
        
        indices = torch.randperm(batch_size, device=concepts.device)
        c_prime = concepts[indices]
        
        mixing_weights = torch.rand(batch_size, 1, device=concepts.device)
        c_mixed = mixing_weights * concepts + (1 - mixing_weights) * c_prime
        
        x_mixed = decoder(c_mixed)
        c_reconstructed = encoder(x_mixed)
        
        return F.mse_loss(c_reconstructed, c_mixed)
    
    def label_fidelity_loss(self, f_model: Callable, x: torch.Tensor, x_recon: torch.Tensor) -> torch.Tensor:
        """Compute label fidelity loss.
        
        Args:
            f_model: Black-box model
            x: Original input
            x_recon: Reconstructed input
        Returns:
            torch.Tensor: Label fidelity loss
        """
        with torch.no_grad():
            y_orig = f_model(x)
        
        y_recon = f_model(x_recon)
        
        if y_orig.dim() == 1 or y_orig.size(-1) == 1:
            return F.mse_loss(y_recon, y_orig)
        else:
            return F.cross_entropy(y_recon, y_orig.argmax(dim=-1))
    
    def contrastive_loss(self, f_outputs_anchor: torch.Tensor, 
                        f_outputs_positive: torch.Tensor,
                        f_outputs_negative: torch.Tensor) -> torch.Tensor:
        """Compute InfoNCE contrastive loss for faithfulness.
        
        Args:
            f_outputs_anchor: Anchor outputs from black-box model
            f_outputs_positive: Positive counterfactual outputs
            f_outputs_negative: Negative counterfactual outputs
        Returns:
            torch.Tensor: Contrastive loss
        """
        pos_sim = F.cosine_similarity(f_outputs_anchor, f_outputs_positive, dim=-1)
        
        neg_sims = []
        for i in range(f_outputs_negative.size(0)):
            neg_sim = F.cosine_similarity(
                f_outputs_anchor, 
                f_outputs_negative[i:i+1].expand_as(f_outputs_anchor), 
                dim=-1
            )
            neg_sims.append(neg_sim)
        
        neg_sim_matrix = torch.stack(neg_sims, dim=1)
        
        pos_exp = torch.exp(pos_sim / self.temperature)
        neg_exp = torch.exp(neg_sim_matrix / self.temperature)
        
        denominator = pos_exp + torch.sum(neg_exp, dim=1)
        
        loss = -torch.mean(torch.log(pos_exp / (denominator + 1e-8)))
        return loss
    
    def forward(self, 
                x: torch.Tensor, 
                x_recon: torch.Tensor, 
                concepts: torch.Tensor,
                encoder,
                decoder,
                activation_type: str,
                f_model: Optional[Callable] = None,
                f_outputs_anchor: Optional[torch.Tensor] = None,
                f_outputs_positive: Optional[torch.Tensor] = None,
                f_outputs_negative: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Compute complete TimeSAE loss.
        
        Args:
            x: Original input
            x_recon: Reconstructed input
            concepts: Learned concepts
            encoder: Encoder module
            decoder: Decoder module
            activation_type: Type of activation function
            f_model: Black-box model for label fidelity
            f_outputs_anchor: Anchor outputs for contrastive loss
            f_outputs_positive: Positive outputs for contrastive loss
            f_outputs_negative: Negative outputs for contrastive loss
        Returns:
            Dict[str, torch.Tensor]: Dictionary of all loss components
        """
        losses = {}
        
        losses['reconstruction'] = self.reconstruction_loss(x, x_recon)
        losses['sparsity'] = self.sparsity_loss(concepts, activation_type)
        losses['consistency'] = self.consistency_loss(encoder, decoder, concepts)
        
        if f_model is not None:
            losses['label_fidelity'] = self.label_fidelity_loss(f_model, x, x_recon)
        else:
            losses['label_fidelity'] = torch.tensor(0.0, device=x.device)
        
        if (f_outputs_anchor is not None and 
            f_outputs_positive is not None and 
            f_outputs_negative is not None):
            losses['contrastive'] = self.contrastive_loss(
                f_outputs_anchor, f_outputs_positive, f_outputs_negative
            )
        else:
            losses['contrastive'] = torch.tensor(0.0, device=x.device)
        
        total_loss = (losses['reconstruction'] + 
                     self.eta * losses['sparsity'] + 
                     self.alpha * losses['consistency'] + 
                     self.label_weight * losses['label_fidelity'] + 
                     self.lam * losses['contrastive'])
        
        losses['total'] = total_loss
        
        return losses


class CounterfactualGenerator:
    """Generate counterfactual examples for contrastive learning."""
    
    def __init__(self, intervention_strength: float = 0.5):
        self.intervention_strength = intervention_strength
    
    def generate_interventions(self, concepts: torch.Tensor, num_interventions: int = 5) -> torch.Tensor:
        """Generate counterfactual concepts through interventions.
        
        Args:
            concepts: Original concepts (batch_size, concept_dim)
            num_interventions: Number of different interventions
        Returns:
            torch.Tensor: Counterfactual concepts (num_interventions, batch_size, concept_dim)
        """
        batch_size, concept_dim = concepts.shape
        device = concepts.device
        
        counterfactuals = []
        
        for _ in range(num_interventions):
            cf_concepts = concepts.clone()
            
            num_concepts_to_modify = max(1, concept_dim // 10)
            concept_indices = torch.randperm(concept_dim, device=device)[:num_concepts_to_modify]
            
            for idx in concept_indices:
                if torch.rand(1).item() < 0.5:
                    cf_concepts[:, idx] = 0
                else:
                    noise = torch.randn_like(cf_concepts[:, idx]) * self.intervention_strength
                    cf_concepts[:, idx] = cf_concepts[:, idx] + noise
            
            counterfactuals.append(cf_concepts)
        
        return torch.stack(counterfactuals, dim=0)
    
    def create_positive_negative_pairs(self, 
                                     f_model: Callable,
                                     x_original: torch.Tensor,
                                     decoder,
                                     concepts: torch.Tensor) -> tuple:
        """Create positive and negative counterfactual pairs.
        
        Args:
            f_model: Black-box model
            x_original: Original input
            decoder: Decoder module
            concepts: Original concepts
        Returns:
            tuple: (positive_outputs, negative_outputs)
        """
        with torch.no_grad():
            y_original = f_model(x_original)
        
        counterfactuals = self.generate_interventions(concepts, num_interventions=10)
        
        positive_outputs = []
        negative_outputs = []
        
        for cf_concepts in counterfactuals:
            x_cf = decoder(cf_concepts)
            
            with torch.no_grad():
                y_cf = f_model(x_cf)
            
            if y_original.dim() == 1 or y_original.size(-1) == 1:
                similarity = F.mse_loss(y_cf, y_original, reduction='none').mean(dim=-1)
                threshold = similarity.median()
                
                positive_mask = similarity < threshold
                negative_mask = similarity >= threshold
            else:
                pred_original = y_original.argmax(dim=-1)
                pred_cf = y_cf.argmax(dim=-1)
                
                positive_mask = pred_original == pred_cf
                negative_mask = pred_original != pred_cf
            
            if positive_mask.any():
                positive_outputs.append(y_cf[positive_mask])
            if negative_mask.any():
                negative_outputs.append(y_cf[negative_mask])
        
        if positive_outputs:
            positive_outputs = torch.cat(positive_outputs, dim=0)
        else:
            positive_outputs = y_original
        
        if negative_outputs:
            negative_outputs = torch.cat(negative_outputs, dim=0)
        else:
            negative_outputs = y_original
        
        return positive_outputs, negative_outputs


class FaithfulnessEvaluator:
    """Evaluate faithfulness of explanations."""
    
    def __init__(self):
        pass
    
    def compute_faithfulness_score(self, 
                                 f_model: Callable, 
                                 x_original: torch.Tensor, 
                                 x_modified: torch.Tensor) -> torch.Tensor:
        """Compute faithfulness score as described in the paper.
        
        Args:
            f_model: Black-box model
            x_original: Original input
            x_modified: Modified input (with concepts removed)
        Returns:
            torch.Tensor: Faithfulness scores
        """
        with torch.no_grad():
            y_original = f_model(x_original)
            y_modified = f_model(x_modified)
        
        faithfulness = torch.norm(y_original - y_modified, p=2, dim=-1)
        
        return faithfulness
    
    def remove_top_concepts(self, 
                          concepts: torch.Tensor, 
                          importance_scores: torch.Tensor,
                          removal_ratio: float = 0.1) -> torch.Tensor:
        """Remove top important concepts for faithfulness evaluation.
        
        Args:
            concepts: Original concepts
            importance_scores: Importance scores for each concept
            removal_ratio: Ratio of concepts to remove
        Returns:
            torch.Tensor: Modified concepts with top concepts removed
        """
        batch_size, concept_dim = concepts.shape
        num_to_remove = max(1, int(concept_dim * removal_ratio))
        
        modified_concepts = concepts.clone()
        
        for i in range(batch_size):
            _, top_indices = torch.topk(importance_scores[i], num_to_remove)
            modified_concepts[i, top_indices] = 0
        
        return modified_concepts