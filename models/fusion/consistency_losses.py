"""
Consistency losses for fusion

Goals:
1. Fusion should be consistent with both branches
2. No artifacts introduced
3. Smooth fusion weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConsistencyLoss(nn.Module):
    """
    Consistency loss between fusion and branch outputs
    
    Simple explanation:
    Fusion output should be "close" to both parent outputs
    Not too different from either
    """
    
    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.weight = weight
    
    def forward(self, fused, diffusion_out, gan_out):
        """
        Compute consistency loss
        
        Args:
            fused: Fused output
            diffusion_out: Diffusion branch output
            gan_out: GAN branch output
            
        Returns:
            Consistency loss
        """
        # L1 distance to both outputs
        loss_to_diffusion = F.l1_loss(fused, diffusion_out)
        loss_to_gan = F.l1_loss(fused, gan_out)
        
        # Average
        consistency_loss = (loss_to_diffusion + loss_to_gan) / 2.0
        
        return self.weight * consistency_loss


class SmoothnessLoss(nn.Module):
    """
    Smoothness loss for fusion weights
    
    Simple explanation:
    Fusion weights should change gradually, not jump suddenly
    
    Bad: [0.1, 0.1, 0.9, 0.9] ← Sudden jump creates artifact
    Good: [0.1, 0.3, 0.7, 0.9] ← Smooth transition
    """
    
    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.weight = weight
    
    def compute_gradient(self, x):
        """Compute spatial gradients"""
        # Gradients in all dimensions
        grad_x = x[:, :, 1:, :, :] - x[:, :, :-1, :, :]
        grad_y = x[:, :, :, 1:, :] - x[:, :, :, :-1, :]
        grad_z = x[:, :, :, :, 1:] - x[:, :, :, :, :-1]
        
        return grad_x, grad_y, grad_z
    
    def forward(self, fusion_weights):
        """
        Compute smoothness loss
        
        Args:
            fusion_weights: Weight map [B, 1, D, H, W]
            
        Returns:
            Smoothness loss (lower = smoother)
        """
        grad_x, grad_y, grad_z = self.compute_gradient(fusion_weights)
        
        # L1 norm of gradients
        smoothness = (
            grad_x.abs().mean() +
            grad_y.abs().mean() +
            grad_z.abs().mean()
        ) / 3.0
        
        return self.weight * smoothness


class FeatureAlignmentLoss(nn.Module):
    """
    Feature alignment loss
    
    Simple explanation:
    Features from both branches should align spatially
    Prevents misalignment artifacts
    
    Example:
    Diffusion: Tumor at (50, 50)
    GAN: Tumor at (52, 52)
    → Penalize misalignment
    """
    
    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.weight = weight
        
        # Simple feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Conv3d(1, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # Freeze (pretrained or fixed)
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def forward(self, diffusion_out, gan_out):
        """
        Compute feature alignment loss
        
        Args:
            diffusion_out: Diffusion output
            gan_out: GAN output
            
        Returns:
            Alignment loss
        """
        # Extract features
        features_diff = self.feature_extractor(diffusion_out)
        features_gan = self.feature_extractor(gan_out)
        
        # Correlation loss (features should be similar)
        alignment_loss = F.mse_loss(features_diff, features_gan)
        
        return self.weight * alignment_loss


class PerceptualConsistencyLoss(nn.Module):
    """
    Perceptual consistency
    
    Simple explanation:
    Fusion should look perceptually similar to both branches
    Uses high-level features (not just pixels)
    """
    
    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.weight = weight
        
        # Multi-layer feature extractor
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(1, 32, 3, padding=1),
                nn.ReLU(inplace=True)
            ),
            nn.Sequential(
                nn.Conv3d(32, 64, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(2)
            ),
            nn.Sequential(
                nn.Conv3d(64, 128, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(2)
            )
        ])
        
        # Freeze
        for layer in self.layers:
            for param in layer.parameters():
                param.requires_grad = False
    
    def extract_features(self, x):
        """Extract multi-layer features"""
        features = []
        h = x
        
        for layer in self.layers:
            h = layer(h)
            features.append(h)
        
        return features
    
    def forward(self, fused, diffusion_out, gan_out):
        """
        Compute perceptual consistency
        
        Args:
            fused: Fused output
            diffusion_out: Diffusion output
            gan_out: GAN output
            
        Returns:
            Perceptual consistency loss
        """
        # Extract features
        fused_features = self.extract_features(fused)
        diff_features = self.extract_features(diffusion_out)
        gan_features = self.extract_features(gan_out)
        
        # Compare at each layer
        loss = 0
        for f_fused, f_diff, f_gan in zip(fused_features, diff_features, gan_features):
            # Fusion should be between diffusion and gan
            loss += F.mse_loss(f_fused, (f_diff + f_gan) / 2.0)
        
        loss = loss / len(fused_features)
        
        return self.weight * loss


class CombinedFusionLoss(nn.Module):
    """
    Combined loss for fusion training
    
    Total = Consistency + Smoothness + Alignment + Perceptual
    """
    
    def __init__(
        self,
        consistency_weight: float = 1.0,
        smoothness_weight: float = 0.1,
        alignment_weight: float = 0.5,
        perceptual_weight: float = 1.0
    ):
        super().__init__()
        
        self.consistency_loss = ConsistencyLoss(consistency_weight)
        self.smoothness_loss = SmoothnessLoss(smoothness_weight)
        self.alignment_loss = FeatureAlignmentLoss(alignment_weight)
        self.perceptual_loss = PerceptualConsistencyLoss(perceptual_weight)
    
    def forward(
        self,
        fused,
        diffusion_out,
        gan_out,
        fusion_weights
    ):
        """
        Compute total fusion loss
        
        Args:
            fused: Fused output
            diffusion_out: Diffusion output
            gan_out: GAN output
            fusion_weights: Weight map used
            
        Returns:
            Total loss and components
        """
        losses = {}
        
        # Consistency
        losses['consistency'] = self.consistency_loss(fused, diffusion_out, gan_out)
        
        # Smoothness
        losses['smoothness'] = self.smoothness_loss(fusion_weights)
        
        # Alignment
        losses['alignment'] = self.alignment_loss(diffusion_out, gan_out)
        
        # Perceptual
        losses['perceptual'] = self.perceptual_loss(fused, diffusion_out, gan_out)
        
        # Total
        total_loss = sum(losses.values())
        losses['total'] = total_loss
        
        return total_loss, losses


# Simplified 2D version for testing
class CombinedFusionLoss2D(nn.Module):
    """2D fusion loss for testing"""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, fused, diffusion_out, gan_out, fusion_weights):
        """Compute combined loss"""
        # Consistency
        consistency = (F.l1_loss(fused, diffusion_out) + F.l1_loss(fused, gan_out)) / 2.0
        
        # Smoothness (gradient penalty)
        grad_x = fusion_weights[:, :, 1:, :] - fusion_weights[:, :, :-1, :]
        grad_y = fusion_weights[:, :, :, 1:] - fusion_weights[:, :, :, :-1]
        smoothness = (grad_x.abs().mean() + grad_y.abs().mean()) / 2.0
        
        # Total
        total = consistency + 0.1 * smoothness
        
        return total, {'consistency': consistency, 'smoothness': smoothness, 'total': total}