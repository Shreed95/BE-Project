"""
Spatial uncertainty-based weighting for fusion

Key idea: Use uncertainty to decide which branch to trust more
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialWeightGenerator(nn.Module):
    """
    Generate spatial weights based on uncertainty
    
    Simple explanation:
    High uncertainty → Use more Diffusion (safer)
    Low uncertainty → Use more GAN (faster)
    """
    
    def __init__(
        self,
        strategy: str = 'linear',  # 'linear', 'sigmoid', or 'learned'
        diffusion_bias: float = 0.5  # Bias towards diffusion
    ):
        super().__init__()
        
        self.strategy = strategy
        self.diffusion_bias = diffusion_bias
    
    def linear_weighting(self, uncertainty):
        """
        Linear weighting: weight = uncertainty
        
        Args:
            uncertainty: [B, 1, D, H, W] in [0, 1]
            
        Returns:
            diffusion_weight: How much to use diffusion
        """
        # Normalize uncertainty to [0, 1]
        u_min = uncertainty.min()
        u_max = uncertainty.max()
        uncertainty_norm = (uncertainty - u_min) / (u_max - u_min + 1e-8)
        
        # Add bias
        diffusion_weight = uncertainty_norm * (1 - self.diffusion_bias) + self.diffusion_bias
        
        return diffusion_weight
    
    def sigmoid_weighting(self, uncertainty, steepness=10.0, threshold=0.5):
        """
        Sigmoid weighting: Sharper transition
        
        Args:
            uncertainty: Uncertainty map
            steepness: How sharp the transition
            threshold: Uncertainty threshold
            
        Returns:
            diffusion_weight: Smooth weights
        """
        # Sigmoid centered at threshold
        diffusion_weight = torch.sigmoid(steepness * (uncertainty - threshold))
        
        return diffusion_weight
    
    def forward(self, uncertainty):
        """
        Generate fusion weights
        
        Args:
            uncertainty: Uncertainty map [B, 1, D, H, W]
            
        Returns:
            diffusion_weight: Weight for diffusion branch
            gan_weight: Weight for GAN branch
        """
        if self.strategy == 'linear':
            diffusion_weight = self.linear_weighting(uncertainty)
        elif self.strategy == 'sigmoid':
            diffusion_weight = self.sigmoid_weighting(uncertainty)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        
        # GAN weight is complement
        gan_weight = 1.0 - diffusion_weight
        
        return diffusion_weight, gan_weight


class RegionWiseFusion(nn.Module):
    """
    Region-wise fusion strategy
    
    Simple explanation:
    Segment image into regions, apply different strategies per region
    
    Example:
    - Tumor region: High uncertainty → 80% Diffusion
    - Edema: Medium uncertainty → 50% Diffusion
    - Healthy: Low uncertainty → 20% Diffusion
    """
    
    def __init__(self, num_regions: int = 3):
        super().__init__()
        
        self.num_regions = num_regions
        
        # Learnable weights per region
        self.region_weights = nn.Parameter(
            torch.linspace(0.2, 0.8, num_regions)
        )
    
    def segment_by_uncertainty(self, uncertainty):
        """
        Segment image into regions based on uncertainty levels
        
        Args:
            uncertainty: [B, 1, D, H, W]
            
        Returns:
            Region masks [B, num_regions, D, H, W]
        """
        B, C, D, H, W = uncertainty.shape
        
        # Quantize uncertainty into regions
        uncertainty_flat = uncertainty.view(B, -1)
        
        # Get percentiles for region boundaries
        boundaries = []
        for i in range(1, self.num_regions):
            percentile = i / self.num_regions * 100
            boundary = torch.quantile(uncertainty_flat, percentile / 100.0, dim=1)
            boundaries.append(boundary)
        
        # Create region masks
        regions = []
        for i in range(self.num_regions):
            if i == 0:
                # Lowest uncertainty region
                mask = uncertainty < boundaries[0].view(B, 1, 1, 1, 1)
            elif i == self.num_regions - 1:
                # Highest uncertainty region
                mask = uncertainty >= boundaries[-1].view(B, 1, 1, 1, 1)
            else:
                # Middle regions
                mask = (uncertainty >= boundaries[i-1].view(B, 1, 1, 1, 1)) & \
                       (uncertainty < boundaries[i].view(B, 1, 1, 1, 1))
            
            regions.append(mask.float())
        
        return torch.stack(regions, dim=1).squeeze(2)  # [B, num_regions, D, H, W]
    
    def forward(self, diffusion_out, gan_out, uncertainty):
        """
        Fuse with region-wise strategy
        
        Args:
            diffusion_out: Diffusion branch output
            gan_out: GAN branch output
            uncertainty: Uncertainty map
            
        Returns:
            Fused output
        """
        # Segment into regions
        region_masks = self.segment_by_uncertainty(uncertainty)
        
        # Fuse per region
        fused = torch.zeros_like(diffusion_out)
        
        for i in range(self.num_regions):
            mask = region_masks[:, i:i+1, :, :, :]
            weight = self.region_weights[i]
            
            # Weighted fusion for this region
            region_fused = weight * diffusion_out + (1 - weight) * gan_out
            
            # Add to final output
            fused += region_fused * mask
        
        return fused


# Simplified 2D version for testing
class SpatialWeightGenerator2D(nn.Module):
    """2D spatial weighting for testing"""
    
    def __init__(self, strategy='linear'):
        super().__init__()
        self.strategy = strategy
    
    def forward(self, uncertainty):
        """Generate weights from uncertainty"""
        # Normalize
        u_norm = (uncertainty - uncertainty.min()) / (uncertainty.max() - uncertainty.min() + 1e-8)
        
        if self.strategy == 'linear':
            diffusion_weight = u_norm
        elif self.strategy == 'sigmoid':
            diffusion_weight = torch.sigmoid(10 * (u_norm - 0.5))
        
        gan_weight = 1.0 - diffusion_weight
        
        return diffusion_weight, gan_weight