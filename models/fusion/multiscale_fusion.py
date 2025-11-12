"""
Multi-scale fusion strategy

Key idea: Fuse at multiple resolution levels
- Coarse: Global structure
- Fine: Local details
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleFusionModule(nn.Module):
    """
    Multi-scale fusion
    
    Simple explanation:
    Fuse at 3 levels:
    1. Coarse (32×32): Overall anatomy
    2. Medium (64×64): Regional structures
    3. Fine (128×128): Detailed boundaries
    
    Then combine all scales
    """
    
    def __init__(
        self,
        num_scales: int = 3,
        base_channels: int = 64
    ):
        super().__init__()
        
        self.num_scales = num_scales
        
        # Fusion networks for each scale
        self.scale_fusion_networks = nn.ModuleList([
            self._make_fusion_net(base_channels // (2 ** i))
            for i in range(num_scales)
        ])
        
        # Weight predictor for each scale
        self.scale_weights = nn.ModuleList([
            self._make_weight_net(base_channels // (2 ** i))
            for i in range(num_scales)
        ])
        
        # Final aggregation network
        self.aggregation_net = nn.Sequential(
            nn.Conv3d(num_scales, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 1, 1)
        )
    
    def _make_fusion_net(self, channels):
        """Create fusion network for one scale"""
        return nn.Sequential(
            nn.Conv3d(3, channels, 3, padding=1),  # 3 = diff + gan + uncertainty
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
    
    def _make_weight_net(self, channels):
        """Create weight prediction network for one scale"""
        return nn.Sequential(
            nn.Conv3d(channels, channels // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels // 2, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, diffusion_out, gan_out, uncertainty):
        """
        Multi-scale fusion
        
        Args:
            diffusion_out: Diffusion output [B, 1, D, H, W]
            gan_out: GAN output [B, 1, D, H, W]
            uncertainty: Uncertainty map [B, 1, D, H, W]
            
        Returns:
            fused: Multi-scale fused output
            scale_weights: Weights used at each scale
        """
        B, C, D, H, W = diffusion_out.shape
        
        scale_outputs = []
        scale_weight_maps = []
        
        # Fuse at each scale
        for i in range(self.num_scales):
            # Downsample to current scale
            scale_factor = 2 ** i
            
            if scale_factor > 1:
                diff_scaled = F.avg_pool3d(diffusion_out, scale_factor)
                gan_scaled = F.avg_pool3d(gan_out, scale_factor)
                unc_scaled = F.avg_pool3d(uncertainty, scale_factor)
            else:
                diff_scaled = diffusion_out
                gan_scaled = gan_out
                unc_scaled = uncertainty
            
            # Combine inputs
            combined = torch.cat([diff_scaled, gan_scaled, unc_scaled], dim=1)
            
            # Extract features
            features = self.scale_fusion_networks[i](combined)
            
            # Predict fusion weights
            weights = self.scale_weights[i](features)
            
            # Fuse at this scale
            fused_scale = weights * diff_scaled + (1 - weights) * gan_scaled
            
            # Upsample back to original size
            if scale_factor > 1:
                fused_scale = F.interpolate(
                    fused_scale,
                    size=(D, H, W),
                    mode='trilinear',
                    align_corners=True
                )
            
            scale_outputs.append(fused_scale)
            scale_weight_maps.append(weights)
        
        # Aggregate all scales
        multi_scale_stack = torch.cat(scale_outputs, dim=1)
        final_fused = self.aggregation_net(multi_scale_stack)
        
        return final_fused, scale_weight_maps


class PyramidFusion(nn.Module):
    """
    Pyramid-based fusion
    
    Simple explanation:
    Build a pyramid (coarse to fine) and fuse at each level
    
    Level 0 (finest): 128×128 - detail fusion
    Level 1: 64×64 - medium fusion  
    Level 2 (coarsest): 32×32 - structure fusion
    
    Combine from coarse to fine
    """
    
    def __init__(self, num_levels: int = 3):
        super().__init__()
        
        self.num_levels = num_levels
        
        # Fusion network for each pyramid level
        self.level_fusion = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(3, 64, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv3d(64, 1, 3, padding=1)
            )
            for _ in range(num_levels)
        ])
    
    def build_pyramid(self, x, num_levels):
        """Build Gaussian pyramid"""
        pyramid = [x]
        current = x
        
        for _ in range(num_levels - 1):
            current = F.avg_pool3d(current, 2)
            pyramid.append(current)
        
        return pyramid
    
    def forward(self, diffusion_out, gan_out, uncertainty):
        """
        Pyramid fusion
        
        Args:
            diffusion_out: Diffusion output
            gan_out: GAN output
            uncertainty: Uncertainty map
            
        Returns:
            fused: Pyramid-fused output
        """
        # Build pyramids for all inputs
        diff_pyramid = self.build_pyramid(diffusion_out, self.num_levels)
        gan_pyramid = self.build_pyramid(gan_out, self.num_levels)
        unc_pyramid = self.build_pyramid(uncertainty, self.num_levels)
        
        # Fuse from coarse to fine
        fused = None
        
        for level in range(self.num_levels - 1, -1, -1):
            # Get inputs at this level
            diff_level = diff_pyramid[level]
            gan_level = gan_pyramid[level]
            unc_level = unc_pyramid[level]
            
            # Combine
            combined = torch.cat([diff_level, gan_level, unc_level], dim=1)
            
            # Fuse at this level
            fused_level = self.level_fusion[level](combined)
            
            # If not first iteration, add upsampled previous level
            if fused is not None:
                fused_upsampled = F.interpolate(
                    fused,
                    size=fused_level.shape[2:],
                    mode='trilinear',
                    align_corners=True
                )
                fused_level = fused_level + fused_upsampled
            
            fused = fused_level
        
        return fused


# Simplified 2D version for testing
class MultiScaleFusion2D(nn.Module):
    """2D multi-scale fusion for testing"""
    
    def __init__(self, num_scales=3):
        super().__init__()
        self.num_scales = num_scales
        
        # Fusion networks
        self.fusion_nets = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 1, 3, padding=1),
                nn.Sigmoid()
            )
            for _ in range(num_scales)
        ])
    
    def forward(self, diffusion_out, gan_out, uncertainty):
        """Multi-scale fusion"""
        scale_outputs = []
        
        for i in range(self.num_scales):
            scale = 2 ** i
            
            # Downsample
            if scale > 1:
                diff_s = F.avg_pool2d(diffusion_out, scale)
                gan_s = F.avg_pool2d(gan_out, scale)
                unc_s = F.avg_pool2d(uncertainty, scale)
            else:
                diff_s, gan_s, unc_s = diffusion_out, gan_out, uncertainty
            
            # Fuse
            combined = torch.cat([diff_s, gan_s, unc_s], dim=1)
            weights = self.fusion_nets[i](combined)
            fused_s = weights * diff_s + (1 - weights) * gan_s
            
            # Upsample
            if scale > 1:
                fused_s = F.interpolate(fused_s, size=diffusion_out.shape[2:], mode='bilinear')
            
            scale_outputs.append(fused_s)
        
        # Average all scales
        final = torch.stack(scale_outputs, dim=0).mean(dim=0)
        
        return final, scale_outputs