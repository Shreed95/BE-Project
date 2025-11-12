"""
Multi-scale PatchGAN discriminator for STABLE

Goal: Judge if image is real or fake at multiple scales
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchDiscriminator(nn.Module):
    """
    PatchGAN discriminator
    
    Simple explanation:
    Instead of outputting single "real/fake" score,
    outputs a grid of scores (one per patch)
    
    Why? Better at detecting local artifacts
    
    Example:
    Input: 128×128 image
    Output: 16×16 grid of real/fake scores
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        num_layers: int = 3
    ):
        super().__init__()
        
        layers = []
        
        # First layer (no normalization)
        layers.append(nn.Sequential(
            nn.utils.spectral_norm(nn.Conv3d(in_channels, base_channels, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True)
        ))
        
        # Middle layers
        in_ch = base_channels
        for i in range(1, num_layers):
            out_ch = min(base_channels * (2 ** i), 512)
            layers.append(nn.Sequential(
                nn.utils.spectral_norm(nn.Conv3d(in_ch, out_ch, 4, stride=2, padding=1)),
                nn.InstanceNorm3d(out_ch),
                nn.LeakyReLU(0.2, inplace=True)
            ))
            in_ch = out_ch
        
        # Final layer
        layers.append(nn.Sequential(
            nn.utils.spectral_norm(nn.Conv3d(in_ch, out_ch, 4, stride=1, padding=1)),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(0.2, inplace=True)
        ))
        
        # Output layer (no activation - raw scores)
        layers.append(nn.Conv3d(out_ch, 1, 4, stride=1, padding=1))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: Image [B, C, D, H, W]
            
        Returns:
            Patch predictions [B, 1, D', H', W']
        """
        return self.model(x)


class MultiScaleDiscriminator(nn.Module):
    """
    Multi-scale discriminator
    
    Simple explanation:
    Judge image at different resolutions:
    - Scale 1: Full resolution (fine details)
    - Scale 2: Half resolution (medium features)
    - Scale 3: Quarter resolution (coarse structure)
    
    Why? Captures both local and global realism
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        num_scales: int = 3
    ):
        super().__init__()
        
        self.num_scales = num_scales
        
        # Create discriminator for each scale
        self.discriminators = nn.ModuleList([
            PatchDiscriminator(in_channels)
            for _ in range(num_scales)
        ])
        
        # Downsampling for multi-scale
        self.downsample = nn.AvgPool3d(3, stride=2, padding=1, count_include_pad=False)
    
    def forward(self, x):
        """
        Discriminate at multiple scales
        
        Args:
            x: Image [B, C, D, H, W]
            
        Returns:
            List of predictions at each scale
        """
        outputs = []
        
        # Discriminate at each scale
        x_scaled = x
        for i, discriminator in enumerate(self.discriminators):
            outputs.append(discriminator(x_scaled))
            
            # Downsample for next scale (except last)
            if i < self.num_scales - 1:
                x_scaled = self.downsample(x_scaled)
        
        return outputs


class StructureTextureDiscriminator(nn.Module):
    """
    Separate discriminators for structure and texture
    
    Simple explanation:
    - Structure D: Judges anatomical correctness
    - Texture D: Judges realistic appearance
    
    Why separate?
    - Structure: "Is tumor in right place?"
    - Texture: "Does tissue look realistic?"
    """
    
    def __init__(self, in_channels: int = 1):
        super().__init__()
        
        # Structure discriminator (focuses on edges/shapes)
        self.structure_D = PatchDiscriminator(in_channels)
        
        # Texture discriminator (focuses on intensity patterns)
        self.texture_D = PatchDiscriminator(in_channels)
        
        # Edge detector for structure
        self.edge_detector = nn.Conv3d(in_channels, in_channels, 3, padding=1)
        nn.init.constant_(self.edge_detector.weight, 0)
        # Sobel-like initialization
        self.edge_detector.weight.data[0, 0, 1, 1, 0] = -1
        self.edge_detector.weight.data[0, 0, 1, 1, 2] = 1
    
    def forward(self, x):
        """
        Discriminate structure and texture separately
        
        Args:
            x: Image [B, C, D, H, W]
            
        Returns:
            structure_out: Structure discriminator output
            texture_out: Texture discriminator output
        """
        # Structure: Use edge map
        edges = self.edge_detector(x)
        structure_out = self.structure_D(edges)
        
        # Texture: Use original image
        texture_out = self.texture_D(x)
        
        return structure_out, texture_out


# Simplified 2D version for testing
class PatchDiscriminator2D(nn.Module):
    """2D PatchGAN for slice-based testing"""
    
    def __init__(self, in_channels=1, base_channels=64):
        super().__init__()
        
        self.model = nn.Sequential(
            # Layer 1
            nn.Conv2d(in_channels, base_channels, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 2
            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 3
            nn.Conv2d(base_channels * 2, base_channels * 4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 4
            nn.Conv2d(base_channels * 4, base_channels * 8, 4, stride=1, padding=1),
            nn.InstanceNorm2d(base_channels * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Output
            nn.Conv2d(base_channels * 8, 1, 4, stride=1, padding=1)
        )
    
    def forward(self, x):
        return self.model(x)