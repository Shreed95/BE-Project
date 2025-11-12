"""
STABLE-inspired Generator for medical image translation

Simple flow:
Source Image → Encoder → Bottleneck → Decoder → Generated Image
                ↓_______________________↑
                    Skip connections
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralNorm(nn.Module):
    """
    Spectral Normalization for stable training
    
    Simple explanation:
    Prevents model weights from becoming too large
    (which would cause training instability)
    
    Analogy: Like a speed limiter on a car
    """
    def __init__(self, module, name='weight'):
        super().__init__()
        self.module = module
        self.name = name
        self._make_params()

    def _make_params(self):
        w = getattr(self.module, self.name)
        height = w.shape[0]
        width = w.view(height, -1).shape[1]
        
        u = nn.Parameter(w.new_empty(height).normal_(0, 1), requires_grad=False)
        v = nn.Parameter(w.new_empty(width).normal_(0, 1), requires_grad=False)
        
        self.module.register_parameter(self.name + "_u", u)
        self.module.register_parameter(self.name + "_v", v)
        self.module.register_parameter(self.name + "_orig", nn.Parameter(w.data))

    def forward(self, *args):
        return self.module.forward(*args)


def spectral_norm(module):
    """Apply spectral normalization to a layer"""
    return nn.utils.spectral_norm(module)


class ResidualBlock(nn.Module):
    """
    Residual block for deep networks
    
    Simple explanation:
    Instead of: output = F(input)
    We do: output = F(input) + input
    
    Why? Helps gradients flow in deep networks
    """
    
    def __init__(self, channels):
        super().__init__()
        
        self.conv1 = spectral_norm(nn.Conv3d(channels, channels, 3, padding=1))
        self.norm1 = nn.InstanceNorm3d(channels)
        self.conv2 = spectral_norm(nn.Conv3d(channels, channels, 3, padding=1))
        self.norm2 = nn.InstanceNorm3d(channels)
    
    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = F.relu(out, inplace=True)
        
        out = self.conv2(out)
        out = self.norm2(out)
        
        return out + residual  # Add input back


class UNetGenerator(nn.Module):
    """
    U-Net Generator with skip connections
    
    Architecture:
    Encoder (4 layers) → Bottleneck (residual blocks) → Decoder (4 layers)
         ↓_____________________________________________↑
                    Skip connections
    """
    
    def __init__(
        self,
        in_channels: int = 4,       # 4 MRI modalities
        out_channels: int = 1,      # 1 target modality
        base_channels: int = 64,
        num_residual_blocks: int = 6
    ):
        super().__init__()
        
        # Initial convolution
        self.initial = nn.Sequential(
            spectral_norm(nn.Conv3d(in_channels, base_channels, 7, padding=3)),
            nn.InstanceNorm3d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        # Encoder (downsampling)
        self.enc1 = self._encoder_block(base_channels, base_channels * 2)      # 64 → 128
        self.enc2 = self._encoder_block(base_channels * 2, base_channels * 4)  # 128 → 256
        self.enc3 = self._encoder_block(base_channels * 4, base_channels * 8)  # 256 → 512
        self.enc4 = self._encoder_block(base_channels * 8, base_channels * 8)  # 512 → 512
        
        # Bottleneck (residual blocks)
        self.bottleneck = nn.Sequential(
            *[ResidualBlock(base_channels * 8) for _ in range(num_residual_blocks)]
        )
        
        # Decoder (upsampling with skip connections)
        self.dec4 = self._decoder_block(base_channels * 8, base_channels * 8)   # 512 → 512
        self.dec3 = self._decoder_block(base_channels * 16, base_channels * 4)  # 1024 → 256 (skip: 512+512)
        self.dec2 = self._decoder_block(base_channels * 8, base_channels * 2)   # 512 → 128 (skip: 256+256)
        self.dec1 = self._decoder_block(base_channels * 4, base_channels)       # 256 → 64 (skip: 128+128)
        
        # Final convolution
        self.final = nn.Sequential(
            nn.Conv3d(base_channels * 2, out_channels, 7, padding=3),  # Skip: 64+64
            nn.Tanh()  # Output in [-1, 1]
        )
    
    def _encoder_block(self, in_ch, out_ch):
        """Encoder block: Conv → Norm → ReLU → Downsample"""
        return nn.Sequential(
            spectral_norm(nn.Conv3d(in_ch, out_ch, 4, stride=2, padding=1)),
            nn.InstanceNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def _decoder_block(self, in_ch, out_ch):
        """Decoder block: Upsample → Conv → Norm → ReLU"""
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True),
            spectral_norm(nn.Conv3d(in_ch, out_ch, 3, padding=1)),
            nn.InstanceNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        Forward pass with skip connections
        
        Args:
            x: Input image [B, C, D, H, W]
            
        Returns:
            Generated image [B, 1, D, H, W]
        """
        # Initial
        x0 = self.initial(x)
        
        # Encoder with skip storage
        e1 = self.enc1(x0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        
        # Bottleneck
        b = self.bottleneck(e4)
        
        # Decoder with skip connections
        d4 = self.dec4(b)
        d4 = torch.cat([d4, e4], dim=1)  # Skip connection
        
        d3 = self.dec3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        
        d2 = self.dec2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        
        d1 = self.dec1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        
        # Final
        out = self.final(torch.cat([d1, x0], dim=1))
        
        return out


class CycleGANGenerator(nn.Module):
    """
    Two generators for cycle-consistency
    
    Flow:
    A → G_AB → B → G_BA → A (should match original A)
    """
    
    def __init__(self, in_channels=4, out_channels=1):
        super().__init__()
        
        # Generator A→B (e.g., T1 → T2)
        self.G_AB = UNetGenerator(in_channels, out_channels)
        
        # Generator B→A (e.g., T2 → T1)
        self.G_BA = UNetGenerator(out_channels, in_channels)
    
    def forward(self, x, direction='AB'):
        """
        Args:
            x: Input image
            direction: 'AB' or 'BA'
            
        Returns:
            Generated image
        """
        if direction == 'AB':
            return self.G_AB(x)
        else:
            return self.G_BA(x)
    
    def cycle_forward(self, x):
        """
        Full cycle: A → B → A
        
        Args:
            x: Input from domain A
            
        Returns:
            fake_B: Generated B
            reconstructed_A: Cycled back to A
        """
        fake_B = self.G_AB(x)
        reconstructed_A = self.G_BA(fake_B)
        
        return fake_B, reconstructed_A


# Simplified 2D version for testing
class UNetGenerator2D(nn.Module):
    """2D U-Net for slice-based testing"""
    
    def __init__(self, in_channels=4, out_channels=1, base_channels=64):
        super().__init__()
        
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 7, padding=3),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 4),
            nn.ReLU(inplace=True)
        )
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.InstanceNorm2d(base_channels * 4),
            nn.ReLU(inplace=True)
        )
        
        # Decoder
        self.dec2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_channels * 8, base_channels * 2, 3, padding=1),  # 8 = 4 + 4 (skip)
            nn.InstanceNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )
        
        self.dec1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_channels * 4, base_channels, 3, padding=1),  # 4 = 2 + 2 (skip)
            nn.InstanceNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        self.final = nn.Sequential(
            nn.Conv2d(base_channels * 2, out_channels, 7, padding=3),  # 2 = 1 + 1 (skip)
            nn.Tanh()
        )
    
    def forward(self, x):
        x0 = self.initial(x)
        e1 = self.enc1(x0)
        e2 = self.enc2(e1)
        b = self.bottleneck(e2)
        
        d2 = self.dec2(torch.cat([b, e2], dim=1))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        out = self.final(torch.cat([d1, x0], dim=1))
        
        return out