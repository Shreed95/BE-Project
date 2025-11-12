"""
Variational Autoencoder for medical image compression
Simple explanation: ZIP and UNZIP images
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    """
    Compress image to small latent code
    
    Think of it as: Taking a 128×128×128 brain scan and 
    summarizing it into a 16×16×16 "essence"
    """
    
    def __init__(
        self,
        in_channels: int = 4,      # 4 MRI modalities
        latent_dim: int = 16,       # Size of compressed code
        base_channels: int = 32
    ):
        super().__init__()
        
        # Gradually compress: 128 → 64 → 32 → 16
        self.conv1 = self._conv_block(in_channels, base_channels)
        self.pool1 = nn.MaxPool3d(2)  # 128 → 64
        
        self.conv2 = self._conv_block(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool3d(2)  # 64 → 32
        
        self.conv3 = self._conv_block(base_channels * 2, base_channels * 4)
        self.pool3 = nn.MaxPool3d(2)  # 32 → 16
        
        # Final compression to latent code
        self.conv4 = self._conv_block(base_channels * 4, latent_dim)
    
    def _conv_block(self, in_ch, out_ch):
        """Basic building block"""
        return nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        Compress image
        
        Args:
            x: Image [B, 4, 128, 128, 128]
            
        Returns:
            Latent code [B, 16, 16, 16, 16]
        """
        h1 = self.conv1(x)          # [B, 32, 128, 128, 128]
        h1 = self.pool1(h1)         # [B, 32, 64, 64, 64]
        
        h2 = self.conv2(h1)         # [B, 64, 64, 64, 64]
        h2 = self.pool2(h2)         # [B, 64, 32, 32, 32]
        
        h3 = self.conv3(h2)         # [B, 128, 32, 32, 32]
        h3 = self.pool3(h3)         # [B, 128, 16, 16, 16]
        
        latent = self.conv4(h3)     # [B, 16, 16, 16, 16]
        
        return latent


class Decoder(nn.Module):
    """
    Decompress latent code back to image
    
    Think of it as: Taking the 16×16×16 "essence" and 
    reconstructing the full 128×128×128 brain scan
    """
    
    def __init__(
        self,
        latent_dim: int = 16,
        out_channels: int = 1,      # 1 output modality
        base_channels: int = 32
    ):
        super().__init__()
        
        # Gradually decompress: 16 → 32 → 64 → 128
        self.conv1 = self._conv_block(latent_dim, base_channels * 4)
        
        self.up2 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.conv2 = self._conv_block(base_channels * 4, base_channels * 2)
        
        self.up3 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.conv3 = self._conv_block(base_channels * 2, base_channels)
        
        self.up4 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.conv4 = self._conv_block(base_channels, base_channels)
        
        # Final layer to get output
        self.final = nn.Conv3d(base_channels, out_channels, 1)
    
    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, z):
        """
        Decompress latent code
        
        Args:
            z: Latent code [B, 16, 16, 16, 16]
            
        Returns:
            Reconstructed image [B, 1, 128, 128, 128]
        """
        h1 = self.conv1(z)          # [B, 128, 16, 16, 16]
        
        h2 = self.up2(h1)           # [B, 128, 32, 32, 32]
        h2 = self.conv2(h2)         # [B, 64, 32, 32, 32]
        
        h3 = self.up3(h2)           # [B, 64, 64, 64, 64]
        h3 = self.conv3(h3)         # [B, 32, 64, 64, 64]
        
        h4 = self.up4(h3)           # [B, 32, 128, 128, 128]
        h4 = self.conv4(h4)         # [B, 32, 128, 128, 128]
        
        out = self.final(h4)        # [B, 1, 128, 128, 128]
        
        return out


class VAE(nn.Module):
    """
    Complete Variational Autoencoder
    
    Simple flow:
    Image → Encoder → Latent Code → Decoder → Reconstructed Image
    """
    
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        latent_dim: int = 16
    ):
        super().__init__()
        
        self.encoder = Encoder(in_channels, latent_dim)
        self.decoder = Decoder(latent_dim, out_channels)
    
    def encode(self, x):
        """Compress image to latent code"""
        return self.encoder(x)
    
    def decode(self, z):
        """Decompress latent code to image"""
        return self.decoder(z)
    
    def forward(self, x):
        """Full cycle: encode then decode"""
        z = self.encode(x)
        reconstruction = self.decode(z)
        return reconstruction, z


class VAELoss(nn.Module):
    """
    Loss function for training VAE
    
    Simple goal: Make reconstructed image look like original
    """
    
    def __init__(self, reconstruction_weight=1.0):
        super().__init__()
        self.reconstruction_weight = reconstruction_weight
    
    def forward(self, reconstruction, target):
        """
        Compute reconstruction loss
        
        Args:
            reconstruction: Decoder output
            target: Original image
            
        Returns:
            Loss value (lower = better)
        """
        # Mean Squared Error: How different are pixels?
        mse_loss = F.mse_loss(reconstruction, target)
        
        # L1 Loss: Alternative measure
        l1_loss = F.l1_loss(reconstruction, target)
        
        # Combined loss
        total_loss = self.reconstruction_weight * (mse_loss + 0.1 * l1_loss)
        
        return total_loss


# Simplified 2D version for testing
class VAE2D(nn.Module):
    """2D VAE for slice-based testing"""
    
    def __init__(self, in_channels=4, out_channels=1, latent_dim=16):
        super().__init__()
        
        # Encoder: 128x128 → 16x16
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, 2, 1),    # 128→64
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1),             # 64→32
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),            # 32→16
            nn.ReLU(inplace=True),
            nn.Conv2d(128, latent_dim, 3, 1, 1)     # 16×16×latent_dim
        )
        
        # Decoder: 16x16 → 128x128
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_dim, 128, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 64, 3, 1, 1),            # 16→32
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 32, 3, 1, 1),             # 32→64
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(32, out_channels, 3, 1, 1)    # 64→128
        )
    
    def forward(self, x):
        z = self.encoder(x)
        reconstruction = self.decoder(z)
        return reconstruction, z