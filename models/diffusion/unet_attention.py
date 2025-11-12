"""
Attention mechanisms for preserving fine details

Simple explanation:
Attention = "Focus on important parts"
- Self-attention: Look at all parts of image and find relationships
- Cross-attention: Look at source image and focus on relevant parts
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfAttention3D(nn.Module):
    """
    Self-attention for 3D features
    
    Simple explanation:
    Each voxel "looks" at all other voxels and decides
    which ones are important for understanding it
    
    Example: A tumor voxel might pay attention to nearby
    tumor voxels to understand the tumor boundary
    """
    
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        
        # Query, Key, Value projections
        self.qkv = nn.Conv3d(channels, channels * 3, 1)
        self.proj_out = nn.Conv3d(channels, channels, 1)
        
        self.norm = nn.GroupNorm(8, channels)
    
    def forward(self, x):
        """
        Apply self-attention
        
        Args:
            x: Input features [B, C, D, H, W]
            
        Returns:
            Attended features [B, C, D, H, W]
        """
        B, C, D, H, W = x.shape
        
        # Normalize
        residual = x
        x = self.norm(x)
        
        # Compute Q, K, V
        qkv = self.qkv(x)  # [B, 3*C, D, H, W]
        qkv = qkv.reshape(B, 3, self.num_heads, self.head_dim, D * H * W)
        qkv = qkv.permute(1, 0, 2, 4, 3)  # [3, B, heads, DHW, head_dim]
        
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention scores
        scale = self.head_dim ** -0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        
        # Apply attention to values
        out = torch.matmul(attn, v)  # [B, heads, DHW, head_dim]
        
        # Reshape back
        out = out.permute(0, 1, 3, 2).reshape(B, C, D, H, W)
        
        # Output projection
        out = self.proj_out(out)
        
        # Residual connection
        return out + residual


class CrossAttention3D(nn.Module):
    """
    Cross-attention between target and source
    
    Simple explanation:
    Target image "looks" at source image and focuses on
    relevant features
    
    Example: When generating T2, each voxel looks at the
    corresponding T1 region to understand what to generate
    """
    
    def __init__(
        self, 
        query_dim: int,      # Dimension of target features
        context_dim: int,    # Dimension of source features
        num_heads: int = 8
    ):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = query_dim // num_heads
        
        # Query from target, Key and Value from source
        self.to_q = nn.Conv3d(query_dim, query_dim, 1)
        self.to_k = nn.Conv3d(context_dim, query_dim, 1)
        self.to_v = nn.Conv3d(context_dim, query_dim, 1)
        
        self.proj_out = nn.Conv3d(query_dim, query_dim, 1)
        self.norm = nn.GroupNorm(8, query_dim)
    
    def forward(self, x, context):
        """
        Apply cross-attention
        
        Args:
            x: Target features [B, C1, D, H, W]
            context: Source features [B, C2, D, H, W]
            
        Returns:
            Attended features [B, C1, D, H, W]
        """
        B, C, D, H, W = x.shape
        
        residual = x
        x = self.norm(x)
        
        # Queries from target
        q = self.to_q(x)
        q = q.reshape(B, self.num_heads, self.head_dim, D * H * W)
        q = q.permute(0, 1, 3, 2)  # [B, heads, DHW, head_dim]
        
        # Keys and Values from source
        k = self.to_k(context)
        k = k.reshape(B, self.num_heads, self.head_dim, D * H * W)
        k = k.permute(0, 1, 3, 2)
        
        v = self.to_v(context)
        v = v.reshape(B, self.num_heads, self.head_dim, D * H * W)
        v = v.permute(0, 1, 3, 2)
        
        # Cross-attention
        scale = self.head_dim ** -0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        
        # Apply to values
        out = torch.matmul(attn, v)
        
        # Reshape
        out = out.permute(0, 1, 3, 2).reshape(B, C, D, H, W)
        out = self.proj_out(out)
        
        return out + residual


class AttentionUNet3D(nn.Module):
    """
    U-Net with self-attention and cross-attention
    
    Benefits:
    1. Self-attention: Captures long-range dependencies
    2. Cross-attention: Preserves details from source
    3. Better detail preservation than vanilla U-Net
    """
    
    def __init__(
        self,
        latent_channels: int = 16,
        condition_channels: int = 16,
        out_channels: int = 16,
        base_channels: int = 64
    ):
        super().__init__()
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(1, 128),
            nn.GELU(),
            nn.Linear(128, 128)
        )
        
        # Condition encoder
        self.cond_encoder = nn.Conv3d(condition_channels, base_channels, 3, padding=1)
        
        # Encoder
        self.enc1 = self._conv_block(latent_channels, base_channels)
        self.attn1 = SelfAttention3D(base_channels, num_heads=4)
        self.cross_attn1 = CrossAttention3D(base_channels, base_channels, num_heads=4)
        self.pool1 = nn.MaxPool3d(2)
        
        self.enc2 = self._conv_block(base_channels, base_channels * 2)
        self.attn2 = SelfAttention3D(base_channels * 2, num_heads=4)
        self.pool2 = nn.MaxPool3d(2)
        
        # Bottleneck
        self.bottleneck = self._conv_block(base_channels * 2, base_channels * 4)
        self.attn_bottleneck = SelfAttention3D(base_channels * 4, num_heads=8)
        
        # Decoder
        self.up2 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.dec2 = self._conv_block(base_channels * 4 + base_channels * 2, base_channels * 2)
        
        self.up1 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.dec1 = self._conv_block(base_channels * 2 + base_channels, base_channels)
        
        self.out_proj = nn.Conv3d(base_channels, out_channels, 1)
    
    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.GELU()
        )
    
    def forward(self, x, timesteps, condition):
        """
        Forward with attention mechanisms
        
        Args:
            x: Noisy latent
            timesteps: Timesteps
            condition: Source image latent
            
        Returns:
            Predicted noise
        """
        # Encode condition
        cond_features = self.cond_encoder(condition)
        
        # Encoder
        e1 = self.enc1(x)
        e1 = self.attn1(e1)  # Self-attention
        e1 = self.cross_attn1(e1, cond_features)  # Cross-attention with source
        
        e2 = self.enc2(self.pool1(e1))
        e2 = self.attn2(e2)
        
        # Bottleneck
        b = self.bottleneck(self.pool2(e2))
        b = self.attn_bottleneck(b)
        
        # Decoder
        d2 = self.up2(b)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        out = self.out_proj(d1)
        
        return out


class PerceptualLoss(nn.Module):
    """
    Perceptual loss for detail preservation
    
    Simple explanation:
    Instead of comparing pixels directly, compare high-level
    features (edges, textures, structures)
    
    How it works:
    1. Pass both images through a pretrained network
    2. Compare intermediate features
    3. Similar features = similar appearance
    """
    
    def __init__(self, feature_layers=[1, 2, 3]):
        super().__init__()
        
        # Simple feature extractor (in practice, use pretrained VGG or medical encoder)
        self.feature_extractor = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(1, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool3d(2)
            ),
            nn.Sequential(
                nn.Conv3d(32, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool3d(2)
            ),
            nn.Sequential(
                nn.Conv3d(64, 128, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool3d(2)
            )
        ])
        
        self.feature_layers = feature_layers
        
        # Freeze feature extractor
        for param in self.parameters():
            param.requires_grad = False
    
    def extract_features(self, x):
        """Extract multi-scale features"""
        features = []
        h = x
        
        for i, layer in enumerate(self.feature_extractor):
            h = layer(h)
            if i in self.feature_layers:
                features.append(h)
        
        return features
    
    def forward(self, generated, target):
        """
        Compute perceptual loss
        
        Args:
            generated: Generated image
            target: Target image
            
        Returns:
            Perceptual loss
        """
        # Extract features
        gen_features = self.extract_features(generated)
        target_features = self.extract_features(target)
        
        # Compare features at each layer
        loss = 0
        for gen_feat, target_feat in zip(gen_features, target_features):
            loss += F.mse_loss(gen_feat, target_feat)
        
        return loss / len(gen_features)


class CombinedLoss(nn.Module):
    """
    Combined loss for training diffusion model
    
    Components:
    1. Noise prediction loss (main objective)
    2. Perceptual loss (detail preservation)
    3. Optional: SSIM, gradient loss, etc.
    """
    
    def __init__(
        self,
        noise_weight: float = 1.0,
        perceptual_weight: float = 0.1
    ):
        super().__init__()
        
        self.noise_weight = noise_weight
        self.perceptual_weight = perceptual_weight
        self.perceptual_loss = PerceptualLoss()
    
    def forward(
        self,
        predicted_noise,
        target_noise,
        generated_image=None,
        target_image=None
    ):
        """
        Compute combined loss
        
        Args:
            predicted_noise: Model's noise prediction
            target_noise: Ground truth noise
            generated_image: Optional generated image for perceptual loss
            target_image: Optional target for perceptual loss
            
        Returns:
            Total loss
        """
        # Noise prediction loss (main)
        noise_loss = F.mse_loss(predicted_noise, target_noise)
        total_loss = self.noise_weight * noise_loss
        
        # Perceptual loss (if images provided)
        if generated_image is not None and target_image is not None:
            perc_loss = self.perceptual_loss(generated_image, target_image)
            total_loss += self.perceptual_weight * perc_loss
        
        return total_loss