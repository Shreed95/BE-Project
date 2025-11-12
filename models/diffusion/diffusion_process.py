"""
Diffusion process: Adding and removing noise
"""

import torch
import torch.nn as nn
import numpy as np

class DiffusionSchedule:
    """
    Noise schedule: How much noise to add at each step
    
    Simple explanation:
    - Step 0: 0% noise (clear image)
    - Step 500: 50% noise
    - Step 1000: 100% noise (pure random)
    """
    
    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        schedule_type: str = 'linear'
    ):
        self.num_timesteps = num_timesteps
        
        # Create beta schedule (noise levels)
        if schedule_type == 'linear':
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        elif schedule_type == 'cosine':
            self.betas = self._cosine_beta_schedule(num_timesteps)
        
        # Pre-compute useful values
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
    
    def _cosine_beta_schedule(self, timesteps, s=0.008):
        """Cosine schedule (smoother than linear)"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)


class ForwardDiffusion:
    """
    Add noise to images
    
    Simple process:
    1. Start with clear image
    2. Add small amount of noise at each step
    3. End with pure noise
    """
    
    def __init__(self, schedule: DiffusionSchedule):
        self.schedule = schedule
    
    def add_noise(
        self,
        x_start: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor = None
    ):
        """
        Add noise to image at specific timestep
        
        Args:
            x_start: Clean image [B, C, D, H, W]
            timesteps: Which step [B]
            noise: Random noise (generated if None)
            
        Returns:
            Noisy image
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        # Get noise levels for these timesteps
        sqrt_alpha = self.schedule.sqrt_alphas_cumprod[timesteps]
        sqrt_one_minus_alpha = self.schedule.sqrt_one_minus_alphas_cumprod[timesteps]
        
        # Reshape for broadcasting
        while len(sqrt_alpha.shape) < len(x_start.shape):
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)
        
        # Formula: noisy = sqrt(alpha) * clean + sqrt(1-alpha) * noise
        noisy = sqrt_alpha * x_start + sqrt_one_minus_alpha * noise
        
        return noisy


class SimpleUNet3D(nn.Module):
    """
    Simplified U-Net for noise prediction
    
    Job: Given noisy image, predict the noise
    
    Architecture:
    Input (noisy) → Encoder → Bottleneck → Decoder → Output (predicted noise)
                      ↓_________________________↑
                         Skip connections
    """
    
    def __init__(
        self,
        in_channels: int = 16,      # Latent dimension
        out_channels: int = 16,
        base_channels: int = 64,
        time_embed_dim: int = 128
    ):
        super().__init__()
        
        # Time embedding: Convert timestep number to features
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.ReLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        # Encoder
        self.enc1 = self._conv_block(in_channels, base_channels)
        self.pool1 = nn.MaxPool3d(2)
        
        self.enc2 = self._conv_block(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool3d(2)
        
        # Bottleneck
        self.bottleneck = self._conv_block(base_channels * 2, base_channels * 4)
        
        # Decoder
        self.up2 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.dec2 = self._conv_block(base_channels * 4 + base_channels * 2, base_channels * 2)
        
        self.up1 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.dec1 = self._conv_block(base_channels * 2 + base_channels, base_channels)
        
        # Output
        self.final = nn.Conv3d(base_channels, out_channels, 1)
    
    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, timesteps):
        """
        Predict noise
        
        Args:
            x: Noisy latent [B, C, D, H, W]
            timesteps: Which timestep [B]
            
        Returns:
            Predicted noise
        """
        # Embed timestep
        t_emb = self.time_mlp(timesteps.float().view(-1, 1))
        
        # Encoder with skip connections
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        
        # Bottleneck
        b = self.bottleneck(self.pool2(e2))
        
        # Decoder with skip connections
        d2 = self.up2(b)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        # Output predicted noise
        noise_pred = self.final(d1)
        
        return noise_pred


class ReverseDiffusion:
    """
    Remove noise step by step
    
    Process:
    1. Start with pure noise (step 1000)
    2. Use model to predict noise
    3. Subtract predicted noise
    4. Repeat until step 0 (clear image)
    """
    
    def __init__(
        self,
        model: nn.Module,
        schedule: DiffusionSchedule
    ):
        self.model = model
        self.schedule = schedule
    
    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        num_inference_steps: int = 50,
        device: str = 'cpu'
    ):
        """
        Generate image by removing noise
        
        Args:
            shape: Output shape [B, C, D, H, W]
            num_inference_steps: How many denoising steps
            device: CPU or GPU
            
        Returns:
            Generated clean image
        """
        # Start with pure noise
        x = torch.randn(shape, device=device)
        
        # Gradually remove noise
        timesteps = torch.linspace(
            self.schedule.num_timesteps - 1,
            0,
            num_inference_steps
        ).long().to(device)
        
        for t in timesteps:
            # Predict noise at this step
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
            predicted_noise = self.model(x, t_batch)
            
            # Remove predicted noise
            alpha = self.schedule.alphas[t]
            alpha_cumprod = self.schedule.alphas_cumprod[t]
            
            # Denoising formula
            x = (x - ((1 - alpha) / torch.sqrt(1 - alpha_cumprod)) * predicted_noise) / torch.sqrt(alpha)
            
            # Add small noise (except last step)
            if t > 0:
                noise = torch.randn_like(x)
                x = x + torch.sqrt(self.schedule.betas[t]) * noise
        
        return x


# Simplified 2D version for testing
class SimpleUNet2D(nn.Module):
    """2D U-Net for slice-based testing"""
    
    def __init__(self, in_channels=16, out_channels=16, time_embed_dim=128):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.ReLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU()
        )
        
        self.enc2 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU()
        )
        
        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )
        
        self.dec2 = nn.Sequential(
            nn.Conv2d(256 + 128, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )
        
        self.dec1 = nn.Sequential(
            nn.Conv2d(128 + 64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, out_channels, 3, padding=1)
        )
    
    def forward(self, x, timesteps):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        b = self.bottleneck(e2)
        d2 = self.dec2(torch.cat([b, e2], dim=1))
        out = self.dec1(torch.cat([d2, e1], dim=1))
        return out