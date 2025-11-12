"""
Conditioning mechanisms for controlled image generation

Simple explanation:
Instead of generating random images, we guide the generation
based on a source image (e.g., "generate T2 that looks like this T1")
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConditionalUNet3D(nn.Module):
    """
    U-Net that takes both noisy latent AND source image
    
    Flow:
    Noisy Latent + Source Image → Model → Predicted Noise
         ↑                ↑
    (what to denoise)  (reference to follow)
    """
    
    def __init__(
        self,
        latent_channels: int = 16,
        condition_channels: int = 16,  # Encoded source image
        out_channels: int = 16,
        base_channels: int = 64,
        time_embed_dim: int = 128
    ):
        super().__init__()
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.GELU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        # Condition encoder: Process source image
        self.condition_encoder = nn.Sequential(
            nn.Conv3d(condition_channels, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.GELU()
        )
        
        # Input projection: Combine noisy latent with time info
        self.input_proj = nn.Conv3d(
            latent_channels, 
            base_channels, 
            3, 
            padding=1
        )
        
        # Encoder path
        self.enc1 = self._conv_block(base_channels * 2, base_channels)  # *2 for concat with condition
        self.pool1 = nn.MaxPool3d(2)
        
        self.enc2 = self._conv_block(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool3d(2)
        
        self.enc3 = self._conv_block(base_channels * 2, base_channels * 4)
        self.pool3 = nn.MaxPool3d(2)
        
        # Bottleneck
        self.bottleneck = self._conv_block(base_channels * 4, base_channels * 8)
        
        # Decoder path with skip connections
        self.up3 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.dec3 = self._conv_block(base_channels * 8 + base_channels * 4, base_channels * 4)
        
        self.up2 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.dec2 = self._conv_block(base_channels * 4 + base_channels * 2, base_channels * 2)
        
        self.up1 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.dec1 = self._conv_block(base_channels * 2 + base_channels, base_channels)
        
        # Output projection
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
    
    def forward(
        self, 
        x: torch.Tensor,           # Noisy latent
        timesteps: torch.Tensor,   # Timestep
        condition: torch.Tensor    # Source image (encoded)
    ):
        """
        Forward pass with conditioning
        
        Args:
            x: Noisy latent [B, C, D, H, W]
            timesteps: Timestep [B]
            condition: Encoded source image [B, C, D, H, W]
            
        Returns:
            Predicted noise [B, C, D, H, W]
        """
        # Encode time
        t_emb = self.time_mlp(timesteps.float().view(-1, 1))
        
        # Process condition (source image)
        cond_features = self.condition_encoder(condition)
        
        # Process noisy input
        x_features = self.input_proj(x)
        
        # Concatenate input with condition
        x_cond = torch.cat([x_features, cond_features], dim=1)
        
        # Encoder with skip connections
        e1 = self.enc1(x_cond)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        
        # Bottleneck
        b = self.bottleneck(self.pool3(e3))
        
        # Decoder with skip connections
        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        # Output
        noise_pred = self.out_proj(d1)
        
        return noise_pred


class ClassifierFreeGuidance:
    """
    Classifier-free guidance for better control
    
    Simple explanation:
    We train the model to work both WITH and WITHOUT conditioning.
    At inference, we can control how much to follow the condition.
    
    Formula:
    output = unconditional + guidance_scale * (conditional - unconditional)
    
    guidance_scale = 0: Ignore condition (random generation)
    guidance_scale = 1: Use condition normally
    guidance_scale = 7: Strongly follow condition
    """
    
    def __init__(
        self,
        model: nn.Module,
        guidance_scale: float = 7.0,
        unconditional_prob: float = 0.1  # 10% training without condition
    ):
        self.model = model
        self.guidance_scale = guidance_scale
        self.unconditional_prob = unconditional_prob
    
    def training_step(
        self,
        noisy_latent: torch.Tensor,
        timesteps: torch.Tensor,
        condition: torch.Tensor,
        target_noise: torch.Tensor
    ):
        """
        Training with random condition dropping
        
        Args:
            noisy_latent: Noisy input
            timesteps: Timesteps
            condition: Source image
            target_noise: Ground truth noise
            
        Returns:
            Loss value
        """
        batch_size = noisy_latent.shape[0]
        
        # Randomly drop condition for some samples
        mask = torch.rand(batch_size, device=noisy_latent.device) > self.unconditional_prob
        
        # Create masked condition (zeros where dropped)
        masked_condition = condition * mask.view(-1, 1, 1, 1, 1)
        
        # Predict noise
        predicted_noise = self.model(noisy_latent, timesteps, masked_condition)
        
        # MSE loss
        loss = F.mse_loss(predicted_noise, target_noise)
        
        return loss
    
    @torch.no_grad()
    def guided_sampling(
        self,
        noisy_latent: torch.Tensor,
        timesteps: torch.Tensor,
        condition: torch.Tensor
    ):
        """
        Sample with classifier-free guidance
        
        Args:
            noisy_latent: Current noisy state
            timesteps: Current timestep
            condition: Source image
            
        Returns:
            Guided noise prediction
        """
        # Predict with condition
        noise_cond = self.model(noisy_latent, timesteps, condition)
        
        # Predict without condition (zeros)
        noise_uncond = self.model(
            noisy_latent, 
            timesteps, 
            torch.zeros_like(condition)
        )
        
        # Guided prediction
        noise_pred = noise_uncond + self.guidance_scale * (noise_cond - noise_uncond)
        
        return noise_pred


class ConditionalDiffusionPipeline:
    """
    Complete pipeline for conditional image generation
    
    Simple flow:
    1. Encode source image to latent
    2. Start with noise
    3. Iteratively denoise, guided by source
    4. Decode final latent to image
    """
    
    def __init__(
        self,
        vae,                    # Encoder/Decoder
        unet,                   # Denoising model
        schedule,               # Noise schedule
        guidance_scale: float = 7.0
    ):
        self.vae = vae
        self.unet = unet
        self.schedule = schedule
        self.guidance_scale = guidance_scale
    
    @torch.no_grad()
    def generate(
        self,
        source_image: torch.Tensor,
        num_inference_steps: int = 50,
        device: str = 'cpu'
    ):
        """
        Generate target image from source
        
        Args:
            source_image: Input image [B, C, D, H, W]
            num_inference_steps: Denoising steps
            device: CPU or GPU
            
        Returns:
            Generated image [B, C, D, H, W]
        """
        # Encode source image
        source_latent = self.vae.encode(source_image)
        
        # Start with noise in latent space
        latent = torch.randn_like(source_latent)
        
        # Denoising loop
        timesteps = torch.linspace(
            self.schedule.num_timesteps - 1,
            0,
            num_inference_steps
        ).long().to(device)
        
        for t in timesteps:
            # Batch timestep
            t_batch = torch.full(
                (latent.shape[0],), 
                t, 
                device=device, 
                dtype=torch.long
            )
            
            # Predict noise with guidance
            noise_cond = self.unet(latent, t_batch, source_latent)
            noise_uncond = self.unet(latent, t_batch, torch.zeros_like(source_latent))
            
            noise_pred = noise_uncond + self.guidance_scale * (noise_cond - noise_uncond)
            
            # Denoise
            alpha = self.schedule.alphas[t]
            alpha_cumprod = self.schedule.alphas_cumprod[t]
            
            latent = (
                latent - ((1 - alpha) / torch.sqrt(1 - alpha_cumprod)) * noise_pred
            ) / torch.sqrt(alpha)
            
            # Add noise (except last step)
            if t > 0:
                noise = torch.randn_like(latent)
                latent = latent + torch.sqrt(self.schedule.betas[t]) * noise
        
        # Decode to image
        generated_image = self.vae.decode(latent)
        
        return generated_image