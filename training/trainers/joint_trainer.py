"""
Joint Fine-tuning of All Components

Goal: Make all components work together harmoniously
Success metric: Fusion output better than individual branches
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os

class JointTrainer:
    """
    Joint training of all components
    
    Simple explanation:
    Train all models together to cooperate
    Like a sports team practicing together after individual training
    """
    
    def __init__(
        self,
        vae,
        diffusion_unet,
        gan_generator,
        uncertainty_model,
        fusion_network,
        diffusion_schedule,
        train_loader,
        val_loader,
        device='cuda',
        lr=1e-5,  # Smaller LR for fine-tuning
        num_epochs=50,
        checkpoint_dir='checkpoints/joint',
        # Loss weights
        lambda_diffusion=1.0,
        lambda_gan=1.0,
        lambda_fusion_consistency=0.5,
        lambda_uncertainty_calibration=0.3
    ):
        # Move all models to device
        self.vae = vae.to(device)
        self.diffusion_unet = diffusion_unet.to(device)
        self.gan_generator = gan_generator.to(device)
        self.uncertainty_model = uncertainty_model.to(device)
        self.fusion_network = fusion_network.to(device)
        
        self.diffusion_schedule = diffusion_schedule
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.checkpoint_dir = checkpoint_dir
        
        # Freeze VAE (already well-trained)
        for param in self.vae.parameters():
            param.requires_grad = False
        
        # Collect trainable parameters
        trainable_params = (
            list(self.diffusion_unet.parameters()) +
            list(self.gan_generator.parameters()) +
            list(self.uncertainty_model.parameters()) +
            list(self.fusion_network.parameters())
        )
        
        # Optimizer with parameter groups
        self.optimizer = optim.AdamW([
            {'params': self.diffusion_unet.parameters(), 'lr': lr},
            {'params': self.gan_generator.parameters(), 'lr': lr * 0.5},  # Slower for GAN
            {'params': self.uncertainty_model.parameters(), 'lr': lr * 2},  # Faster for uncertainty
            {'params': self.fusion_network.parameters(), 'lr': lr * 2}  # Faster for fusion
        ], weight_decay=0.01)
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs
        )
        
        # Loss weights
        self.lambda_diffusion = lambda_diffusion
        self.lambda_gan = lambda_gan
        self.lambda_fusion_consistency = lambda_fusion_consistency
        self.lambda_uncertainty_calibration = lambda_uncertainty_calibration
        
        # Tracking
        self.best_val_loss = float('inf')
        
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        # Set all to train mode (except VAE)
        self.diffusion_unet.train()
        self.gan_generator.train()
        self.uncertainty_model.train()
        self.fusion_network.train()
        self.vae.eval()
        
        epoch_losses = {
            'total': 0,
            'diffusion': 0,
            'gan': 0,
            'fusion_consistency': 0,
            'uncertainty_calibration': 0
        }
        
        pbar = tqdm(self.train_loader, desc=f'Joint Training Epoch {epoch+1}')
        for batch_idx, (source_images, target_images) in enumerate(pbar):
            source_images = source_images.to(self.device)
            target_images = target_images.to(self.device)
            
            self.optimizer.zero_grad()
            
            # ============================================
            # Forward Pass - All Branches
            # ============================================
            
            # 1. Diffusion Branch
            with torch.no_grad():
                source_latent = self.vae.encode(source_images)
            
            # Add noise and predict (simplified for joint training)
            timesteps = torch.randint(0, 500, (source_images.shape[0],), device=self.device)
            noise = torch.randn_like(source_latent)
            noisy_latent = self.add_noise(source_latent, noise, timesteps)
            predicted_noise = self.diffusion_unet(noisy_latent, timesteps)
            
            # Decode (for fusion)
            with torch.no_grad():
                diffusion_output = self.vae.decode(source_latent - predicted_noise * 0.1)
            
            # 2. GAN Branch
            gan_output = self.gan_generator(source_images)
            
            # 3. Uncertainty Estimation
            uncertainty_map = self.uncertainty_model(source_images)
            
            # 4. Fusion
            fused_output, fusion_weights = self.fusion_network(
                diffusion_output.detach(),
                gan_output,
                uncertainty_map
            )
            
            # ============================================
            # Compute Losses
            # ============================================
            
            # Diffusion loss (denoising)
            loss_diffusion = nn.functional.mse_loss(predicted_noise, noise)
            
            # GAN loss (reconstruction)
            loss_gan = nn.functional.l1_loss(gan_output, target_images)
            
            # Fusion consistency loss
            # Fusion should be close to both branches
            loss_fusion_consistency = (
                nn.functional.l1_loss(fused_output, diffusion_output.detach()) +
                nn.functional.l1_loss(fused_output, gan_output.detach())
            ) / 2.0
            
            # Uncertainty calibration loss
            # High uncertainty should correlate with high reconstruction error
            with torch.no_grad():
                reconstruction_error = torch.abs(gan_output - target_images)
                reconstruction_error_norm = (reconstruction_error - reconstruction_error.min()) / \
                                          (reconstruction_error.max() - reconstruction_error.min() + 1e-8)
            
            loss_uncertainty = nn.functional.mse_loss(uncertainty_map, reconstruction_error_norm)
            
            # Total loss
            total_loss = (
                self.lambda_diffusion * loss_diffusion +
                self.lambda_gan * loss_gan +
                self.lambda_fusion_consistency * loss_fusion_consistency +
                self.lambda_uncertainty_calibration * loss_uncertainty
            )
            
            # ============================================
            # Backward Pass
            # ============================================
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.diffusion_unet.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(self.gan_generator.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(self.uncertainty_model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(self.fusion_network.parameters(), 1.0)
            
            self.optimizer.step()
            
            # Track losses
            epoch_losses['total'] += total_loss.item()
            epoch_losses['diffusion'] += loss_diffusion.item()
            epoch_losses['gan'] += loss_gan.item()
            epoch_losses['fusion_consistency'] += loss_fusion_consistency.item()
            epoch_losses['uncertainty_calibration'] += loss_uncertainty.item()
            
            # Update progress bar
            pbar.set_postfix({
                'total': f'{total_loss.item():.4f}',
                'diff': f'{loss_diffusion.item():.4f}',
                'gan': f'{loss_gan.item():.4f}'
            })
        
        # Average losses
        for key in epoch_losses:
            epoch_losses[key] /= len(self.train_loader)
        
        return epoch_losses
    
    def add_noise(self, latent, noise, timesteps):
        """Add noise for diffusion training"""
        sqrt_alpha = self.diffusion_schedule.sqrt_alphas_cumprod[timesteps]
        sqrt_one_minus_alpha = self.diffusion_schedule.sqrt_one_minus_alphas_cumprod[timesteps]
        
        while len(sqrt_alpha.shape) < len(latent.shape):
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)
        
        return sqrt_alpha * latent + sqrt_one_minus_alpha * noise
    
    def validate(self):
        """Validate all components"""
        self.diffusion_unet.eval()
        self.gan_generator.eval()
        self.uncertainty_model.eval()
        self.fusion_network.eval()
        
        val_loss = 0
        
        with torch.no_grad():
            for source_images, target_images in self.val_loader:
                source_images = source_images.to(self.device)
                target_images = target_images.to(self.device)
                
                # Generate from both branches
                gan_output = self.gan_generator(source_images)
                uncertainty = self.uncertainty_model(source_images)
                
                # Simple validation loss (reconstruction)
                loss = nn.functional.l1_loss(gan_output, target_images)
                val_loss += loss.item()
        
        return val_loss / len(self.val_loader)
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save all models"""
        checkpoint = {
            'epoch': epoch,
            'diffusion_unet': self.diffusion_unet.state_dict(),
            'gan_generator': self.gan_generator.state_dict(),
            'uncertainty_model': self.uncertainty_model.state_dict(),
            'fusion_network': self.fusion_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'val_loss': val_loss
        }
        
        path = os.path.join(self.checkpoint_dir, f'joint_epoch_{epoch}.pt')
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'joint_best.pt')
            torch.save(checkpoint, best_path)
            print(f'✓ Best joint model saved: {val_loss:.4f}')
    
    def train(self):
        """Full joint training loop"""
        print("="*60)
        print("JOINT FINE-TUNING ALL COMPONENTS")
        print("="*60)
        
        for epoch in range(self.num_epochs):
            losses = self.train_epoch(epoch)
            val_loss = self.validate()
            
            self.scheduler.step()
            
            print(f'\nEpoch {epoch+1}/{self.num_epochs}')
            print(f'  Total Loss: {losses["total"]:.4f}')
            print(f'  Diffusion Loss: {losses["diffusion"]:.4f}')
            print(f'  GAN Loss: {losses["gan"]:.4f}')
            print(f'  Fusion Consistency: {losses["fusion_consistency"]:.4f}')
            print(f'  Uncertainty Calibration: {losses["uncertainty_calibration"]:.4f}')
            print(f'  Val Loss: {val_loss:.4f}')
            
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            if (epoch + 1) % 5 == 0 or is_best:
                self.save_checkpoint(epoch, val_loss, is_best)
        
        print("="*60)
        print("JOINT TRAINING COMPLETE")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("="*60)