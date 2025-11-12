"""
Diffusion Model Pre-training

Goal: Learn to denoise images at all timesteps
Success metric: Denoising loss < 0.05
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os

class DiffusionTrainer:
    """
    Diffusion model trainer
    
    Simple explanation:
    Train model to predict and remove noise
    Like learning to restore old photos
    """
    
    def __init__(
        self,
        vae,                  # Pre-trained VAE (frozen)
        unet,                 # Noise prediction network
        diffusion_schedule,   # Noise schedule
        train_loader,
        val_loader,
        device='cuda',
        lr=1e-4,
        num_epochs=200,
        checkpoint_dir='checkpoints/diffusion'
    ):
        self.vae = vae.to(device).eval()  # Frozen
        self.unet = unet.to(device)
        self.schedule = diffusion_schedule
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.checkpoint_dir = checkpoint_dir
        
        # Freeze VAE
        for param in self.vae.parameters():
            param.requires_grad = False
        
        # Optimizer
        self.optimizer = optim.AdamW(self.unet.parameters(), lr=lr, weight_decay=0.01)
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=lr,
            epochs=num_epochs,
            steps_per_epoch=len(train_loader)
        )
        
        # Loss
        self.criterion = nn.MSELoss()
        
        # Tracking
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.unet.train()
        epoch_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.num_epochs}')
        for batch_idx, (images, _) in enumerate(pbar):
            images = images.to(self.device)
            
            # Encode to latent space (frozen VAE)
            with torch.no_grad():
                latent = self.vae.encode(images)
            
            # Sample random timesteps
            batch_size = latent.shape[0]
            timesteps = torch.randint(
                0, 
                self.schedule.num_timesteps, 
                (batch_size,),
                device=self.device
            )
            
            # Add noise
            noise = torch.randn_like(latent)
            noisy_latent = self.add_noise(latent, noise, timesteps)
            
            # Predict noise
            self.optimizer.zero_grad()
            predicted_noise = self.unet(noisy_latent, timesteps)
            
            # Loss
            loss = self.criterion(predicted_noise, noise)
            
            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.unet.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            # Track
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        return epoch_loss / len(self.train_loader)
    
    def add_noise(self, latent, noise, timesteps):
        """Add noise according to schedule"""
        sqrt_alpha_cumprod = self.schedule.sqrt_alphas_cumprod[timesteps]
        sqrt_one_minus_alpha_cumprod = self.schedule.sqrt_one_minus_alphas_cumprod[timesteps]
        
        # Reshape for broadcasting
        while len(sqrt_alpha_cumprod.shape) < len(latent.shape):
            sqrt_alpha_cumprod = sqrt_alpha_cumprod.unsqueeze(-1)
            sqrt_one_minus_alpha_cumprod = sqrt_one_minus_alpha_cumprod.unsqueeze(-1)
        
        # Add noise
        noisy = sqrt_alpha_cumprod * latent + sqrt_one_minus_alpha_cumprod * noise
        
        return noisy
    
    def validate(self):
        """Validate"""
        self.unet.eval()
        val_loss = 0
        
        with torch.no_grad():
            for images, _ in self.val_loader:
                images = images.to(self.device)
                
                # Encode
                latent = self.vae.encode(images)
                
                # Random timesteps
                batch_size = latent.shape[0]
                timesteps = torch.randint(0, self.schedule.num_timesteps, (batch_size,), device=self.device)
                
                # Add noise
                noise = torch.randn_like(latent)
                noisy_latent = self.add_noise(latent, noise, timesteps)
                
                # Predict
                predicted_noise = self.unet(noisy_latent, timesteps)
                
                # Loss
                loss = self.criterion(predicted_noise, noise)
                val_loss += loss.item()
        
        return val_loss / len(self.val_loader)
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'unet_state_dict': self.unet.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss
        }
        
        path = os.path.join(self.checkpoint_dir, f'diffusion_epoch_{epoch}.pt')
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'diffusion_best.pt')
            torch.save(checkpoint, best_path)
            print(f'✓ Best diffusion model saved: {val_loss:.4f}')
    
    def train(self):
        """Full training loop"""
        print("="*60)
        print("TRAINING DIFFUSION MODEL")
        print("="*60)
        
        for epoch in range(self.num_epochs):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            print(f'Epoch {epoch+1}/{self.num_epochs}')
            print(f'  Train Loss: {train_loss:.4f}')
            print(f'  Val Loss: {val_loss:.4f}')
            
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            if (epoch + 1) % 10 == 0 or is_best:
                self.save_checkpoint(epoch, val_loss, is_best)
            
            # Early stopping
            if epoch > 30:
                recent = self.val_losses[-30:]
                if all(l >= self.best_val_loss for l in recent):
                    print("Early stopping!")
                    break
        
        print("="*60)
        print("DIFFUSION TRAINING COMPLETE")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("="*60)