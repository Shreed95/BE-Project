"""
VAE Pre-training

Goal: Learn to compress and reconstruct medical images
Success metric: Reconstruction loss < 0.1
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

class VAETrainer:
    """
    VAE trainer for medical image compression
    
    Simple explanation:
    Train VAE to compress images to small codes and reconstruct them
    Like learning to sketch (compress) and redraw (reconstruct)
    """
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        device='cuda',
        lr=1e-4,
        num_epochs=100,
        checkpoint_dir='checkpoints/vae'
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.checkpoint_dir = checkpoint_dir
        
        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs,
            eta_min=1e-6
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Tracking
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        
        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def train_epoch(self, epoch):
        """
        Train for one epoch
        
        Returns:
            Average loss for epoch
        """
        self.model.train()
        epoch_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.num_epochs}')
        for batch_idx, (images, _) in enumerate(pbar):
            images = images.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            reconstruction, latent = self.model(images)
            
            # Reconstruction loss
            recon_loss = self.criterion(reconstruction, images)
            
            # Optional: Add KL divergence for variational loss
            # kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
            # loss = recon_loss + 0.001 * kl_loss
            
            loss = recon_loss
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Track loss
            epoch_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = epoch_loss / len(self.train_loader)
        return avg_loss
    
    def validate(self):
        """
        Validate on validation set
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for images, _ in self.val_loader:
                images = images.to(self.device)
                
                # Forward pass
                reconstruction, latent = self.model(images)
                
                # Loss
                loss = self.criterion(reconstruction, images)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(self.val_loader)
        return avg_val_loss
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        
        # Save regular checkpoint
        path = os.path.join(self.checkpoint_dir, f'vae_epoch_{epoch}.pt')
        torch.save(checkpoint, path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'vae_best.pt')
            torch.save(checkpoint, best_path)
            print(f'✓ Best model saved with val_loss: {val_loss:.4f}')
    
    def train(self):
        """
        Full training loop
        """
        print("="*60)
        print("TRAINING VAE")
        print("="*60)
        
        for epoch in range(self.num_epochs):
            # Train
            train_loss = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss = self.validate()
            self.val_losses.append(val_loss)
            
            # Update scheduler
            self.scheduler.step()
            
            # Print progress
            print(f'Epoch {epoch+1}/{self.num_epochs}')
            print(f'  Train Loss: {train_loss:.4f}')
            print(f'  Val Loss: {val_loss:.4f}')
            print(f'  LR: {self.optimizer.param_groups[0]["lr"]:.6f}')
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            # Save every 10 epochs or if best
            if (epoch + 1) % 10 == 0 or is_best:
                self.save_checkpoint(epoch, val_loss, is_best)
            
            # Early stopping (if val loss not improving for 20 epochs)
            if epoch > 20:
                recent_losses = self.val_losses[-20:]
                if all(l >= self.best_val_loss for l in recent_losses):
                    print("Early stopping triggered!")
                    break
        
        print("="*60)
        print("VAE TRAINING COMPLETE")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("="*60)


# Simplified 2D trainer for testing
class VAETrainer2D:
    """Simplified 2D VAE trainer"""
    
    def __init__(self, model, device='cpu', lr=1e-4):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
    
    def train_batch(self, images):
        """Train single batch"""
        images = images.to(self.device)
        
        self.optimizer.zero_grad()
        reconstruction, latent = self.model(images)
        loss = self.criterion(reconstruction, images)
        loss.backward()
        self.optimizer.step()
        
        return loss.item()