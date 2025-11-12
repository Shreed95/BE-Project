"""
GAN Pre-training

Goal: Learn fast image-to-image translation
Success metrics:
- FID < 30
- No mode collapse
- Discriminator accuracy ~50-60%
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os

class GANTrainer:
    """
    GAN trainer with stability mechanisms
    
    Simple explanation:
    Train generator and discriminator in competition
    Like training a forger and detective together
    """
    
    def __init__(
        self,
        generator,
        discriminator,
        train_loader,
        val_loader,
        device='cuda',
        lr_g=2e-4,
        lr_d=2e-4,
        num_epochs=150,
        checkpoint_dir='checkpoints/gan',
        lambda_cycle=10.0,
        lambda_identity=5.0
    ):
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.checkpoint_dir = checkpoint_dir
        
        # Loss weights
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity
        
        # Optimizers
        self.optimizer_G = optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.999))
        self.optimizer_D = optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999))
        
        # Schedulers
        self.scheduler_G = optim.lr_scheduler.LambdaLR(
            self.optimizer_G,
            lr_lambda=lambda epoch: 1.0 - max(0, epoch - 100) / 50
        )
        self.scheduler_D = optim.lr_scheduler.LambdaLR(
            self.optimizer_D,
            lr_lambda=lambda epoch: 1.0 - max(0, epoch - 100) / 50
        )
        
        # Losses
        self.criterion_GAN = nn.MSELoss()  # LSGAN
        self.criterion_cycle = nn.L1Loss()
        self.criterion_identity = nn.L1Loss()
        
        # Tracking
        self.best_val_loss = float('inf')
        self.g_losses = []
        self.d_losses = []
        
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.generator.train()
        self.discriminator.train()
        
        epoch_g_loss = 0
        epoch_d_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.num_epochs}')
        for batch_idx, (real_A, real_B) in enumerate(pbar):
            real_A = real_A.to(self.device)
            real_B = real_B.to(self.device)
            batch_size = real_A.shape[0]
            
            # ============================================
            # Train Generator
            # ============================================
            self.optimizer_G.zero_grad()
            
            # Generate fake
            fake_B = self.generator(real_A)
            
            # Adversarial loss
            pred_fake = self.discriminator(fake_B)
            loss_GAN = self.criterion_GAN(pred_fake, torch.ones_like(pred_fake))
            
            # Cycle consistency loss (optional)
            # reconstructed_A = self.generator_BA(fake_B)
            # loss_cycle = self.criterion_cycle(reconstructed_A, real_A)
            loss_cycle = torch.tensor(0.0, device=self.device)
            
            # Identity loss (optional)
            # identity_B = self.generator(real_B)
            # loss_identity = self.criterion_identity(identity_B, real_B)
            loss_identity = torch.tensor(0.0, device=self.device)
            
            # Total generator loss
            loss_G = loss_GAN + self.lambda_cycle * loss_cycle + self.lambda_identity * loss_identity
            
            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=1.0)
            self.optimizer_G.step()
            
            # ============================================
            # Train Discriminator
            # ============================================
            self.optimizer_D.zero_grad()
            
            # Real loss
            pred_real = self.discriminator(real_B)
            loss_D_real = self.criterion_GAN(pred_real, torch.ones_like(pred_real))
            
            # Fake loss
            pred_fake = self.discriminator(fake_B.detach())
            loss_D_fake = self.criterion_GAN(pred_fake, torch.zeros_like(pred_fake))
            
            # Total discriminator loss
            loss_D = (loss_D_real + loss_D_fake) * 0.5
            
            loss_D.backward()
            torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=1.0)
            self.optimizer_D.step()
            
            # Track
            epoch_g_loss += loss_G.item()
            epoch_d_loss += loss_D.item()
            
            # Update progress bar
            pbar.set_postfix({
                'G_loss': f'{loss_G.item():.4f}',
                'D_loss': f'{loss_D.item():.4f}'
            })
        
        avg_g_loss = epoch_g_loss / len(self.train_loader)
        avg_d_loss = epoch_d_loss / len(self.train_loader)
        
        return avg_g_loss, avg_d_loss
    
    def validate(self):
        """Validate"""
        self.generator.eval()
        self.discriminator.eval()
        
        val_loss = 0
        
        with torch.no_grad():
            for real_A, real_B in self.val_loader:
                real_A = real_A.to(self.device)
                real_B = real_B.to(self.device)
                
                # Generate
                fake_B = self.generator(real_A)
                
                # Discriminator accuracy
                pred_real = self.discriminator(real_B)
                pred_fake = self.discriminator(fake_B)
                
                # Simple L1 loss for validation
                loss = nn.functional.l1_loss(fake_B, real_B)
                val_loss += loss.item()
        
        return val_loss / len(self.val_loader)
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'optimizer_D_state_dict': self.optimizer_D.state_dict(),
            'val_loss': val_loss
        }
        
        path = os.path.join(self.checkpoint_dir, f'gan_epoch_{epoch}.pt')
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'gan_best.pt')
            torch.save(checkpoint, best_path)
            print(f'✓ Best GAN saved: {val_loss:.4f}')
    
    def check_mode_collapse(self):
        """
        Check for mode collapse
        
        Mode collapse: Generator produces same output for all inputs
        """
        self.generator.eval()
        
        with torch.no_grad():
            # Get a few samples
            samples = []
            for i, (real_A, _) in enumerate(self.val_loader):
                if i >= 5:
                    break
                real_A = real_A.to(self.device)
                fake_B = self.generator(real_A)
                samples.append(fake_B)
            
            # Check variance
            all_samples = torch.cat(samples, dim=0)
            variance = all_samples.var()
            
            if variance < 0.01:
                print("⚠️ WARNING: Possible mode collapse detected!")
                return True
        
        return False
    
    def train(self):
        """Full training loop"""
        print("="*60)
        print("TRAINING GAN")
        print("="*60)
        
        for epoch in range(self.num_epochs):
            g_loss, d_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            
            self.g_losses.append(g_loss)
            self.d_losses.append(d_loss)
            
            # Update schedulers
            self.scheduler_G.step()
            self.scheduler_D.step()
            
            print(f'Epoch {epoch+1}/{self.num_epochs}')
            print(f'  G Loss: {g_loss:.4f}')
            print(f'  D Loss: {d_loss:.4f}')
            print(f'  Val Loss: {val_loss:.4f}')
            
            # Check mode collapse
            if (epoch + 1) % 10 == 0:
                self.check_mode_collapse()
            
            # Save
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            if (epoch + 1) % 10 == 0 or is_best:
                self.save_checkpoint(epoch, val_loss, is_best)
        
        print("="*60)
        print("GAN TRAINING COMPLETE")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("="*60)