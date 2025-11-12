"""
Uncertainty Estimation Pre-training

Goal: Learn to predict model confidence
Success metric: High uncertainty in complex regions, low in simple regions
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os

class UncertaintyTrainer:
    """
    Uncertainty estimator trainer
    
    Simple explanation:
    Train model to know when it's uncertain
    Like learning to say "I don't know" when appropriate
    """
    
    def __init__(
        self,
        uncertainty_model,
        generator,  # Pre-trained generator (frozen)
        train_loader,
        val_loader,
        device='cuda',
        lr=1e-4,
        num_epochs=50,
        checkpoint_dir='checkpoints/uncertainty'
    ):
        self.uncertainty_model = uncertainty_model.to(device)
        self.generator = generator.to(device).eval()
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.checkpoint_dir = checkpoint_dir
        
        # Freeze generator
        for param in self.generator.parameters():
            param.requires_grad = False
        
        # Optimizer
        self.optimizer = optim.Adam(uncertainty_model.parameters(), lr=lr)
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs
        )
        
        # Tracking
        self.best_val_loss = float('inf')
        
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def compute_uncertainty_target(self, input_image, target_image):
        """
        Compute ground truth uncertainty
        
        Simple explanation:
        Calculate how difficult this region is
        - High gradient regions = high uncertainty (edges)
        - Low variance regions = low uncertainty (uniform areas)
        """
        # Method 1: Gradient-based uncertainty
        # High gradient = high uncertainty (complex regions)
        grad_x = torch.abs(target_image[:, :, 1:, :] - target_image[:, :, :-1, :])
        grad_y = torch.abs(target_image[:, :, :, 1:] - target_image[:, :, :, :-1])
        
        # Pad to original size
        grad_x = nn.functional.pad(grad_x, (0, 0, 0, 1))
        grad_y = nn.functional.pad(grad_y, (0, 0, 1, 0))
        
        gradient_uncertainty = (grad_x + grad_y) / 2.0
        
        # Method 2: Prediction variance (Monte Carlo Dropout)
        predictions = []
        self.generator.train()  # Enable dropout
        
        with torch.no_grad():
            for _ in range(5):  # 5 MC samples
                pred = self.generator(input_image)
                predictions.append(pred)
        
        predictions = torch.stack(predictions, dim=0)
        prediction_variance = predictions.var(dim=0)
        
        self.generator.eval()  # Back to eval
        
        # Combine both uncertainties
        total_uncertainty = torch.sqrt(
            gradient_uncertainty ** 2 + prediction_variance ** 2
        )
        
        # Normalize to [0, 1]
        total_uncertainty = (total_uncertainty - total_uncertainty.min()) / \
                          (total_uncertainty.max() - total_uncertainty.min() + 1e-8)
        
        return total_uncertainty
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.uncertainty_model.train()
        epoch_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.num_epochs}')
        for batch_idx, (input_images, target_images) in enumerate(pbar):
            input_images = input_images.to(self.device)
            target_images = target_images.to(self.device)
            
            # Compute ground truth uncertainty
            with torch.no_grad():
                uncertainty_target = self.compute_uncertainty_target(
                    input_images, target_images
                )
            
            # Predict uncertainty
            self.optimizer.zero_grad()
            uncertainty_pred = self.uncertainty_model(input_images)
            
            # Loss (MSE between predicted and target uncertainty)
            loss = nn.functional.mse_loss(uncertainty_pred, uncertainty_target)
            
            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.uncertainty_model.parameters(), 1.0)
            self.optimizer.step()
            
            # Track
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        return epoch_loss / len(self.train_loader)
    
    def validate(self):
        """Validate"""
        self.uncertainty_model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for input_images, target_images in self.val_loader:
                input_images = input_images.to(self.device)
                target_images = target_images.to(self.device)
                
                # Ground truth uncertainty
                uncertainty_target = self.compute_uncertainty_target(
                    input_images, target_images
                )
                
                # Predict
                uncertainty_pred = self.uncertainty_model(input_images)
                
                # Loss
                loss = nn.functional.mse_loss(uncertainty_pred, uncertainty_target)
                val_loss += loss.item()
        
        return val_loss / len(self.val_loader)
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.uncertainty_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss
        }
        
        path = os.path.join(self.checkpoint_dir, f'uncertainty_epoch_{epoch}.pt')
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'uncertainty_best.pt')
            torch.save(checkpoint, best_path)
            print(f'✓ Best uncertainty model saved: {val_loss:.4f}')
    
    def train(self):
        """Full training loop"""
        print("="*60)
        print("TRAINING UNCERTAINTY ESTIMATOR")
        print("="*60)
        
        for epoch in range(self.num_epochs):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            
            self.scheduler.step()
            
            print(f'Epoch {epoch+1}/{self.num_epochs}')
            print(f'  Train Loss: {train_loss:.4f}')
            print(f'  Val Loss: {val_loss:.4f}')
            
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            if (epoch + 1) % 5 == 0 or is_best:
                self.save_checkpoint(epoch, val_loss, is_best)
        
        print("="*60)
        print("UNCERTAINTY TRAINING COMPLETE")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("="*60)