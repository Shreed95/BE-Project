"""
Training utilities and configurations
"""

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional

@dataclass
class TrainingConfig:
    """
    Unified training configuration
    
    Simple explanation:
    All hyperparameters in one place
    Easy to experiment with different settings
    """
    
    # General
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    seed: int = 42
    num_workers: int = 4
    
    # VAE Training
    vae_lr: float = 1e-4
    vae_epochs: int = 100
    vae_batch_size: int = 4  # Small for 3D medical images
    
    # Diffusion Training
    diffusion_lr: float = 1e-4
    diffusion_epochs: int = 200
    diffusion_batch_size: int = 4
    diffusion_timesteps: int = 1000
    
    # GAN Training
    gan_lr_g: float = 2e-4
    gan_lr_d: float = 2e-4
    gan_epochs: int = 150
    gan_batch_size: int = 4
    lambda_cycle: float = 10.0
    lambda_identity: float = 5.0
    
    # Uncertainty Training
    uncertainty_lr: float = 1e-4
    uncertainty_epochs: int = 50
    uncertainty_batch_size: int = 8
    
    # Joint Fine-tuning
    joint_lr: float = 1e-5  # Smaller for fine-tuning
    joint_epochs: int = 50
    joint_batch_size: int = 2  # Smallest (all models in memory)
    
    # Loss weights for joint training
    lambda_diffusion: float = 1.0
    lambda_gan: float = 1.0
    lambda_fusion_consistency: float = 0.5
    lambda_uncertainty_calibration: float = 0.3
    
    # Optimization
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    
    # Learning rate scheduling
    lr_warmup_epochs: int = 5
    lr_scheduler: str = 'cosine'  # 'cosine', 'step', 'onecycle'
    
    # Early stopping
    patience: int = 20
    min_delta: float = 1e-4
    
    # Checkpointing
    save_every_n_epochs: int = 10
    keep_n_checkpoints: int = 5
    
    # Paths
    checkpoint_dir: str = 'checkpoints'
    log_dir: str = 'logs'
    
    # Data augmentation
    use_augmentation: bool = True
    augmentation_prob: float = 0.5


class LearningRateScheduler:
    """
    Learning rate scheduler with warmup
    
    Simple explanation:
    - Warmup: Gradually increase LR (prevents early instability)
    - Main: Decrease LR over time (fine-tune at end)
    """
    
    def __init__(
        self,
        optimizer,
        scheduler_type='cosine',
        warmup_epochs=5,
        total_epochs=100,
        min_lr=1e-6
    ):
        self.optimizer = optimizer
        self.scheduler_type = scheduler_type
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lr = optimizer.param_groups[0]['lr']
        
        # Create main scheduler
        if scheduler_type == 'cosine':
            self.main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=total_epochs - warmup_epochs,
                eta_min=min_lr
            )
        elif scheduler_type == 'step':
            self.main_scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=30,
                gamma=0.1
            )
        
        self.current_epoch = 0
    
    def step(self):
        """Step the scheduler"""
        if self.current_epoch < self.warmup_epochs:
            # Warmup phase: linearly increase LR
            lr = self.base_lr * (self.current_epoch + 1) / self.warmup_epochs
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
        else:
            # Main phase: use main scheduler
            self.main_scheduler.step()
        
        self.current_epoch += 1
    
    def get_lr(self):
        """Get current learning rate"""
        return self.optimizer.param_groups[0]['lr']


class EarlyStopping:
    """
    Early stopping to prevent overfitting
    
    Simple explanation:
    Stop training if validation loss doesn't improve for N epochs
    Saves time and prevents overfitting
    """
    
    def __init__(self, patience=20, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.should_stop = False
    
    def __call__(self, val_loss):
        """
        Check if should stop
        
        Args:
            val_loss: Current validation loss
            
        Returns:
            True if should stop, False otherwise
        """
        if val_loss < self.best_loss - self.min_delta:
            # Improvement
            self.best_loss = val_loss
            self.counter = 0
        else:
            # No improvement
            self.counter += 1
            
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"Early stopping triggered after {self.counter} epochs without improvement")
        
        return self.should_stop


class GradientAccumulator:
    """
    Gradient accumulation for large effective batch sizes
    
    Simple explanation:
    If GPU memory too small for large batches:
    - Process small batches
    - Accumulate gradients
    - Update after N small batches
    
    Example: 
    - Want batch_size=16 but GPU only fits 4
    - Process 4 samples, accumulate gradient (no update)
    - Process 4 more, accumulate (no update)
    - Process 4 more, accumulate (no update)
    - Process 4 more, accumulate then UPDATE
    - Effective batch_size = 16!
    """
    
    def __init__(self, model, optimizer, accumulation_steps=4):
        self.model = model
        self.optimizer = optimizer
        self.accumulation_steps = accumulation_steps
        self.step_counter = 0
    
    def backward(self, loss):
        """Backward pass with accumulation"""
        # Scale loss by accumulation steps
        loss = loss / self.accumulation_steps
        loss.backward()
        
        self.step_counter += 1
        
        # Update if accumulated enough
        if self.step_counter % self.accumulation_steps == 0:
            self.optimizer.step()
            self.optimizer.zero_grad()
            return True  # Did update
        
        return False  # No update yet