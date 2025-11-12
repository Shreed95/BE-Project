"""
Training monitoring and logging utilities
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import os

class TrainingMonitor:
    """
    Monitor training progress
    
    Features:
    - Loss tracking
    - Visual sample generation
    - TensorBoard logging
    - Metric computation
    """
    
    def __init__(self, log_dir='logs', experiment_name='training'):
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        
        # Create TensorBoard writer
        self.writer = SummaryWriter(os.path.join(log_dir, experiment_name))
        
        # Loss history
        self.train_losses = []
        self.val_losses = []
        
        print(f"Logging to: {os.path.join(log_dir, experiment_name)}")
    
    def log_scalar(self, tag, value, step):
        """Log scalar value"""
        self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag, tag_scalar_dict, step):
        """Log multiple scalars"""
        self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def log_image(self, tag, image, step):
        """
        Log image to TensorBoard
        
        Args:
            tag: Image name
            image: Tensor [C, H, W] or numpy array
            step: Training step
        """
        if isinstance(image, torch.Tensor):
            image = image.cpu().numpy()
        
        # Normalize to [0, 1]
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        
        self.writer.add_image(tag, image, step)
    
    def log_images_comparison(self, source, target, generated, step, tag='comparison'):
        """
        Log side-by-side comparison
        
        Args:
            source: Source image
            target: Ground truth
            generated: Generated image
            step: Training step
        """
        # Create comparison grid
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(source[0].cpu().numpy(), cmap='gray')
        axes[0].set_title('Source')
        axes[0].axis('off')
        
        axes[1].imshow(target[0].cpu().numpy(), cmap='gray')
        axes[1].set_title('Target')
        axes[1].axis('off')
        
        axes[2].imshow(generated[0].detach().cpu().numpy(), cmap='gray')
        axes[2].set_title('Generated')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        # Convert to image and log
        self.writer.add_figure(tag, fig, step)
        plt.close(fig)
    
    def log_losses(self, epoch, train_loss, val_loss):
        """Log training and validation losses"""
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        
        self.writer.add_scalars('Loss', {
            'train': train_loss,
            'val': val_loss
        }, epoch)
    
    def plot_training_curves(self, save_path=None):
        """Plot training curves"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs = range(1, len(self.train_losses) + 1)
        ax.plot(epochs, self.train_losses, 'b-', label='Train Loss')
        ax.plot(epochs, self.val_losses, 'r-', label='Val Loss')
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training Progress')
        ax.legend()
        ax.grid(True)
        
        if save_path:
            plt.savefig(save_path)
        
        self.writer.add_figure('training_curves', fig)
        plt.close(fig)
    
    def close(self):
        """Close writer"""
        self.writer.close()


class MetricTracker:
    """
    Track multiple metrics during training
    """
    
    def __init__(self):
        self.metrics = {}
    
    def update(self, metric_name, value):
        """Update metric"""
        if metric_name not in self.metrics:
            self.metrics[metric_name] = []
        
        self.metrics[metric_name].append(value)
    
    def get_average(self, metric_name):
        """Get average of metric"""
        if metric_name not in self.metrics or len(self.metrics[metric_name]) == 0:
            return 0.0
        
        return np.mean(self.metrics[metric_name])
    
    def reset(self):
        """Reset all metrics"""
        self.metrics = {}
    
    def get_summary(self):
        """Get summary of all metrics"""
        summary = {}
        for name, values in self.metrics.items():
            summary[name] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }
        return summary