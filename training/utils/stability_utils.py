"""
Utilities for handling training challenges and instability
"""

import torch
import torch.nn as nn
import numpy as np

class GradientClipper:
    """
    Gradient clipping to prevent exploding gradients
    
    Simple explanation:
    If gradients too large → training explodes
    Clip gradients to maximum value → stable training
    """
    
    def __init__(self, max_norm=1.0):
        self.max_norm = max_norm
    
    def clip(self, model):
        """Clip gradients of model"""
        torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_norm)
    
    def clip_value(self, model, clip_value=1.0):
        """Clip gradients by value"""
        torch.nn.utils.clip_grad_value_(model.parameters(), clip_value)


class GANStabilizer:
    """
    Stabilize GAN training
    
    Techniques:
    1. Balance generator/discriminator updates
    2. Monitor discriminator accuracy
    3. Detect mode collapse
    4. Adaptive learning rates
    """
    
    def __init__(self, target_d_accuracy=0.65):
        self.target_d_accuracy = target_d_accuracy
        self.d_accuracies = []
        self.g_update_ratio = 1  # How many G updates per D update
    
    def should_update_discriminator(self, d_loss, g_loss):
        """
        Decide if discriminator should be updated
        
        Strategy:
        - If D too good (accuracy > 80%): Skip D update, let G catch up
        - If D too bad (accuracy < 50%): Update D more
        """
        # Compute discriminator accuracy from losses
        d_accuracy = self.estimate_accuracy(d_loss, g_loss)
        self.d_accuracies.append(d_accuracy)
        
        if d_accuracy > 0.8:
            # D too strong, skip update
            return False
        elif d_accuracy < 0.5:
            # D too weak, definitely update
            return True
        else:
            # Normal range
            return True
    
    def estimate_accuracy(self, d_loss, g_loss):
        """
        Estimate discriminator accuracy from losses
        
        Simple heuristic:
        - Low D loss, high G loss → D is winning (high accuracy)
        - High D loss, low G loss → G is winning (low accuracy)
        """
        # Normalize losses
        total = d_loss + g_loss + 1e-8
        d_ratio = d_loss / total
        
        # Convert to accuracy (inverse relationship)
        accuracy = 1.0 - d_ratio
        
        return accuracy
    
    def check_mode_collapse(self, generated_samples, threshold=0.01):
        """
        Check for mode collapse
        
        Mode collapse: All generated images look the same
        Detection: Low variance in generated samples
        """
        variance = generated_samples.var()
        
        if variance < threshold:
            print("⚠️ WARNING: Possible mode collapse detected!")
            print(f"   Sample variance: {variance:.6f} (threshold: {threshold})")
            return True
        
        return False
    
    def get_adaptive_lr_factor(self):
        """
        Get learning rate adjustment factor
        
        Returns:
            Factor to multiply LR by (0.5 to 2.0)
        """
        if len(self.d_accuracies) < 10:
            return 1.0
        
        recent_acc = np.mean(self.d_accuracies[-10:])
        
        if recent_acc > 0.75:
            # D too strong, increase G learning rate
            return 1.5
        elif recent_acc < 0.55:
            # D too weak, increase D learning rate
            return 1.5
        else:
            return 1.0


class DiffusionMonitor:
    """
    Monitor diffusion training convergence
    """
    
    def __init__(self, num_timesteps=1000):
        self.num_timesteps = num_timesteps
        self.losses_per_timestep = {t: [] for t in range(0, num_timesteps, 100)}
    
    def record_loss(self, timestep, loss):
        """Record loss for specific timestep"""
        # Round to nearest 100
        t_bucket = (timestep // 100) * 100
        
        if t_bucket in self.losses_per_timestep:
            self.losses_per_timestep[t_bucket].append(loss)
    
    def get_timestep_summary(self):
        """Get summary of losses per timestep range"""
        summary = {}
        
        for t, losses in self.losses_per_timestep.items():
            if len(losses) > 0:
                summary[t] = {
                    'mean': np.mean(losses),
                    'std': np.std(losses)
                }
        
        return summary
    
    def should_adjust_schedule(self):
        """
        Check if noise schedule should be adjusted
        
        Heuristic: If early timesteps much harder than late, adjust schedule
        """
        summary = self.get_timestep_summary()
        
        if len(summary) < 2:
            return False
        
        early_loss = summary.get(0, {}).get('mean', 0)
        late_loss = summary.get(900, {}).get('mean', 0)
        
        if early_loss > late_loss * 2:
            print("⚠️ Early timesteps significantly harder than late timesteps")
            print("   Consider adjusting noise schedule")
            return True
        
        return False


class MemoryManager:
    """
    Manage GPU memory efficiently
    """
    
    @staticmethod
    def get_memory_usage():
        """Get current GPU memory usage"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3  # GB
            reserved = torch.cuda.memory_reserved() / 1024**3
            
            return {
                'allocated': allocated,
                'reserved': reserved
            }
        return None
    
    @staticmethod
    def clear_cache():
        """Clear GPU cache"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    @staticmethod
    def optimize_memory():
        """
        Optimize memory usage
        
        Techniques:
        - Clear cache
        - Set deterministic algorithms (slower but less memory)
        """
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    
    @staticmethod
    def suggest_batch_size(model, input_shape, device='cuda'):
        """
        Suggest optimal batch size for given model
        
        Strategy:
        - Start with batch_size=1
        - Double until OOM
        - Use 80% of max
        """
        if not torch.cuda.is_available():
            return 1
        
        batch_size = 1
        max_batch_size = 1
        
        model = model.to(device)
        
        while True:
            try:
                # Test forward pass
                dummy_input = torch.randn(batch_size, *input_shape, device=device)
                
                with torch.no_grad():
                    _ = model(dummy_input)
                
                max_batch_size = batch_size
                batch_size *= 2
                
                # Clear memory
                del dummy_input
                torch.cuda.empty_cache()
                
            except RuntimeError as e:
                if 'out of memory' in str(e):
                    print(f"Max batch size: {max_batch_size}")
                    break
                else:
                    raise e
        
        # Return 80% of max (safety margin)
        suggested = int(max_batch_size * 0.8)
        print(f"Suggested batch size: {suggested}")
        
        return suggested