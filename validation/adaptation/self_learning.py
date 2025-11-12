"""
Self-learning threshold adaptation

Goal: Update thresholds based on downstream performance
"""

import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from typing import List, Dict

class FeedbackBuffer:
    """
    Buffer to store validation decisions and outcomes
    
    Simple explanation:
    Remember:
    - Which images were accepted/rejected
    - What were their metrics
    - How they performed in downstream tasks
    """
    
    def __init__(self, max_size=1000):
        self.max_size = max_size
        self.buffer = deque(maxlen=max_size)
    
    def add(
        self,
        image_id: str,
        metrics: Dict[str, float],
        decision: bool,  # accepted or rejected
        region_type: str,
        uncertainty: float,
        downstream_performance: float = None
    ):
        """Add validation decision to buffer"""
        self.buffer.append({
            'image_id': image_id,
            'metrics': metrics,
            'decision': decision,
            'region_type': region_type,
            'uncertainty': uncertainty,
            'downstream_performance': downstream_performance
        })
    
    def update_downstream_performance(self, image_id: str, performance: float):
        """Update downstream performance for an image"""
        for entry in self.buffer:
            if entry['image_id'] == image_id:
                entry['downstream_performance'] = performance
                break
    
    def get_samples_for_training(self, min_samples=100):
        """Get samples with downstream performance for training"""
        samples = [
            entry for entry in self.buffer
            if entry['downstream_performance'] is not None
        ]
        
        if len(samples) < min_samples:
            return None
        
        return samples


class ThresholdAdaptationTrainer:
    """
    Train threshold learning network based on feedback
    
    Simple explanation:
    - Collect feedback on validation decisions
    - If accepted image → good model performance → good threshold
    - If accepted image → poor model performance → threshold too lenient
    - Update network to make better decisions
    """
    
    def __init__(
        self,
        threshold_network,
        learning_rate=1e-4,
        device='cuda'
    ):
        self.threshold_network = threshold_network.to(device)
        self.optimizer = optim.Adam(threshold_network.parameters(), lr=learning_rate)
        self.device = device
        
        # Loss function
        self.criterion = nn.MSELoss()
    
    def compute_target_threshold(
        self,
        actual_metric: float,
        downstream_performance: float,
        baseline_metric: float
    ) -> float:
        """
        Compute what the threshold should have been
        
        Logic:
        - If downstream performance good → threshold was appropriate
        - If downstream performance bad → threshold should have been higher
        
        Args:
            actual_metric: The metric value of accepted image
            downstream_performance: How well it performed (0-1)
            baseline_metric: Expected metric value
            
        Returns:
            Target threshold
        """
        if downstream_performance > 0.8:
            # Good performance → threshold was okay or could be lower
            target = actual_metric * 0.95
        elif downstream_performance > 0.6:
            # Okay performance → threshold about right
            target = actual_metric
        else:
            # Poor performance → threshold should have been higher
            target = actual_metric * 1.1
        
        # Clamp to reasonable range
        target = max(min(target, baseline_metric * 1.5), baseline_metric * 0.5)
        
        return target
    
    def train_step(self, feedback_samples: List[Dict]):
        """
        Training step on feedback samples
        
        Args:
            feedback_samples: List of feedback entries
        """
        self.threshold_network.train()
        
        total_loss = 0
        
        for sample in feedback_samples:
            # Skip if no downstream performance
            if sample['downstream_performance'] is None:
                continue
            
            # Get region type
            region_type = torch.tensor(
                [self._region_to_index(sample['region_type'])],
                device=self.device
            )
            
            uncertainty = torch.tensor([sample['uncertainty']], device=self.device)
            complexity = torch.tensor([0.5], device=self.device)  # Placeholder
            
            # Baseline stats
            baseline_stats = torch.tensor([
                sample['metrics'].get('ssim', 0.8),
                0.1,  # std placeholder
                sample['metrics'].get('psnr', 25.0),
                2.0   # std placeholder
            ], device=self.device).unsqueeze(0)
            
            # Forward pass
            predicted_thresholds = self.threshold_network(
                region_type,
                uncertainty,
                complexity,
                baseline_stats
            )
            
            # Compute target thresholds based on downstream performance
            target_ssim = self.compute_target_threshold(
                sample['metrics']['ssim'],
                sample['downstream_performance'],
                0.8  # baseline SSIM
            )
            
            target_psnr = self.compute_target_threshold(
                sample['metrics'].get('psnr', 25.0),
                sample['downstream_performance'],
                25.0  # baseline PSNR
            )
            
            # Loss
            loss = (
                self.criterion(
                    predicted_thresholds['ssim'],
                    torch.tensor([target_ssim], device=self.device)
                ) +
                self.criterion(
                    predicted_thresholds['psnr'],
                    torch.tensor([target_psnr], device=self.device)
                )
            )
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(feedback_samples)
        return avg_loss
    
    def _region_to_index(self, region_name: str) -> int:
        """Convert region name to index"""
        mapping = {
            'tumor_core': 0,
            'edema': 1,
            'healthy': 2,
            'background': 3
        }
        return mapping.get(region_name, 2)


class SelfLearningValidator:
    """
    Complete self-learning validation system
    
    Combines:
    - Multi-stage filtering
    - Feedback collection
    - Threshold adaptation
    """
    
    def __init__(
        self,
        filtering_pipeline,
        threshold_network,
        feedback_buffer_size=1000,
        adaptation_frequency=100  # Update every N samples
    ):
        self.filtering_pipeline = filtering_pipeline
        self.feedback_buffer = FeedbackBuffer(max_size=feedback_buffer_size)
        self.adaptation_trainer = ThresholdAdaptationTrainer(threshold_network)
        self.adaptation_frequency = adaptation_frequency
        
        self.samples_since_adaptation = 0
    
    def validate_and_record(
        self,
        image_id: str,
        generated_image: torch.Tensor,
        target_image: torch.Tensor,
        uncertainty_map: torch.Tensor,
        region_type: str = 'unknown'
    ) -> bool:
        """
        Validate image and record decision
        
        Args:
            image_id: Unique identifier
            generated_image: Generated image
            target_image: Ground truth
            uncertainty_map: Uncertainty estimates
            region_type: Primary region type
            
        Returns:
            True if accepted, False if rejected
        """
        # Run filtering
        result = self.filtering_pipeline.validate(
            generated_image,
            target_image,
            uncertainty_map
        )
        
        # Record decision
        avg_uncertainty = uncertainty_map.mean().item()
        
        self.feedback_buffer.add(
            image_id=image_id,
            metrics=result.metrics,
            decision=result.accepted,
            region_type=region_type,
            uncertainty=avg_uncertainty,
            downstream_performance=None  # Will be updated later
        )
        
        self.samples_since_adaptation += 1
        
        # Check if time to adapt
        if self.samples_since_adaptation >= self.adaptation_frequency:
            self._adapt_thresholds()
            self.samples_since_adaptation = 0
        
        return result.accepted
    
    def update_downstream_performance(
        self,
        image_id: str,
        performance: float
    ):
        """
        Update downstream performance for a validated image
        
        Args:
            image_id: Image identifier
            performance: Downstream task performance (0-1)
        """
        self.feedback_buffer.update_downstream_performance(image_id, performance)
    
    def _adapt_thresholds(self):
        """Adapt thresholds based on feedback"""
        # Get training samples
        samples = self.feedback_buffer.get_samples_for_training(min_samples=50)
        
        if samples is None:
            print("Not enough samples with downstream performance for adaptation")
            return
        
        print(f"\n{'='*60}")
        print(f"ADAPTING THRESHOLDS")
        print(f"Training on {len(samples)} samples with feedback")
        print(f"{'='*60}")
        
        # Train threshold network
        loss = self.adaptation_trainer.train_step(samples)
        
        print(f"Adaptation loss: {loss:.4f}")
        print(f"{'='*60}\n")


# Simplified version for testing
class SimpleSelfLearning:
    """Simplified self-learning for testing"""
    
    def __init__(self):
        self.decisions = []
        self.threshold = 0.8
    
    def validate(self, metric_value, uncertainty):
        """Simple validation"""
        # Adaptive threshold
        adaptive_threshold = self.threshold * (1.0 - 0.3 * uncertainty)
        
        decision = metric_value >= adaptive_threshold
        
        self.decisions.append({
            'metric': metric_value,
            'threshold': adaptive_threshold,
            'decision': decision
        })
        
        return decision
    
    def adapt(self, performances):
        """Adapt threshold based on performance"""
        if len(performances) == 0:
            return
        
        avg_performance = sum(performances) / len(performances)
        
        if avg_performance > 0.8:
            # Good performance → can lower threshold
            self.threshold *= 0.95
        elif avg_performance < 0.6:
            # Poor performance → need higher threshold
            self.threshold *= 1.05
        
        # Clamp
        self.threshold = max(0.5, min(0.95, self.threshold))
        
        print(f"Updated threshold to: {self.threshold:.3f}")