"""
Aleatoric (data) uncertainty estimation
Predicts both mean and variance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class AleatoricUncertaintyEstimator(nn.Module):
    """
    Network that predicts both mean and uncertainty
    
    Think of it as:
    - One head says "This is what the image looks like"
    - Another head says "This is how confident I am"
    """
    
    def __init__(
        self,
        in_channels: int = 4,  # 4 MRI modalities
        out_channels: int = 1,  # 1 output modality
        base_features: int = 32
    ):
        """
        Args:
            in_channels: Number of input channels (modalities)
            out_channels: Number of output channels
            base_features: Base number of feature channels
        """
        super().__init__()
        
        # Shared encoder (learns features from input)
        self.encoder = nn.Sequential(
            # Layer 1: 4 → 32 channels
            nn.Conv3d(in_channels, base_features, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_features),
            nn.ReLU(inplace=True),
            
            # Layer 2: 32 → 64 channels
            nn.Conv3d(base_features, base_features * 2, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_features * 2),
            nn.ReLU(inplace=True),
            
            # Layer 3: 64 → 128 channels
            nn.Conv3d(base_features * 2, base_features * 4, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_features * 4),
            nn.ReLU(inplace=True),
        )
        
        # Mean head (predicts the image)
        self.mean_head = nn.Sequential(
            nn.Conv3d(base_features * 4, base_features * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_features * 2, out_channels, kernel_size=1)
        )
        
        # Variance head (predicts uncertainty)
        # Note: Predicts log-variance for numerical stability
        self.variance_head = nn.Sequential(
            nn.Conv3d(base_features * 4, base_features * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_features * 2, out_channels, kernel_size=1)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: Input image [B, C, D, H, W]
            
        Returns:
            mean: Predicted image [B, 1, D, H, W]
            log_variance: Log of predicted variance [B, 1, D, H, W]
        """
        # Extract features
        features = self.encoder(x)
        
        # Predict mean and log-variance
        mean = self.mean_head(features)
        log_variance = self.variance_head(features)
        
        return mean, log_variance
    
    def predict_with_uncertainty(
        self, 
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict image and uncertainty
        
        Args:
            x: Input image
            
        Returns:
            mean: Predicted image
            uncertainty: Uncertainty map (standard deviation)
        """
        mean, log_var = self.forward(x)
        
        # Convert log-variance to standard deviation
        # std = sqrt(exp(log_var))
        std = torch.exp(0.5 * log_var)
        
        return mean, std


class AleatoricLoss(nn.Module):
    """
    Loss function for aleatoric uncertainty
    
    Simple explanation:
    - If model is very uncertain (high variance), loss is smaller
    - But we penalize being uncertain everywhere (that's cheating!)
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(
        self,
        predicted_mean: torch.Tensor,
        predicted_log_var: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute heteroscedastic loss
        
        Formula:
        Loss = 0.5 * exp(-log_var) * |mean - target|² + 0.5 * log_var
        
        Intuition:
        - First term: Prediction error weighted by certainty
        - Second term: Penalty for being too uncertain
        
        Args:
            predicted_mean: Model's prediction
            predicted_log_var: Model's log-variance
            target: Ground truth
            
        Returns:
            Loss value
        """
        # Compute squared error
        squared_error = (predicted_mean - target) ** 2
        
        # Weighted by inverse variance (exp(-log_var))
        # If uncertain (high var), error matters less
        weighted_error = torch.exp(-predicted_log_var) * squared_error
        
        # Penalty for uncertainty (prevents trivial solution)
        uncertainty_penalty = predicted_log_var
        
        # Total loss
        loss = 0.5 * (weighted_error + uncertainty_penalty)
        
        return loss.mean()


# Simplified 2D version for testing
class AleatoricUncertaintyEstimator2D(nn.Module):
    """2D version for slice-based processing"""
    
    def __init__(self, in_channels=4, out_channels=1, base_features=32):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, base_features, 3, padding=1),
            nn.BatchNorm2d(base_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_features, base_features * 2, 3, padding=1),
            nn.BatchNorm2d(base_features * 2),
            nn.ReLU(inplace=True),
        )
        
        self.mean_head = nn.Sequential(
            nn.Conv2d(base_features * 2, base_features, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_features, out_channels, 1)
        )
        
        self.variance_head = nn.Sequential(
            nn.Conv2d(base_features * 2, base_features, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_features, out_channels, 1)
        )
    
    def forward(self, x):
        features = self.encoder(x)
        mean = self.mean_head(features)
        log_var = self.variance_head(features)
        return mean, log_var