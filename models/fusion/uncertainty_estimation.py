"""
Uncertainty estimation for fusion guidance

Two types of uncertainty:
1. Aleatoric: Data uncertainty (inherent noise)
2. Epistemic: Model uncertainty (lack of knowledge)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class AleatoricUncertainty(nn.Module):
    """
    Aleatoric (data) uncertainty
    
    Simple explanation:
    Measures how noisy/ambiguous the input data is
    
    Method: Model predicts both mean and variance
    High variance = high uncertainty
    """
    
    def __init__(self, in_channels: int = 1):
        super().__init__()
        
        # Network to predict variance from input
        self.variance_predictor = nn.Sequential(
            nn.Conv3d(in_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 1, 1),
            nn.Softplus()  # Ensures positive variance
        )
    
    def forward(self, x):
        """
        Estimate aleatoric uncertainty
        
        Args:
            x: Input image [B, C, D, H, W]
            
        Returns:
            Uncertainty map [B, 1, D, H, W]
        """
        variance = self.variance_predictor(x)
        
        # Uncertainty = standard deviation
        uncertainty = torch.sqrt(variance + 1e-6)
        
        return uncertainty


class EpistemicUncertainty(nn.Module):
    """
    Epistemic (model) uncertainty
    
    Simple explanation:
    Measures how uncertain the model is about its prediction
    
    Method: Monte Carlo Dropout
    - Run model multiple times with dropout
    - High variance in predictions = high uncertainty
    """
    
    def __init__(self, num_samples: int = 10):
        super().__init__()
        self.num_samples = num_samples
    
    def forward(self, model, x):
        """
        Estimate epistemic uncertainty using MC Dropout
        
        Args:
            model: Generator model
            x: Input image [B, C, D, H, W]
            
        Returns:
            mean: Average prediction [B, 1, D, H, W]
            uncertainty: Prediction variance [B, 1, D, H, W]
        """
        # Enable dropout for inference
        model.train()
        
        predictions = []
        
        # Multiple forward passes
        for _ in range(self.num_samples):
            with torch.no_grad():
                pred = model(x)
                predictions.append(pred)
        
        # Stack predictions
        predictions = torch.stack(predictions, dim=0)  # [num_samples, B, C, D, H, W]
        
        # Compute statistics
        mean = predictions.mean(dim=0)
        variance = predictions.var(dim=0)
        uncertainty = torch.sqrt(variance + 1e-6)
        
        # Restore model to eval mode
        model.eval()
        
        return mean, uncertainty


class CombinedUncertainty(nn.Module):
    """
    Combine both types of uncertainty
    
    Total uncertainty = sqrt(aleatoric² + epistemic²)
    """
    
    def __init__(self, num_mc_samples: int = 10):
        super().__init__()
        
        self.aleatoric_estimator = AleatoricUncertainty()
        self.epistemic_estimator = EpistemicUncertainty(num_mc_samples)
    
    def forward(self, model, x):
        """
        Compute total uncertainty
        
        Args:
            model: Generator model
            x: Input image
            
        Returns:
            prediction: Model output
            total_uncertainty: Combined uncertainty map
            aleatoric: Data uncertainty
            epistemic: Model uncertainty
        """
        # Epistemic uncertainty (from model predictions)
        prediction, epistemic = self.epistemic_estimator(model, x)
        
        # Aleatoric uncertainty (from input)
        aleatoric = self.aleatoric_estimator(x)
        
        # Total uncertainty
        total_uncertainty = torch.sqrt(aleatoric ** 2 + epistemic ** 2)
        
        return prediction, total_uncertainty, aleatoric, epistemic


# Simplified 2D version for testing
class UncertaintyEstimator2D(nn.Module):
    """2D uncertainty estimation for testing"""
    
    def __init__(self):
        super().__init__()
        
        self.uncertainty_net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )
    
    def forward(self, x):
        """
        Simple uncertainty estimation
        
        High gradient regions → High uncertainty
        """
        uncertainty = self.uncertainty_net(x)
        return uncertainty