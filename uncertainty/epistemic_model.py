"""
Epistemic (model) uncertainty estimation
Uses Monte Carlo Dropout or Ensembles
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import numpy as np

class MCDropoutModel(nn.Module):
    """
    Monte Carlo Dropout for epistemic uncertainty
    
    Simple explanation:
    - During training: Dropout randomly disables neurons (normal)
    - During testing: We KEEP dropout active (unusual!)
    - Run multiple predictions with different dropouts
    - Variance = model uncertainty
    """
    
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        base_features: int = 32,
        dropout_rate: float = 0.2
    ):
        """
        Args:
            in_channels: Input channels
            out_channels: Output channels
            base_features: Base feature channels
            dropout_rate: Probability of dropping neurons
        """
        super().__init__()
        
        self.dropout_rate = dropout_rate
        
        # Simple U-Net style architecture
        # Encoder
        self.enc1 = self._conv_block(in_channels, base_features)
        self.enc2 = self._conv_block(base_features, base_features * 2)
        self.enc3 = self._conv_block(base_features * 2, base_features * 4)
        
        # Bottleneck with dropout
        self.bottleneck = nn.Sequential(
            nn.Conv3d(base_features * 4, base_features * 8, 3, padding=1),
            nn.BatchNorm3d(base_features * 8),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout_rate),  # Key: Dropout here
        )
        
        # Decoder
        self.dec3 = self._conv_block(base_features * 8, base_features * 4)
        self.dec2 = self._conv_block(base_features * 4, base_features * 2)
        self.dec1 = self._conv_block(base_features * 2, base_features)
        
        # Output
        self.out = nn.Conv3d(base_features, out_channels, 1)
    
    def _conv_block(self, in_ch, out_ch):
        """Convolutional block"""
        return nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass"""
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool3d(e1, 2))
        e3 = self.enc3(F.max_pool3d(e2, 2))
        
        # Bottleneck
        b = self.bottleneck(F.max_pool3d(e3, 2))
        
        # Decoder (simplified - no skip connections for brevity)
        d3 = self.dec3(F.interpolate(b, scale_factor=2))
        d2 = self.dec2(F.interpolate(d3, scale_factor=2))
        d1 = self.dec1(F.interpolate(d2, scale_factor=2))
        
        # Output
        out = self.out(d1)
        
        return out
    
    def enable_dropout(self):
        """
        Enable dropout during inference
        This is the KEY trick for MC Dropout
        """
        for module in self.modules():
            if isinstance(module, nn.Dropout3d) or isinstance(module, nn.Dropout2d):
                module.train()  # Set to training mode (enables dropout)
    
    def mc_predict(
        self,
        x: torch.Tensor,
        n_samples: int = 20
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Monte Carlo prediction with uncertainty
        
        Args:
            x: Input image
            n_samples: Number of MC samples (more = better estimate)
            
        Returns:
            mean: Average prediction
            uncertainty: Standard deviation across samples
        """
        # Enable dropout
        self.enable_dropout()
        
        # Collect predictions
        predictions = []
        
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self.forward(x)
                predictions.append(pred)
        
        # Stack predictions
        predictions = torch.stack(predictions)  # [n_samples, B, C, D, H, W]
        
        # Compute mean and std
        mean = predictions.mean(dim=0)
        std = predictions.std(dim=0)
        
        return mean, std


class EnsembleModel:
    """
    Deep Ensemble for epistemic uncertainty
    
    Simple explanation:
    - Train multiple independent models
    - Each sees the data slightly differently
    - Average their predictions
    - Disagreement = uncertainty
    """
    
    def __init__(
        self,
        model_class,
        model_kwargs: dict,
        n_models: int = 5
    ):
        """
        Args:
            model_class: Model class to use
            model_kwargs: Arguments for model initialization
            n_models: Number of models in ensemble
        """
        self.n_models = n_models
        self.models = []
        
        # Create multiple models with different random initializations
        for i in range(n_models):
            torch.manual_seed(i * 42)  # Different seed for each
            model = model_class(**model_kwargs)
            self.models.append(model)
    
    def to(self, device):
        """Move all models to device"""
        for model in self.models:
            model.to(device)
        return self
    
    def train_mode(self):
        """Set all models to training mode"""
        for model in self.models:
            model.train()
    
    def eval_mode(self):
        """Set all models to evaluation mode"""
        for model in self.models:
            model.eval()
    
    def ensemble_predict(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict using ensemble
        
        Args:
            x: Input image
            
        Returns:
            mean: Average prediction across models
            uncertainty: Standard deviation across models
        """
        predictions = []
        
        with torch.no_grad():
            for model in self.models:
                pred = model(x)
                predictions.append(pred)
        
        # Stack and compute statistics
        predictions = torch.stack(predictions)
        mean = predictions.mean(dim=0)
        std = predictions.std(dim=0)
        
        return mean, std
    
    def get_model(self, idx: int):
        """Get specific model from ensemble"""
        return self.models[idx]