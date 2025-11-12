"""
Adaptive threshold learning network

Goal: Learn appropriate quality thresholds for different regions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

class ThresholdLearningNetwork(nn.Module):
    """
    Neural network that learns adaptive thresholds
    
    Simple explanation:
    Input: region_type, baseline_stats, uncertainty
    Output: appropriate thresholds for each metric
    
    Example:
    Input: [tumor_core, high_uncertainty]
    Output: [SSIM_threshold=0.70, PSNR_threshold=24]
    
    Input: [healthy_tissue, low_uncertainty]
    Output: [SSIM_threshold=0.90, PSNR_threshold=28]
    """
    
    def __init__(
        self,
        num_region_types: int = 4,
        num_metrics: int = 4,  # SSIM, PSNR, FID, LPIPS
        hidden_dim: int = 128
    ):
        super().__init__()
        
        self.num_region_types = num_region_types
        self.num_metrics = num_metrics
        
        # Region type embedding
        self.region_embedding = nn.Embedding(num_region_types, 32)
        
        # Input features:
        # - region embedding: 32
        # - uncertainty: 1
        # - region complexity: 1
        # - baseline stats: 4 (mean, std for 2 metrics)
        input_dim = 32 + 1 + 1 + 4
        
        # MLP to predict thresholds
        self.threshold_predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_metrics),
            nn.Sigmoid()  # Output in [0, 1]
        )
        
        # Learnable base thresholds (will be adjusted)
        self.register_buffer('base_ssim_threshold', torch.tensor(0.80))
        self.register_buffer('base_psnr_threshold', torch.tensor(25.0))
        self.register_buffer('base_fid_threshold', torch.tensor(30.0))
        self.register_buffer('base_lpips_threshold', torch.tensor(0.3))
    
    def forward(
        self,
        region_type: torch.Tensor,
        uncertainty: torch.Tensor,
        complexity: torch.Tensor,
        baseline_stats: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Predict adaptive thresholds
        
        Args:
            region_type: Region type indices [B]
            uncertainty: Uncertainty values [B]
            complexity: Region complexity [B]
            baseline_stats: Baseline statistics [B, 4]
            
        Returns:
            Dictionary of thresholds for each metric
        """
        batch_size = region_type.shape[0]
        
        # Embed region type
        region_emb = self.region_embedding(region_type)  # [B, 32]
        
        # Concatenate all features
        features = torch.cat([
            region_emb,
            uncertainty.view(batch_size, 1),
            complexity.view(batch_size, 1),
            baseline_stats
        ], dim=1)  # [B, input_dim]
        
        # Predict adjustment factors [0, 1]
        adjustment_factors = self.threshold_predictor(features)  # [B, num_metrics]
        
        # Apply adjustments to base thresholds
        # Factor of 0.5 means: use 0.5 * base_threshold
        # Factor of 1.0 means: use 1.5 * base_threshold
        # This allows both lowering and raising thresholds
        
        ssim_threshold = self.base_ssim_threshold * (0.5 + adjustment_factors[:, 0])
        psnr_threshold = self.base_psnr_threshold * (0.5 + adjustment_factors[:, 1])
        fid_threshold = self.base_fid_threshold * (0.5 + adjustment_factors[:, 2])
        lpips_threshold = self.base_lpips_threshold * (0.5 + adjustment_factors[:, 3])
        
        thresholds = {
            'ssim': ssim_threshold,
            'psnr': psnr_threshold,
            'fid': fid_threshold,
            'lpips': lpips_threshold,
            'adjustment_factors': adjustment_factors
        }
        
        return thresholds


class AdaptiveThresholdManager:
    """
    Manage adaptive thresholds for different regions
    
    Simple explanation:
    Maintains and applies region-specific thresholds
    """
    
    def __init__(
        self,
        threshold_network: ThresholdLearningNetwork,
        baseline_stats,
        device='cuda'
    ):
        self.threshold_network = threshold_network.to(device)
        self.baseline_stats = baseline_stats
        self.device = device
        
        # Region type mapping
        self.region_type_map = {
            'tumor_core': 0,
            'edema': 1,
            'healthy': 2,
            'background': 3
        }
    
    def get_thresholds_for_region(
        self,
        region_name: str,
        uncertainty: float,
        complexity: float
    ) -> Dict[str, float]:
        """
        Get adaptive thresholds for a specific region
        
        Args:
            region_name: Name of the region
            uncertainty: Uncertainty value for this region
            complexity: Complexity measure
            
        Returns:
            Dictionary of thresholds
        """
        # Convert to tensors
        region_type = torch.tensor(
            [self.region_type_map[region_name]], 
            device=self.device
        )
        uncertainty_tensor = torch.tensor([uncertainty], device=self.device)
        complexity_tensor = torch.tensor([complexity], device=self.device)
        
        # Baseline stats (mean and std for SSIM and PSNR)
        baseline_tensor = torch.tensor([
            self.baseline_stats.ssim_mean,
            self.baseline_stats.ssim_std,
            self.baseline_stats.psnr_mean,
            self.baseline_stats.psnr_std
        ], device=self.device).unsqueeze(0)
        
        # Get thresholds
        with torch.no_grad():
            thresholds = self.threshold_network(
                region_type,
                uncertainty_tensor,
                complexity_tensor,
                baseline_tensor
            )
        
        # Convert to dictionary of floats
        return {
            'ssim': thresholds['ssim'].item(),
            'psnr': thresholds['psnr'].item(),
            'fid': thresholds['fid'].item(),
            'lpips': thresholds['lpips'].item()
        }
    
    def update_base_thresholds(self, new_thresholds: Dict[str, float]):
        """Update base thresholds based on validation performance"""
        if 'ssim' in new_thresholds:
            self.threshold_network.base_ssim_threshold.data = torch.tensor(
                new_thresholds['ssim']
            )
        if 'psnr' in new_thresholds:
            self.threshold_network.base_psnr_threshold.data = torch.tensor(
                new_thresholds['psnr']
            )
        if 'fid' in new_thresholds:
            self.threshold_network.base_fid_threshold.data = torch.tensor(
                new_thresholds['fid']
            )
        if 'lpips' in new_thresholds:
            self.threshold_network.base_lpips_threshold.data = torch.tensor(
                new_thresholds['lpips']
            )


# Simplified version for testing
class SimpleThresholdPredictor(nn.Module):
    """Simplified threshold predictor for testing"""
    
    def __init__(self):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(3, 32),  # region_type, uncertainty, complexity
            nn.ReLU(),
            nn.Linear(32, 2),  # SSIM, PSNR thresholds
            nn.Sigmoid()
        )
        
        # Base thresholds
        self.register_buffer('base_ssim', torch.tensor(0.80))
        self.register_buffer('base_psnr', torch.tensor(25.0))
    
    def forward(self, region_type, uncertainty, complexity):
        """Predict thresholds"""
        x = torch.cat([
            region_type.float().unsqueeze(1),
            uncertainty.unsqueeze(1),
            complexity.unsqueeze(1)
        ], dim=1)
        
        factors = self.net(x)
        
        ssim_threshold = self.base_ssim * (0.7 + 0.6 * factors[:, 0])
        psnr_threshold = self.base_psnr * (0.7 + 0.6 * factors[:, 1])
        
        return {
            'ssim': ssim_threshold,
            'psnr': psnr_threshold
        }