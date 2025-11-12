"""
Uncertainty-weighted metric computation

Key innovation: Weight metrics by confidence
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict

class UncertaintyWeightedSSIM:
    """
    SSIM weighted by uncertainty
    
    Simple explanation:
    - High uncertainty regions: Lower weight (model unsure, be lenient)
    - Low uncertainty regions: Higher weight (model confident, be strict)
    
    Formula:
    weighted_SSIM = sum(SSIM * weight) / sum(weight)
    where weight = 1 / (uncertainty + epsilon)
    """
    
    def __init__(self, window_size=11):
        self.window_size = window_size
    
    def compute(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        uncertainty_map: torch.Tensor
    ) -> float:
        """
        Compute uncertainty-weighted SSIM
        
        Args:
            img1, img2: Images to compare [B, C, H, W]
            uncertainty_map: Uncertainty values [B, 1, H, W]
            
        Returns:
            Weighted SSIM score
        """
        # Compute local SSIM
        ssim_map = self._compute_ssim_map(img1, img2)
        
        # Compute weights (inverse uncertainty)
        # High uncertainty → low weight
        # Low uncertainty → high weight
        weights = 1.0 / (uncertainty_map + 1e-8)
        
        # Normalize weights
        weights = weights / weights.sum()
        
        # Weighted average
        weighted_ssim = (ssim_map * weights).sum()
        
        return weighted_ssim.item()
    
    def _compute_ssim_map(self, img1, img2):
        """Compute SSIM map (local SSIM values)"""
        # Simplified SSIM computation
        # In practice, use full SSIM with Gaussian window
        
        # Mean
        mu1 = F.avg_pool2d(img1, self.window_size, stride=1, padding=self.window_size//2)
        mu2 = F.avg_pool2d(img2, self.window_size, stride=1, padding=self.window_size//2)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        # Variance
        sigma1_sq = F.avg_pool2d(img1**2, self.window_size, stride=1, padding=self.window_size//2) - mu1_sq
        sigma2_sq = F.avg_pool2d(img2**2, self.window_size, stride=1, padding=self.window_size//2) - mu2_sq
        sigma12 = F.avg_pool2d(img1*img2, self.window_size, stride=1, padding=self.window_size//2) - mu1_mu2
        
        # SSIM
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim_map = ((2*mu1_mu2 + C1) * (2*sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return ssim_map


class UncertaintyWeightedPSNR:
    """
    PSNR weighted by uncertainty
    
    Simple explanation:
    Compute MSE only on high-confidence regions
    Ignore high-uncertainty regions (where model is unsure)
    """
    
    def compute(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        uncertainty_map: torch.Tensor,
        confidence_threshold: float = 0.5
    ) -> float:
        """
        Compute uncertainty-weighted PSNR
        
        Args:
            img1, img2: Images to compare
            uncertainty_map: Uncertainty values
            confidence_threshold: Only consider regions with uncertainty < threshold
            
        Returns:
            Weighted PSNR score
        """
        # Create confidence mask
        confidence_mask = (uncertainty_map < confidence_threshold).float()
        
        # Compute MSE only on confident regions
        diff = (img1 - img2) ** 2
        masked_diff = diff * confidence_mask
        
        # Weighted MSE
        mse = masked_diff.sum() / (confidence_mask.sum() + 1e-8)
        
        # PSNR
        if mse == 0:
            return float('inf')
        
        psnr = 20 * torch.log10(torch.tensor(1.0)) - 10 * torch.log10(mse)
        
        return psnr.item()


class UncertaintyAwareFID:
    """
    FID that excludes high-uncertainty regions
    
    Simple explanation:
    Extract features only from confident regions
    Compute FID on these filtered features
    """
    
    def compute(
        self,
        real_images: torch.Tensor,
        fake_images: torch.Tensor,
        uncertainty_maps: torch.Tensor,
        feature_extractor: nn.Module,
        confidence_threshold: float = 0.5
    ):
        """
        Compute uncertainty-aware FID
        
        Args:
            real_images: Real images
            fake_images: Generated images
            uncertainty_maps: Uncertainty for fake images
            feature_extractor: Network to extract features
            confidence_threshold: Uncertainty threshold
            
        Returns:
            FID score computed on confident regions
        """
        # Create masks for confident regions
        confidence_masks = (uncertainty_maps < confidence_threshold).float()
        
        # Mask images
        masked_real = real_images * confidence_masks
        masked_fake = fake_images * confidence_masks
        
        # Extract features
        with torch.no_grad():
            real_features = feature_extractor(masked_real)
            fake_features = feature_extractor(masked_fake)
        
        # Compute FID on masked features
        from validation.metrics.baseline_metrics import BaselineMetricsComputer
        computer = BaselineMetricsComputer()
        
        fid = computer.compute_fid(
            real_features.cpu().numpy(),
            fake_features.cpu().numpy()
        )
        
        return fid


class RegionSpecificMetrics:
    """
    Compute metrics separately for each region
    
    Simple explanation:
    Instead of one global metric, compute:
    - Tumor SSIM
    - Edema SSIM
    - Healthy SSIM
    
    Judge each region by appropriate standards
    """
    
    def __init__(self):
        self.ssim_computer = UncertaintyWeightedSSIM()
        self.psnr_computer = UncertaintyWeightedPSNR()
    
    def compute_region_metrics(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        region_masks: Dict[str, torch.Tensor],
        uncertainty_map: torch.Tensor
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute metrics for each region separately
        
        Args:
            img1, img2: Images to compare
            region_masks: Dictionary of region masks
            uncertainty_map: Uncertainty values
            
        Returns:
            Dictionary of metrics per region
        """
        region_metrics = {}
        
        for region_name, mask in region_masks.items():
            if mask.sum() == 0:
                # Empty region
                continue
            
            # Mask images to this region
            img1_region = img1 * mask
            img2_region = img2 * mask
            uncertainty_region = uncertainty_map * mask
            
            # Compute metrics
            ssim = self.ssim_computer.compute(
                img1_region,
                img2_region,
                uncertainty_region
            )
            
            psnr = self.psnr_computer.compute(
                img1_region,
                img2_region,
                uncertainty_region
            )
            
            region_metrics[region_name] = {
                'ssim': ssim,
                'psnr': psnr,
                'area': mask.sum().item()
            }
        
        return region_metrics


# Simplified version for testing
class SimpleUncertaintyWeightedMetrics:
    """Simplified uncertainty-weighted metrics for testing"""
    
    def weighted_ssim(self, img1, img2, uncertainty):
        """Compute weighted SSIM"""
        # Simple MSE-based similarity
        mse = F.mse_loss(img1, img2, reduction='none')
        similarity = torch.exp(-mse)
        
        # Weight by inverse uncertainty
        weights = 1.0 / (uncertainty + 0.1)
        weights = weights / weights.sum()
        
        weighted_sim = (similarity * weights).sum()
        
        return weighted_sim.item()
    
    def weighted_psnr(self, img1, img2, uncertainty, threshold=0.5):
        """Compute weighted PSNR"""
        # Mask by confidence
        mask = (uncertainty < threshold).float()
        
        # MSE on confident regions
        mse = ((img1 - img2) ** 2 * mask).sum() / (mask.sum() + 1e-8)
        
        if mse == 0:
            return 100.0
        
        psnr = -10 * torch.log10(mse)
        return psnr.item()