"""
Quantitative preservation mechanisms for STABLE

Goal: Preserve intensity distributions and statistics
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class HistogramMatcher(nn.Module):
    """
    Match intensity histograms between images
    
    Simple explanation:
    Ensures generated image has same distribution of
    dark/medium/bright pixels as target
    
    Example:
    Source: 30% dark, 50% medium, 20% bright
    Generated: Should also be 30% dark, 50% medium, 20% bright
    """
    
    def __init__(self, num_bins: int = 256):
        super().__init__()
        self.num_bins = num_bins
    
    def compute_histogram(self, x):
        """
        Compute histogram of image
        
        Args:
            x: Image tensor [B, C, D, H, W] or [B, C, H, W]
            
        Returns:
            Histogram [B, num_bins]
        """
        B = x.shape[0]
        
        # Flatten spatial dimensions
        x_flat = x.view(B, -1)
        
        # Normalize to [0, 1]
        x_min = x_flat.min(dim=1, keepdim=True)[0]
        x_max = x_flat.max(dim=1, keepdim=True)[0]
        x_norm = (x_flat - x_min) / (x_max - x_min + 1e-8)
        
        # Compute histogram
        histograms = []
        for i in range(B):
            hist = torch.histc(x_norm[i], bins=self.num_bins, min=0, max=1)
            hist = hist / hist.sum()  # Normalize
            histograms.append(hist)
        
        return torch.stack(histograms)
    
    def histogram_loss(self, source, generated):
        """
        Loss for histogram matching
        
        Args:
            source: Source image
            generated: Generated image
            
        Returns:
            Histogram matching loss
        """
        hist_source = self.compute_histogram(source)
        hist_generated = self.compute_histogram(generated)
        
        # Earth Mover's Distance (Wasserstein distance)
        # Simpler version: L1 distance between histograms
        loss = F.l1_loss(hist_generated, hist_source)
        
        return loss


class StatisticalMomentPreserver(nn.Module):
    """
    Preserve statistical moments (mean, variance, skewness, kurtosis)
    
    Simple explanation:
    Ensures generated image has similar statistics:
    - Mean: Average brightness
    - Variance: Spread of intensities
    - Skewness: Asymmetry of distribution
    - Kurtosis: Tail heaviness
    """
    
    def __init__(self):
        super().__init__()
    
    def compute_moments(self, x):
        """
        Compute first 4 statistical moments
        
        Args:
            x: Image [B, C, D, H, W]
            
        Returns:
            Dictionary with moments
        """
        # Flatten spatial dimensions
        x_flat = x.view(x.shape[0], -1)
        
        # Mean (1st moment)
        mean = x_flat.mean(dim=1)
        
        # Variance (2nd central moment)
        variance = x_flat.var(dim=1)
        
        # Skewness (3rd standardized moment)
        std = torch.sqrt(variance + 1e-8)
        centered = x_flat - mean.unsqueeze(1)
        skewness = (centered ** 3).mean(dim=1) / (std ** 3 + 1e-8)
        
        # Kurtosis (4th standardized moment)
        kurtosis = (centered ** 4).mean(dim=1) / (std ** 4 + 1e-8)
        
        return {
            'mean': mean,
            'variance': variance,
            'skewness': skewness,
            'kurtosis': kurtosis
        }
    
    def moment_loss(self, source, generated):
        """
        Loss for preserving statistical moments
        
        Args:
            source: Source image
            generated: Generated image
            
        Returns:
            Moment preservation loss
        """
        moments_source = self.compute_moments(source)
        moments_generated = self.compute_moments(generated)
        
        # Compare each moment
        loss = 0
        for key in moments_source.keys():
            loss += F.mse_loss(moments_generated[key], moments_source[key])
        
        return loss / len(moments_source)


class RegionWiseIntensityMatcher(nn.Module):
    """
    Match intensity distributions per region
    
    Simple explanation:
    Different regions should preserve their intensities:
    - Tumor region: Bright
    - Edema: Medium
    - Healthy: Dark
    Each region's intensity should match expected values
    """
    
    def __init__(self, num_regions: int = 3):
        super().__init__()
        self.num_regions = num_regions
    
    def segment_image(self, x):
        """
        Simple segmentation using k-means clustering
        
        Args:
            x: Image [B, C, D, H, W]
            
        Returns:
            Region masks [B, num_regions, D, H, W]
        """
        B, C, D, H, W = x.shape
        
        # Flatten
        x_flat = x.view(B, C, -1).permute(0, 2, 1)  # [B, N, C]
        
        # Simple segmentation: threshold-based (for speed)
        # In practice, use k-means or pretrained segmentation
        regions = []
        
        # Normalize to [0, 1]
        x_min = x_flat.min(dim=1, keepdim=True)[0]
        x_max = x_flat.max(dim=1, keepdim=True)[0]
        x_norm = (x_flat - x_min) / (x_max - x_min + 1e-8)
        
        # Intensity-based regions
        intensity = x_norm.mean(dim=2)  # [B, N]
        
        for i in range(self.num_regions):
            low = i / self.num_regions
            high = (i + 1) / self.num_regions
            
            mask = ((intensity >= low) & (intensity < high)).float()
            mask = mask.view(B, D, H, W).unsqueeze(1)
            regions.append(mask)
        
        return torch.cat(regions, dim=1)
    
    def region_intensity_loss(self, source, generated):
        """
        Ensure each region has matching intensity
        
        Args:
            source: Source image
            generated: Generated image
            
        Returns:
            Region-wise intensity loss
        """
        # Segment both images
        regions_source = self.segment_image(source)
        
        loss = 0
        for i in range(self.num_regions):
            # Get region mask
            mask = regions_source[:, i:i+1, :, :, :]
            
            # Extract region intensities
            source_region = source * mask
            generated_region = generated * mask
            
            # Compare mean intensities
            if mask.sum() > 0:  # Only if region exists
                source_mean = source_region.sum() / (mask.sum() + 1e-8)
                generated_mean = generated_region.sum() / (mask.sum() + 1e-8)
                
                loss += F.mse_loss(generated_mean, source_mean)
        
        return loss / self.num_regions


class QuantitativePreservationLoss(nn.Module):
    """
    Combined quantitative preservation loss
    
    Components:
    1. Histogram matching
    2. Statistical moment preservation
    3. Region-wise intensity matching
    """
    
    def __init__(
        self,
        histogram_weight: float = 1.0,
        moment_weight: float = 1.0,
        region_weight: float = 1.0
    ):
        super().__init__()
        
        self.histogram_weight = histogram_weight
        self.moment_weight = moment_weight
        self.region_weight = region_weight
        
        self.histogram_matcher = HistogramMatcher()
        self.moment_preserver = StatisticalMomentPreserver()
        self.region_matcher = RegionWiseIntensityMatcher()
    
    def forward(self, source, generated, target=None):
        """
        Total quantitative preservation loss
        
        Args:
            source: Source image
            generated: Generated image
            target: Optional target image (for supervised learning)
            
        Returns:
            Total loss
        """
        # Use target if available, otherwise use source
        reference = target if target is not None else source
        
        # Histogram loss
        hist_loss = self.histogram_matcher.histogram_loss(reference, generated)
        
        # Moment loss
        moment_loss = self.moment_preserver.moment_loss(reference, generated)
        
        # Region loss
        region_loss = self.region_matcher.region_intensity_loss(reference, generated)
        
        # Total loss
        total_loss = (
            self.histogram_weight * hist_loss +
            self.moment_weight * moment_loss +
            self.region_weight * region_loss
        )
        
        return total_loss