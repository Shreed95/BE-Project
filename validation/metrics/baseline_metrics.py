"""
Baseline metric computation on original dataset

Goal: Establish what "good quality" looks like for each metric
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
from skimage.metrics import structural_similarity as ssim
from scipy import linalg

@dataclass
class BaselineStatistics:
    """Store baseline statistics for all metrics"""
    
    # SSIM statistics
    ssim_mean: float
    ssim_std: float
    ssim_min: float
    ssim_max: float
    ssim_percentiles: Dict[int, float]  # {10: 0.75, 25: 0.82, ...}
    
    # PSNR statistics
    psnr_mean: float
    psnr_std: float
    psnr_min: float
    psnr_max: float
    psnr_percentiles: Dict[int, float]
    
    # FID statistics
    fid_mean: float
    fid_std: float
    fid_percentiles: Dict[int, float]
    
    # LPIPS statistics
    lpips_mean: float
    lpips_std: float
    lpips_percentiles: Dict[int, float]


class BaselineMetricsComputer:
    """
    Compute baseline metrics on original dataset
    
    Simple explanation:
    Analyze the original BraTS dataset to understand:
    - What is "normal" quality for each metric?
    - What variation exists naturally?
    - What should we expect from generated images?
    """
    
    def __init__(self, device='cuda'):
        self.device = device
        self.metrics_cache = []
    
    def compute_ssim(self, img1, img2):
        """
        Compute SSIM between two images
        
        Args:
            img1, img2: Images [H, W] or [B, C, H, W]
            
        Returns:
            SSIM value (0-1, higher is better)
        """
        if isinstance(img1, torch.Tensor):
            img1 = img1.cpu().numpy()
        if isinstance(img2, torch.Tensor):
            img2 = img2.cpu().numpy()
        
        # Handle batch dimension
        if img1.ndim == 4:
            img1 = img1[0, 0]  # Take first image, first channel
        if img2.ndim == 4:
            img2 = img2[0, 0]
        
        # Compute SSIM
        ssim_value = ssim(img1, img2, data_range=img1.max() - img1.min())
        
        return ssim_value
    
    def compute_psnr(self, img1, img2):
        """
        Compute PSNR between two images
        
        PSNR = 20 * log10(MAX) - 10 * log10(MSE)
        
        Args:
            img1, img2: Images
            
        Returns:
            PSNR in dB (higher is better)
        """
        if isinstance(img1, torch.Tensor):
            img1 = img1.float()
        else:
            img1 = torch.from_numpy(img1).float()
        
        if isinstance(img2, torch.Tensor):
            img2 = img2.float()
        else:
            img2 = torch.from_numpy(img2).float()
        
        # MSE
        mse = torch.mean((img1 - img2) ** 2)
        
        if mse == 0:
            return float('inf')
        
        # PSNR
        max_pixel = 1.0  # Assuming normalized images
        psnr = 20 * torch.log10(torch.tensor(max_pixel)) - 10 * torch.log10(mse)
        
        return psnr.item()
    
    def compute_fid(self, real_features, fake_features):
        """
        Compute Fréchet Inception Distance
        
        FID = ||mu1 - mu2||^2 + Tr(Sigma1 + Sigma2 - 2*sqrt(Sigma1*Sigma2))
        
        Args:
            real_features: Features from real images [N, feature_dim]
            fake_features: Features from generated images [N, feature_dim]
            
        Returns:
            FID score (lower is better)
        """
        if isinstance(real_features, torch.Tensor):
            real_features = real_features.cpu().numpy()
        if isinstance(fake_features, torch.Tensor):
            fake_features = fake_features.cpu().numpy()
        
        # Calculate mean and covariance
        mu1 = np.mean(real_features, axis=0)
        mu2 = np.mean(fake_features, axis=0)
        
        sigma1 = np.cov(real_features, rowvar=False)
        sigma2 = np.cov(fake_features, rowvar=False)
        
        # Calculate FID
        diff = mu1 - mu2
        
        # Product might be almost singular
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        
        if not np.isfinite(covmean).all():
            offset = np.eye(sigma1.shape[0]) * 1e-6
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
        
        # Numerical error might give complex numbers
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        
        fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
        
        return fid
    
    def compute_lpips(self, img1, img2, lpips_model):
        """
        Compute LPIPS (Learned Perceptual Image Patch Similarity)
        
        Uses pretrained network to compute perceptual distance
        
        Args:
            img1, img2: Images
            lpips_model: Pretrained LPIPS model
            
        Returns:
            LPIPS score (lower is better)
        """
        if not isinstance(img1, torch.Tensor):
            img1 = torch.from_numpy(img1)
        if not isinstance(img2, torch.Tensor):
            img2 = torch.from_numpy(img2)
        
        img1 = img1.to(self.device)
        img2 = img2.to(self.device)
        
        # Ensure 4D tensor [B, C, H, W]
        if img1.ndim == 2:
            img1 = img1.unsqueeze(0).unsqueeze(0)
        elif img1.ndim == 3:
            img1 = img1.unsqueeze(0)
        
        if img2.ndim == 2:
            img2 = img2.unsqueeze(0).unsqueeze(0)
        elif img2.ndim == 3:
            img2 = img2.unsqueeze(0)
        
        # Compute LPIPS
        with torch.no_grad():
            lpips_value = lpips_model(img1, img2)
        
        return lpips_value.item()
    
    def analyze_dataset_pairs(
        self,
        image_pairs: List[Tuple[torch.Tensor, torch.Tensor]],
        feature_extractor=None,
        lpips_model=None
    ) -> BaselineStatistics:
        """
        Analyze dataset to establish baseline statistics
        
        Args:
            image_pairs: List of (source, target) image pairs
            feature_extractor: For FID computation
            lpips_model: For LPIPS computation
            
        Returns:
            BaselineStatistics object with all metrics
        """
        print("="*60)
        print("COMPUTING BASELINE STATISTICS")
        print("="*60)
        
        ssim_values = []
        psnr_values = []
        fid_values = []
        lpips_values = []
        
        # Compute metrics for all pairs
        for idx, (img1, img2) in enumerate(image_pairs):
            if idx % 10 == 0:
                print(f"Processing pair {idx}/{len(image_pairs)}")
            
            # SSIM
            ssim_val = self.compute_ssim(img1, img2)
            ssim_values.append(ssim_val)
            
            # PSNR
            psnr_val = self.compute_psnr(img1, img2)
            psnr_values.append(psnr_val)
            
            # LPIPS (if model provided)
            if lpips_model is not None:
                lpips_val = self.compute_lpips(img1, img2, lpips_model)
                lpips_values.append(lpips_val)
        
        # FID (if feature extractor provided)
        if feature_extractor is not None:
            real_features = []
            fake_features = []
            
            for img1, img2 in image_pairs:
                feat1 = feature_extractor(img1.unsqueeze(0).to(self.device))
                feat2 = feature_extractor(img2.unsqueeze(0).to(self.device))
                
                real_features.append(feat1.cpu())
                fake_features.append(feat2.cpu())
            
            real_features = torch.cat(real_features, dim=0)
            fake_features = torch.cat(fake_features, dim=0)
            
            fid_val = self.compute_fid(real_features, fake_features)
            fid_values.append(fid_val)
        
        # Compute statistics
        ssim_values = np.array(ssim_values)
        psnr_values = np.array(psnr_values)
        
        baseline_stats = BaselineStatistics(
            # SSIM statistics
            ssim_mean=float(np.mean(ssim_values)),
            ssim_std=float(np.std(ssim_values)),
            ssim_min=float(np.min(ssim_values)),
            ssim_max=float(np.max(ssim_values)),
            ssim_percentiles={
                10: float(np.percentile(ssim_values, 10)),
                25: float(np.percentile(ssim_values, 25)),
                50: float(np.percentile(ssim_values, 50)),
                75: float(np.percentile(ssim_values, 75)),
                90: float(np.percentile(ssim_values, 90))
            },
            
            # PSNR statistics
            psnr_mean=float(np.mean(psnr_values)),
            psnr_std=float(np.std(psnr_values)),
            psnr_min=float(np.min(psnr_values)),
            psnr_max=float(np.max(psnr_values)),
            psnr_percentiles={
                10: float(np.percentile(psnr_values, 10)),
                25: float(np.percentile(psnr_values, 25)),
                50: float(np.percentile(psnr_values, 50)),
                75: float(np.percentile(psnr_values, 75)),
                90: float(np.percentile(psnr_values, 90))
            },
            
            # FID statistics
            fid_mean=float(np.mean(fid_values)) if fid_values else 0.0,
            fid_std=float(np.std(fid_values)) if fid_values else 0.0,
            fid_percentiles={
                10: float(np.percentile(fid_values, 10)) if fid_values else 0.0,
                50: float(np.percentile(fid_values, 50)) if fid_values else 0.0,
                90: float(np.percentile(fid_values, 90)) if fid_values else 0.0
            },
            
            # LPIPS statistics
            lpips_mean=float(np.mean(lpips_values)) if lpips_values else 0.0,
            lpips_std=float(np.std(lpips_values)) if lpips_values else 0.0,
            lpips_percentiles={
                10: float(np.percentile(lpips_values, 10)) if lpips_values else 0.0,
                50: float(np.percentile(lpips_values, 50)) if lpips_values else 0.0,
                90: float(np.percentile(lpips_values, 90)) if lpips_values else 0.0
            }
        )
        
        # Print summary
        print("\n" + "="*60)
        print("BASELINE STATISTICS SUMMARY")
        print("="*60)
        print(f"\nSSIM:")
        print(f"  Mean: {baseline_stats.ssim_mean:.4f} ± {baseline_stats.ssim_std:.4f}")
        print(f"  Range: [{baseline_stats.ssim_min:.4f}, {baseline_stats.ssim_max:.4f}]")
        print(f"  Percentiles: {baseline_stats.ssim_percentiles}")
        
        print(f"\nPSNR:")
        print(f"  Mean: {baseline_stats.psnr_mean:.2f} ± {baseline_stats.psnr_std:.2f} dB")
        print(f"  Range: [{baseline_stats.psnr_min:.2f}, {baseline_stats.psnr_max:.2f}] dB")
        print(f"  Percentiles: {baseline_stats.psnr_percentiles}")
        
        if fid_values:
            print(f"\nFID:")
            print(f"  Mean: {baseline_stats.fid_mean:.2f} ± {baseline_stats.fid_std:.2f}")
        
        if lpips_values:
            print(f"\nLPIPS:")
            print(f"  Mean: {baseline_stats.lpips_mean:.4f} ± {baseline_stats.lpips_std:.4f}")
        
        return baseline_stats