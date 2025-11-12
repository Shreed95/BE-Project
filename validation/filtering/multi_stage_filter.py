"""
Multi-stage filtering pipeline

Stage 1: Fast coarse filtering (reject obvious failures)
Stage 2: Detailed fine filtering (thorough analysis)
Stage 3: Uncertainty validation (check calibration)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple
from dataclasses import dataclass

@dataclass
class FilteringResult:
    """Result of filtering pipeline"""
    accepted: bool
    stage_stopped: int  # Which stage rejected (0=passed all)
    metrics: Dict[str, float]
    reason: str


class Stage1CoarseFilter:
    """
    Stage 1: Fast coarse filtering
    
    Goal: Quickly eliminate obviously poor samples
    Methods: Fast metrics (PSNR, MSE)
    """
    
    def __init__(
        self,
        min_psnr: float = 20.0,
        max_mse: float = 0.1
    ):
        self.min_psnr = min_psnr
        self.max_mse = max_mse
    
    def filter(
        self,
        generated_image: torch.Tensor,
        target_image: torch.Tensor
    ) -> Tuple[bool, Dict[str, float], str]:
        """
        Fast filtering check
        
        Args:
            generated_image: Generated image
            target_image: Ground truth
            
        Returns:
            (passes, metrics, reason)
        """
        # Compute MSE
        mse = F.mse_loss(generated_image, target_image)
        
        # Compute PSNR
        if mse == 0:
            psnr = float('inf')
        else:
            psnr = -10 * torch.log10(mse)
        
        metrics = {
            'mse': mse.item(),
            'psnr': psnr.item() if psnr != float('inf') else 100.0
        }
        
        # Check thresholds
        if mse > self.max_mse:
            return False, metrics, f"MSE too high: {mse.item():.4f} > {self.max_mse}"
        
        if psnr < self.min_psnr:
            return False, metrics, f"PSNR too low: {psnr.item():.2f} < {self.min_psnr}"
        
        return True, metrics, "Passed coarse filtering"


class Stage2FineFilter:
    """
    Stage 2: Fine-grained filtering
    
    Goal: Detailed quality assessment
    Methods: Expensive metrics (FID, LPIPS, region-specific analysis)
    """
    
    def __init__(
        self,
        threshold_manager,
        region_segmenter,
        ssim_computer,
        min_ssim: float = 0.7
    ):
        self.threshold_manager = threshold_manager
        self.region_segmenter = region_segmenter
        self.ssim_computer = ssim_computer
        self.min_ssim = min_ssim
    
    def filter(
        self,
        generated_image: torch.Tensor,
        target_image: torch.Tensor,
        uncertainty_map: torch.Tensor
    ) -> Tuple[bool, Dict[str, float], str]:
        """
        Fine filtering check
        
        Args:
            generated_image: Generated image
            target_image: Ground truth
            uncertainty_map: Uncertainty values
            
        Returns:
            (passes, metrics, reason)
        """
        # Segment regions
        region_masks, _ = self.region_segmenter.segment_regions(generated_image)
        
        # Compute metrics per region
        region_metrics = {}
        
        for region_name, mask in region_masks.items():
            if mask.sum() == 0:
                continue
            
            # Get adaptive thresholds for this region
            avg_uncertainty = (uncertainty_map * mask).sum() / (mask.sum() + 1e-8)
            
            # Simplified complexity (for testing)
            complexity = 0.5
            
            thresholds = self.threshold_manager.get_thresholds_for_region(
                region_name,
                avg_uncertainty.item(),
                complexity
            )
            
            # Compute region-specific SSIM
            masked_gen = generated_image * mask
            masked_tgt = target_image * mask
            
            ssim = self.ssim_computer.compute(
                masked_gen,
                masked_tgt,
                uncertainty_map * mask
            )
            
            region_metrics[region_name] = {
                'ssim': ssim,
                'threshold': thresholds['ssim'],
                'passes': ssim >= thresholds['ssim']
            }
        
        # Check if all regions pass
        all_pass = all(m['passes'] for m in region_metrics.values())
        
        # Aggregate metrics
        avg_ssim = np.mean([m['ssim'] for m in region_metrics.values()])
        
        metrics = {
            'avg_ssim': avg_ssim,
            'region_metrics': region_metrics
        }
        
        if not all_pass:
            failed_regions = [
                name for name, m in region_metrics.items() if not m['passes']
            ]
            return False, metrics, f"Regions failed: {failed_regions}"
        
        return True, metrics, "Passed fine filtering"


class Stage3UncertaintyValidator:
    """
    Stage 3: Uncertainty validation
    
    Goal: Verify uncertainty estimates are reliable
    Methods: Calibration checks, consistency validation
    """
    
    def __init__(
        self,
        max_uncertainty: float = 0.9,
        min_confidence_coverage: float = 0.7
    ):
        self.max_uncertainty = max_uncertainty
        self.min_confidence_coverage = min_confidence_coverage
    
    def filter(
        self,
        uncertainty_map: torch.Tensor,
        generated_image: torch.Tensor,
        target_image: torch.Tensor
    ) -> Tuple[bool, Dict[str, float], str]:
        """
        Uncertainty validation check
        
        Args:
            uncertainty_map: Uncertainty values
            generated_image: Generated image
            target_image: Ground truth
            
        Returns:
            (passes, metrics, reason)
        """
        # Check 1: Average uncertainty not too high
        avg_uncertainty = uncertainty_map.mean()
        
        if avg_uncertainty > self.max_uncertainty:
            return False, {'avg_uncertainty': avg_uncertainty.item()}, \
                   f"Uncertainty too high: {avg_uncertainty.item():.3f}"
        
        # Check 2: Sufficient confident regions
        confident_pixels = (uncertainty_map < 0.5).float().sum()
        total_pixels = uncertainty_map.numel()
        confidence_coverage = confident_pixels / total_pixels
        
        if confidence_coverage < self.min_confidence_coverage:
            return False, {
                'avg_uncertainty': avg_uncertainty.item(),
                'confidence_coverage': confidence_coverage.item()
            }, f"Insufficient confident regions: {confidence_coverage.item():.2%}"
        
        # Check 3: Uncertainty calibration
        # High uncertainty should correspond to high error
        error_map = torch.abs(generated_image - target_image)
        
        # Correlation between uncertainty and error
        correlation = self._compute_correlation(
            uncertainty_map.flatten(),
            error_map.flatten()
        )
        
        metrics = {
            'avg_uncertainty': avg_uncertainty.item(),
            'confidence_coverage': confidence_coverage.item(),
            'calibration_correlation': correlation
        }
        
        if correlation < 0.3:
            return False, metrics, f"Poor calibration: {correlation:.3f}"
        
        return True, metrics, "Passed uncertainty validation"
    
    def _compute_correlation(self, x, y):
        """Compute Pearson correlation"""
        x = x - x.mean()
        y = y - y.mean()
        
        correlation = (x * y).sum() / (torch.sqrt((x**2).sum() * (y**2).sum()) + 1e-8)
        
        return correlation.item()


class MultiStageFilteringPipeline:
    """
    Complete multi-stage filtering pipeline
    
    Simple explanation:
    Run 3 stages of filtering, from fast to thorough
    Stop as soon as any stage rejects the image
    """
    
    def __init__(
        self,
        threshold_manager,
        region_segmenter,
        ssim_computer
    ):
        # Initialize stages
        self.stage1 = Stage1CoarseFilter()
        self.stage2 = Stage2FineFilter(
            threshold_manager,
            region_segmenter,
            ssim_computer
        )
        self.stage3 = Stage3UncertaintyValidator()
        
        # Statistics
        self.total_processed = 0
        self.rejected_stage1 = 0
        self.rejected_stage2 = 0
        self.rejected_stage3 = 0
        self.accepted = 0
    
    def validate(
        self,
        generated_image: torch.Tensor,
        target_image: torch.Tensor,
        uncertainty_map: torch.Tensor
    ) -> FilteringResult:
        """
        Run complete filtering pipeline
        
        Args:
            generated_image: Generated image
            target_image: Ground truth
            uncertainty_map: Uncertainty estimates
            
        Returns:
            FilteringResult object
        """
        self.total_processed += 1
        
        all_metrics = {}
        
        # Stage 1: Coarse filtering
        pass1, metrics1, reason1 = self.stage1.filter(generated_image, target_image)
        all_metrics.update(metrics1)
        
        if not pass1:
            self.rejected_stage1 += 1
            return FilteringResult(
                accepted=False,
                stage_stopped=1,
                metrics=all_metrics,
                reason=reason1
            )
        
        # Stage 2: Fine filtering
        pass2, metrics2, reason2 = self.stage2.filter(
            generated_image,
            target_image,
            uncertainty_map
        )
        all_metrics.update(metrics2)
        
        if not pass2:
            self.rejected_stage2 += 1
            return FilteringResult(
                accepted=False,
                stage_stopped=2,
                metrics=all_metrics,
                reason=reason2
            )
        
        # Stage 3: Uncertainty validation
        pass3, metrics3, reason3 = self.stage3.filter(
            uncertainty_map,
            generated_image,
            target_image
        )
        all_metrics.update(metrics3)
        
        if not pass3:
            self.rejected_stage3 += 1
            return FilteringResult(
                accepted=False,
                stage_stopped=3,
                metrics=all_metrics,
                reason=reason3
            )
        
        # Passed all stages!
        self.accepted += 1
        return FilteringResult(
            accepted=True,
            stage_stopped=0,
            metrics=all_metrics,
            reason="Passed all stages"
        )
    
    def get_statistics(self) -> Dict[str, float]:
        """Get filtering statistics"""
        return {
            'total_processed': self.total_processed,
            'accepted': self.accepted,
            'acceptance_rate': self.accepted / (self.total_processed + 1e-8),
            'rejected_stage1': self.rejected_stage1,
            'rejected_stage2': self.rejected_stage2,
            'rejected_stage3': self.rejected_stage3,
            'rejection_rate_stage1': self.rejected_stage1 / (self.total_processed + 1e-8),
            'rejection_rate_stage2': self.rejected_stage2 / (self.total_processed + 1e-8),
            'rejection_rate_stage3': self.rejected_stage3 / (self.total_processed + 1e-8)
        }