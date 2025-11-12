"""
Complete Adaptive Validation System

Integrates all components into a single, easy-to-use validator
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
import os
import json

from validation.metrics.baseline_metrics import BaselineMetricsComputer, BaselineStatistics
from validation.segmentation.region_segmenter import BrainRegionSegmenter, RegionAnalyzer
from validation.thresholds.threshold_learner import ThresholdLearningNetwork, AdaptiveThresholdManager
from validation.metrics.uncertainty_weighted import (
    UncertaintyWeightedSSIM,
    RegionSpecificMetrics
)
from validation.filtering.multi_stage_filter import MultiStageFilteringPipeline
from validation.adaptation.self_learning import SelfLearningValidator

class AdaptiveValidationSystem:
    """
    Complete adaptive validation system
    
    Simple explanation:
    One-stop shop for validating generated medical images with:
    - Baseline computation
    - Region segmentation
    - Adaptive thresholds
    - Multi-stage filtering
    - Self-learning adaptation
    
    Usage:
        validator = AdaptiveValidationSystem()
        validator.compute_baselines(training_data)
        
        result = validator.validate(
            generated_image,
            target_image,
            uncertainty_map
        )
        
        if result.accepted:
            print("Image accepted!")
    """
    
    def __init__(
        self,
        device='cuda',
        checkpoint_dir='checkpoints/validator'
    ):
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Initialize components
        print("Initializing Adaptive Validation System...")
        
        # 1. Baseline metrics computer
        self.baseline_computer = BaselineMetricsComputer(device=device)
        self.baseline_stats = None
        
        # 2. Region segmenter
        self.region_segmenter = BrainRegionSegmenter().to(device)
        self.region_analyzer = RegionAnalyzer()
        
        # 3. Threshold learning network
        self.threshold_network = ThresholdLearningNetwork().to(device)
        self.threshold_manager = None  # Will be initialized after baselines
        
        # 4. Uncertainty-weighted metrics
        self.ssim_computer = UncertaintyWeightedSSIM()
        self.region_metrics_computer = RegionSpecificMetrics()
        
        # 5. Filtering pipeline
        self.filtering_pipeline = None  # Will be initialized after threshold manager
        
        # 6. Self-learning validator
        self.self_learning_validator = None
        
        print("✓ Adaptive Validation System initialized")
    
    def compute_baselines(
        self,
        image_pairs,
        save_path: Optional[str] = None
    ) -> BaselineStatistics:
        """
        Compute baseline statistics on training dataset
        
        Args:
            image_pairs: List of (source, target) image pairs
            save_path: Optional path to save statistics
            
        Returns:
            BaselineStatistics object
        """
        print("\n" + "="*70)
        print("STEP 9.1: COMPUTING BASELINE STATISTICS")
        print("="*70)
        
        self.baseline_stats = self.baseline_computer.analyze_dataset_pairs(
            image_pairs=image_pairs,
            feature_extractor=None,  # Optional
            lpips_model=None  # Optional
        )
        
        # Initialize threshold manager now that we have baselines
        self.threshold_manager = AdaptiveThresholdManager(
            threshold_network=self.threshold_network,
            baseline_stats=self.baseline_stats,
            device=self.device
        )
        
        # Initialize filtering pipeline
        self.filtering_pipeline = MultiStageFilteringPipeline(
            threshold_manager=self.threshold_manager,
            region_segmenter=self.region_segmenter,
            ssim_computer=self.ssim_computer
        )
        
        # Initialize self-learning validator
        self.self_learning_validator = SelfLearningValidator(
            filtering_pipeline=self.filtering_pipeline,
            threshold_network=self.threshold_network,
            feedback_buffer_size=1000,
            adaptation_frequency=100
        )
        
        # Save if requested
        if save_path:
            self.save_baselines(save_path)
        
        print("\n✓ Baseline statistics computed and saved")
        return self.baseline_stats
    
    def validate(
        self,
        generated_image: torch.Tensor,
        target_image: torch.Tensor,
        uncertainty_map: torch.Tensor,
        image_id: str = "unknown",
        return_detailed: bool = False
    ):
        """
        Validate a generated image
        
        Args:
            generated_image: Generated MRI image
            target_image: Ground truth image
            uncertainty_map: Uncertainty estimates
            image_id: Unique identifier for tracking
            return_detailed: Return detailed metrics
            
        Returns:
            FilteringResult if return_detailed=False
            (FilteringResult, detailed_metrics) if return_detailed=True
        """
        if self.filtering_pipeline is None:
            raise ValueError("Must compute baselines first!")
        
        # Move to device
        generated_image = generated_image.to(self.device)
        target_image = target_image.to(self.device)
        uncertainty_map = uncertainty_map.to(self.device)
        
        # Validate using self-learning validator
        result = self.filtering_pipeline.validate(
            generated_image,
            target_image,
            uncertainty_map
        )
        
        if not return_detailed:
            return result
        
        # Compute detailed metrics
        detailed_metrics = self._compute_detailed_metrics(
            generated_image,
            target_image,
            uncertainty_map
        )
        
        return result, detailed_metrics
    
    def validate_with_adaptation(
        self,
        image_id: str,
        generated_image: torch.Tensor,
        target_image: torch.Tensor,
        uncertainty_map: torch.Tensor,
        region_type: str = 'unknown'
    ) -> bool:
        """
        Validate with self-learning adaptation
        
        Args:
            image_id: Unique identifier
            generated_image: Generated image
            target_image: Ground truth
            uncertainty_map: Uncertainty map
            region_type: Primary region type
            
        Returns:
            True if accepted, False if rejected
        """
        if self.self_learning_validator is None:
            raise ValueError("Must compute baselines first!")
        
        # Move to device
        generated_image = generated_image.to(self.device)
        target_image = target_image.to(self.device)
        uncertainty_map = uncertainty_map.to(self.device)
        
        # Validate and record
        accepted = self.self_learning_validator.validate_and_record(
            image_id=image_id,
            generated_image=generated_image,
            target_image=target_image,
            uncertainty_map=uncertainty_map,
            region_type=region_type
        )
        
        return accepted
    
    def update_downstream_performance(
        self,
        image_id: str,
        performance: float
    ):
        """
        Update downstream performance for adaptation
        
        Args:
            image_id: Image identifier
            performance: Task performance (0-1)
        """
        if self.self_learning_validator is None:
            raise ValueError("Self-learning validator not initialized!")
        
        self.self_learning_validator.update_downstream_performance(
            image_id,
            performance
        )
    
    def _compute_detailed_metrics(
        self,
        generated_image,
        target_image,
        uncertainty_map
    ) -> Dict:
        """Compute detailed per-region metrics"""
        # Segment regions
        region_masks, _ = self.region_segmenter.segment_regions(generated_image)
        
        # Compute region-specific metrics
        region_metrics = self.region_metrics_computer.compute_region_metrics(
            generated_image,
            target_image,
            region_masks,
            uncertainty_map
        )
        
        # Analyze each region
        region_analysis = {}
        for region_name, mask in region_masks.items():
            if mask.sum() > 0:
                analysis = self.region_analyzer.analyze_region(
                    generated_image,
                    mask
                )
                region_analysis[region_name] = analysis
        
        return {
            'region_metrics': region_metrics,
            'region_analysis': region_analysis,
            'overall_uncertainty': uncertainty_map.mean().item()
        }
    
    def get_statistics(self) -> Dict:
        """Get validation statistics"""
        if self.filtering_pipeline is None:
            return {}
        
        return self.filtering_pipeline.get_statistics()
    
    def save_baselines(self, path: str):
        """Save baseline statistics"""
        if self.baseline_stats is None:
            raise ValueError("No baseline statistics to save!")
        
        # Convert to dictionary
        stats_dict = {
            'ssim_mean': self.baseline_stats.ssim_mean,
            'ssim_std': self.baseline_stats.ssim_std,
            'ssim_min': self.baseline_stats.ssim_min,
            'ssim_max': self.baseline_stats.ssim_max,
            'ssim_percentiles': self.baseline_stats.ssim_percentiles,
            'psnr_mean': self.baseline_stats.psnr_mean,
            'psnr_std': self.baseline_stats.psnr_std,
            'psnr_min': self.baseline_stats.psnr_min,
            'psnr_max': self.baseline_stats.psnr_max,
            'psnr_percentiles': self.baseline_stats.psnr_percentiles,
            'fid_mean': self.baseline_stats.fid_mean,
            'fid_std': self.baseline_stats.fid_std,
            'lpips_mean': self.baseline_stats.lpips_mean,
            'lpips_std': self.baseline_stats.lpips_std
        }
        
        with open(path, 'w') as f:
            json.dump(stats_dict, f, indent=2)
        
        print(f"✓ Baseline statistics saved to: {path}")
    
    def load_baselines(self, path: str):
        """Load baseline statistics"""
        with open(path, 'r') as f:
            stats_dict = json.load(f)
        
        self.baseline_stats = BaselineStatistics(**stats_dict)
        
        # Re-initialize dependent components
        self.threshold_manager = AdaptiveThresholdManager(
            threshold_network=self.threshold_network,
            baseline_stats=self.baseline_stats,
            device=self.device
        )
        
        self.filtering_pipeline = MultiStageFilteringPipeline(
            threshold_manager=self.threshold_manager,
            region_segmenter=self.region_segmenter,
            ssim_computer=self.ssim_computer
        )
        
        print(f"✓ Baseline statistics loaded from: {path}")
    
    def save_checkpoint(self, path: str):
        """Save complete validator state"""
        checkpoint = {
            'threshold_network': self.threshold_network.state_dict(),
            'region_segmenter': self.region_segmenter.state_dict(),
            'baseline_stats': self.baseline_stats,
            'filtering_stats': self.get_statistics()
        }
        
        torch.save(checkpoint, path)
        print(f"✓ Validator checkpoint saved to: {path}")
    
    def load_checkpoint(self, path: str):
        """Load complete validator state"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.threshold_network.load_state_dict(checkpoint['threshold_network'])
        self.region_segmenter.load_state_dict(checkpoint['region_segmenter'])
        self.baseline_stats = checkpoint['baseline_stats']
        
        # Re-initialize components
        self.threshold_manager = AdaptiveThresholdManager(
            threshold_network=self.threshold_network,
            baseline_stats=self.baseline_stats,
            device=self.device
        )
        
        self.filtering_pipeline = MultiStageFilteringPipeline(
            threshold_manager=self.threshold_manager,
            region_segmenter=self.region_segmenter,
            ssim_computer=self.ssim_computer
        )
        
        print(f"✓ Validator checkpoint loaded from: {path}")