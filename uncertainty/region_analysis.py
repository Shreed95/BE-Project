"""
Region-based uncertainty analysis
"""

import torch
import numpy as np
from typing import Dict, List
from scipy import ndimage

class RegionBasedUncertaintyAnalyzer:
    """
    Analyze uncertainty per anatomical region
    
    Simple explanation:
    - Divide brain into regions (tumor, edema, healthy)
    - Check if uncertainty is high where expected
    - Generate region-wise statistics
    """
    
    def __init__(self):
        self.region_names = {
            0: 'background',
            1: 'ncr_net',  # Necrotic/Non-enhancing tumor
            2: 'edema',
            4: 'enhancing'  # Enhancing tumor
        }
    
    def create_simple_regions(
        self,
        segmentation: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Create region masks from segmentation
        
        Args:
            segmentation: Segmentation mask [B, D, H, W]
            
        Returns:
            Dictionary of region masks
        """
        regions = {}
        
        # Background
        regions['background'] = (segmentation == 0)
        
        # Tumor core (classes 1 and 4)
        regions['tumor_core'] = (segmentation == 1) | (segmentation == 4)
        
        # Edema
        regions['edema'] = (segmentation == 2)
        
        # Whole tumor (all non-background)
        regions['whole_tumor'] = segmentation > 0
        
        # Healthy brain (background but not air/skull)
        # Simple heuristic: regions with some intensity
        regions['healthy_brain'] = (segmentation == 0)
        
        return regions
    
    def compute_region_uncertainty(
        self,
        uncertainty: torch.Tensor,
        region_mask: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute uncertainty statistics for a region
    
        Args:
            uncertainty: Uncertainty map [B, C, D, H, W] or [B, D, H, W]
            region_mask: Binary mask for region [B, D, H, W]
        
        Returns:
            Dictionary with statistics
        """
        # Ensure uncertainty and mask have compatible shapes
        if uncertainty.dim() == 5:  # [B, C, D, H, W]
            uncertainty = uncertainty[:, 0, :, :, :]  # Remove channel dim -> [B, D, H, W]
    
        # Verify shapes match
        if uncertainty.shape != region_mask.shape:
            # Try to make them compatible
            if uncertainty.shape[0] == region_mask.shape[0]:  # Batch matches
                # Check if only dimension order differs
                if set(uncertainty.shape) == set(region_mask.shape):
                    # Permute uncertainty to match mask
                    print(f"Warning: Reshaping uncertainty from {uncertainty.shape} to match mask {region_mask.shape}")
                    # This is a fallback - shapes should ideally match from the start
                
            raise ValueError(
                f"Shape mismatch: uncertainty {uncertainty.shape} vs mask {region_mask.shape}. "
                f"Expected same shape after removing channel dimension."
            )
    
        # Extract uncertainty values in region
        region_uncertainty = uncertainty[region_mask].detach().cpu().numpy()
    
        if len(region_uncertainty) == 0:
            return {
                'mean': 0.0,
                'std': 0.0,
                'max': 0.0,
                'median': 0.0,
                'voxel_count': 0
            }
    
        stats = {
            'mean': float(region_uncertainty.mean()),
            'std': float(region_uncertainty.std()),
            'max': float(region_uncertainty.max()),
            'median': float(np.median(region_uncertainty)),
            'voxel_count': len(region_uncertainty)
        }
    
        return stats
    
    def analyze_all_regions(
        self,
        uncertainty: torch.Tensor,
        segmentation: torch.Tensor
    ) -> Dict[str, Dict]:
        """
        Analyze uncertainty across all regions
        
        Args:
            uncertainty: Uncertainty map
            segmentation: Segmentation mask
            
        Returns:
            Dictionary mapping region names to statistics
        """
        # Create region masks
        regions = self.create_simple_regions(segmentation)
        
        # Analyze each region
        results = {}
        for region_name, region_mask in regions.items():
            stats = self.compute_region_uncertainty(uncertainty, region_mask)
            results[region_name] = stats
        
        return results
    
    def create_uncertainty_profile(
        self,
        uncertainty: torch.Tensor,
        segmentation: torch.Tensor
    ) -> Dict:
        """
        Create comprehensive uncertainty profile
        
        Args:
            uncertainty: Uncertainty map
            segmentation: Segmentation mask
            
        Returns:
            Complete profile with region analysis
        """
        profile = {
            'global': {
                'mean': float(uncertainty.mean()),
                'std': float(uncertainty.std()),
                'max': float(uncertainty.max())
            },
            'regions': self.analyze_all_regions(uncertainty, segmentation)
        }
        
        return profile
    
    def visualize_region_uncertainty(
        self,
        uncertainty: torch.Tensor,
        segmentation: torch.Tensor,
        slice_idx: int = None
    ):
        """
        Visualize uncertainty overlaid on regions
        
        Args:
            uncertainty: Uncertainty map
            segmentation: Segmentation mask
            slice_idx: Slice to visualize
        """
        import matplotlib.pyplot as plt
        
        if slice_idx is None:
            slice_idx = uncertainty.shape[3] // 2
        
        # Extract slices
        unc_slice = uncertainty[0, 0, :, :, slice_idx].cpu().numpy()
        seg_slice = segmentation[0, :, :, slice_idx].cpu().numpy()
        
        # Create regions
        regions = self.create_simple_regions(segmentation)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Plot uncertainty
        axes[0, 0].imshow(unc_slice, cmap='hot')
        axes[0, 0].set_title('Uncertainty Map')
        axes[0, 0].axis('off')
        
        # Plot segmentation
        axes[0, 1].imshow(seg_slice, cmap='jet')
        axes[0, 1].set_title('Segmentation')
        axes[0, 1].axis('off')
        
        # Plot overlay
        axes[0, 2].imshow(unc_slice, cmap='gray')
        axes[0, 2].contour(seg_slice, colors='red', linewidths=1)
        axes[0, 2].set_title('Overlay')
        axes[0, 2].axis('off')
        
        # Plot region-specific uncertainty
        region_list = ['tumor_core', 'edema', 'background']
        for idx, region_name in enumerate(region_list):
            region_mask = regions[region_name][0, :, :, slice_idx].cpu().numpy()
            region_unc = unc_slice * region_mask
            
            axes[1, idx].imshow(region_unc, cmap='hot')
            axes[1, idx].set_title(f'{region_name.replace("_", " ").title()}')
            axes[1, idx].axis('off')
        
        plt.tight_layout()
        plt.show()