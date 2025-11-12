"""
Brain extraction and skull stripping utilities
BraTS data is pre-skull-stripped, but we verify and create masks
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from scipy import ndimage
from typing import Tuple, Optional

class BrainExtractor:
    """
    Brain extraction and mask creation
    """
    
    def __init__(self):
        self.modalities = ['flair', 't1', 't1ce', 't2']
    
    def create_brain_mask(
        self, 
        data: np.ndarray, 
        threshold: float = 0
    ) -> np.ndarray:
        """
        Create binary brain mask from image data
        
        Args:
            data: 3D volume
            threshold: Intensity threshold (voxels > threshold are brain)
            
        Returns:
            Binary mask (1=brain, 0=background)
        """
        # Simple thresholding
        mask = (data > threshold).astype(np.uint8)
        
        # Remove small isolated regions
        mask = self._remove_small_regions(mask, min_size=1000)
        
        # Fill holes
        mask = ndimage.binary_fill_holes(mask).astype(np.uint8)
        
        return mask
    
    def create_consensus_mask(
        self, 
        modality_data: dict
    ) -> np.ndarray:
        """
        Create brain mask using all modalities (consensus approach)
        
        Args:
            modality_data: Dict of modality arrays
            
        Returns:
            Consensus binary mask
        """
        masks = []
        
        for modality, data in modality_data.items():
            mask = self.create_brain_mask(data)
            masks.append(mask)
        
        # Consensus: brain voxel if ANY modality shows brain tissue
        consensus_mask = np.logical_or.reduce(masks).astype(np.uint8)
        
        return consensus_mask
    
    def verify_skull_stripping(self, data: np.ndarray) -> dict:
        """
        Verify quality of skull stripping
        
        Args:
            data: 3D volume
            
        Returns:
            Quality metrics
        """
        # Create mask
        mask = self.create_brain_mask(data)
        
        total_voxels = data.size
        brain_voxels = np.sum(mask)
        non_zero_voxels = np.sum(data > 0)
        
        # Calculate metrics
        brain_ratio = brain_voxels / total_voxels
        coverage = brain_voxels / non_zero_voxels if non_zero_voxels > 0 else 0
        
        quality = {
            'total_voxels': int(total_voxels),
            'brain_voxels': int(brain_voxels),
            'brain_ratio': float(brain_ratio),
            'coverage': float(coverage),
            'is_skull_stripped': coverage > 0.9,  # If >90% of non-zero voxels are brain
            'quality_score': 'good' if coverage > 0.9 else 'needs_review'
        }
        
        return quality
    
    def apply_mask(
        self, 
        data: np.ndarray, 
        mask: np.ndarray
    ) -> np.ndarray:
        """
        Apply brain mask to data
        
        Args:
            data: 3D volume
            mask: Binary mask
            
        Returns:
            Masked data (background set to 0)
        """
        return data * mask
    
    def get_brain_bounding_box(self, mask: np.ndarray) -> Tuple:
        """
        Get bounding box coordinates of brain region
        
        Args:
            mask: Binary brain mask
            
        Returns:
            Tuple of (min_x, max_x, min_y, max_y, min_z, max_z)
        """
        # Find non-zero coordinates
        coords = np.where(mask > 0)
        
        if len(coords[0]) == 0:
            # Empty mask
            return None
        
        bbox = (
            coords[0].min(), coords[0].max(),
            coords[1].min(), coords[1].max(),
            coords[2].min(), coords[2].max()
        )
        
        return bbox
    
    def crop_to_brain(
        self, 
        data: np.ndarray, 
        mask: np.ndarray,
        margin: int = 5
    ) -> Tuple[np.ndarray, Tuple]:
        """
        Crop volume to brain region with margin
        
        Args:
            data: 3D volume
            mask: Binary mask
            margin: Voxels to add around brain
            
        Returns:
            Cropped data and bounding box
        """
        bbox = self.get_brain_bounding_box(mask)
        
        if bbox is None:
            return data, None
        
        # Add margin
        min_x = max(0, bbox[0] - margin)
        max_x = min(data.shape[0], bbox[1] + margin)
        min_y = max(0, bbox[2] - margin)
        max_y = min(data.shape[1], bbox[3] + margin)
        min_z = max(0, bbox[4] - margin)
        max_z = min(data.shape[2], bbox[5] + margin)
        
        # Crop
        cropped = data[min_x:max_x, min_y:max_y, min_z:max_z]
        
        return cropped, (min_x, max_x, min_y, max_y, min_z, max_z)
    
    def _remove_small_regions(
        self, 
        mask: np.ndarray, 
        min_size: int = 1000
    ) -> np.ndarray:
        """Remove small disconnected regions"""
        labeled, num_features = ndimage.label(mask)
        
        # Count sizes
        sizes = ndimage.sum(mask, labeled, range(num_features + 1))
        
        # Remove small regions
        mask_cleaned = np.zeros_like(mask)
        for i in range(1, num_features + 1):
            if sizes[i] >= min_size:
                mask_cleaned[labeled == i] = 1
        
        return mask_cleaned