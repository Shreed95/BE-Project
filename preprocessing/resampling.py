"""
Resampling and resizing utilities for 3D medical images
"""

import numpy as np
from scipy import ndimage
from typing import Tuple, Optional
import nibabel as nib

class VolumeResampler:
    """
    Resample and resize 3D medical imaging volumes
    """
    
    def __init__(self, target_shape: Optional[Tuple[int, int, int]] = None):
        """
        Args:
            target_shape: Target shape (e.g., (128, 128, 128))
                         If None, keeps original (240, 240, 155)
        """
        self.target_shape = target_shape
        self.original_shape = (240, 240, 155)
    
    def resize_volume(
        self,
        data: np.ndarray,
        target_shape: Optional[Tuple[int, int, int]] = None,
        order: int = 1
    ) -> np.ndarray:
        """
        Resize volume to target shape
        
        Args:
            data: 3D volume
            target_shape: Target dimensions
            order: Interpolation order
                   0 = nearest neighbor (for masks)
                   1 = linear (for images)
                   3 = cubic (higher quality)
                   
        Returns:
            Resized volume
        """
        if target_shape is None:
            target_shape = self.target_shape
        
        if target_shape is None:
            return data
        
        # Calculate zoom factors
        zoom_factors = np.array(target_shape) / np.array(data.shape)
        
        # Resample
        resampled = ndimage.zoom(data, zoom_factors, order=order)
        
        return resampled
    
    def resize_patient_data(
        self,
        modality_data: dict,
        label: Optional[np.ndarray] = None,
        target_shape: Optional[Tuple[int, int, int]] = None
    ) -> Tuple[dict, Optional[np.ndarray]]:
        """
        Resize all modalities and label for a patient
        
        Args:
            modality_data: Dict of modality arrays
            label: Optional segmentation mask
            target_shape: Target dimensions
            
        Returns:
            Resized modalities and label
        """
        if target_shape is None:
            target_shape = self.target_shape
        
        resized_modalities = {}
        
        # Resize each modality (linear interpolation)
        for modality, data in modality_data.items():
            resized_modalities[modality] = self.resize_volume(
                data, target_shape, order=1
            )
        
        # Resize label (nearest neighbor to preserve integer labels)
        resized_label = None
        if label is not None:
            resized_label = self.resize_volume(
                label, target_shape, order=0
            )
        
        return resized_modalities, resized_label
    
    def resample_to_spacing(
        self,
        data: np.ndarray,
        original_spacing: Tuple[float, float, float],
        target_spacing: Tuple[float, float, float],
        order: int = 1
    ) -> np.ndarray:
        """
        Resample to specific voxel spacing
        
        Args:
            data: 3D volume
            original_spacing: Original voxel spacing (mm)
            target_spacing: Target voxel spacing (mm)
            order: Interpolation order
            
        Returns:
            Resampled volume
        """
        # Calculate zoom factors based on spacing
        zoom_factors = np.array(original_spacing) / np.array(target_spacing)
        
        # Resample
        resampled = ndimage.zoom(data, zoom_factors, order=order)
        
        return resampled
    
    def pad_or_crop_to_shape(
        self,
        data: np.ndarray,
        target_shape: Tuple[int, int, int],
        mode: str = 'constant'
    ) -> np.ndarray:
        """
        Pad or crop volume to exact target shape
        
        Args:
            data: 3D volume
            target_shape: Target dimensions
            mode: Padding mode ('constant', 'edge', 'reflect')
            
        Returns:
            Padded or cropped volume
        """
        current_shape = np.array(data.shape)
        target_shape = np.array(target_shape)
        
        # Calculate differences
        diff = target_shape - current_shape
        
        # Pad if smaller
        if np.any(diff > 0):
            pad_width = []
            for d in diff:
                if d > 0:
                    pad_before = d // 2
                    pad_after = d - pad_before
                    pad_width.append((pad_before, pad_after))
                else:
                    pad_width.append((0, 0))
            
            data = np.pad(data, pad_width, mode=mode)
        
        # Crop if larger
        if np.any(diff < 0):
            crop_indices = []
            for i, d in enumerate(diff):
                if d < 0:
                    crop_start = abs(d) // 2
                    crop_end = data.shape[i] - (abs(d) - crop_start)
                    crop_indices.append(slice(crop_start, crop_end))
                else:
                    crop_indices.append(slice(None))
            
            data = data[tuple(crop_indices)]
        
        return data
    
    def center_crop(
        self,
        data: np.ndarray,
        crop_shape: Tuple[int, int, int]
    ) -> np.ndarray:
        """
        Crop volume from center
        
        Args:
            data: 3D volume
            crop_shape: Desired crop dimensions
            
        Returns:
            Cropped volume
        """
        start_indices = []
        for i in range(3):
            start = (data.shape[i] - crop_shape[i]) // 2
            start_indices.append(start)
        
        cropped = data[
            start_indices[0]:start_indices[0] + crop_shape[0],
            start_indices[1]:start_indices[1] + crop_shape[1],
            start_indices[2]:start_indices[2] + crop_shape[2]
        ]
        
        return cropped