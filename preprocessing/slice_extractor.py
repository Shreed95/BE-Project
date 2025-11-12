"""
Extract 2D slices or 3D patches from volumes
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
import random

class SliceExtractor:
    """
    Extract 2D slices from 3D volumes
    """
    
    def __init__(self, axis: int = 2, min_tumor_ratio: float = 0.001):
        """
        Args:
            axis: Axis to extract slices (0=sagittal, 1=coronal, 2=axial)
            min_tumor_ratio: Minimum ratio of tumor voxels to keep slice
        """
        self.axis = axis
        self.min_tumor_ratio = min_tumor_ratio
    
    def extract_slice(
        self,
        volume: np.ndarray,
        slice_idx: int,
        axis: Optional[int] = None
    ) -> np.ndarray:
        """
        Extract single slice from volume
        
        Args:
            volume: 3D array
            slice_idx: Index of slice
            axis: Axis to extract along
            
        Returns:
            2D slice
        """
        if axis is None:
            axis = self.axis
        
        if axis == 0:
            return volume[slice_idx, :, :]
        elif axis == 1:
            return volume[:, slice_idx, :]
        else:  # axis == 2
            return volume[:, :, slice_idx]
    
    def extract_all_slices(
        self,
        volume: np.ndarray,
        axis: Optional[int] = None
    ) -> List[np.ndarray]:
        """
        Extract all slices from volume
        
        Args:
            volume: 3D array
            axis: Axis to extract along
            
        Returns:
            List of 2D slices
        """
        if axis is None:
            axis = self.axis
        
        n_slices = volume.shape[axis]
        slices = []
        
        for i in range(n_slices):
            slice_data = self.extract_slice(volume, i, axis)
            slices.append(slice_data)
        
        return slices
    
    def filter_empty_slices(
        self,
        slices: List[np.ndarray],
        label_slices: Optional[List[np.ndarray]] = None,
        min_ratio: Optional[float] = None
    ) -> Tuple[List[int], List[np.ndarray]]:
        """
        Filter out slices with no or minimal tumor content
        
        Args:
            slices: List of image slices
            label_slices: Corresponding label slices
            min_ratio: Minimum non-zero ratio to keep
            
        Returns:
            Valid slice indices and filtered slices
        """
        if min_ratio is None:
            min_ratio = self.min_tumor_ratio
        
        valid_indices = []
        valid_slices = []
        
        for i, slice_data in enumerate(slices):
            # Check if slice has content
            if label_slices is not None:
                # Use label to determine if tumor present
                label_slice = label_slices[i]
                tumor_ratio = np.sum(label_slice > 0) / label_slice.size
            else:
                # Use image intensity
                tumor_ratio = np.sum(slice_data > 0) / slice_data.size
            
            if tumor_ratio >= min_ratio:
                valid_indices.append(i)
                valid_slices.append(slice_data)
        
        return valid_indices, valid_slices
    
    def extract_patient_slices(
        self,
        modality_data: Dict[str, np.ndarray],
        label: Optional[np.ndarray] = None,
        filter_empty: bool = True
    ) -> Dict:
        """
        Extract slices for all modalities of a patient
        
        Args:
            modality_data: Dict of modality volumes
            label: Optional segmentation
            filter_empty: Whether to filter empty slices
            
        Returns:
            Dict with slices and metadata
        """
        # Extract slices for each modality
        modality_slices = {}
        for modality, volume in modality_data.items():
            slices = self.extract_all_slices(volume)
            modality_slices[modality] = slices
        
        # Extract label slices
        label_slices = None
        if label is not None:
            label_slices = self.extract_all_slices(label)
        
        # Filter empty slices if requested
        if filter_empty and label_slices is not None:
            # Use first modality for reference
            first_modality = list(modality_slices.keys())[0]
            valid_indices, _ = self.filter_empty_slices(
                modality_slices[first_modality],
                label_slices
            )
            
            # Filter all modalities
            for modality in modality_slices:
                modality_slices[modality] = [
                    modality_slices[modality][i] for i in valid_indices
                ]
            
            if label_slices is not None:
                label_slices = [label_slices[i] for i in valid_indices]
        else:
            valid_indices = list(range(len(modality_slices[first_modality])))
        
        return {
            'modality_slices': modality_slices,
            'label_slices': label_slices,
            'valid_indices': valid_indices,
            'n_slices': len(valid_indices)
        }


class PatchExtractor:
    """
    Extract 3D patches from volumes
    """
    
    def __init__(self, patch_size: Tuple[int, int, int] = (64, 64, 64)):
        """
        Args:
            patch_size: Size of patches to extract
        """
        self.patch_size = patch_size
    
    def extract_random_patch(
        self,
        volume: np.ndarray,
        patch_size: Optional[Tuple[int, int, int]] = None
    ) -> Tuple[np.ndarray, Tuple[int, int, int]]:
        """
        Extract random patch from volume
        
        Args:
            volume: 3D array
            patch_size: Size of patch
            
        Returns:
            Patch and starting coordinates
        """
        if patch_size is None:
            patch_size = self.patch_size
        
        # Random starting point
        max_start = [
            volume.shape[i] - patch_size[i] 
            for i in range(3)
        ]
        
        start = [
            random.randint(0, max(0, max_start[i]))
            for i in range(3)
        ]
        
        # Extract patch
        patch = volume[
            start[0]:start[0] + patch_size[0],
            start[1]:start[1] + patch_size[1],
            start[2]:start[2] + patch_size[2]
        ]
        
        return patch, tuple(start)
    
    def extract_center_patch(
        self,
        volume: np.ndarray,
        patch_size: Optional[Tuple[int, int, int]] = None
    ) -> np.ndarray:
        """
        Extract patch from center of volume
        
        Args:
            volume: 3D array
            patch_size: Size of patch
            
        Returns:
            Center patch
        """
        if patch_size is None:
            patch_size = self.patch_size
        
        # Center starting point
        start = [
            (volume.shape[i] - patch_size[i]) // 2
            for i in range(3)
        ]
        
        # Extract patch
        patch = volume[
            start[0]:start[0] + patch_size[0],
            start[1]:start[1] + patch_size[1],
            start[2]:start[2] + patch_size[2]
        ]
        
        return patch
    
    def extract_patches_sliding_window(
        self,
        volume: np.ndarray,
        patch_size: Optional[Tuple[int, int, int]] = None,
        stride: Optional[Tuple[int, int, int]] = None
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int]]]:
        """
        Extract patches using sliding window
        
        Args:
            volume: 3D array
            patch_size: Size of patches
            stride: Stride for sliding window
            
        Returns:
            List of (patch, start_coordinates) tuples
        """
        if patch_size is None:
            patch_size = self.patch_size
        
        if stride is None:
            stride = patch_size  # Non-overlapping by default
        
        patches = []
        
        # Calculate number of patches in each dimension
        n_patches = [
            (volume.shape[i] - patch_size[i]) // stride[i] + 1
            for i in range(3)
        ]
        
        # Extract patches
        for i in range(n_patches[0]):
            for j in range(n_patches[1]):
                for k in range(n_patches[2]):
                    start = (
                        i * stride[0],
                        j * stride[1],
                        k * stride[2]
                    )
                    
                    patch = volume[
                        start[0]:start[0] + patch_size[0],
                        start[1]:start[1] + patch_size[1],
                        start[2]:start[2] + patch_size[2]
                    ]
                    
                    patches.append((patch, start))
        
        return patches
    
    def extract_patches_around_tumor(
        self,
        volume: np.ndarray,
        label: np.ndarray,
        n_patches: int = 5,
        patch_size: Optional[Tuple[int, int, int]] = None
    ) -> List[np.ndarray]:
        """
        Extract patches centered around tumor regions
        
        Args:
            volume: 3D image array
            label: Segmentation mask
            n_patches: Number of patches to extract
            patch_size: Size of patches
            
        Returns:
            List of patches
        """
        if patch_size is None:
            patch_size = self.patch_size
        
        # Find tumor voxel coordinates
        tumor_coords = np.where(label > 0)
        
        if len(tumor_coords[0]) == 0:
            # No tumor, extract random patches
            return [
                self.extract_random_patch(volume)[0]
                for _ in range(n_patches)
            ]
        
        patches = []
        
        for _ in range(n_patches):
            # Random tumor voxel as center
            idx = random.randint(0, len(tumor_coords[0]) - 1)
            center = (
                tumor_coords[0][idx],
                tumor_coords[1][idx],
                tumor_coords[2][idx]
            )
            
            # Calculate patch start (centered on tumor voxel)
            start = [
                max(0, center[i] - patch_size[i] // 2)
                for i in range(3)
            ]
            
            # Ensure patch doesn't exceed volume bounds
            for i in range(3):
                if start[i] + patch_size[i] > volume.shape[i]:
                    start[i] = volume.shape[i] - patch_size[i]
            
            # Extract patch
            patch = volume[
                start[0]:start[0] + patch_size[0],
                start[1]:start[1] + patch_size[1],
                start[2]:start[2] + patch_size[2]
            ]
            
            patches.append(patch)
        
        return patches