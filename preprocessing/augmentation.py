"""
Data augmentation techniques for medical imaging
"""

import numpy as np
from scipy import ndimage
from typing import Tuple, Optional, Dict
import random

class MedicalAugmentor:
    """
    Augmentation techniques for medical images
    """
    
    def __init__(self, seed: Optional[int] = None):
        """
        Args:
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
    
    def rotate(
        self,
        data: np.ndarray,
        angle_range: Tuple[float, float] = (-15, 15),
        axes: Tuple[int, int] = (0, 1)
    ) -> np.ndarray:
        """
        Random rotation
        
        Args:
            data: 3D volume or 2D image
            angle_range: Range of rotation angles in degrees
            axes: Axes to rotate around
            
        Returns:
            Rotated data
        """
        angle = np.random.uniform(angle_range[0], angle_range[1])
        rotated = ndimage.rotate(data, angle, axes=axes, reshape=False, order=1)
        
        return rotated
    
    def scale(
        self,
        data: np.ndarray,
        scale_range: Tuple[float, float] = (0.9, 1.1)
    ) -> np.ndarray:
        """
        Random scaling
        
        Args:
            data: 3D volume or 2D image
            scale_range: Range of scale factors
            
        Returns:
            Scaled data
        """
        scale_factor = np.random.uniform(scale_range[0], scale_range[1])
        zoom_factors = [scale_factor] * data.ndim
        
        scaled = ndimage.zoom(data, zoom_factors, order=1)
        
        # Crop or pad to original size
        if scaled.shape != data.shape:
            # Center crop or pad
            result = np.zeros_like(data)
            
            # Calculate slicing
            slices = []
            for i in range(data.ndim):
                if scaled.shape[i] > data.shape[i]:
                    # Crop
                    start = (scaled.shape[i] - data.shape[i]) // 2
                    slices.append(slice(start, start + data.shape[i]))
                else:
                    # Will pad
                    slices.append(slice(None))
            
            cropped = scaled[tuple(slices)]
            
            # Pad if needed
            if cropped.shape != data.shape:
                pad_width = []
                for i in range(data.ndim):
                    diff = data.shape[i] - cropped.shape[i]
                    pad_before = diff // 2
                    pad_after = diff - pad_before
                    pad_width.append((pad_before, pad_after))
                
                result = np.pad(cropped, pad_width, mode='constant')
            else:
                result = cropped
            
            return result
        
        return scaled
    
    def flip(
        self,
        data: np.ndarray,
        axis: int = 0,
        probability: float = 0.5
    ) -> np.ndarray:
        """
        Random flip along axis
        
        Args:
            data: 3D volume or 2D image
            axis: Axis to flip
            probability: Probability of flipping
            
        Returns:
            Flipped or original data
        """
        if np.random.random() < probability:
            return np.flip(data, axis=axis)
        return data
    
    def add_gaussian_noise(
        self,
        data: np.ndarray,
        mean: float = 0.0,
        std_range: Tuple[float, float] = (0.01, 0.05)
    ) -> np.ndarray:
        """
        Add Gaussian noise
        
        Args:
            data: Input data
            mean: Mean of noise
            std_range: Range for standard deviation
            
        Returns:
            Noisy data
        """
        std = np.random.uniform(std_range[0], std_range[1])
        noise = np.random.normal(mean, std, data.shape)
        
        noisy = data + noise
        
        return noisy
    
    def adjust_brightness(
        self,
        data: np.ndarray,
        factor_range: Tuple[float, float] = (0.8, 1.2)
    ) -> np.ndarray:
        """
        Random brightness adjustment
        
        Args:
            data: Input data
            factor_range: Range of brightness factors
            
        Returns:
            Adjusted data
        """
        factor = np.random.uniform(factor_range[0], factor_range[1])
        adjusted = data * factor
        
        return adjusted
    
    def adjust_contrast(
        self,
        data: np.ndarray,
        factor_range: Tuple[float, float] = (0.8, 1.2)
    ) -> np.ndarray:
        """
        Random contrast adjustment
        
        Args:
            data: Input data
            factor_range: Range of contrast factors
            
        Returns:
            Adjusted data
        """
        factor = np.random.uniform(factor_range[0], factor_range[1])
        
        mean = data.mean()
        adjusted = (data - mean) * factor + mean
        
        return adjusted
    
    def gamma_correction(
        self,
        data: np.ndarray,
        gamma_range: Tuple[float, float] = (0.8, 1.2)
    ) -> np.ndarray:
        """
        Apply gamma correction
        
        Args:
            data: Input data (should be normalized to [0, 1])
            gamma_range: Range of gamma values
            
        Returns:
            Gamma-corrected data
        """
        gamma = np.random.uniform(gamma_range[0], gamma_range[1])
        
        # Ensure data is in [0, 1]
        data_min, data_max = data.min(), data.max()
        if data_max > data_min:
            normalized = (data - data_min) / (data_max - data_min)
            corrected = np.power(normalized, gamma)
            # Scale back
            corrected = corrected * (data_max - data_min) + data_min
        else:
            corrected = data
        
        return corrected
    
    def elastic_deformation(
        self,
        data: np.ndarray,
        alpha_range: Tuple[float, float] = (500, 1000),
        sigma: float = 30
    ) -> np.ndarray:
        """
        Apply elastic deformation
        Handles both 2D, 3D, and multi-channel 3D data
    
        Args:
            data: Input data (can be 2D, 3D, or 4D with channels)
            alpha_range: Range for deformation strength
            sigma: Smoothness of deformation
        
        Returns:
            Deformed data
        """
        alpha = np.random.uniform(alpha_range[0], alpha_range[1])
    
        # Check if data has channel dimension (4D: C, D, H, W)
        if data.ndim == 4:
            # Apply deformation to spatial dimensions only
            num_channels = data.shape[0]
            spatial_shape = data.shape[1:]  # (D, H, W)
        
            # Generate displacement fields for spatial dimensions only
            dx = ndimage.gaussian_filter(
                (np.random.random(spatial_shape) * 2 - 1),
                sigma,
                mode="constant",
                cval=0
            ) * alpha
        
            dy = ndimage.gaussian_filter(
                (np.random.random(spatial_shape) * 2 - 1),
                sigma,
                mode="constant",
                cval=0
            ) * alpha
        
            dz = ndimage.gaussian_filter(
                (np.random.random(spatial_shape) * 2 - 1),
                sigma,
                mode="constant",
                cval=0
            ) * alpha
        
            # Create meshgrid for spatial dimensions
            x, y, z = np.meshgrid(
                np.arange(spatial_shape[0]),
                np.arange(spatial_shape[1]),
                np.arange(spatial_shape[2]),
                indexing='ij'
            )
            indices = np.array([x + dx, y + dy, z + dz])
        
            # Apply deformation to each channel
            deformed = np.zeros_like(data)
            for c in range(num_channels):
                deformed[c] = ndimage.map_coordinates(
                    data[c], 
                    indices, 
                    order=1
                )
        
            return deformed
    
    def augment_sample(
        self,
        data: np.ndarray,
        augmentation_config: Optional[Dict] = None
    ) -> np.ndarray:
        """
        Apply random augmentations based on config
        
        Args:
            data: Input data
            augmentation_config: Dict specifying which augmentations to apply
            
        Returns:
            Augmented data
        """
        if augmentation_config is None:
            augmentation_config = {
                'rotation': 0.7,
                'scaling': 0.5,
                'flip': 0.5,
                'noise': 0.3,
                'brightness': 0.5,
                'contrast': 0.5,
                'gamma': 0.3,
                'elastic': 0.2
            }
        
        augmented = data.copy()
        
        # Apply each augmentation with probability
        if np.random.random() < augmentation_config.get('rotation', 0):
            augmented = self.rotate(augmented)
        
        if np.random.random() < augmentation_config.get('scaling', 0):
            augmented = self.scale(augmented)
        
        if np.random.random() < augmentation_config.get('flip', 0):
            axis = np.random.choice([0, 1])
            augmented = self.flip(augmented, axis=axis)
        
        if np.random.random() < augmentation_config.get('noise', 0):
            augmented = self.add_gaussian_noise(augmented)
        
        if np.random.random() < augmentation_config.get('brightness', 0):
            augmented = self.adjust_brightness(augmented)
        
        if np.random.random() < augmentation_config.get('contrast', 0):
            augmented = self.adjust_contrast(augmented)
        
        if np.random.random() < augmentation_config.get('gamma', 0):
            augmented = self.gamma_correction(augmented)
        
        if np.random.random() < augmentation_config.get('elastic', 0):
            augmented = self.elastic_deformation(augmented)
        
        return augmented