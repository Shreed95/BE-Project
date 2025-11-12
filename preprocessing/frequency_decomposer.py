"""
Frequency-spatial domain decomposition using wavelets
"""

import numpy as np
import pywt
from typing import Dict, Tuple, Optional

class FrequencyDecomposer:
    """
    Decompose images into frequency components using wavelet transforms
    """
    
    def __init__(self, wavelet: str = 'db4', level: int = 2):
        """
        Args:
            wavelet: Wavelet type ('db4', 'haar', 'sym4', etc.)
            level: Decomposition level
        """
        self.wavelet = wavelet
        self.level = level
    
    def decompose_2d(
        self,
        image: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        2D wavelet decomposition of image slice
        
        Args:
            image: 2D image array
            
        Returns:
            Dict with approximation and detail coefficients
        """
        coeffs = pywt.wavedec2(image, self.wavelet, level=self.level)
        
        # Extract components
        approximation = coeffs[0]  # Low frequency
        details = coeffs[1:]  # High frequency details
        
        result = {
            'approximation': approximation,
            'details': details,
            'level': self.level
        }
        
        return result
    
    def reconstruct_2d(
        self,
        coeffs_dict: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Reconstruct image from wavelet coefficients
        
        Args:
            coeffs_dict: Dict with approximation and details
            
        Returns:
            Reconstructed image
        """
        coeffs = [coeffs_dict['approximation']] + coeffs_dict['details']
        reconstructed = pywt.waverec2(coeffs, self.wavelet)
        
        return reconstructed
    
    def decompose_3d(
        self,
        volume: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        3D wavelet decomposition (slice-by-slice on axial plane)
        
        Args:
            volume: 3D volume array
            
        Returns:
            Dict with decomposed components
        """
        n_slices = volume.shape[2]
        
        # Initialize storage
        first_decomp = self.decompose_2d(volume[:, :, 0])
        approx_shape = first_decomp['approximation'].shape
        
        approximations = np.zeros((approx_shape[0], approx_shape[1], n_slices))
        
        # Decompose each slice
        all_details = []
        
        for i in range(n_slices):
            slice_decomp = self.decompose_2d(volume[:, :, i])
            approximations[:, :, i] = slice_decomp['approximation']
            all_details.append(slice_decomp['details'])
        
        result = {
            'approximations': approximations,
            'details': all_details,
            'original_shape': volume.shape
        }
        
        return result
    
    def decompose_patient_modalities(
        self,
        modality_data: Dict[str, np.ndarray],
        use_3d: bool = True
    ) -> Dict[str, Dict]:
        """
        Decompose all modalities for a patient
        
        Args:
            modality_data: Dict of modality volumes
            use_3d: Use 3D decomposition (vs 2D on middle slice)
            
        Returns:
            Dict of decomposed modalities
        """
        decomposed = {}
        
        for modality, volume in modality_data.items():
            if use_3d:
                decomposed[modality] = self.decompose_3d(volume)
            else:
                # Decompose middle slice only
                middle_slice = volume[:, :, volume.shape[2] // 2]
                decomposed[modality] = self.decompose_2d(middle_slice)
        
        return decomposed
    
    def extract_frequency_bands(
        self,
        volume: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Extract low and high frequency bands
        
        Args:
            volume: 3D volume
            
        Returns:
            Dict with 'low_freq' and 'high_freq' volumes
        """
        decomposed = self.decompose_3d(volume)
        
        # Low frequency: approximation coefficients
        low_freq = decomposed['approximations']
        
        # High frequency: reconstruct from detail coefficients
        n_slices = volume.shape[2]
        high_freq = np.zeros_like(volume)
        
        for i in range(n_slices):
            # Create zero approximation, keep details
            approx_shape = decomposed['approximations'][:, :, i].shape
            zero_approx = np.zeros(approx_shape)
            
            coeffs = [zero_approx] + decomposed['details'][i]
            high_freq[:, :, i] = pywt.waverec2(coeffs, self.wavelet)
        
        return {
            'low_freq': low_freq,
            'high_freq': high_freq,
            'original': volume
        }
    
    def separate_structure_texture(
        self,
        volume: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Separate structure (low-freq) from texture (high-freq)
        
        Args:
            volume: 3D volume
            
        Returns:
            structure (low-freq) and texture (high-freq) volumes
        """
        bands = self.extract_frequency_bands(volume)
        
        structure = bands['low_freq']
        texture = bands['high_freq']
        
        return structure, texture