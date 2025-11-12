"""
Intensity normalization strategies for medical imaging
"""

import numpy as np
from typing import Tuple, Optional, Dict
import json
from pathlib import Path

class IntensityNormalizer:
    """
    Various intensity normalization techniques
    """
    
    def __init__(self):
        self.norm_params = {}
    
    def z_score_normalize(
        self, 
        data: np.ndarray, 
        mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Z-score normalization (zero mean, unit variance)
        
        Args:
            data: 3D volume
            mask: Optional brain mask (normalize only brain region)
            
        Returns:
            Normalized data and parameters
        """
        if mask is not None:
            brain_voxels = data[mask > 0]
        else:
            brain_voxels = data[data > 0]
        
        if len(brain_voxels) == 0:
            return data, {'mean': 0, 'std': 1}
        
        mean = brain_voxels.mean()
        std = brain_voxels.std()
        
        # Avoid division by zero
        if std < 1e-8:
            std = 1.0
        
        # Normalize
        normalized = np.zeros_like(data)
        if mask is not None:
            normalized[mask > 0] = (data[mask > 0] - mean) / std
        else:
            normalized[data > 0] = (data[data > 0] - mean) / std
        
        params = {'mean': float(mean), 'std': float(std), 'method': 'z_score'}
        
        return normalized, params
    
    def min_max_normalize(
        self, 
        data: np.ndarray, 
        mask: Optional[np.ndarray] = None,
        feature_range: Tuple[float, float] = (0, 1)
    ) -> Tuple[np.ndarray, Dict]:
        """
        Min-max normalization to [min, max] range
        
        Args:
            data: 3D volume
            mask: Optional brain mask
            feature_range: Target range (min, max)
            
        Returns:
            Normalized data and parameters
        """
        if mask is not None:
            brain_voxels = data[mask > 0]
        else:
            brain_voxels = data[data > 0]
        
        if len(brain_voxels) == 0:
            return data, {'min': 0, 'max': 1}
        
        data_min = brain_voxels.min()
        data_max = brain_voxels.max()
        
        # Avoid division by zero
        if data_max - data_min < 1e-8:
            return data, {'min': float(data_min), 'max': float(data_max)}
        
        # Normalize to [0, 1] first
        normalized = np.zeros_like(data)
        if mask is not None:
            normalized[mask > 0] = (data[mask > 0] - data_min) / (data_max - data_min)
        else:
            normalized[data > 0] = (data[data > 0] - data_min) / (data_max - data_min)
        
        # Scale to feature_range
        target_min, target_max = feature_range
        normalized = normalized * (target_max - target_min) + target_min
        
        params = {
            'data_min': float(data_min),
            'data_max': float(data_max),
            'feature_range': feature_range,
            'method': 'min_max'
        }
        
        return normalized, params
    
    def percentile_normalize(
        self,
        data: np.ndarray,
        mask: Optional[np.ndarray] = None,
        lower_percentile: float = 1,
        upper_percentile: float = 99
    ) -> Tuple[np.ndarray, Dict]:
        """
        Percentile-based normalization (clips outliers)
        
        Args:
            data: 3D volume
            mask: Optional brain mask
            lower_percentile: Lower percentile to clip
            upper_percentile: Upper percentile to clip
            
        Returns:
            Normalized data and parameters
        """
        if mask is not None:
            brain_voxels = data[mask > 0]
        else:
            brain_voxels = data[data > 0]
        
        if len(brain_voxels) == 0:
            return data, {'lower': 0, 'upper': 1}
        
        lower_val = np.percentile(brain_voxels, lower_percentile)
        upper_val = np.percentile(brain_voxels, upper_percentile)
        
        # Clip values
        clipped = np.clip(data, lower_val, upper_val)
        
        # Min-max normalize clipped data
        normalized, _ = self.min_max_normalize(clipped, mask)
        
        params = {
            'lower_percentile': lower_percentile,
            'upper_percentile': upper_percentile,
            'lower_value': float(lower_val),
            'upper_value': float(upper_val),
            'method': 'percentile'
        }
        
        return normalized, params
    
    def normalize_patient_modalities(
        self,
        modality_data: Dict[str, np.ndarray],
        mask: Optional[np.ndarray] = None,
        method: str = 'z_score'
    ) -> Tuple[Dict[str, np.ndarray], Dict]:
        """
        Normalize all modalities for a patient
        
        Args:
            modality_data: Dict of modality arrays
            mask: Optional consensus brain mask
            method: 'z_score', 'min_max', or 'percentile'
            
        Returns:
            Normalized modalities and parameters
        """
        normalized_data = {}
        all_params = {}
        
        for modality, data in modality_data.items():
            if method == 'z_score':
                norm_data, params = self.z_score_normalize(data, mask)
            elif method == 'min_max':
                norm_data, params = self.min_max_normalize(data, mask)
            elif method == 'percentile':
                norm_data, params = self.percentile_normalize(data, mask)
            else:
                raise ValueError(f"Unknown normalization method: {method}")
            
            normalized_data[modality] = norm_data
            all_params[modality] = params
        
        return normalized_data, all_params
    
    def save_normalization_params(self, params: Dict, output_path: Path):
        """Save normalization parameters for later use"""
        with open(output_path, 'w') as f:
            json.dump(params, f, indent=2)
    
    def load_normalization_params(self, input_path: Path) -> Dict:
        """Load saved normalization parameters"""
        with open(input_path, 'r') as f:
            return json.load(f)
    
    def apply_saved_normalization(
        self,
        data: np.ndarray,
        params: Dict,
        mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Apply previously computed normalization parameters
        Useful for test data
        
        Args:
            data: 3D volume
            params: Previously saved parameters
            mask: Optional brain mask
            
        Returns:
            Normalized data
        """
        method = params.get('method', 'z_score')
        
        if method == 'z_score':
            mean = params['mean']
            std = params['std']
            normalized = np.zeros_like(data)
            if mask is not None:
                normalized[mask > 0] = (data[mask > 0] - mean) / std
            else:
                normalized[data > 0] = (data[data > 0] - mean) / std
        
        elif method == 'min_max':
            data_min = params['data_min']
            data_max = params['data_max']
            target_min, target_max = params['feature_range']
            
            normalized = np.zeros_like(data)
            if mask is not None:
                normalized[mask > 0] = (data[mask > 0] - data_min) / (data_max - data_min)
            else:
                normalized[data > 0] = (data[data > 0] - data_min) / (data_max - data_min)
            
            normalized = normalized * (target_max - target_min) + target_min
        
        elif method == 'percentile':
            lower_val = params['lower_value']
            upper_val = params['upper_value']
            clipped = np.clip(data, lower_val, upper_val)
            normalized, _ = self.min_max_normalize(clipped, mask)
        
        return normalized