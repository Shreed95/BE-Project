"""
NIfTI file handling for efficient loading of medical images
"""

import nibabel as nib
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import torch

class NIfTILoader:
    """
    Efficient loader for NIfTI medical imaging files
    Handles .nii and .nii.gz formats
    """
    
    def __init__(self, cache_size: int = 10):
        """
        Args:
            cache_size: Number of recently loaded files to keep in memory
        """
        self.modalities = ['flair', 't1', 't1ce', 't2']
        self.cache = {}
        self.cache_size = cache_size
        self.cache_order = []
        
    def load_volume(self, file_path: Path) -> Tuple[np.ndarray, nib.Nifti1Image]:
        """
        Load a single NIfTI volume
        
        Args:
            file_path: Path to .nii or .nii.gz file
            
        Returns:
            data: 3D numpy array
            img: NIfTI image object (contains metadata)
        """
        file_path = Path(file_path)
        
        # Check cache first
        cache_key = str(file_path)
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # Load file
        try:
            img = nib.load(str(file_path))
            data = img.get_fdata(dtype=np.float32)  # Load as float32 for memory efficiency
            
            # Add to cache
            self._add_to_cache(cache_key, (data, img))
            
            return data, img
            
        except Exception as e:
            raise IOError(f"Failed to load {file_path}: {str(e)}")
    
    def load_patient_modalities(self, patient_dir: Path) -> Dict[str, np.ndarray]:
        """
        Load all modalities for a single patient
        
        Args:
            patient_dir: Directory containing patient's NIfTI files
            
        Returns:
            Dictionary mapping modality names to 3D arrays
        """
        modality_data = {}
        
        for modality in self.modalities:
            # Find file for this modality
            files = list(patient_dir.glob(f"*{modality}.nii*"))
            
            if not files:
                raise FileNotFoundError(f"No {modality} file found in {patient_dir}")
            
            # Load volume
            data, _ = self.load_volume(files[0])
            modality_data[modality] = data
        
        return modality_data
    
    def load_patient_with_label(
        self, 
        patient_dir: Path, 
        labels_dir: Path
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """
        Load patient modalities and segmentation label
        
        Args:
            patient_dir: Directory with patient images
            labels_dir: Directory with segmentation labels
            
        Returns:
            modalities: Dict of modality arrays
            label: Segmentation mask array
        """
        # Load modalities
        modalities = self.load_patient_modalities(patient_dir)
        
        # Load segmentation
        patient_id = patient_dir.name
        label_dir = labels_dir / patient_id
        seg_file = list(label_dir.glob("*seg.nii*"))[0]
        label, _ = self.load_volume(seg_file)
        
        return modalities, label
    
    def extract_metadata(self, file_path: Path) -> Dict:
        """
        Extract metadata from NIfTI file
        
        Args:
            file_path: Path to NIfTI file
            
        Returns:
            Dictionary with metadata
        """
        _, img = self.load_volume(file_path)
        
        metadata = {
            'shape': img.shape,
            'affine': img.affine,
            'voxel_spacing': img.header.get_zooms(),
            'data_type': img.get_data_dtype(),
            'orientation': nib.aff2axcodes(img.affine)
        }
        
        return metadata
    
    def batch_load_patients(
        self, 
        patient_ids: List[str],
        images_dir: Path,
        labels_dir: Optional[Path] = None,
        modalities: Optional[List[str]] = None
    ) -> List[Dict]:
        """
        Batch load multiple patients
        
        Args:
            patient_ids: List of patient IDs to load
            images_dir: Directory containing patient folders
            labels_dir: Optional directory with labels
            modalities: Optional list of specific modalities to load
            
        Returns:
            List of dictionaries with patient data
        """
        if modalities is None:
            modalities = self.modalities
        
        batch_data = []
        
        for patient_id in patient_ids:
            patient_dir = images_dir / patient_id
            
            # Load selected modalities
            patient_data = {'patient_id': patient_id, 'modalities': {}}
            
            for modality in modalities:
                files = list(patient_dir.glob(f"*{modality}.nii*"))
                if files:
                    data, _ = self.load_volume(files[0])
                    patient_data['modalities'][modality] = data
            
            # Load label if directory provided
            if labels_dir:
                label_dir = labels_dir / patient_id
                seg_files = list(label_dir.glob("*seg.nii*"))
                if seg_files:
                    label, _ = self.load_volume(seg_files[0])
                    patient_data['label'] = label
            
            batch_data.append(patient_data)
        
        return batch_data
    
    def _add_to_cache(self, key: str, value: Tuple):
        """Add item to cache with LRU eviction"""
        if key in self.cache:
            # Move to end (most recent)
            self.cache_order.remove(key)
            self.cache_order.append(key)
            return
        
        # Add new item
        if len(self.cache) >= self.cache_size:
            # Remove oldest
            oldest = self.cache_order.pop(0)
            del self.cache[oldest]
        
        self.cache[key] = value
        self.cache_order.append(key)
    
    def clear_cache(self):
        """Clear the cache"""
        self.cache.clear()
        self.cache_order.clear()
    
    def get_cache_info(self) -> Dict:
        """Get cache statistics"""
        return {
            'size': len(self.cache),
            'max_size': self.cache_size,
            'cached_files': list(self.cache_order)
        }


class EfficientNIfTILoader:
    """
    Memory-efficient loader using memory mapping
    Useful for very large datasets
    """
    
    def __init__(self):
        self.modalities = ['flair', 't1', 't1ce', 't2']
    
    def load_volume_mmap(self, file_path: Path) -> np.ndarray:
        """
        Load volume using memory mapping (doesn't load entire file into RAM)
        
        Args:
            file_path: Path to NIfTI file
            
        Returns:
            Memory-mapped array
        """
        img = nib.load(str(file_path))
        # Use memory mapping - data stays on disk until accessed
        data = np.asarray(img.dataobj)
        return data
    
    def load_slice(
        self, 
        file_path: Path, 
        slice_idx: int, 
        axis: int = 2
    ) -> np.ndarray:
        """
        Load a single slice without loading entire volume
        
        Args:
            file_path: Path to NIfTI file
            slice_idx: Index of slice to load
            axis: Axis along which to slice (0=sagittal, 1=coronal, 2=axial)
            
        Returns:
            2D slice array
        """
        img = nib.load(str(file_path))
        data = np.asarray(img.dataobj)
        
        if axis == 0:
            slice_data = data[slice_idx, :, :]
        elif axis == 1:
            slice_data = data[:, slice_idx, :]
        else:  # axis == 2
            slice_data = data[:, :, slice_idx]
        
        return slice_data.astype(np.float32)


# Utility functions
def save_nifti(data: np.ndarray, affine: np.ndarray, output_path: Path):
    """
    Save numpy array as NIfTI file
    
    Args:
        data: 3D numpy array
        affine: Affine transformation matrix
        output_path: Where to save file
    """
    img = nib.Nifti1Image(data, affine)
    nib.save(img, str(output_path))


def convert_to_tensor(data: np.ndarray) -> torch.Tensor:
    """
    Convert numpy array to PyTorch tensor
    
    Args:
        data: Numpy array
        
    Returns:
        PyTorch tensor
    """
    return torch.from_numpy(data).float()