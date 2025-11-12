"""
PyTorch Dataset and DataLoader for BraTS data
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import json

from .nifti_loader import NIfTILoader
from .brain_extraction import BrainExtractor
from .normalization import IntensityNormalizer
from .resampling import VolumeResampler
from .slice_extractor import SliceExtractor, PatchExtractor
from .augmentation import MedicalAugmentor

class BraTSDataset(Dataset):
    """
    PyTorch Dataset for BraTS data with preprocessing
    """
    
    def __init__(
        self,
        data_dir: Path,
        patient_ids: List[str],
        mode: str = '3d',  # '2d' or '3d'
        target_shape: Optional[Tuple[int, int, int]] = None,
        normalize: bool = True,
        augment: bool = False,
        load_labels: bool = True,
        modalities: Optional[List[str]] = None
    ):
        """
        Args:
            data_dir: Root data directory
            patient_ids: List of patient IDs to include
            mode: '2d' for slices, '3d' for volumes/patches
            target_shape: Target shape for resampling
            normalize: Whether to normalize intensities
            augment: Whether to apply augmentation
            load_labels: Whether to load segmentation labels
            modalities: List of modalities to load (default: all)
        """
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "raw" / "images"
        self.labels_dir = self.data_dir / "raw" / "labels"
        self.patient_ids = patient_ids
        self.mode = mode
        self.target_shape = target_shape
        self.normalize = normalize
        self.augment = augment
        self.load_labels = load_labels
        
        if modalities is None:
            self.modalities = ['flair', 't1', 't1ce', 't2']
        else:
            self.modalities = modalities
        
        # Initialize components
        self.loader = NIfTILoader()
        self.brain_extractor = BrainExtractor()
        self.normalizer = IntensityNormalizer()
        self.resampler = VolumeResampler(target_shape)
        self.augmentor = MedicalAugmentor() if augment else None
        
        if mode == '2d':
            self.slice_extractor = SliceExtractor()
            self._prepare_slice_index()
        elif mode == '3d':
            self.patch_extractor = PatchExtractor(
                patch_size=target_shape if target_shape else (128, 128, 128)
            )
    
    def _prepare_slice_index(self):
        """Prepare index mapping for 2D slices"""
        self.slice_index = []
        
        for patient_id in self.patient_ids:
            patient_dir = self.images_dir / patient_id
            
            # Load one modality to get number of slices
            first_modality = self.modalities[0]
            files = list(patient_dir.glob(f"*{first_modality}.nii*"))
            if files:
                data, _ = self.loader.load_volume(files[0])
                n_slices = data.shape[2]
                
                # Add each valid slice to index
                for slice_idx in range(n_slices):
                    self.slice_index.append({
                        'patient_id': patient_id,
                        'slice_idx': slice_idx
                    })
    
    def __len__(self) -> int:
        """Return dataset size"""
        if self.mode == '2d':
            return len(self.slice_index)
        else:
            return len(self.patient_ids)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get item by index
        
        Returns:
            Dict with 'image' and optionally 'label' tensors
        """
        if self.mode == '2d':
            return self._get_slice_item(idx)
        else:
            return self._get_volume_item(idx)
    
    def _get_slice_item(self, idx: int) -> Dict:
        """Get 2D slice item"""
        slice_info = self.slice_index[idx]
        patient_id = slice_info['patient_id']
        slice_idx = slice_info['slice_idx']
        
        patient_dir = self.images_dir / patient_id
        
        # Load modalities
        modality_slices = []
        for modality in self.modalities:
            files = list(patient_dir.glob(f"*{modality}.nii*"))
            data, _ = self.loader.load_volume(files[0])
            
            # Extract slice
            slice_data = data[:, :, slice_idx]
            
            # Normalize
            if self.normalize:
                mask = slice_data > 0
                if mask.any():
                    slice_data, _ = self.normalizer.z_score_normalize(
                        slice_data, mask
                    )
            
            modality_slices.append(slice_data)
        
        # Stack modalities as channels
        image = np.stack(modality_slices, axis=0)  # Shape: (C, H, W)
        
        # Load label if requested
        label = None
        if self.load_labels:
            label_dir = self.labels_dir / patient_id
            seg_files = list(label_dir.glob("*seg.nii*"))
            if seg_files:
                seg_data, _ = self.loader.load_volume(seg_files[0])
                label = seg_data[:, :, slice_idx]
        
        # Augment
        if self.augment and self.augmentor:
            image = self.augmentor.augment_sample(image)
        
        # Convert to tensors
        image_tensor = torch.from_numpy(image).float()
        
        result = {'image': image_tensor, 'patient_id': patient_id}
        
        if label is not None:
            label_tensor = torch.from_numpy(label).long()
            result['label'] = label_tensor
        
        return result
    
    def _get_volume_item(self, idx: int) -> Dict:
        """Get 3D volume/patch item"""
        patient_id = self.patient_ids[idx]
        patient_dir = self.images_dir / patient_id
        
        # Load modalities
        modality_data = {}
        for modality in self.modalities:
            files = list(patient_dir.glob(f"*{modality}.nii*"))
            data, _ = self.loader.load_volume(files[0])
            modality_data[modality] = data
        
        # Load label
        label = None
        if self.load_labels:
            label_dir = self.labels_dir / patient_id
            seg_files = list(label_dir.glob("*seg.nii*"))
            if seg_files:
                label, _ = self.loader.load_volume(seg_files[0])
        
        # Create brain mask
        mask = self.brain_extractor.create_consensus_mask(modality_data)
        
        # Normalize
        if self.normalize:
            modality_data, _ = self.normalizer.normalize_patient_modalities(
                modality_data, mask, method='z_score'
            )
        
        # Resample
        if self.target_shape:
            modality_data, label = self.resampler.resize_patient_data(
                modality_data, label, self.target_shape
            )
        
        # Stack modalities
        image = np.stack([modality_data[m] for m in self.modalities], axis=0)
        
        # Augment
        if self.augment and self.augmentor:
            image = self.augmentor.augment_sample(image)
        
        # Convert to tensors
        image_tensor = torch.from_numpy(image).float()
        
        result = {'image': image_tensor, 'patient_id': patient_id}
        
        if label is not None:
            label_tensor = torch.from_numpy(label).long()
            result['label'] = label_tensor
        
        return result


def create_dataloaders(
    data_dir: Path,
    splits_file: Path,
    batch_size: int = 4,
    num_workers: int = 4,
    mode: str = '3d',
    target_shape: Optional[Tuple] = None,
    augment_train: bool = True
) -> Dict[str, DataLoader]:
    """
    Create train/val/test dataloaders
    
    Args:
        data_dir: Root data directory
        splits_file: Path to splits.json
        batch_size: Batch size
        num_workers: Number of data loading workers
        mode: '2d' or '3d'
        target_shape: Target shape for resampling
        augment_train: Whether to augment training data
        
    Returns:
        Dict with 'train', 'val', 'test' dataloaders
    """
    # Load splits
    with open(splits_file, 'r') as f:
        splits = json.load(f)
    
    # Create datasets
    datasets = {}
    for split in ['train', 'val', 'test']:
        datasets[split] = BraTSDataset(
            data_dir=data_dir,
            patient_ids=splits[split],
            mode=mode,
            target_shape=target_shape,
            normalize=True,
            augment=(split == 'train' and augment_train),
            load_labels=True
        )
    
    # Create dataloaders
    dataloaders = {}
    for split, dataset in datasets.items():
        shuffle = (split == 'train')
        
        dataloaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True
        )
    
    return dataloaders