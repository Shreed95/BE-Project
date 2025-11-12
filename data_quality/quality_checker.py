"""
Comprehensive quality checking for BraTS dataset
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

class QualityChecker:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "raw" / "images"
        self.labels_dir = self.data_dir / "raw" / "labels"
        self.modalities = ['flair', 't1', 't1ce', 't2']
        
    def check_data_completeness(self):
        """Check if all expected files exist"""
        print("Checking data completeness...")
        
        patient_dirs = sorted(list(self.images_dir.glob("BraTS20_Training_*")))
        
        stats = {
            'total_patients': len(patient_dirs),
            'complete_patients': 0,
            'incomplete_patients': [],
            'modality_counts': {mod: 0 for mod in self.modalities},
            'segmentation_count': 0
        }
        
        for patient_dir in tqdm(patient_dirs, desc="Checking completeness"):
            patient_id = patient_dir.name
            is_complete = True
            
            # Check modalities
            for modality in self.modalities:
                files = list(patient_dir.glob(f"*{modality}.nii*"))
                if files:
                    stats['modality_counts'][modality] += 1
                else:
                    is_complete = False
            
            # Check segmentation
            label_dir = self.labels_dir / patient_id
            if label_dir.exists():
                seg_files = list(label_dir.glob("*seg.nii*"))
                if seg_files:
                    stats['segmentation_count'] += 1
                else:
                    is_complete = False
            else:
                is_complete = False
            
            if is_complete:
                stats['complete_patients'] += 1
            else:
                stats['incomplete_patients'].append(patient_id)
        
        return stats
    
    def check_intensity_consistency(self, n_samples=50):
        """Check intensity value consistency"""
        print("\nChecking intensity consistency...")
        
        patient_dirs = sorted(list(self.images_dir.glob("BraTS20_Training_*")))[:n_samples]
        
        modality_stats = {mod: {'means': [], 'stds': [], 'ranges': []} 
                         for mod in self.modalities}
        
        for patient_dir in tqdm(patient_dirs, desc="Analyzing intensities"):
            for modality in self.modalities:
                try:
                    file_path = list(patient_dir.glob(f"*{modality}.nii*"))[0]
                    img = nib.load(file_path)
                    data = img.get_fdata()
                    
                    brain_data = data[data > 0]
                    if len(brain_data) > 0:
                        modality_stats[modality]['means'].append(brain_data.mean())
                        modality_stats[modality]['stds'].append(brain_data.std())
                        modality_stats[modality]['ranges'].append(
                            (brain_data.min(), brain_data.max())
                        )
                except Exception:
                    continue
        
        # Calculate coefficient of variation (CV) for each modality
        cv_stats = {}
        for modality, stats in modality_stats.items():
            if stats['means']:
                mean_of_means = np.mean(stats['means'])
                std_of_means = np.std(stats['means'])
                cv = (std_of_means / mean_of_means) * 100 if mean_of_means > 0 else 0
                cv_stats[modality] = cv
        
        return modality_stats, cv_stats
    
    def check_segmentation_quality(self, n_samples=50):
        """Check segmentation label quality"""
        print("\nChecking segmentation quality...")
        
        label_dirs = sorted(list(self.labels_dir.glob("BraTS20_Training_*")))[:n_samples]
        
        issues = []
        valid_labels = {0, 1, 2, 4}  # BraTS valid labels
        
        for label_dir in tqdm(label_dirs, desc="Checking segmentations"):
            patient_id = label_dir.name
            
            try:
                seg_file = list(label_dir.glob("*seg.nii*"))[0]
                seg = nib.load(seg_file)
                seg_data = seg.get_fdata()
                
                # Check for invalid labels
                unique_labels = set(np.unique(seg_data))
                invalid_labels = unique_labels - valid_labels
                
                if invalid_labels:
                    issues.append({
                        'patient': patient_id,
                        'issue': f'Invalid labels: {invalid_labels}'
                    })
                
                # Check if segmentation is too small (potential error)
                tumor_volume = np.sum(seg_data > 0)
                if tumor_volume < 100:  # Less than 100 voxels
                    issues.append({
                        'patient': patient_id,
                        'issue': f'Very small tumor volume: {tumor_volume} voxels'
                    })
                
                # Check if segmentation is too large (potential error)
                if tumor_volume > 500000:  # More than 500k voxels
                    issues.append({
                        'patient': patient_id,
                        'issue': f'Very large tumor volume: {tumor_volume} voxels'
                    })
                
            except Exception as e:
                issues.append({
                    'patient': patient_id,
                    'issue': f'Cannot process segmentation: {str(e)}'
                })
        
        return issues
    
    def check_slice_quality(self, n_patients=10):
        """Check for empty or low-quality slices"""
        print("\nChecking slice quality...")
        
        patient_dirs = sorted(list(self.images_dir.glob("BraTS20_Training_*")))[:n_patients]
        
        slice_stats = {mod: {'empty_slices': 0, 'low_contrast_slices': 0} 
                      for mod in self.modalities}
        
        for patient_dir in tqdm(patient_dirs, desc="Checking slices"):
            for modality in self.modalities:
                try:
                    file_path = list(patient_dir.glob(f"*{modality}.nii*"))[0]
                    img = nib.load(file_path)
                    data = img.get_fdata()
                    
                    for slice_idx in range(data.shape[2]):
                        slice_data = data[:, :, slice_idx]
                        
                        # Check for empty slices
                        if np.sum(slice_data > 0) < 100:  # Very few non-zero pixels
                            slice_stats[modality]['empty_slices'] += 1
                        
                        # Check for low contrast
                        if np.std(slice_data) < 1:
                            slice_stats[modality]['low_contrast_slices'] += 1
                
                except Exception:
                    continue
        
        return slice_stats