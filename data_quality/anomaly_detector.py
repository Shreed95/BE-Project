"""
Anomaly detection for medical imaging data
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class AnomalyDetector:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "raw" / "images"
        self.labels_dir = self.data_dir / "raw" / "labels"
        self.modalities = ['flair', 't1', 't1ce', 't2']
        
    def detect_all_anomalies(self):
        """Run all anomaly detection checks"""
        print("Running anomaly detection checks...\n")
        
        all_issues = {
            'corrupted_files': [],
            'dimension_mismatches': [],
            'intensity_outliers': [],
            'missing_data': [],
            'invalid_values': []
        }
        
        patient_dirs = sorted(list(self.images_dir.glob("BraTS20_Training_*")))
        
        for patient_dir in tqdm(patient_dirs, desc="Checking patients"):
            patient_id = patient_dir.name
            
            # Check 1: File corruption
            corrupt_issues = self._check_file_corruption(patient_dir, patient_id)
            all_issues['corrupted_files'].extend(corrupt_issues)
            
            # Check 2: Dimension consistency
            dim_issues = self._check_dimensions(patient_dir, patient_id)
            all_issues['dimension_mismatches'].extend(dim_issues)
            
            # Check 3: Intensity outliers
            intensity_issues = self._check_intensity_outliers(patient_dir, patient_id)
            all_issues['intensity_outliers'].extend(intensity_issues)
            
            # Check 4: Invalid values (NaN, Inf)
            invalid_issues = self._check_invalid_values(patient_dir, patient_id)
            all_issues['invalid_values'].extend(invalid_issues)
            
            # Check 5: Missing data
            missing_issues = self._check_missing_data(patient_dir, patient_id)
            all_issues['missing_data'].extend(missing_issues)
        
        return all_issues
    
    def _check_file_corruption(self, patient_dir, patient_id):
        """Check if files can be loaded"""
        issues = []
        
        for modality in self.modalities:
            try:
                file_path = list(patient_dir.glob(f"*{modality}.nii*"))[0]
                img = nib.load(file_path)
                data = img.get_fdata()
                
                # Check if data is empty
                if data.size == 0:
                    issues.append({
                        'patient': patient_id,
                        'modality': modality,
                        'issue': 'Empty file'
                    })
            except Exception as e:
                issues.append({
                    'patient': patient_id,
                    'modality': modality,
                    'issue': f'Cannot load file: {str(e)}'
                })
        
        return issues
    
    def _check_dimensions(self, patient_dir, patient_id):
        """Check dimension consistency"""
        issues = []
        expected_shape = (240, 240, 155)
        
        for modality in self.modalities:
            try:
                file_path = list(patient_dir.glob(f"*{modality}.nii*"))[0]
                img = nib.load(file_path)
                
                if img.shape != expected_shape:
                    issues.append({
                        'patient': patient_id,
                        'modality': modality,
                        'issue': f'Shape mismatch: {img.shape} != {expected_shape}'
                    })
            except Exception:
                pass  # Already caught in corruption check
        
        return issues
    
    def _check_intensity_outliers(self, patient_dir, patient_id):
        """Detect extreme intensity values"""
        issues = []
        
        # Expected reasonable ranges (based on BraTS statistics)
        expected_ranges = {
            'flair': (0, 2000),
            't1': (0, 2000),
            't1ce': (0, 4000),
            't2': (0, 4000)
        }
        
        for modality in self.modalities:
            try:
                file_path = list(patient_dir.glob(f"*{modality}.nii*"))[0]
                img = nib.load(file_path)
                data = img.get_fdata()
                
                brain_data = data[data > 0]
                if len(brain_data) > 0:
                    max_val = brain_data.max()
                    min_range, max_range = expected_ranges[modality]
                    
                    if max_val > max_range:
                        issues.append({
                            'patient': patient_id,
                            'modality': modality,
                            'issue': f'Intensity outlier: max={max_val:.0f} > {max_range}'
                        })
            except Exception:
                pass
        
        return issues
    
    def _check_invalid_values(self, patient_dir, patient_id):
        """Check for NaN and Inf values"""
        issues = []
        
        for modality in self.modalities:
            try:
                file_path = list(patient_dir.glob(f"*{modality}.nii*"))[0]
                img = nib.load(file_path)
                data = img.get_fdata()
                
                if np.isnan(data).any():
                    nan_count = np.isnan(data).sum()
                    issues.append({
                        'patient': patient_id,
                        'modality': modality,
                        'issue': f'Contains {nan_count} NaN values'
                    })
                
                if np.isinf(data).any():
                    inf_count = np.isinf(data).sum()
                    issues.append({
                        'patient': patient_id,
                        'modality': modality,
                        'issue': f'Contains {inf_count} Inf values'
                    })
            except Exception:
                pass
        
        return issues
    
    def _check_missing_data(self, patient_dir, patient_id):
        """Check for missing modalities"""
        issues = []
        
        for modality in self.modalities:
            files = list(patient_dir.glob(f"*{modality}.nii*"))
            if not files:
                issues.append({
                    'patient': patient_id,
                    'modality': modality,
                    'issue': 'Modality file missing'
                })
        
        return issues
    
    def check_spatial_alignment(self, n_samples=20):
        """Check if modalities are spatially aligned"""
        print("\nChecking spatial alignment...")
        
        patient_dirs = sorted(list(self.images_dir.glob("BraTS20_Training_*")))[:n_samples]
        alignment_issues = []
        
        for patient_dir in tqdm(patient_dirs, desc="Checking alignment"):
            patient_id = patient_dir.name
            
            # Load all modalities
            affines = {}
            for modality in self.modalities:
                try:
                    file_path = list(patient_dir.glob(f"*{modality}.nii*"))[0]
                    img = nib.load(file_path)
                    affines[modality] = img.affine
                except Exception:
                    continue
            
            # Compare affine matrices
            if len(affines) >= 2:
                reference_affine = affines[self.modalities[0]]
                for modality, affine in affines.items():
                    if not np.allclose(reference_affine, affine, atol=1e-3):
                        alignment_issues.append({
                            'patient': patient_id,
                            'issue': f'Misaligned affine for {modality}'
                        })
        
        return alignment_issues