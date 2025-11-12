"""
Verify spatial alignment of multi-modal MRI scans
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Dict, List, Tuple
from .nifti_loader import NIfTILoader

class AlignmentChecker:
    """
    Check spatial alignment across modalities
    BraTS data is pre-registered, but verification is good practice
    """
    
    def __init__(self, tolerance: float = 1e-3):
        """
        Args:
            tolerance: Maximum allowed difference in affine matrices
        """
        self.tolerance = tolerance
        self.loader = NIfTILoader()
        self.modalities = ['flair', 't1', 't1ce', 't2']
    
    def check_patient_alignment(self, patient_dir: Path) -> Dict:
        """
        Check if all modalities for a patient are aligned
        
        Args:
            patient_dir: Directory with patient's NIfTI files
            
        Returns:
            Dictionary with alignment status and details
        """
        # Load all modality images
        modality_imgs = {}
        for modality in self.modalities:
            files = list(patient_dir.glob(f"*{modality}.nii*"))
            if files:
                _, img = self.loader.load_volume(files[0])
                modality_imgs[modality] = img
        
        if len(modality_imgs) < 2:
            return {'aligned': True, 'reason': 'Insufficient modalities to check'}
        
        # Use first modality as reference
        reference_modality = list(modality_imgs.keys())[0]
        reference_img = modality_imgs[reference_modality]
        
        alignment_results = {
            'aligned': True,
            'reference': reference_modality,
            'checks': {}
        }
        
        for modality, img in modality_imgs.items():
            if modality == reference_modality:
                continue
            
            # Check 1: Shape match
            shape_match = img.shape == reference_img.shape
            
            # Check 2: Affine matrix match
            affine_match = np.allclose(
                img.affine, 
                reference_img.affine, 
                atol=self.tolerance
            )
            
            # Check 3: Voxel spacing match
            voxel_match = np.allclose(
                img.header.get_zooms(),
                reference_img.header.get_zooms(),
                atol=self.tolerance
            )
            
            # Check 4: Orientation match
            orientation_match = (
                nib.aff2axcodes(img.affine) == 
                nib.aff2axcodes(reference_img.affine)
            )
            
            modality_aligned = all([
                shape_match, 
                affine_match, 
                voxel_match, 
                orientation_match
            ])
            
            alignment_results['checks'][modality] = {
                'aligned': modality_aligned,
                'shape_match': shape_match,
                'affine_match': affine_match,
                'voxel_match': voxel_match,
                'orientation_match': orientation_match,
                'shape': img.shape,
                'voxel_spacing': img.header.get_zooms()
            }
            
            if not modality_aligned:
                alignment_results['aligned'] = False
        
        return alignment_results
    
    def verify_dataset_alignment(
        self, 
        images_dir: Path, 
        n_samples: int = 50
    ) -> Dict:
        """
        Verify alignment across multiple patients
        
        Args:
            images_dir: Directory containing patient folders
            n_samples: Number of patients to check
            
        Returns:
            Summary of alignment verification
        """
        patient_dirs = sorted(list(images_dir.glob("BraTS20_Training_*")))[:n_samples]
        
        results = {
            'total_checked': len(patient_dirs),
            'fully_aligned': 0,
            'misaligned_patients': [],
            'common_issues': {
                'shape_mismatch': 0,
                'affine_mismatch': 0,
                'voxel_mismatch': 0,
                'orientation_mismatch': 0
            }
        }
        
        print(f"Checking alignment for {len(patient_dirs)} patients...")
        
        for patient_dir in patient_dirs:
            patient_id = patient_dir.name
            alignment = self.check_patient_alignment(patient_dir)
            
            if alignment['aligned']:
                results['fully_aligned'] += 1
            else:
                results['misaligned_patients'].append(patient_id)
                
                # Track specific issues
                for modality, checks in alignment['checks'].items():
                    if not checks['shape_match']:
                        results['common_issues']['shape_mismatch'] += 1
                    if not checks['affine_match']:
                        results['common_issues']['affine_mismatch'] += 1
                    if not checks['voxel_match']:
                        results['common_issues']['voxel_mismatch'] += 1
                    if not checks['orientation_match']:
                        results['common_issues']['orientation_mismatch'] += 1
        
        return results
    
    def get_alignment_summary(self, results: Dict) -> str:
        """Generate human-readable summary"""
        summary = f"""
        Alignment Verification Summary
        {'='*50}
        Total patients checked: {results['total_checked']}
        Fully aligned: {results['fully_aligned']} ({results['fully_aligned']/results['total_checked']*100:.1f}%)
        Misaligned: {len(results['misaligned_patients'])}
        
        Common Issues:
        - Shape mismatches: {results['common_issues']['shape_mismatch']}
        - Affine mismatches: {results['common_issues']['affine_mismatch']}
        - Voxel spacing mismatches: {results['common_issues']['voxel_mismatch']}
        - Orientation mismatches: {results['common_issues']['orientation_mismatch']}
        """
        
        if results['misaligned_patients']:
            summary += f"\n        Misaligned patients: {results['misaligned_patients'][:5]}"
            if len(results['misaligned_patients']) > 5:
                summary += f" ... and {len(results['misaligned_patients']) - 5} more"
        
        return summary