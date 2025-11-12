"""
Data Verification Script
Checks integrity and completeness of organized dataset
"""

import nibabel as nib
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json

class DataVerifier:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "raw" / "images"
        self.labels_dir = self.data_dir / "raw" / "labels"
        self.modalities = ['flair', 't1', 't1ce', 't2']
        
    def verify_dataset(self):
        """Run all verification checks"""
        print("Starting dataset verification...\n")
        
        issues = []
        
        # Check 1: Directory structure
        print("Check 1: Directory structure...")
        if not self.images_dir.exists():
            issues.append("Images directory not found")
        if not self.labels_dir.exists():
            issues.append("Labels directory not found")
        
        # Check 2: Patient completeness
        print("Check 2: Checking patient completeness...")
        completeness_issues = self._check_completeness()
        issues.extend(completeness_issues)
        
        # Check 3: File integrity
        print("Check 3: Checking file integrity (sampling)...")
        integrity_issues = self._check_file_integrity()
        issues.extend(integrity_issues)
        
        # Check 4: Data dimensions
        print("Check 4: Checking data dimensions...")
        dimension_issues = self._check_dimensions()
        issues.extend(dimension_issues)
        
        # Generate report
        self._generate_report(issues)
        
    def _check_completeness(self):
        """Check if all patients have all required modalities"""
        issues = []
        patient_dirs = sorted(list(self.images_dir.glob("BraTS20_Training_*")))
        
        for patient_dir in tqdm(patient_dirs, desc="Checking patients"):
            patient_id = patient_dir.name
            
            # Check each modality
            for mod in self.modalities:
                pattern = f"*{mod}.nii*"
                files = list(patient_dir.glob(pattern))
                if not files:
                    issues.append(f"{patient_id}: Missing {mod} modality")
            
            # Check segmentation
            label_dir = self.labels_dir / patient_id
            if not label_dir.exists():
                issues.append(f"{patient_id}: Missing label directory")
            else:
                seg_files = list(label_dir.glob("*seg.nii*"))
                if not seg_files:
                    issues.append(f"{patient_id}: Missing segmentation file")
        
        return issues
    
    def _check_file_integrity(self, sample_size=10):
        """Check if files can be loaded (sample check)"""
        issues = []
        patient_dirs = sorted(list(self.images_dir.glob("BraTS20_Training_*")))
        
        # Sample random patients
        import random
        sample_patients = random.sample(patient_dirs, min(sample_size, len(patient_dirs)))
        
        for patient_dir in tqdm(sample_patients, desc="Checking integrity"):
            patient_id = patient_dir.name
            files = list(patient_dir.glob("*.nii*"))
            
            for file_path in files:
                try:
                    img = nib.load(file_path)
                    data = img.get_fdata()
                    if data.size == 0:
                        issues.append(f"{patient_id}/{file_path.name}: Empty file")
                except Exception as e:
                    issues.append(f"{patient_id}/{file_path.name}: Corrupted - {str(e)}")
        
        return issues
    
    def _check_dimensions(self, sample_size=10):
        """Check if all images have consistent dimensions"""
        issues = []
        patient_dirs = sorted(list(self.images_dir.glob("BraTS20_Training_*")))
        
        expected_shape = (240, 240, 155)  # BraTS standard
        
        # Sample patients
        import random
        sample_patients = random.sample(patient_dirs, min(sample_size, len(patient_dirs)))
        
        for patient_dir in tqdm(sample_patients, desc="Checking dimensions"):
            patient_id = patient_dir.name
            files = list(patient_dir.glob("*.nii*"))
            
            for file_path in files:
                try:
                    img = nib.load(file_path)
                    shape = img.shape
                    if shape != expected_shape:
                        issues.append(
                            f"{patient_id}/{file_path.name}: "
                            f"Unexpected shape {shape}, expected {expected_shape}"
                        )
                except Exception as e:
                    pass  # Already caught in integrity check
        
        return issues
    
    def _generate_report(self, issues):
        """Generate verification report"""
        print("\n" + "="*50)
        print("VERIFICATION REPORT")
        print("="*50)
        
        if not issues:
            print("✓ All checks passed! Dataset is complete and valid.")
        else:
            print(f"✗ Found {len(issues)} issues:\n")
            for issue in issues[:20]:  # Show first 20 issues
                print(f"  - {issue}")
            if len(issues) > 20:
                print(f"  ... and {len(issues) - 20} more issues")
        
        # Save report to file
        report_path = self.data_dir / "verification_report.txt"
        with open(report_path, 'w') as f:
            f.write("VERIFICATION REPORT\n")
            f.write("="*50 + "\n\n")
            if issues:
                for issue in issues:
                    f.write(f"{issue}\n")
            else:
                f.write("All checks passed!\n")
        
        print(f"\nReport saved to: {report_path}")
        print("="*50 + "\n")


def main():
    DATA_DIR = "data/organized"
    
    verifier = DataVerifier(DATA_DIR)
    verifier.verify_dataset()


if __name__ == "__main__":
    main()