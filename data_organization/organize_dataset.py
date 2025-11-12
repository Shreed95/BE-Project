"""
Dataset Organization Script for BraTS 2020
Organizes downloaded data into structured format
"""

import os
import shutil
from pathlib import Path
import glob
from tqdm import tqdm

class BraTSOrganizer:
    def __init__(self, source_dir, target_dir):
        """
        Args:
            source_dir: Path to downloaded BraTS data
            target_dir: Path where organized data will be stored
        """
        self.source_dir = Path(source_dir)
        self.target_dir = Path(target_dir)
        self.modalities = ['flair', 't1', 't1ce', 't2', 'seg']
        
    def organize_dataset(self):
        """Main organization function"""
        print("Starting dataset organization...")
        
        # Create target directory structure
        self._create_directory_structure()
        
        # Find all patient folders
        patient_folders = self._find_patient_folders()
        print(f"Found {len(patient_folders)} patients")
        
        # Organize each patient's data
        for patient_folder in tqdm(patient_folders, desc="Organizing patients"):
            self._organize_patient(patient_folder)
        
        print("Organization complete!")
        
    def _create_directory_structure(self):
        """Create organized directory structure"""
        dirs_to_create = [
            self.target_dir / "raw" / "images",
            self.target_dir / "raw" / "labels",
            self.target_dir / "processed",
            self.target_dir / "splits"
        ]
        
        for dir_path in dirs_to_create:
            dir_path.mkdir(parents=True, exist_ok=True)
        print(f"Created directory structure at {self.target_dir}")
    
    def _find_patient_folders(self):
        """Find all patient folders in source directory"""
        # BraTS data is typically in: BraTS20_Training_XXX format
        pattern = str(self.source_dir / "BraTS20_Training_*")
        patient_folders = glob.glob(pattern)
        
        # If not found, try alternative structure
        if not patient_folders:
            pattern = str(self.source_dir / "**" / "BraTS20_Training_*")
            patient_folders = glob.glob(pattern, recursive=True)
        
        return sorted([Path(p) for p in patient_folders])
    
    def _organize_patient(self, patient_folder):
        """Organize a single patient's data"""
        patient_id = patient_folder.name  # e.g., BraTS20_Training_001
        
        # Find all files for this patient
        patient_files = list(patient_folder.glob("*.nii"))
        
        for file_path in patient_files:
            filename = file_path.name
            
            # Determine modality
            if '_seg.nii' in filename:
                # This is segmentation mask
                target_dir = self.target_dir / "raw" / "labels" / patient_id
                target_dir.mkdir(parents=True, exist_ok=True)
                target_file = target_dir / filename
            else:
                # This is image modality
                target_dir = self.target_dir / "raw" / "images" / patient_id
                target_dir.mkdir(parents=True, exist_ok=True)
                target_file = target_dir / filename
            
            # Copy file (use symlink for large datasets to save space)
            if not target_file.exists():
                shutil.copy2(file_path, target_file)
    
    def generate_summary(self):
        """Generate summary of organized dataset"""
        images_dir = self.target_dir / "raw" / "images"
        labels_dir = self.target_dir / "raw" / "labels"
        
        patient_dirs = sorted(list(images_dir.glob("BraTS20_Training_*")))
        
        print("\n" + "="*50)
        print("DATASET ORGANIZATION SUMMARY")
        print("="*50)
        print(f"Total patients: {len(patient_dirs)}")
        
        # Check first patient for structure verification
        if patient_dirs:
            first_patient = patient_dirs[0]
            files = sorted(list(first_patient.glob("*.nii")))
            print(f"\nFiles per patient (example: {first_patient.name}):")
            for f in files:
                print(f"  - {f.name}")
        
        # Count files per modality
        modality_counts = {mod: 0 for mod in self.modalities}
        for patient_dir in patient_dirs:
            for mod in self.modalities:
                pattern = f"*{mod}.nii*"
                if list(patient_dir.glob(pattern)):
                    modality_counts[mod] += 1
        
        print("\nModality counts:")
        for mod, count in modality_counts.items():
            print(f"  {mod}: {count} patients")
        
        print("="*50 + "\n")


def main():
    # Configuration
    SOURCE_DIR = "data/archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"
    TARGET_DIR = "data/organized"
    
    # Initialize organizer
    organizer = BraTSOrganizer(SOURCE_DIR, TARGET_DIR)
    
    # Run organization
    organizer.organize_dataset()
    
    # Generate summary
    organizer.generate_summary()


if __name__ == "__main__":
    main()