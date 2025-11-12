"""
Intensity distribution and statistical analysis
"""

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import json

class IntensityAnalyzer:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "raw" / "images"
        self.labels_dir = self.data_dir / "raw" / "labels"
        self.modalities = ['flair', 't1', 't1ce', 't2']
    
    def analyze_intensity_ranges(self, n_samples=50):
        """Analyze intensity ranges across modalities"""
        print("Analyzing intensity distributions...")
        
        patient_dirs = sorted(list(self.images_dir.glob("BraTS20_Training_*")))[:n_samples]
        
        stats = {mod: {'min': [], 'max': [], 'mean': [], 'std': []} 
                 for mod in self.modalities}
        
        for patient_dir in tqdm(patient_dirs, desc="Processing patients"):
            for modality in self.modalities:
                file_path = list(patient_dir.glob(f"*{modality}.nii*"))[0]
                img = nib.load(file_path)
                data = img.get_fdata()
                
                # Only consider non-zero voxels (brain region)
                brain_data = data[data > 0]
                
                if len(brain_data) > 0:
                    stats[modality]['min'].append(brain_data.min())
                    stats[modality]['max'].append(brain_data.max())
                    stats[modality]['mean'].append(brain_data.mean())
                    stats[modality]['std'].append(brain_data.std())
        
        # Compute summary statistics
        summary = {}
        for modality in self.modalities:
            summary[modality] = {
                'min_range': [np.min(stats[modality]['min']), np.max(stats[modality]['min'])],
                'max_range': [np.min(stats[modality]['max']), np.max(stats[modality]['max'])],
                'mean_avg': np.mean(stats[modality]['mean']),
                'std_avg': np.mean(stats[modality]['std'])
            }
        
        return summary, stats
    
    def plot_intensity_distributions(self, n_samples=30, save_path=None):
        """Plot intensity histograms for each modality"""
        patient_dirs = sorted(list(self.images_dir.glob("BraTS20_Training_*")))[:n_samples]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, modality in enumerate(self.modalities):
            all_intensities = []
            
            for patient_dir in tqdm(patient_dirs, desc=f"Loading {modality}", leave=False):
                file_path = list(patient_dir.glob(f"*{modality}.nii*"))[0]
                img = nib.load(file_path)
                data = img.get_fdata()
                
                # Sample voxels to avoid memory issues
                brain_data = data[data > 0]
                if len(brain_data) > 10000:
                    brain_data = np.random.choice(brain_data, 10000, replace=False)
                
                all_intensities.extend(brain_data)
            
            # Plot histogram
            axes[idx].hist(all_intensities, bins=100, alpha=0.7, edgecolor='black')
            axes[idx].set_title(f'{modality.upper()} Intensity Distribution', 
                               fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Intensity Value')
            axes[idx].set_ylabel('Frequency')
            axes[idx].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def analyze_segmentation_distribution(self, n_samples=None):
        """Analyze tumor class distribution"""
        print("Analyzing segmentation distributions...")
        
        label_dirs = sorted(list(self.labels_dir.glob("BraTS20_Training_*")))
        if n_samples:
            label_dirs = label_dirs[:n_samples]
        
        class_counts = {0: 0, 1: 0, 2: 0, 4: 0}
        tumor_volumes = []
        
        for label_dir in tqdm(label_dirs, desc="Processing labels"):
            seg_file = list(label_dir.glob("*seg.nii*"))[0]
            seg = nib.load(seg_file)
            seg_data = seg.get_fdata()
            
            # Count each class
            unique, counts = np.unique(seg_data, return_counts=True)
            for val, count in zip(unique, counts):
                if val in class_counts:
                    class_counts[int(val)] += count
            
            # Calculate tumor volume (non-zero voxels)
            tumor_volume = np.sum(seg_data > 0)
            tumor_volumes.append(tumor_volume)
        
        return class_counts, tumor_volumes
    
    def plot_segmentation_stats(self, class_counts, tumor_volumes, save_path=None):
        """Plot segmentation statistics"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Class distribution
        labels = ['Background (0)', 'NCR/NET (1)', 'Edema (2)', 'Enhancing (4)']
        values = [class_counts[k] for k in [0, 1, 2, 4]]
        colors = ['gray', 'red', 'green', 'blue']
        
        axes[0].bar(labels, values, color=colors, alpha=0.7, edgecolor='black')
        axes[0].set_title('Voxel Count by Class', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Number of Voxels')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(alpha=0.3, axis='y')
        
        # Tumor volume distribution
        axes[1].hist(tumor_volumes, bins=50, alpha=0.7, edgecolor='black', color='purple')
        axes[1].set_title('Tumor Volume Distribution', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Tumor Volume (voxels)')
        axes[1].set_ylabel('Number of Patients')
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig