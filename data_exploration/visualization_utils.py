"""
Visualization utilities for medical imaging data
"""

import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
from pathlib import Path

class MedicalImageVisualizer:
    def __init__(self):
        self.modalities = ['flair', 't1', 't1ce', 't2']
        
    def plot_multi_modality(self, patient_dir, slice_idx=None, save_path=None):
        """Plot all modalities for a patient"""
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        for idx, modality in enumerate(self.modalities):
            # Load modality
            file_path = list(patient_dir.glob(f"*{modality}.nii*"))[0]
            img = nib.load(file_path)
            data = img.get_fdata()
            
            # Use middle slice if not specified
            if slice_idx is None:
                slice_idx = data.shape[2] // 2
            
            # Plot
            axes[idx].imshow(data[:, :, slice_idx], cmap='gray')
            axes[idx].set_title(f'{modality.upper()}', fontsize=14, fontweight='bold')
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_slice_progression(self, nii_file, n_slices=8, save_path=None):
        """Plot progression through volume slices"""
        img = nib.load(nii_file)
        data = img.get_fdata()
        
        # Select evenly spaced slices
        total_slices = data.shape[2]
        slice_indices = np.linspace(20, total_slices-20, n_slices, dtype=int)
        
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        
        for idx, slice_idx in enumerate(slice_indices):
            axes[idx].imshow(data[:, :, slice_idx], cmap='gray')
            axes[idx].set_title(f'Slice {slice_idx}', fontsize=10)
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_with_segmentation(self, image_file, seg_file, slice_idx=None, save_path=None):
        """Plot image with segmentation overlay"""
        # Load image
        img = nib.load(image_file)
        img_data = img.get_fdata()
        
        # Load segmentation
        seg = nib.load(seg_file)
        seg_data = seg.get_fdata()
        
        if slice_idx is None:
            slice_idx = img_data.shape[2] // 2
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(img_data[:, :, slice_idx], cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Segmentation mask
        axes[1].imshow(seg_data[:, :, slice_idx], cmap='jet')
        axes[1].set_title('Segmentation Mask')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(img_data[:, :, slice_idx], cmap='gray')
        mask = np.ma.masked_where(seg_data[:, :, slice_idx] == 0, seg_data[:, :, slice_idx])
        axes[2].imshow(mask, cmap='jet', alpha=0.5)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig