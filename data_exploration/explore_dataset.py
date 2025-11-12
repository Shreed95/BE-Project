"""
Main data exploration script
"""

import json
from pathlib import Path
import numpy as np
from intensity_analysis import IntensityAnalyzer
from visualization_utils import MedicalImageVisualizer

class DatasetExplorer:
    def __init__(self, data_dir, output_dir):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.images_dir = self.data_dir / "raw" / "images"
        self.labels_dir = self.data_dir / "raw" / "labels"
        
        self.visualizer = MedicalImageVisualizer()
        self.analyzer = IntensityAnalyzer(data_dir)
    
    def run_full_exploration(self):
        """Run complete exploration pipeline"""
        print("="*60)
        print("STARTING DATASET EXPLORATION")
        print("="*60 + "\n")
        
        # 1. Basic statistics
        self._print_basic_stats()
        
        # 2. Intensity analysis
        print("\n--- Intensity Analysis ---")
        summary, stats = self.analyzer.analyze_intensity_ranges(n_samples=50)
        self._save_intensity_summary(summary)
        self._print_intensity_summary(summary)
        
        # 3. Plot intensity distributions
        print("\n--- Generating Intensity Distribution Plots ---")
        self.analyzer.plot_intensity_distributions(
            n_samples=30,
            save_path=self.output_dir / "intensity_distributions.png"
        )
        print("Saved: intensity_distributions.png")
        
        # 4. Segmentation analysis
        print("\n--- Segmentation Analysis ---")
        class_counts, tumor_volumes = self.analyzer.analyze_segmentation_distribution(n_samples=100)
        self._print_segmentation_stats(class_counts, tumor_volumes)
        
        self.analyzer.plot_segmentation_stats(
            class_counts, tumor_volumes,
            save_path=self.output_dir / "segmentation_stats.png"
        )
        print("Saved: segmentation_stats.png")
        
        # 5. Visualize sample patients
        print("\n--- Generating Sample Visualizations ---")
        self._visualize_samples(n_samples=5)
        
        print("\n" + "="*60)
        print("EXPLORATION COMPLETE")
        print(f"Results saved to: {self.output_dir}")
        print("="*60)
    
    def _print_basic_stats(self):
        """Print basic dataset statistics"""
        patient_dirs = list(self.images_dir.glob("BraTS20_Training_*"))
        
        print("--- Basic Dataset Statistics ---")
        print(f"Total patients: {len(patient_dirs)}")
        print(f"Modalities per patient: 4 (FLAIR, T1, T1ce, T2)")
        print(f"Image dimensions: 240 x 240 x 155")
        print(f"Segmentation classes: 4 (0=background, 1=NCR/NET, 2=edema, 4=enhancing)")
    
    def _print_intensity_summary(self, summary):
        """Print intensity statistics"""
        print("\nIntensity Ranges (from non-zero voxels):")
        for modality, stats in summary.items():
            print(f"\n{modality.upper()}:")
            print(f"  Min range: [{stats['min_range'][0]:.2f}, {stats['min_range'][1]:.2f}]")
            print(f"  Max range: [{stats['max_range'][0]:.2f}, {stats['max_range'][1]:.2f}]")
            print(f"  Avg mean: {stats['mean_avg']:.2f}")
            print(f"  Avg std: {stats['std_avg']:.2f}")
    
    def _save_intensity_summary(self, summary):
        """Save intensity statistics to JSON"""
        output_file = self.output_dir / "intensity_statistics.json"
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"Saved: intensity_statistics.json")
    
    def _print_segmentation_stats(self, class_counts, tumor_volumes):
        """Print segmentation statistics"""
        total_voxels = sum(class_counts.values())
        
        print("\nSegmentation Class Distribution:")
        print(f"  Background (0): {class_counts[0]:,} voxels ({class_counts[0]/total_voxels*100:.1f}%)")
        print(f"  NCR/NET (1): {class_counts[1]:,} voxels ({class_counts[1]/total_voxels*100:.1f}%)")
        print(f"  Edema (2): {class_counts[2]:,} voxels ({class_counts[2]/total_voxels*100:.1f}%)")
        print(f"  Enhancing (4): {class_counts[4]:,} voxels ({class_counts[4]/total_voxels*100:.1f}%)")
        
        print("\nTumor Volume Statistics:")
        print(f"  Mean: {np.mean(tumor_volumes):,.0f} voxels")
        print(f"  Median: {np.median(tumor_volumes):,.0f} voxels")
        print(f"  Min: {np.min(tumor_volumes):,.0f} voxels")
        print(f"  Max: {np.max(tumor_volumes):,.0f} voxels")
    
    def _visualize_samples(self, n_samples=5):
        """Generate visualizations for sample patients"""
        patient_dirs = sorted(list(self.images_dir.glob("BraTS20_Training_*")))[:n_samples]
        
        for patient_dir in patient_dirs:
            patient_id = patient_dir.name
            
            # Multi-modality plot
            self.visualizer.plot_multi_modality(
                patient_dir,
                save_path=self.output_dir / f"{patient_id}_modalities.png"
            )
            
            # Plot with segmentation
            t1ce_file = list(patient_dir.glob("*t1ce.nii*"))[0]
            seg_file = list((self.labels_dir / patient_id).glob("*seg.nii*"))[0]
            
            self.visualizer.plot_with_segmentation(
                t1ce_file, seg_file,
                save_path=self.output_dir / f"{patient_id}_segmentation.png"
            )
        
        print(f"Generated visualizations for {n_samples} sample patients")


def main():
    DATA_DIR = "data/organized"
    OUTPUT_DIR = "experiments/exploration"
    
    explorer = DatasetExplorer(DATA_DIR, OUTPUT_DIR)
    explorer.run_full_exploration()


if __name__ == "__main__":
    main()