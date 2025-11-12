"""
Create train/validation/test splits
"""

import json
from pathlib import Path
import random

class SplitCreator:
    def __init__(self, data_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "raw" / "images"
        self.splits_dir = self.data_dir / "splits"
        
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        
        # Validate ratios
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Split ratios must sum to 1.0"
    
    def create_splits(self, seed=42):
        """Create random splits"""
        print("Creating dataset splits...")
        
        # Get all patient IDs
        patient_dirs = sorted(list(self.images_dir.glob("BraTS20_Training_*")))
        patient_ids = [d.name for d in patient_dirs]
        
        print(f"Total patients: {len(patient_ids)}")
        
        # Shuffle with seed for reproducibility
        random.seed(seed)
        random.shuffle(patient_ids)
        
        # Calculate split indices
        n_total = len(patient_ids)
        n_train = int(n_total * self.train_ratio)
        n_val = int(n_total * self.val_ratio)
        
        # Create splits
        train_ids = patient_ids[:n_train]
        val_ids = patient_ids[n_train:n_train + n_val]
        test_ids = patient_ids[n_train + n_val:]
        
        print(f"Train: {len(train_ids)} patients ({self.train_ratio*100:.1f}%)")
        print(f"Val: {len(val_ids)} patients ({self.val_ratio*100:.1f}%)")
        print(f"Test: {len(test_ids)} patients ({self.test_ratio*100:.1f}%)")
        
        # Save splits
        self._save_splits(train_ids, val_ids, test_ids)
        
        return train_ids, val_ids, test_ids
    
    def _save_splits(self, train_ids, val_ids, test_ids):
        """Save splits to JSON files"""
        self.splits_dir.mkdir(parents=True, exist_ok=True)
        
        splits = {
            'train': train_ids,
            'val': val_ids,
            'test': test_ids
        }
        
        # Save combined splits
        splits_file = self.splits_dir / "splits.json"
        with open(splits_file, 'w') as f:
            json.dump(splits, f, indent=2)
        print(f"\nSplits saved to: {splits_file}")
        
        # Save individual split files
        for split_name, ids in splits.items():
            split_file = self.splits_dir / f"{split_name}.txt"
            with open(split_file, 'w') as f:
                f.write('\n'.join(ids))
        
        print("Individual split files saved.")


def main():
    DATA_DIR = "data/organized"
    
    # Create splits with 70/15/15 ratio
    splitter = SplitCreator(
        data_dir=DATA_DIR,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15
    )
    
    splitter.create_splits(seed=42)


if __name__ == "__main__":
    main()