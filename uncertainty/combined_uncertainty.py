"""
Combine aleatoric and epistemic uncertainties
"""

import torch
import numpy as np
from typing import Tuple, Dict
import matplotlib.pyplot as plt

class CombinedUncertaintyEstimator:
    """
    Combine both types of uncertainty
    
    Simple formula:
    Total Uncertainty = Aleatoric + Epistemic
    
    Where:
    - Aleatoric = Data noise (irreducible)
    - Epistemic = Model confusion (reducible with more data)
    """
    
    def __init__(
        self,
        aleatoric_model=None,
        epistemic_model=None
    ):
        """
        Args:
            aleatoric_model: Model that predicts mean + variance
            epistemic_model: Model with MC dropout or ensemble
        """
        self.aleatoric_model = aleatoric_model
        self.epistemic_model = epistemic_model
    
    def estimate_combined_uncertainty(
        self,
        x: torch.Tensor,
        use_mc_dropout: bool = True,
        n_samples: int = 20
    ) -> Dict[str, torch.Tensor]:
        """
        Estimate all uncertainties
        
        Args:
            x: Input image [B, C, D, H, W]
            use_mc_dropout: Use MC dropout (vs ensemble)
            n_samples: Number of MC samples
            
        Returns:
            Dictionary with all uncertainty estimates
        """
        results = {}
        
        # 1. Aleatoric uncertainty
        if self.aleatoric_model is not None:
            mean_pred, aleatoric_std = self.aleatoric_model.predict_with_uncertainty(x)
            results['prediction'] = mean_pred
            results['aleatoric'] = aleatoric_std
        
        # 2. Epistemic uncertainty
        if self.epistemic_model is not None:
            if use_mc_dropout and hasattr(self.epistemic_model, 'mc_predict'):
                mean_pred, epistemic_std = self.epistemic_model.mc_predict(x, n_samples)
            elif hasattr(self.epistemic_model, 'ensemble_predict'):
                mean_pred, epistemic_std = self.epistemic_model.ensemble_predict(x)
            else:
                mean_pred = self.epistemic_model(x)
                epistemic_std = torch.zeros_like(mean_pred)
            
            if 'prediction' not in results:
                results['prediction'] = mean_pred
            results['epistemic'] = epistemic_std
        
        # 3. Combined uncertainty
        if 'aleatoric' in results and 'epistemic' in results:
            # Total uncertainty = sqrt(aleatoric² + epistemic²)
            total = torch.sqrt(
                results['aleatoric'] ** 2 + results['epistemic'] ** 2
            )
            results['total'] = total
        
        return results
    
    def normalize_uncertainty(
        self,
        uncertainty: torch.Tensor
    ) -> torch.Tensor:
        """
        Normalize uncertainty to [0, 1] range
        
        Args:
            uncertainty: Uncertainty map
            
        Returns:
            Normalized uncertainty
        """
        u_min = uncertainty.min()
        u_max = uncertainty.max()
        
        if u_max > u_min:
            normalized = (uncertainty - u_min) / (u_max - u_min)
        else:
            normalized = torch.zeros_like(uncertainty)
        
        return normalized
    
    def visualize_uncertainty(
        self,
        image: torch.Tensor,
        uncertainties: Dict[str, torch.Tensor],
        slice_idx: int = None,
        save_path: str = None
    ):
        """
        Visualize all types of uncertainty
        
        Args:
            image: Input image [B, C, D, H, W]
            uncertainties: Dict with uncertainty maps
            slice_idx: Which slice to visualize
            save_path: Optional path to save figure
        """
        # Extract slice
        if slice_idx is None:
            slice_idx = image.shape[3] // 2  # Middle slice
        
        # Convert to numpy
        image_slice = image[0, 0, :, :, slice_idx].cpu().numpy()
        
        # Number of uncertainty types to show
        uncertainty_types = ['aleatoric', 'epistemic', 'total']
        available_types = [t for t in uncertainty_types if t in uncertainties]
        n_plots = len(available_types) + 1  # +1 for image
        
        # Create figure
        fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5))
        
        # Plot image
        axes[0].imshow(image_slice, cmap='gray')
        axes[0].set_title('Input Image')
        axes[0].axis('off')
        
        # Plot each uncertainty type
        for idx, unc_type in enumerate(available_types, start=1):
            unc_map = uncertainties[unc_type][0, 0, :, :, slice_idx].cpu().numpy()
            
            # Normalize for visualization
            unc_normalized = (unc_map - unc_map.min()) / (unc_map.max() - unc_map.min() + 1e-8)
            
            im = axes[idx].imshow(unc_normalized, cmap='hot')
            axes[idx].set_title(f'{unc_type.capitalize()} Uncertainty')
            axes[idx].axis('off')
            plt.colorbar(im, ax=axes[idx], fraction=0.046)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
    
    def get_uncertainty_statistics(
        self,
        uncertainty: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute statistics of uncertainty map
        
        Args:
            uncertainty: Uncertainty tensor
            
        Returns:
            Dictionary with statistics
        """
        u_np = uncertainty.cpu().numpy().flatten()
        
        stats = {
            'mean': float(np.mean(u_np)),
            'std': float(np.std(u_np)),
            'min': float(np.min(u_np)),
            'max': float(np.max(u_np)),
            'median': float(np.median(u_np)),
            'q25': float(np.percentile(u_np, 25)),
            'q75': float(np.percentile(u_np, 75))
        }
        
        return stats