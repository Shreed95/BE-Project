"""
Adaptive fusion with learned weighting network

Key innovation: Let a neural network learn the optimal fusion strategy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveFusionNetwork(nn.Module):
    """
    Learnable fusion network
    
    Simple explanation:
    Instead of fixed formula (weight = uncertainty),
    use a small network that LEARNS the best fusion strategy
    
    Inputs:
    - Uncertainty maps
    - Features from both branches
    - Image characteristics
    
    Output:
    - Spatial weight map (how much to use each branch at each location)
    """
    
    def __init__(
        self,
        feature_channels: int = 64,
        hidden_channels: int = 32
    ):
        super().__init__()
        
        # Feature extraction from both branches
        self.diffusion_feature_extractor = nn.Sequential(
            nn.Conv3d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, feature_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        self.gan_feature_extractor = nn.Sequential(
            nn.Conv3d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, feature_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # Fusion weight predictor
        # Input: diffusion features + gan features + uncertainty
        input_channels = feature_channels * 2 + 1
        
        self.weight_predictor = nn.Sequential(
            nn.Conv3d(input_channels, hidden_channels, 3, padding=1),
            nn.InstanceNorm3d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_channels, hidden_channels, 3, padding=1),
            nn.InstanceNorm3d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_channels, 1, 1),
            nn.Sigmoid()  # Output weight in [0, 1]
        )
    
    def forward(self, diffusion_out, gan_out, uncertainty):
        """
        Adaptive fusion with learned weights
        
        Args:
            diffusion_out: Output from diffusion branch [B, 1, D, H, W]
            gan_out: Output from GAN branch [B, 1, D, H, W]
            uncertainty: Uncertainty map [B, 1, D, H, W]
            
        Returns:
            fused: Fused output [B, 1, D, H, W]
            fusion_weights: Weight map used [B, 1, D, H, W]
        """
        # Extract features from both outputs
        diffusion_features = self.diffusion_feature_extractor(diffusion_out)
        gan_features = self.gan_feature_extractor(gan_out)
        
        # Concatenate all information
        combined = torch.cat([
            diffusion_features,
            gan_features,
            uncertainty
        ], dim=1)
        
        # Predict fusion weights
        fusion_weights = self.weight_predictor(combined)
        
        # Apply weighted fusion
        fused = fusion_weights * diffusion_out + (1 - fusion_weights) * gan_out
        
        return fused, fusion_weights


class AttentionBasedFusion(nn.Module):
    """
    Attention-based fusion mechanism
    
    Simple explanation:
    Use attention to decide which branch to focus on at each location
    
    Like having an expert that looks at both outputs and says:
    "At this pixel, trust Diffusion more"
    "At that pixel, trust GAN more"
    """
    
    def __init__(self, channels: int = 64):
        super().__init__()
        
        # Query: What do we want to focus on?
        self.query = nn.Conv3d(1, channels, 1)
        
        # Key: What information is available?
        self.key_diffusion = nn.Conv3d(1, channels, 1)
        self.key_gan = nn.Conv3d(1, channels, 1)
        
        # Value: The actual outputs
        self.value_diffusion = nn.Conv3d(1, channels, 1)
        self.value_gan = nn.Conv3d(1, channels, 1)
        
        # Output projection
        self.out_proj = nn.Conv3d(channels, 1, 1)
        
        self.scale = channels ** -0.5
    
    def forward(self, diffusion_out, gan_out, uncertainty):
        """
        Attention-based fusion
        
        Args:
            diffusion_out: Diffusion branch output
            gan_out: GAN branch output
            uncertainty: Uncertainty map (used as query)
            
        Returns:
            fused: Attention-fused output
            attention_weights: Where model focused
        """
        B, C, D, H, W = diffusion_out.shape
        
        # Compute query from uncertainty
        q = self.query(uncertainty)  # [B, channels, D, H, W]
        q = q.view(B, -1, D * H * W).permute(0, 2, 1)  # [B, DHW, channels]
        
        # Compute keys from both outputs
        k_diff = self.key_diffusion(diffusion_out)
        k_diff = k_diff.view(B, -1, D * H * W).permute(0, 2, 1)
        
        k_gan = self.key_gan(gan_out)
        k_gan = k_gan.view(B, -1, D * H * W).permute(0, 2, 1)
        
        # Stack keys: [B, DHW, 2*channels]
        k = torch.cat([k_diff, k_gan], dim=2)
        
        # Compute values
        v_diff = self.value_diffusion(diffusion_out)
        v_diff = v_diff.view(B, -1, D * H * W).permute(0, 2, 1)
        
        v_gan = self.value_gan(gan_out)
        v_gan = v_gan.view(B, -1, D * H * W).permute(0, 2, 1)
        
        # Stack values
        v = torch.cat([v_diff, v_gan], dim=2)
        
        # Attention scores
        attn = torch.bmm(q, k.transpose(1, 2)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        # Apply attention
        out = torch.bmm(attn, v)
        
        # Reshape back
        out = out.permute(0, 2, 1).view(B, -1, D, H, W)
        out = self.out_proj(out)
        
        return out, attn


class FeatureBasedFusion(nn.Module):
    """
    Feature-level fusion
    
    Simple explanation:
    Instead of fusing final outputs, fuse intermediate features
    Allows more sophisticated combination
    """
    
    def __init__(self, feature_channels: int = 64):
        super().__init__()
        
        # Feature extractors
        self.feature_net = nn.Sequential(
            nn.Conv3d(2, 64, 3, padding=1),  # 2 = diffusion + gan
            nn.ReLU(inplace=True),
            nn.Conv3d(64, feature_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # Feature fusion with uncertainty guidance
        self.fusion_net = nn.Sequential(
            nn.Conv3d(feature_channels + 1, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 1, 1)
        )
    
    def forward(self, diffusion_out, gan_out, uncertainty):
        """
        Feature-level fusion
        
        Args:
            diffusion_out: Diffusion output
            gan_out: GAN output
            uncertainty: Uncertainty map
            
        Returns:
            fused: Fused output
        """
        # Concatenate outputs
        combined = torch.cat([diffusion_out, gan_out], dim=1)
        
        # Extract features
        features = self.feature_net(combined)
        
        # Fuse with uncertainty guidance
        features_with_uncertainty = torch.cat([features, uncertainty], dim=1)
        fused = self.fusion_net(features_with_uncertainty)
        
        return fused


# Simplified 2D version for testing
class AdaptiveFusionNetwork2D(nn.Module):
    """2D adaptive fusion for testing"""
    
    def __init__(self):
        super().__init__()
        
        # Simple fusion network
        self.fusion_net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),  # 3 = diffusion + gan + uncertainty
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, diffusion_out, gan_out, uncertainty):
        """Predict fusion weights"""
        # Combine inputs
        combined = torch.cat([diffusion_out, gan_out, uncertainty], dim=1)
        
        # Predict weights
        weights = self.fusion_net(combined)
        
        # Fuse
        fused = weights * diffusion_out + (1 - weights) * gan_out
        
        return fused, weights