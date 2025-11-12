"""
Spatial preservation mechanisms for STABLE

Goal: Keep anatomical structures in correct positions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class EdgeDetector(nn.Module):
    """
    Detect edges (anatomical boundaries)
    
    Simple explanation:
    Finds places where intensity changes rapidly
    (e.g., tumor boundary, ventricle edges)
    
    Uses Sobel filters (standard edge detection)
    """
    
    def __init__(self):
        super().__init__()
        
        # Sobel filter for edge detection
        sobel_x = torch.tensor([
            [[-1, 0, 1],
             [-2, 0, 2],
             [-1, 0, 1]]
        ], dtype=torch.float32)
        
        sobel_y = torch.tensor([
            [[-1, -2, -1],
             [ 0,  0,  0],
             [ 1,  2,  1]]
        ], dtype=torch.float32)
        
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
    
    def forward(self, x):
        """
        Detect edges in 2D slice
        
        Args:
            x: Image [B, C, H, W]
            
        Returns:
            Edge map [B, C, H, W]
        """
        # Convert to grayscale if needed
        if x.shape[1] > 1:
            x = x.mean(dim=1, keepdim=True)
        
        # Apply Sobel filters
        edges_x = F.conv2d(x, self.sobel_x, padding=1)
        edges_y = F.conv2d(x, self.sobel_y, padding=1)
        
        # Combine gradients
        edges = torch.sqrt(edges_x ** 2 + edges_y ** 2)
        
        return edges


class LandmarkDetector(nn.Module):
    """
    Detect anatomical landmarks (keypoints)
    
    Simple explanation:
    Finds important points like:
    - Ventricle corners
    - Tumor center
    - Brain outline points
    
    Uses Harris corner detection or learned features
    """
    
    def __init__(self, num_landmarks: int = 10):
        super().__init__()
        
        self.num_landmarks = num_landmarks
        
        # Simple CNN to detect salient points
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),  # Heatmap of landmark probability
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """
        Detect landmarks
        
        Args:
            x: Image [B, C, H, W]
            
        Returns:
            Landmark heatmap [B, 1, H, W]
            Landmark coordinates [B, num_landmarks, 2]
        """
        # Convert to grayscale
        if x.shape[1] > 1:
            x = x.mean(dim=1, keepdim=True)
        
        # Get landmark probability heatmap
        heatmap = self.feature_extractor(x)
        
        # Extract top-k landmark positions
        B, _, H, W = heatmap.shape
        heatmap_flat = heatmap.view(B, -1)
        
        # Get top-k values and indices
        top_values, top_indices = torch.topk(heatmap_flat, self.num_landmarks, dim=1)
        
        # Convert to (x, y) coordinates
        landmarks = torch.zeros(B, self.num_landmarks, 2, device=x.device)
        landmarks[:, :, 0] = top_indices % W  # x coordinate
        landmarks[:, :, 1] = top_indices // W  # y coordinate
        
        return heatmap, landmarks


class SpatialAttentionModule(nn.Module):
    """
    Spatial attention to focus on anatomical structures
    
    Simple explanation:
    Creates a map showing "where to pay attention"
    (e.g., high attention on tumor, low on background)
    """
    
    def __init__(self, channels: int):
        super().__init__()
        
        self.conv1 = nn.Conv3d(channels, channels // 8, 1)
        self.conv2 = nn.Conv3d(channels // 8, 1, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        Compute spatial attention
        
        Args:
            x: Features [B, C, D, H, W]
            
        Returns:
            Attended features [B, C, D, H, W]
            Attention map [B, 1, D, H, W]
        """
        # Compute attention map
        attn = self.conv1(x)
        attn = F.relu(attn, inplace=True)
        attn = self.conv2(attn)
        attn = self.sigmoid(attn)
        
        # Apply attention
        out = x * attn
        
        return out, attn


class SpatialPreservationLoss(nn.Module):
    """
    Loss functions for spatial preservation
    
    Components:
    1. Edge consistency: Edges should be in same places
    2. Landmark consistency: Keypoints shouldn't move
    """
    
    def __init__(
        self,
        edge_weight: float = 1.0,
        landmark_weight: float = 1.0
    ):
        super().__init__()
        
        self.edge_weight = edge_weight
        self.landmark_weight = landmark_weight
        
        self.edge_detector = EdgeDetector()
        self.landmark_detector = LandmarkDetector()
    
    def edge_consistency_loss(self, source, generated):
        """
        Ensure edges are in same positions
        
        Args:
            source: Source image [B, C, H, W]
            generated: Generated image [B, C, H, W]
            
        Returns:
            Edge consistency loss
        """
        # Detect edges
        edges_source = self.edge_detector(source)
        edges_generated = self.edge_detector(generated)
        
        # Compare edge maps
        loss = F.l1_loss(edges_generated, edges_source)
        
        return loss
    
    def landmark_consistency_loss(self, source, generated):
        """
        Ensure landmarks don't move
        
        Args:
            source: Source image [B, C, H, W]
            generated: Generated image [B, C, H, W]
            
        Returns:
            Landmark consistency loss
        """
        # Detect landmarks
        _, landmarks_source = self.landmark_detector(source)
        _, landmarks_generated = self.landmark_detector(generated)
        
        # Compute distance between corresponding landmarks
        loss = F.mse_loss(landmarks_generated, landmarks_source)
        
        return loss
    
    def forward(self, source, generated):
        """
        Total spatial preservation loss
        
        Args:
            source: Source image
            generated: Generated image
            
        Returns:
            Total loss
        """
        edge_loss = self.edge_consistency_loss(source, generated)
        landmark_loss = self.landmark_consistency_loss(source, generated)
        
        total_loss = (
            self.edge_weight * edge_loss +
            self.landmark_weight * landmark_loss
        )
        
        return total_loss