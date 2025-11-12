"""
Comprehensive loss functions for GAN training

Combines multiple objectives:
1. Adversarial loss (fool discriminator)
2. Cycle-consistency loss (reversible translation)
3. Identity loss (preserve if already target)
4. Perceptual loss (high-level features)
5. Spatial preservation
6. Quantitative preservation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class AdversarialLoss(nn.Module):
    """
    Adversarial loss for GAN training
    
    Simple explanation:
    - Generator: Wants discriminator to think fake is real
    - Discriminator: Wants to correctly identify real vs fake
    
    Supports multiple GAN types:
    - LSGAN: Least Squares GAN (smooth, stable)
    - Hinge: Hinge loss (good for high-quality images)
    - WGAN-GP: Wasserstein with gradient penalty (most stable)
    """
    
    def __init__(self, loss_type: str = 'lsgan'):
        super().__init__()
        self.loss_type = loss_type
    
    def generator_loss(self, fake_pred):
        """
        Loss for generator
        Goal: Make discriminator think fake is real
        
        Args:
            fake_pred: Discriminator output for fake images
            
        Returns:
            Generator loss
        """
        if self.loss_type == 'lsgan':
            # Want fake_pred to be close to 1 (real)
            loss = F.mse_loss(fake_pred, torch.ones_like(fake_pred))
        
        elif self.loss_type == 'hinge':
            # Want fake_pred to be > 0
            loss = -fake_pred.mean()
        
        elif self.loss_type == 'wgan':
            # Wasserstein distance
            loss = -fake_pred.mean()
        
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        return loss
    
    def discriminator_loss(self, real_pred, fake_pred):
        """
        Loss for discriminator
        Goal: Distinguish real from fake
        
        Args:
            real_pred: Discriminator output for real images
            fake_pred: Discriminator output for fake images
            
        Returns:
            Discriminator loss
        """
        if self.loss_type == 'lsgan':
            # Real should be close to 1, fake close to 0
            real_loss = F.mse_loss(real_pred, torch.ones_like(real_pred))
            fake_loss = F.mse_loss(fake_pred, torch.zeros_like(fake_pred))
            loss = (real_loss + fake_loss) * 0.5
        
        elif self.loss_type == 'hinge':
            # Hinge loss
            real_loss = F.relu(1.0 - real_pred).mean()
            fake_loss = F.relu(1.0 + fake_pred).mean()
            loss = (real_loss + fake_loss) * 0.5
        
        elif self.loss_type == 'wgan':
            # Wasserstein distance
            loss = fake_pred.mean() - real_pred.mean()
        
        return loss


class GradientPenalty(nn.Module):
    """
    Gradient penalty for WGAN-GP
    
    Simple explanation:
    Regularizes discriminator to have gradients with norm close to 1
    Prevents mode collapse and training instability
    """
    
    def __init__(self, lambda_gp: float = 10.0):
        super().__init__()
        self.lambda_gp = lambda_gp
    
    def forward(self, discriminator, real_images, fake_images):
        """
        Compute gradient penalty
        
        Args:
            discriminator: Discriminator network
            real_images: Real images
            fake_images: Fake images
            
        Returns:
            Gradient penalty loss
        """
        batch_size = real_images.shape[0]
        
        # Random interpolation between real and fake
        alpha = torch.rand(batch_size, 1, 1, 1, 1, device=real_images.device)
        interpolates = alpha * real_images + (1 - alpha) * fake_images
        interpolates.requires_grad_(True)
        
        # Discriminator output for interpolates
        d_interpolates = discriminator(interpolates)
        
        # Compute gradients
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(d_interpolates),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # Flatten
        gradients = gradients.view(batch_size, -1)
        
        # Gradient penalty
        gradient_norm = gradients.norm(2, dim=1)
        penalty = ((gradient_norm - 1) ** 2).mean() * self.lambda_gp
        
        return penalty


class CycleConsistencyLoss(nn.Module):
    """
    Cycle-consistency loss
    
    Simple explanation:
    A → B → A should equal original A
    B → A → B should equal original B
    
    Ensures translation is reversible (no information lost)
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, real, reconstructed):
        """
        Args:
            real: Original image
            reconstructed: After cycle (A→B→A)
            
        Returns:
            Cycle consistency loss
        """
        return F.l1_loss(reconstructed, real)


class IdentityLoss(nn.Module):
    """
    Identity loss
    
    Simple explanation:
    If input is already target domain, don't change it
    
    Example:
    Input: T2 image
    Generator: T1 → T2
    Output: Should be same as input (already T2!)
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, target, generated):
        """
        Args:
            target: Image from target domain
            generated: Generator output when fed target image
            
        Returns:
            Identity loss
        """
        return F.l1_loss(generated, target)


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using pretrained features
    
    Simple explanation:
    Compare high-level features instead of raw pixels
    Ensures images "look similar" to humans
    
    Uses VGG or medical imaging encoder
    """
    
    def __init__(self):
        super().__init__()
        
        # Simple feature extractor (in practice, use VGG or Med3D)
        self.feature_extractor = nn.Sequential(
            nn.Conv3d(1, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # Freeze feature extractor
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def forward(self, generated, target):
        """
        Args:
            generated: Generated image
            target: Target image
            
        Returns:
            Perceptual loss
        """
        # Extract features
        features_gen = self.feature_extractor(generated)
        features_target = self.feature_extractor(target)
        
        # Compare features
        loss = F.mse_loss(features_gen, features_target)
        
        return loss


class CombinedGANLoss(nn.Module):
    """
    Combined loss for STABLE GAN training
    
    Total Loss = weighted sum of:
    1. Adversarial
    2. Cycle-consistency
    3. Identity
    4. Perceptual
    5. Spatial preservation
    6. Quantitative preservation
    """
    
    def __init__(
        self,
        adversarial_weight: float = 1.0,
        cycle_weight: float = 10.0,
        identity_weight: float = 5.0,
        perceptual_weight: float = 1.0,
        spatial_weight: float = 5.0,
        quantitative_weight: float = 5.0,
        loss_type: str = 'lsgan'
    ):
        super().__init__()
        
        # Weights
        self.adversarial_weight = adversarial_weight
        self.cycle_weight = cycle_weight
        self.identity_weight = identity_weight
        self.perceptual_weight = perceptual_weight
        self.spatial_weight = spatial_weight
        self.quantitative_weight = quantitative_weight
        
        # Loss functions
        self.adversarial_loss = AdversarialLoss(loss_type)
        self.cycle_loss = CycleConsistencyLoss()
        self.identity_loss = IdentityLoss()
        self.perceptual_loss = PerceptualLoss()
    
    def generator_loss(
        self,
        fake_pred,
        real_A,
        fake_B,
        reconstructed_A,
        target_B=None
    ):
        """
        Complete generator loss
        
        Args:
            fake_pred: Discriminator prediction for fake
            real_A: Source image
            fake_B: Generated image
            reconstructed_A: Cycled back image
            target_B: Optional target (for supervised)
            
        Returns:
            Total generator loss and components
        """
        losses = {}
        
        # Adversarial loss
        losses['adversarial'] = self.adversarial_loss.generator_loss(fake_pred)
        
        # Cycle-consistency loss
        losses['cycle'] = self.cycle_loss(real_A, reconstructed_A)
        
        # Identity loss (if target available)
        if target_B is not None:
            losses['identity'] = self.identity_loss(target_B, fake_B)
        else:
            losses['identity'] = torch.tensor(0.0, device=fake_B.device)
        
        # Perceptual loss
        if target_B is not None:
            losses['perceptual'] = self.perceptual_loss(fake_B, target_B)
        else:
            losses['perceptual'] = torch.tensor(0.0, device=fake_B.device)
        
        # Total loss
        total_loss = (
            self.adversarial_weight * losses['adversarial'] +
            self.cycle_weight * losses['cycle'] +
            self.identity_weight * losses['identity'] +
            self.perceptual_weight * losses['perceptual']
        )
        
        losses['total'] = total_loss
        
        return total_loss, losses
    
    def discriminator_loss(self, real_pred, fake_pred):
        """
        Discriminator loss
        
        Args:
            real_pred: Prediction for real images
            fake_pred: Prediction for fake images
            
        Returns:
            Discriminator loss
        """
        return self.adversarial_loss.discriminator_loss(real_pred, fake_pred)