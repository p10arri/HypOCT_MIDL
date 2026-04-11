import torch
import torch.nn as nn
from omegaconf import OmegaConf

from src.utils.enums import Space

class EinsteinMidpointPooler(nn.Module):
    def __init__(self, curvature: float = 1.0):
        super().__init__()
        self.c = curvature

    def poincare_to_klein(self, x: torch.Tensor) -> torch.Tensor:
        """Maps points from the Poincaré Ball to the Klein Model."""
        x_sq_norm = torch.sum(x**2, dim=-1, keepdim=True)
        return 2 * x / (1 + self.c * x_sq_norm)

    def klein_to_poincare(self, k: torch.Tensor) -> torch.Tensor:
        """Maps points from the Klein Model to the Poincaré Ball."""
        k_sq_norm = torch.sum(k**2, dim=-1, keepdim=True)
        # Ensure numerical stability within the disk
        denom = 1 + torch.sqrt(torch.clamp(1 - self.c * k_sq_norm, min=1e-7))
        return k / denom

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [Batch, Slices, Dim] in Poincaré space.
        Returns:
            pooled_x: The Einstein Midpoint in Poincaré space [Batch, Dim].
        """
        # Map to Klein Model
        x_klein = self.poincare_to_klein(x)

        # Calculate the Lorentz factors (weights) for the Einstein Midpoint
        # gamma = 1 / sqrt(1 - c * ||x_klein||^2)
        sq_norm = torch.sum(x_klein**2, dim=-1, keepdim=True)
        gamma = 1.0 / torch.sqrt(torch.clamp(1 - self.c * sq_norm, min=1e-7))

        # Einstein Midpoint formula: (sum gamma_i * x_i) / (sum gamma_i)
        numerator = torch.sum(gamma * x_klein, dim=1)
        denominator = torch.sum(gamma, dim=1)
        
        midpoint_klein = numerator / torch.clamp(denominator, min=1e-7)

        # Map back to Poincaré space
        return self.klein_to_poincare(midpoint_klein)
    
class GeometricMeanPooler(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.space = Space(cfg.space.name)
        self.curvature = OmegaConf.select(cfg, "space.curvature", default=0.0)


        if self.space == Space.HYPERBOLIC:
            self.hyperbolic_pooler = EinsteinMidpointPooler(curvature=self.curvature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [Batch, Slices, Dim], already in Space
        """
        if self.space == Space.EUCLIDEAN:
            return torch.mean(x, dim=1)

        elif self.space == Space.SPHERICAL:
            # Geodesic mean is too unefficient
            # Extrinsic mean (efficient)
            # Projected Arithmetic Mean
            mu_e = torch.mean(x, dim=1)
            return torch.nn.functional.normalize(mu_e, p=2, dim=-1)

        elif self.space == Space.HYPERBOLIC:
            return self.hyperbolic_pooler(x)
            
        else:
            raise ValueError(f"Unsupported space: {self.space}")
        



class VolumeMeanPooler(nn.Module):
    """
    Pools multiple slice embeddings from a ViT into a single volume representation.
    Used BEFORE the projector (in Euclidean space).
    input is the collection of all slice embeddings for one volume.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, num_slices: int) -> torch.Tensor:
        """
        Args:
            x: Flattened features [Batch * Slices, Embed_Dim]
            num_slices: Number of slices per volume (S)
        Returns:
            pooled_x: Averaged features [Batch, Embed_Dim]
        """
        total_rows = x.shape[0]
        batch_size = total_rows // num_slices
        embed_dim = x.shape[-1]

        # Reshape to [Batch, Slices, Dim]
        x = x.view(batch_size, num_slices, embed_dim)
        
        # Average across the Slices (dim=1)
        # Result shape: [Batch, Embed_Dim]
        pooled_x = torch.mean(x, dim=1)
        
        return pooled_x