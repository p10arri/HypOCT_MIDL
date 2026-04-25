
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import geoopt
from geoopt.manifolds import PoincareBall

import math

from src.model.transformer import Transformer
from src.utils.enums import Space


class EuclideanProjector(nn.Module):
    """
    Identity projection: x -> x
    """
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
    
class SphericalProjector(nn.Module):
    """
    Projects embeddings to the unit sphere: ||x||_2 = 1
    """
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, p=2, dim=-1, eps=self.eps)

                          
class HyperbolicProjector(nn.Module):
    """
    Projects Euclidean embeddings into the Poincaré ball model.
    """
    def __init__(self, c: float = 1.0, clip_r: float = 2.3, eps: float = 1e-5):
        super().__init__()
        self.c = c
        self.clip_r = clip_r
        self.eps = eps
        self.manifold = PoincareBall(c=c)
    
    def project_to_ball(self, x: torch.Tensor) -> torch.Tensor:
        """
        Ensures points stay within the valid radius of the Poincare Ball.
        """
        norm = x.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        # Max valid norm is slightly less than 1/sqrt(c) to avoid numerical instability
        max_norm = (1.0 - self.eps) / math.sqrt(self.c)
        factor = torch.clamp(max_norm / norm, max=1.0)
        return x * factor
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Euclidean clipping for stability
        x_norm = x.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        factor = torch.minimum(torch.ones_like(x_norm), self.clip_r / x_norm)
        x_clipped = x * factor

        # Map to hyperbolic manifold
        x_hyp = self.manifold.expmap0(x_clipped)

        # Ensure numerical stability
        x_hyp = self.project_to_ball(x_hyp)

        return x_hyp


class Projector(nn.Module):
    def __init__(self, space: Space, curvature: float = 1.0, clip_r: float = 1.0):
        super().__init__()
        self.space_type = space

        if space == Space.HYPERBOLIC:
            self.projector =  HyperbolicProjector(c=curvature, clip_r=clip_r)
        elif space == Space.SPHERICAL:
            self.projector = SphericalProjector()
        elif space == Space.EUCLIDEAN:
            self.projector = EuclideanProjector()
        else:
            raise ValueError(f"Unsupported space: {space}")

    def forward(self, x):
        return self.projector(x)

    @property
    def manifold(self):
        """Helper to access the manifold for Riemannian optimization if needed."""
        return getattr(self.projector, 'manifold', None)

