
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import geoopt
from geoopt.manifolds import PoincareBall

import math

from src.model.transformer import Transformer
from src.utils.enums import Space

class EuclideanHead(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.fc = nn.Linear(embed_dim, num_classes, bias=False)

    def forward(self, x: torch.Tensor):
        logits = self.fc(x)
        embeddings = x 
        
        # Centroids are the weight matrix of the linear layer
        centroids = self.fc.weight

        return {
            "logits": logits,
            "embeddings": embeddings,
            "centroids": centroids
        }
    
class SphericalHead(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int):
        super().__init__()

        self.embed_dim = embed_dim
        self.fc = nn.Linear(embed_dim, num_classes, bias=False) # Bias shifts the vectors away from the origin

    def forward(self, x):
        # x is Euclidean

        # Project embeddings to the unit sphere ||x|| = 1
        embeddings = F.normalize(x, p=2, dim=-1, eps=1e-8)
        
        # Project centroids (or weights) to the unit sphere: ||w|| = 1
        centroids = F.normalize(self.fc.weight, p=2, dim=-1, eps=1e-8)
        
        # Calculate Logits using the Cosine Similarity between the sample and each class.
        logits = F.linear(embeddings, centroids)
        return {
            "logits": logits,
            "embeddings": embeddings,
            "centroids": centroids
        }
                          
class HyperbolicHead(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int, c: float = 1.0, clip_r: float = 2.3):
        super().__init__()
        self.c = c
        self.manifold = PoincareBall(c=c)
        self.embed_dim = embed_dim
        self.clip_r = clip_r
        
        # Initialize centroids in PoincareBall
        # Poincare and Euclidean share the same dimensionality
        init_centroids = self.manifold.random_normal(num_classes, embed_dim, std=1e-3)
        self.centroids = geoopt.ManifoldParameter(init_centroids, manifold=self.manifold)
    

    def project_to_ball(self, x: torch.Tensor) -> torch.Tensor:
        """
        Ensures points stay within the valid radius of the Poincare Ball.
        """
        norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-5)
        # Max valid norm is slightly less than 1/sqrt(c) to avoid numerical instability
        max_norm = (1 - 1e-5) / math.sqrt(self.c)
        factor = torch.clamp(max_norm / norm, max=1.0)
        return x * factor
    
    def forward(self, x):
        # x is Euclidean 
        
        x_norm = torch.norm(x, dim=-1, keepdim=True).clamp_min(1e-5)
        # Taha's clipping-> Threshold at 1.0/norm or use your self.clip_r logic
        fac = torch.minimum(torch.ones_like(x_norm), self.clip_r / x_norm)
        x_clipped = x * fac

        # Project to Poincare
        x_hyp = self.manifold.expmap0(x_clipped)

        # Ensure numericall stability
        x_hyp = self.project_to_ball(x_hyp)

        # Calculate negative distances (logits) for inference
        logits = -self.manifold.dist(
            x_hyp.unsqueeze(1),     # [Batch, 1, Dim]
            self.centroids.unsqueeze(0) # [1, Classes, Dim]
        )
        
        return {
            "logits": logits,
            "embeddings": x_hyp,
            "centroids": self.centroids
        }


class Projector(nn.Module):
    def __init__(self, space: Space, embed_dim: int, num_classes: int, curvature: float = 1.0, clip_r: float = 1.0):
        super().__init__()
        self.space_type = space

        if space == Space.HYPERBOLIC:
            self.head = HyperbolicHead(embed_dim, num_classes, clip_r=clip_r, c=curvature)
        elif space == Space.SPHERICAL:
            self.head = SphericalHead(embed_dim, num_classes)
        elif space == Space.EUCLIDEAN:
            self.head = EuclideanHead(embed_dim, num_classes)
        else:
            raise ValueError(f"Unsupported space: {space}")

    def forward(self, x):
        return self.head(x)

    @property
    def manifold(self):
        """Helper to access the manifold for Riemannian optimization if needed."""
        return getattr(self.head, 'manifold', None)

