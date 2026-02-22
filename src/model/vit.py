from __future__ import annotations

import torch
import torch.nn as nn
import timm
from loguru import logger

from src.model.tools import ModelConstructor, freeze_patch_embed, NormLayer
from src.model.hyperbolic import ToPoincare
from src.utils.enums import Space

class ViT(nn.Module):
    def __init__(
        self, 
        encoder_version: str = 'vit_small_patch16_224_in21k', 
        space: Space = None,
        emb_dim: int = 128, 
        hyp_c: float = 1.0, 
        clip_radius: float = 2.3, 
        freeze: bool = True,
        pretrained: bool = True, 
        device: torch.device | str = 'cuda'
    ):
        super(ViT, self).__init__()
        
        self.device = device
        self.space = space
        self.emb_dim = emb_dim
        self.encoder_version = encoder_version
        self.hyp_c = hyp_c
        self.clip_radius = clip_radius

        backbone = timm.create_model(encoder_version, pretrained=pretrained)
        
        # use ViT as a feature extractor
        self._remove_original_heads(backbone)

        if freeze:
            freeze_patch_embed(backbone)

        # Projection Head based on space 
        projection = self._get_projection_layer()
        
        backbone_dim = backbone.num_features
        head = nn.Sequential(
            nn.Linear(backbone_dim, emb_dim), 
            projection
        )

        self._init_weights(head[0])
        self.model = ModelConstructor(backbone, head)
        self.to(device)

    def _remove_original_heads(self, backbone: nn.Module):
        """Replaces classifier heads with Identity for feature extraction."""
        for attr in ["head", "head_dist", "fc"]:
            if hasattr(backbone, attr):
                setattr(backbone, attr, nn.Identity())

    def _get_projection_layer(self) -> nn.Module:
        """Determines the final layer based on the geometric space."""
        if self.space == Space.HYPERBOLIC:
            return ToPoincare(c=self.hyp_c, clip_r=self.clip_radius)
        
        elif self.space == Space.SPHERICAL:
            return NormLayer()
        elif self.space == Space.EUCLIDEAN:
            return nn.Identity()
        else: 
            raise ValueError(
                f"Invalid space type: {self.space} (Type: {type(self.space)}). "
                f"Expected a member of src.utils.enums.Space."
                )

    def _init_weights(self, layer: nn.Linear):
        nn.init.constant_(layer.bias.data, 0)
        nn.init.orthogonal_(layer.weight.data)

    def forward(self, x: torch.Tensor, skip_head: bool = False) -> torch.Tensor:
        return self.model(x, skip_head=skip_head)