# import torch
# import torch.nn as nn
# import timm

# class Resnet50Classifier_Old(nn.Module):
#     def __init__(self, model_name: str, embedding_dim: int, pretrained: bool = True, drop_rate: float = 0.0):
#         super().__init__()
        
#         self.model = timm.create_model(
#             model_name,
#             pretrained=pretrained,
#             embedding_dim=embedding_dim,
#             drop_rate=drop_rate
#         )

#     def forward(self, x, skip_head=False):
#         # x: [Batch, 3, H, W]
#         if skip_head:
#             # Returns the pooled embedding (Body)
#             features = self.model.forward_features(x)
#             # forward_head with pre_logits=True returns [B, 2048]
#             return self.model.forward_head(features, pre_logits=True)
        
#         return self.model(x)


from __future__ import annotations
import torch
import torch.nn as nn
import timm

from src.model.hyperbolic import ToPoincare
from src.model.tools import NormLayer, ModelConstructor
from src.utils.enums import Space

class Resnet50Classifier(nn.Module):
    def __init__(
        self, 
        model_name: str, 
        embedding_dim: int, 
        space: Space = Space.EUCLIDEAN,
        hyp_c: float = 1.0,
        clip_r: float = 2.3,
        pretrained: bool = True, 
        drop_rate: float = 0.0
    ):
        super().__init__()
        self.space = space

        backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0, # num_classes=0 -> Global Average Pooling
            drop_rate=drop_rate
        )
        feature_dim = backbone.num_features
        projection = self._get_projection_layer(hyp_c, clip_r)
        
        head = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            projection
        )
        self.model = ModelConstructor(backbone=backbone, head=head, space=space)

    def _get_projection_layer(self, hyp_c: float, clip_r: float) -> nn.Module:
        """Determines the geometric transformation for the final output."""
        if self.space == Space.HYPERBOLIC:
            return ToPoincare(c=hyp_c, clip_r=clip_r)
        
        elif self.space == Space.SPHERICAL:
            return NormLayer()
        
        else:
            return nn.Identity()

    def forward(self, x: torch.Tensor, skip_head: bool = False) -> torch.Tensor:           
        return self.model(x, skip_head=skip_head)