import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from src.model.tools import ModelConstructor, freeze_patch_embed, NormLayer
from src.utils.hyperbolic_module import ToPoincare

class ViT(nn.Module):
    def __init__(self, encoder_version = 'vit_small_patch16_224_in21k', freeze=True, emb_dim=128, hyp_c=0, clip_radius=2.3, device='cuda'):
        super(ViT, self).__init__()
        self.device = device
        self.emb_dim = emb_dim
        self.encoder_version = encoder_version
        self.hyp_c = hyp_c
        self.clip_radius = clip_radius
        self.freeze = freeze

        # transformer backbone
        backbone = timm.create_model(encoder_version, pretrained=True, cache_dir="./cached_models/")
        # remove classifier head from backbone
        if hasattr(backbone, "head"):
            backbone.head = nn.Identity()
        if hasattr(backbone, "head_dist"):
            backbone.head_dist = nn.Identity()
        if hasattr(backbone, "fc"):
            backbone.fc = nn.Identity()

        # freeze patch embedding layer
        if freeze:
            freeze_patch_embed(backbone)

        # Projection head
        if hyp_c > 0:
            projection = ToPoincare(
                    c=hyp_c,
                    clip_r=clip_radius,
                    )
        else:
            projection = NormLayer()
        
        backbone_dim = backbone.num_features
        head = nn.Sequential(nn.Linear(backbone_dim, emb_dim), projection)

        # No bias and orthogonal weight initialization in the Linear layer
        nn.init.constant_(head[0].bias.data, 0)
        nn.init.orthogonal_(head[0].weight.data)
        
        # Wrap model
        self.model = ModelConstructor(backbone, head)

    def forward(self, x, skip_head=False):
        # delegate to the contained ModelConstructor
        return self.model(x, skip_head=skip_head)