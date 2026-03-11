from __future__ import annotations


import torch
import torch.nn as nn
import timm

from loguru import logger

from src.model.tools import ModelConstructor, init_weights
from src.utils.enums import Space, NineClassesLabel



class BaselineTransformer(nn.Module):
    def __init__(
        self, 
        encoder_version: str, 
        emb_dim: int = 512, 
        hyp_c: float = 1.0, 
        freeze: bool = True,
        pretrained: bool = True, 
        encoder_variant: str = None,
        dropout: float = 0.1,
        num_classes: int = NineClassesLabel.num_classes(),
    ):
        super(BaselineTransformer, self).__init__()
        
        self.encoder_variant = encoder_variant
        self.space = Space.EUCLIDEAN

        # Load the backbone 
        backbone = timm.create_model(encoder_version, 
            pretrained=pretrained, 
            num_classes=0, # remove classifier nn.Linear-> get encoder features
            in_chans=1,
            )

        # Freeze params if requested
        if freeze:
            for param in backbone.parameters():
                param.requires_grad = False
            logger.info("Backbone weights frozen.")
        
        # Feature dimension (ViT and DINO: 384)
        self.num_features = backbone.num_features
        
        # Classification head
        head = nn.Sequential(
            nn.Linear(self.num_features, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, num_classes)
        )


        for m in head:
            if isinstance(m, nn.Linear):
                init_weights(m)
                
        self.model = ModelConstructor(backbone, head)

    def _forward_features(self, x, delta_t=None):
        #TODO: Integrate custom time dependant logic
        pass

    def forward(self, x: torch.Tensor, skip_head: bool = False) -> torch.Tensor:
        return self.model(x, skip_head=skip_head)