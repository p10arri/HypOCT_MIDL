from __future__ import annotations


import torch
import torch.nn as nn
import timm
from loguru import logger

class Transformer(nn.Module):
    def __init__(
        self, 
        encoder_version: str, 
        pretrained: bool = True, 
    ):
        super(Transformer, self).__init__()

        self.backbone = timm.create_model(encoder_version, pretrained=pretrained, 
                                     num_classes=0, # remove classifier nn.Linear-> get encoder features
                    )
        
        self.encoder_version = encoder_version
        self.num_features = self.backbone.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
    