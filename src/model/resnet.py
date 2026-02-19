import torch
import torch.nn as nn
import timm

class Resnet50Classifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int, pretrained: bool = True, drop_rate: float = 0.0):
        super().__init__()
        
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate
        )

    def forward(self, x, skip_head=False):
        # x: [Batch, 3, H, W]
        if skip_head:
            # Returns the pooled embedding (Body)
            features = self.model.forward_features(x)
            # forward_head with pre_logits=True returns [B, 2048]
            return self.model.forward_head(features, pre_logits=True)
        
        return self.model(x)