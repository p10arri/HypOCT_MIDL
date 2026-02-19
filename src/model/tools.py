import torch
import torch.nn as nn
from src.utils.enums import EncoderVariant, TrainingMode
from src.model.mlp import MLPClassifier
from src.model.resnet import Resnet50Classifier
# from src.model.vit import ViT_s
# from src.model.dino import DINO
# from .wrappers import SiameseWrapper

def get_model(cfg) -> nn.Module:
    model_variant = EncoderVariant(cfg.model.name)
    training_mode = TrainingMode(cfg.simsiam)

    params = cfg.model.encoder.params
    if model_variant == EncoderVariant.MLP:
        backbone = MLPClassifier(**params)
    elif model_variant == EncoderVariant.RESNET:
        backbone = Resnet50Classifier(**params)
    elif model_variant == EncoderVariant.DINO:
        backbone = DINO(**params)
    elif model_variant == EncoderVariant.VIT:
        backbone = ViT(**params)
    else:
        raise ValueError(f"Unsupported model variant: {model_variant}")

    # TODO
    # # Wrap the model if using SimSiam (Self-Supervised)
    # if training_mode == TrainingMode.SIMSIAM:
    #     # SiameseWrapper adds the Projector and Predictor heads
    #     return SiameseWrapper(
    #         backbone, 
    #         proj_dim=cfg.model.proj_dim, 
    #         pred_dim=cfg.model.pred_dim
    #     )

    return backbone


class NormLayer(nn.Module):
    def forward(self, x):
        return F.normalize(x, p=2, dim=1)
    
class ModelConstructor(nn.Module):
    def __init__(self, backbone, head):
        '''  Wrapper class for combining a transformer-based backbone and a head module.
            Integrates a normalization layer into the forward pass.
        '''
        super(ModelConstructor, self).__init__()
        self.backbone = backbone
        self.head = head
        self.norm = NormLayer()

    def forward(self, x, skip_head=False):
        x = self.backbone(x)
        if type(x) == tuple:
            x = x[0]
            
        if not skip_head:
            x = self.head(x)
        else:
            x = self.norm(x)
        return x