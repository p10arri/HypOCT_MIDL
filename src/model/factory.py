import torch.nn as nn
from omegaconf import OmegaConf

from src.utils.enums import EncoderVariant, TrainingMode, Space
from src.model.mlp import MLPClassifier
from src.model.resnet import Resnet50Classifier
from src.model.vit import ViT
from src.model.dino import DINO
# from .wrappers import SiameseWrapper

def get_model(cfg) -> nn.Module:
    

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    model_variant = EncoderVariant(cfg_dict['model']['name'])
    training_mode = TrainingMode(cfg_dict['simsiam'])

    params = cfg_dict['model']['encoder']['params']
    
    if 'space' in params and isinstance(params['space'], str):
        try:
            space_key = params['space'].upper()
            params['space'] = Space[space_key]
        except KeyError:
            raise ValueError(f"Space '{params['space']}' not found in Space Enum")
    print(f"Model parameters: {params}")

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
