import torch
import torch.nn as nn
from src.utils.enums import EncoderVariant, TrainingMode
from src.model.mlp import MLPClassifier
# from src.model.vit import ViT_s
# from src.model.dino import DINO
# from .wrappers import SiameseWrapper

def get_model(cfg, model_variant: EncoderVariant, training_mode: TrainingMode) -> nn.Module:
    if model_variant == EncoderVariant.VIT:
        backbone = ViT(**cfg.model.encoder.params)
    elif model_variant == EncoderVariant.DINO:
        backbone = DINO(**cfg.model.encoder.params)
    elif model_variant == EncoderVariant.MLP:
        backbone = MLPClassifier(**cfg.model.encoder.params)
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