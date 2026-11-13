"""
Load external RETFound pretrained encoder weights into the timm ViT backbone.

RETFound (MAE, ViT-L/16) has the same architecture and parameter names as timm's
`vit_large_patch16_224`. Decoder / mask token / head entries from the MAE checkpoint are dropped.

Download the weights once to
    checkpoints/external/RETFound_mae_natureOCT.pth
"""
from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
from loguru import logger

SKIP_PREFIXES = ("decoder", "mask_token", "head")
ANCHOR = "patch_embed.proj.weight"


def load_external_weights(backbone: nn.Module, checkpoint_path: Union[str, Path]) -> None:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"External weights not found: {path}")

    # weights_only=False: MAE checkpoints also pickle training args.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    state = {k: v for k, v in state.items() if not k.startswith(SKIP_PREFIXES)}

    # Find the timm ViT inside the backbone wrapper
    target = backbone.state_dict()
    anchor = next((k for k in target if k.endswith(ANCHOR)), None)
    if anchor is None:
        raise RuntimeError("Backbone has no ViT patch embedding; is encoder_version a ViT?")
    prefix = anchor[: -len(ANCHOR)]

    # timm with global_pool='avg' uses fc_norm instead of norm: reuse the pretrained final norm
    if f"{prefix}fc_norm.weight" in target and f"{prefix}norm.weight" not in target:
        state = {("fc_norm" + k[len("norm"):] if k.startswith("norm.") else k): v for k, v in state.items()}

    state = {prefix + k: v for k, v in state.items()}
    missing, unexpected = backbone.load_state_dict(state, strict=False)  # shape mismatches still raise

    missing = [k for k in missing if not k.endswith(("head.weight", "head.bias"))]
    if missing:
        raise RuntimeError(f"{len(missing)} backbone weights not found in {path.name}, e.g. {missing[:5]}")
    if unexpected:
        logger.warning(f"Ignored {len(unexpected)} checkpoint keys, e.g. {unexpected[:5]}")
    logger.success(f"Loaded external weights from {path.name} ({len(state)} tensors)")