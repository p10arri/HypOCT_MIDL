#!/bin/bash

# List of experiments to run
# Format: python main.py experiment=NAME parameter=VALUE


EXP_NAME="BaselineViTNormal_v1"
echo "🚀 Starting Experiment $EXP_NAME"

python main.py experiment=$EXP_NAME \
    model=baseline \
    model.encoder.params.encoder_version="vit_small_patch16_224.augreg_in21k" \
    model.encoder.params.encoder_variant="vit" \
    space=euclidean \
    augmentations=normal\


echo "✅ Experiment completed!"

python evaluate.py --experiment=$EXP_NAME

# ----------- EXAMPLES -----------
# Baseline
# python main.py experiment=BaselineViTNormal \
#     model=baseline \
#     model.encoder.params.encoder_version="vit_small_patch16_224.augreg_in21k" \
#     model.encoder.params.encoder_variant="vit" \
#     space=euclidean \
#     augmentations=normal\

# Spherical
# python main.py experiment=SphViTNormal_v3_BatchNorm1d \
#     model=vit \
#     space=spherical \
#     augmentations=normal\
#     space.thau=0.05\
#     model.optimizer_params.contrastive.spherical.lr_ft=1e-5\
#     eval_frequency=2\
#     grad_clip=0.3\
#     data.num_classes=16\
    

# Hyperbolic
# python main.py experiment=HypViTNormal \
#     model=vit \
#     space=hyperbolic \
#     augmentations=normal\

