#!/bin/bash

# List of experiments to run
# Format: python main.py experiment=NAME parameter=VALUE

echo "🚀 Starting Experiment Suite..."

# Baseline
# python main.py experiment=BaselineViTNormal \
#     model=baseline \
#     model.encoder.params.encoder_version="vit_small_patch16_224.augreg_in21k" \
#     model.encoder.params.encoder_variant="vit" \
#     space=euclidean \
#     augmentations=normal\
#     model.optimizer_params.classification.euclidean.lr=1e-4 \
#     optimizer.weight_decay=1e-4 \

# python main.py experiment=BaselineDINONormal \
#     model=baseline \
#     model.encoder.params.encoder_version="vit_small_patch16_224.dino" \
#     model.encoder.params.encoder_variant="dino" \
#     space=euclidean \
#     augmentations=normal\
#     model.optimizer_params.classification.euclidean.lr=1e-4 \
#     optimizer.weight_decay=1e-4 \

python main.py experiment=BaselineViTOCT \
    model=baseline \
    model.encoder.params.encoder_version="vit_small_patch16_224.augreg_in21k" \
    model.encoder.params.encoder_variant="vit" \
    space=euclidean \
    augmentations=oct_classifier\
    model.optimizer_params.classification.euclidean.lr=1e-4 \
    optimizer.weight_decay=0.01 \
    
python main.py experiment=BaselineDINOOCT \
    model=baseline \
    model.encoder.params.encoder_version="vit_small_patch16_224.dino" \
    model.encoder.params.encoder_variant="dino" \
    space=euclidean \
    augmentations=oct_classifier\
    model.optimizer_params.classification.euclidean.lr=1e-4 \
    optimizer.weight_decay=0.01 \

# python main.py experiment=BaselineViTHeavy \
#     model=baseline \
#     model.encoder.params.encoder_version="vit_small_patch16_224.augreg_in21k" \
#     model.encoder.params.encoder_variant="vit" \
#     space=euclidean \
#     augmentations=heavy\

# python main.py experiment=BaselineDINOHeavy  \
#     model=baseline \
#     model.encoder.params.encoder_version="vit_small_patch16_224.dino" \
#     model.encoder.params.encoder_variant="dino" \
#     space=euclidean \
#     augmentations=heavy\

# # Spherical
# python main.py experiment=SphViTNormal \
#     model=vit \
#     space=spherical \
#     augmentations=normal\

# python main.py experiment=SphDINONormal \
#     model=dino \
#     space=spherical \
#     augmentations=normal\

# python main.py experiment=SphViTHeavy \
#     model=vit \
#     space=spherical \
#     augmentations=heavy\

# python main.py experiment=SphDINOHeavy  \
#     model=dino \
#     space=spherical \
#     augmentations=heavy\

# # Hyperbolic
# python main.py experiment=HypViTNormal \
#     model=vit \
#     space=hyperbolic \
#     augmentations=normal\

# python main.py experiment=HypDINONormal \
#     model=dino \
#     space=spherical \
#     augmentations=normal\

# python main.py experiment=HypViTHeavy \
#     model=vit \
#     space=spherical \
#     augmentations=heavy\

# python main.py experiment=HypDINOHeavy  \
#     model=dino \
#     space=spherical \
#     augmentations=heavy\

echo "✅ All experiments completed!"

python evaluate.py