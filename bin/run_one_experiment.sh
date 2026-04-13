#!/bin/bash

# List of experiments to run
# Format: python main.py experiment=NAME parameter=VALUE


# EXP_NAME="spherical_heavy_LR1e-4_WD1e-2"
# echo "🚀 Starting Experiment $EXP_NAME"

# python main.py experiment=$EXP_NAME \
#     fast_dev_run=False \
#     model=vit \
#     space=spherical \
#     augmentations=normal \
#     training_mode=supervised \
#     optimizer.lr=1e-3 \
#     optimizer.weight_decay=1e-4 \
#     trainer.epochs=100 \
#     trainer.early_stopping_patience=5 \
#     optimizer.warmup_epochs=3 \
    

# echo "✅ Experiment completed!"

# EXP_NAME="hyperbolic_heavy_LR1e-4_WD1e-2"
# echo "🚀 Starting Experiment $EXP_NAME"

# python main.py experiment=$EXP_NAME \
#     fast_dev_run=False \
#     model=vit \
#     space=hyperbolic \
#     augmentations=normal \
#     training_mode=supervised \
#     optimizer.lr=1e-3 \
#     optimizer.weight_decay=1e-4 \
#     trainer.epochs=100 \
#     trainer.early_stopping_patience=5 \
#     optimizer.warmup_epochs=3 \
    

# echo "✅ Experiment completed!"

# # EVALUATE

# EXPS_TO_EVAL=(
#     "spherical_heavy_LR1e-4_WD1e-2"
#     "hyperbolic_heavy_LR1e-4_WD1e-2"
# )

# echo "--------------------------------------------------------"
# echo "📊 Starting Bulk Evaluation"
# echo "Experiments: ${EXPS_TO_EVAL[*]}"
# echo "--------------------------------------------------------"


# python evaluate.py --experiments "${EXPS_TO_EVAL[@]}"

# echo "🎉 Evaluation process finished."


EXP_NAME="hyperbolic_oct_heavy_LR1e-3_WD1e-2"
echo "🚀 Starting Experiment $EXP_NAME"

python main.py experiment=$EXP_NAME \
    fast_dev_run=False \
    wandb.mode=online \
    model=vit \
    space=euclidean \
    augmentations=normal \
    training_mode=supervised3d \
    optimizer.lr=1e-4 \
    optimizer.weight_decay=0 \
    optimizer.warmup_epochs=3 \
    trainer.epochs=200 \
    trainer.early_stopping_patience=10 \
    data.dataset="nineclasses3D" \
    data.batch_size=12 \
    