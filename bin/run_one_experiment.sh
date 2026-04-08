#!/bin/bash

# List of experiments to run
# Format: python main.py experiment=NAME parameter=VALUE


EXP_NAME="baseline_euclidean_normal_LR1e-4_WD0"
echo "🚀 Starting Experiment $EXP_NAME"

python main.py experiment=$EXP_NAME \
    fast_dev_run=False\
    model=vit \
    space=euclidean \
    augmentations=normal\
    training_mode=supervised\
    optimizer.lr=1e-4\
    optimizer.weight_decay=0\
    optimizer.warmup_epochs=30\
    stage_name=end-to-end

echo "✅ Experiment completed!"

# python evaluate.py --experiment=$EXP_NAME
