#!/bin/bash

# Exit immediately if a command fails
set -e

echo "🚀 Starting TEST Experiment Suite..."
echo "📂 All dev logs will be mapped to: results/dev_trash"

# Configurations
SPACES=("euclidean" "spherical" "hyperbolic")
AUGMENTATIONS=("normal" "heavy" "oct_classifier" "oct_heavy")
MODES=("supervised3d" "supervised" "contrastive")

# Loop through all combinations
for SPACE in "${SPACES[@]}"; do
    for AUG in "${AUGMENTATIONS[@]}"; do
        for MODE in "${MODES[@]}"; do
            EXP_NAME="TEST_${SPACE}_${AUG}_${MODE}"
            
            echo "------------------------------------------------"
            echo "⚡ Running: $EXP_NAME"
            echo "------------------------------------------------"

            # Parameters
            CMD="python main.py \
                experiment=$EXP_NAME \
                ++fast_dev_run=True \
                ++wandb.mode=disabled \
                space=$SPACE \
                augmentations=$AUG \
                training_mode=$MODE \
                hydra.run.dir=results/dev_trash/$EXP_NAME"

            # Add specific sampling for Contrastive mode to prevent batch errors
            if [ "$MODE" == "contrastive" ]; then
                CMD="$CMD ++data.sampling.m_per_class=1"
            fi

            eval $CMD

            echo -e "✅ Finished: $EXP_NAME\n"
        done
    done
done

echo "🎉 All experiments completed successfully!"