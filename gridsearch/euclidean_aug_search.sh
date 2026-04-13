#!/bin/bash

# Exit immediately if a command fails
set -e


declare -A SEARCH_MAP
SEARCH_MAP=( ["normal"]="aug_search_octheavy" ["oct_normal"]="aug_search_heavy" )

for AUG in "${!SEARCH_MAP[@]}"
do
    EXPERIMENT="GridSearch_Euclidean_${AUG}"
    SEARCH_CONFIG=${SEARCH_MAP[$AUG]}
    
    python gridsearch/gridsearch.py --multirun \
        results_path=gridsearch/results/ \
        hyperparameter_optimization=$SEARCH_CONFIG \
        augmentations=$AUG \
        space=euclidean \
        model=vit \
        experiment=$EXPERIMENT \
        wandb.run_name=$EXPERIMENT \
        trainer.epochs=300 \
        trainer.eval_frequency=5 \
        optimizer.lr=0.0001 \
        optimizer.weight_decay=0 \
        optimizer.warmup_epochs=30 \
        training_mode=contrastive \
        wandb.mode=online

done