#!/bin/bash

# Exit immediately if a command fails
set -e


declare -A SEARCH_MAP
SEARCH_MAP=( ["normal"]="aug_search_normal" ["oct_normal"]="aug_search_octnormal" )

for AUG in "${!SEARCH_MAP[@]}"
do
    SEARCH_CONFIG=${SEARCH_MAP[$AUG]}
    
    python gridsearch/gridsearch.py --multirun \
        results_path=gridsearch/results/ \
        hyperparameter_optimization=$SEARCH_CONFIG \
        augmentations=$AUG \
        space=euclidean \
        model=vit \
        experiment="GridSearch_Baseline_${AUG}" \
        wandb.run_name="GridSearch_Baseline_${AUG}" \
        stage_name=end-to-end \
        trainer.epochs=150 \
        trainer.eval_frequency=5 \
        optimizer.lr=0.0001 \
        optimizer.weight_decay=0 \
        optimizer.warmup_epochs=30 \
        training_mode=supervised \
        fast_dev_run=True \
        wandb.mode=online


done