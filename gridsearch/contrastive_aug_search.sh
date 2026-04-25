#!/bin/bash

# Exit immediately if a command fails
set -e

declare -A SEARCH_MAP


# SPACES = ("euclidean" "spherical" "hyperbolic")
# SEARCH_MAP=(  ["heavy"]="aug_search_heavy" ["oct_heavy"]="aug_search_octheavy" )

SPACES=("euclidean")
SEARCH_MAP=(["oct_heavy"]="aug_search_octheavy")

LR=1e-4 # euclidean: 1e-4 hyperbolic:"1e-4"
WD=0 # euclidean: 0 hyperbolic:"1e-2"


for SPACE  in "${SPACES[@]}"; do
    for AUG in "${!SEARCH_MAP[@]}"; do

        EXPERIMENT="GridSearch_${SPACE}_${AUG}"
        SEARCH_CONFIG=${SEARCH_MAP[$AUG]}
        
        python gridsearch/gridsearch.py --multirun \
            results_path=gridsearch/results/ \
            hydra/sweeper=$SEARCH_CONFIG \
            space=$SPACE \
            model=vit \
            experiment=$EXPERIMENT \
            wandb.run_name=$EXPERIMENT \
            trainer.epochs=300 \
            trainer.eval_frequency=5 \
            optimizer.lr=$LR \
            optimizer.weight_decay=$WD \
            optimizer.warmup_epochs=15 \
            training_mode=contrastive \
            wandb.mode=online \
            data.num_workers=2 
    done
done
