#!/bin/bash
### ----------------- MIDL EXPERIMENT SUITE: IN-DOMAIN PRETRAINING -----------------
# Same recipe as bin/run_experiment_suit.sh, but the contrastive backbones are pretrained on
# KERMANY and on OCTDL instead of nineclasses.
#   1. Contrastive pretraining (Euclidean, Spherical, Hyperbolic) on each PRETRAIN_DATASET
#   2. Linear evaluation of each pretrained backbone (frozen backbone + projector, new linear
#      classifier) on its own dataset.
#
# Usage (from the repo root):
#   bash bin/run_indomain_experiments.sh                          # kermany + octdl, matched eval
#   CROSS_EVAL=1 bash bin/run_indomain_experiments.sh             # also kermany<->octdl transfer
#   PRETRAIN_DATASETS="octdl" bash bin/run_indomain_experiments.sh
#   PRE_EPOCHS=100 bash bin/run_indomain_experiments.sh           # shorter pretraining
#   FAST_DEV_RUN=True bash bin/run_indomain_experiments.sh        # smoke test (linear eval skipped)
#   DRY_RUN=1 bash bin/run_indomain_experiments.sh                # only print the commands
#
# A failed run is logged and the suite continues; failures are listed at the end.
# Linear evaluation only runs if its pretraining run succeeded.

FAST_DEV_RUN="${FAST_DEV_RUN:-False}"
DRY_RUN="${DRY_RUN:-0}"
CROSS_EVAL="${CROSS_EVAL:-0}"
read -ra PRETRAIN_DATASETS <<< "${PRETRAIN_DATASETS:-kermany octdl}"

MODEL="vit"

# Contrastive pretraining
PRE_LR="${PRE_LR:-1e-4}"
PRE_WD="${PRE_WD:-1e-4}"
PRE_EPOCHS="${PRE_EPOCHS:-300}"
PRE_AUG="oct_heavy"

# Linear evaluation
LIN_LR="1e-3"
LIN_WD="1e-4"
LIN_EPOCHS=100
LIN_AUG="normal"

FAILED=()

run() {
    local name="$1"; shift
    echo "------------------------------------------------"
    echo "⚡ Running: $name"
    echo "------------------------------------------------"
    if [ "$DRY_RUN" = "1" ]; then
        echo "python train.py experiment=$name fast_dev_run=$FAST_DEV_RUN $*"
        return 0
    fi
    if python train.py experiment="$name" fast_dev_run="$FAST_DEV_RUN" "$@"; then
        echo -e "✅ Finished: $name\n"
        return 0
    else
        echo -e "❌ Failed: $name\n"
        FAILED+=("$name")
        return 1
    fi
}

echo "🚀 Starting in-domain MIDL suite (pretrain on: ${PRETRAIN_DATASETS[*]}, cross_eval=$CROSS_EVAL, fast_dev_run=$FAST_DEV_RUN)"

declare -A SPACE_PREFIX=( [euclidean]="EucViT" [spherical]="SphViT" [hyperbolic]="HypViT" )

# Pretraining checkpoints:  checkpoints/<pretrain>/pretrain/pretrain/models/best_model.pt
# Linear-eval checkpoints:  checkpoints/<pretrain>_LINEVAL_<dataset>_<aug>/linear_eval/linear_eval/models/best_model.pt
for PRETRAIN_DATASET in "${PRETRAIN_DATASETS[@]}"; do
    if [ "$CROSS_EVAL" = "1" ]; then
        LIN_DATASETS=("${PRETRAIN_DATASETS[@]}")
    else
        LIN_DATASETS=("$PRETRAIN_DATASET")
    fi

    for SPACE in euclidean spherical hyperbolic; do
        PRETRAIN_EXP="${SPACE_PREFIX[$SPACE]}_OCTHeavy_${PRETRAIN_DATASET}"

        run "$PRETRAIN_EXP" \
            data=$PRETRAIN_DATASET \
            model=$MODEL \
            space=$SPACE \
            augmentations=$PRE_AUG \
            training_mode=contrastive \
            optimizer.lr=$PRE_LR \
            optimizer.weight_decay=$PRE_WD \
            optimizer.warmup_epochs=15 \
            trainer.epochs=$PRE_EPOCHS \
            trainer.early_stopping_patience=null \
        || continue  # no pretrained model -> skip linear evaluation

        # fast_dev_run saves no checkpoints, nothing to evaluate
        if [ "$FAST_DEV_RUN" = "True" ]; then
            echo -e "⏭️  Skipping linear evaluation of $PRETRAIN_EXP (fast_dev_run saves no checkpoint)\n"
            continue
        fi

        # Same frozen backbone, one linear classifier per evaluation dataset
        for LIN_DATASET in "${LIN_DATASETS[@]}"; do
            run "${PRETRAIN_EXP}_LINEVAL_${LIN_DATASET}_${LIN_AUG}" \
                ++pretrain_experiment=$PRETRAIN_EXP \
                data=$LIN_DATASET \
                model=$MODEL \
                space=$SPACE \
                augmentations=$LIN_AUG \
                training_mode=supervised \
                optimizer.lr=$LIN_LR \
                optimizer.weight_decay=$LIN_WD \
                optimizer.warmup_epochs=10 \
                trainer.epochs=$LIN_EPOCHS \
                trainer.eval_frequency=5 \
                trainer.early_stopping_patience=15
        done
    done
done

echo "================================================"
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "🏁 All runs finished successfully."
else
    echo "⚠️  ${#FAILED[@]} run(s) failed:"
    printf '   - %s\n' "${FAILED[@]}"
    exit 1
fi