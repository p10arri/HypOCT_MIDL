#!/bin/bash
### ----------------- MIDL EXPERIMENT SUITE: IN-DOMAIN PRETRAINING -----------------
# Same recipe as bin/run_experiment_suit.sh, but the contrastive backbones are pretrained on
# KERMANY instead of nineclasses.
#   1. Contrastive pretraining (Euclidean, Spherical, Hyperbolic) on KERMANY
#   2. Linear evaluation of each pretrained backbone (frozen backbone + projector, new linear
#      classifier) on EVERY dataset in LIN_DATASETS (default: nineclasses kermany octdl)
#   3. evaluate.py on all models
#
# A failed run is logged and the suite continues; failures are listed at the end.
# Linear evaluation only runs if its pretraining run succeeded.

FAST_DEV_RUN="${FAST_DEV_RUN:-False}"
DRY_RUN="${DRY_RUN:-0}"
RUN_EVAL="${RUN_EVAL:-1}"      # run evaluate.py at the end (0 = skip)
EVAL_ARGS="${EVAL_ARGS:-}"     # e.g. EVAL_ARGS="--datasets kermany octdl"
read -ra PRETRAIN_DATASETS <<< "${PRETRAIN_DATASETS:-kermany}"
read -ra LIN_DATASETS <<< "${LIN_DATASETS:-nineclasses kermany octdl}"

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

echo "🚀 Starting in-domain MIDL suite (pretrain on: ${PRETRAIN_DATASETS[*]}, linear eval on: ${LIN_DATASETS[*]}, fast_dev_run=$FAST_DEV_RUN)"

declare -A SPACE_PREFIX=( [euclidean]="EucViT" [spherical]="SphViT" [hyperbolic]="HypViT" )

# Pretraining checkpoints:  checkpoints/<pretrain>/pretrain/pretrain/models/best_model.pt
# Linear-eval checkpoints:  checkpoints/<pretrain>_LINEVAL_<dataset>_<aug>/linear_eval/linear_eval/models/best_model.pt
for PRETRAIN_DATASET in "${PRETRAIN_DATASETS[@]}"; do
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

### ----- Evaluation of all models (writes results/evaluation/) -----
# Runs even if some training runs failed: evaluate.py skips missing checkpoints with a warning.
echo "------------------------------------------------"
if [ "$DRY_RUN" = "1" ]; then
    echo "python evaluate.py $EVAL_ARGS"
elif [ "$FAST_DEV_RUN" = "True" ] || [ "$RUN_EVAL" != "1" ]; then
    echo "⏭️  Skipping evaluate.py"
else
    echo "⚡ Running: evaluate.py $EVAL_ARGS"
    if python evaluate.py $EVAL_ARGS; then
        echo -e "✅ Finished: evaluate.py\n"
    else
        echo -e "❌ Failed: evaluate.py\n"
        FAILED+=("evaluate.py")
    fi
fi

echo "================================================"
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "🏁 All runs finished successfully."
else
    echo "⚠️  ${#FAILED[@]} run(s) failed:"
    printf '   - %s\n' "${FAILED[@]}"
    exit 1
fi