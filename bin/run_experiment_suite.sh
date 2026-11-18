#!/bin/bash
### ----------------- MIDL EXPERIMENT SUITE -----------------
# 1. Supervised end-to-end baseline on every dataset (nineclasses, kermany, octdl)
# 2. Contrastive pretraining (Euclidean, Spherical, Hyperbolic) on nineclasses only
# 3. Linear evaluation of each pretrained model on nineclasses, kermany and octdl
#    (frozen nineclasses backbone, new linear classifier per dataset)
#
# Usage (from the repo root):
#   bash bin/run_midl_experiments.sh                     # run everything
#   FAST_DEV_RUN=True bash bin/run_midl_experiments.sh   # quick smoke test (linear eval is skipped)
#   DRY_RUN=1 bash bin/run_midl_experiments.sh           # only print the commands
#
# A failed run is logged and the suite continues; failures are listed at the end.
# Linear evaluation only runs if its pretraining run succeeded.

FAST_DEV_RUN="${FAST_DEV_RUN:-False}"
DRY_RUN="${DRY_RUN:-0}"

MODEL="vit"

# Supervised end-to-end
E2E_LR="1e-4"
E2E_WD="1e-4"
E2E_EPOCHS=300
E2E_AUG="normal"

# Contrastive pretraining
PRE_LR="1e-4"
PRE_WD="1e-4"
PRE_EPOCHS=300
PRE_AUG="oct_heavy"

# Linear evaluation
LIN_LR="1e-3"
LIN_WD="1e-4"
LIN_EPOCHS=100
LIN_AUG="normal"
LIN_DATASETS=("nineclasses" "kermany" "octdl")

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

echo "🚀 Starting MIDL Experiment Suite (fast_dev_run=$FAST_DEV_RUN)"

### ----- 1. Supervised End-to-End (all datasets) -----
# stage_name=end-to-end trains the full model from scratch (no pretrained weights).
# Checkpoints: checkpoints/<experiment>/end-to-end/end-to-end/models/best_model.pt
for DATASET in nineclasses kermany octdl; do
    run "SupervisedE2E_${E2E_AUG^}_${DATASET}" \
        data=$DATASET \
        model=$MODEL \
        space=euclidean \
        augmentations=$E2E_AUG \
        training_mode=supervised \
        stage_name=end-to-end \
        optimizer.lr=$E2E_LR \
        optimizer.weight_decay=$E2E_WD \
        optimizer.warmup_epochs=30 \
        trainer.epochs=$E2E_EPOCHS
done

### ----- 2. Contrastive Pretraining (nineclasses) + 3. Linear Evaluation (all datasets) -----
# Pretraining checkpoints:  checkpoints/<pretrain>/pretrain/pretrain/models/best_model.pt
# Linear-eval checkpoints:  checkpoints/<pretrain>_LINEVAL_<dataset>_<aug>/linear_eval/linear_eval/models/best_model.pt
PRETRAIN_DATASET="nineclasses"
declare -A SPACE_PREFIX=( [euclidean]="EucViT" [spherical]="SphViT" [hyperbolic]="HypViT" )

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
    || continue  # no pretrained model -> skip its linear evaluation

    # fast_dev_run saves no checkpoints, so there is nothing to evaluate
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

### ----- Evaluation of all models-----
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