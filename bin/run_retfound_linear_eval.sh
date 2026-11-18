#!/bin/bash
### ----------------- RETFOUND LINEAR EVALUATION -----------------
# Frozen RETFound (MAE, OCT weights, ViT-L/16) + a linear classifier, for each
# geometry (Euclidean, Spherical, Hyperbolic read-out) on each dataset.
#
# Requires: checkpoints/external/RETFound_mae_natureOCT.pth and config/model/retfound_mae.yaml
#
# Usage (from the repo root):
#   bash bin/run_retfound_linear_eval.sh                     # run everything
#   FAST_DEV_RUN=True bash bin/run_retfound_linear_eval.sh   # quick smoke test
#   DRY_RUN=1 bash bin/run_retfound_linear_eval.sh           # only print the commands
#
# Checkpoints: checkpoints/RETFound_<Geo>_LINEVAL_<dataset>_<aug>/linear_eval/linear_eval/models/best_model.pt

FAST_DEV_RUN="${FAST_DEV_RUN:-False}"
DRY_RUN="${DRY_RUN:-0}"

MODEL="retfound_mae"
WEIGHTS="checkpoints/external/RETFound_mae_natureOCT.pth"

# Linear evaluation (same as the main suite)
LIN_LR="1e-3"
LIN_WD="1e-4"
LIN_EPOCHS=100
LIN_AUG="normal"
LIN_DATASETS=("nineclasses" "kermany" "octdl")
declare -A SPACE_PREFIX=( [euclidean]="Euc" [spherical]="Sph" [hyperbolic]="Hyp" )

if [ "$DRY_RUN" != "1" ] && [ ! -f "$WEIGHTS" ]; then
    echo "❌ RETFound weights not found: $WEIGHTS"
    exit 1
fi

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

echo "🚀 Starting RETFound linear evaluation (fast_dev_run=$FAST_DEV_RUN)"

for SPACE in euclidean spherical hyperbolic; do
    for LIN_DATASET in "${LIN_DATASETS[@]}"; do
        run "RETFound_${SPACE_PREFIX[$SPACE]}_LINEVAL_${LIN_DATASET}_${LIN_AUG}" \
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