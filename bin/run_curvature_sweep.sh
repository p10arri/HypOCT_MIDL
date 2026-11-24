#!/bin/bash
### ----------------- MIDL EXPERIMENT SUITE: HYPERBOLIC CURVATURE SWEEP -----------------
# For every curvature value in CURVATURES:
#   1. Contrastive pretraining of HypViT on every dataset in PRETRAIN_DATASETS
#      (default: nineclasses kermany)
#   2. Linear evaluation of each pretrained HypViT backbone on EVERY dataset in LIN_DATASETS
#      (default: nineclasses kermany octdl)
#   3. Linear evaluation of Hyperbolic RETFound on EVERY dataset in LIN_DATASETS
#   4. evaluate.py all models.
#
# Examples:
#   DRY_RUN=1 bash bin/run_curvature_sweep.sh
#   CURVATURES="0.5 1.0" PRETRAIN_DATASETS="kermany" bash bin/run_curvature_sweep.sh
#   RUN_HYPVIT=0 bash bin/run_curvature_sweep.sh      # only RETFound

FAST_DEV_RUN="${FAST_DEV_RUN:-False}"
DRY_RUN="${DRY_RUN:-0}"
RUN_EVAL="${RUN_EVAL:-1}"
RUN_HYPVIT="${RUN_HYPVIT:-1}"      # HypViT pretraining + linear eval (0 = skip)
RUN_RETFOUND="${RUN_RETFOUND:-1}"  # Hyperbolic RETFound linear eval (0 = skip)
EVAL_ARGS="${EVAL_ARGS:-}"         # e.g. EVAL_ARGS="--datasets kermany octdl"
read -ra CURVATURES <<< "${CURVATURES:-0.01 0.05 0.3 0.5 1.0}"
read -ra PRETRAIN_DATASETS <<< "${PRETRAIN_DATASETS:-nineclasses kermany}"
read -ra LIN_DATASETS      <<< "${LIN_DATASETS:-nineclasses kermany octdl}"

SPACE="hyperbolic"
CURV_KEY="${CURV_KEY:-space.curvature}" 

# Models
MODEL="vit"
RETFOUND_MODEL="${RETFOUND_MODEL:-retfound_mae}"
read -ra RETFOUND_ARGS <<< "${RETFOUND_ARGS:-}"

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

# Linear-evaluation overrides shared by HypViT and RETFound
lin_args() {
    local dataset="$1"
    echo "data=$dataset space=$SPACE augmentations=$LIN_AUG training_mode=supervised" \
         "optimizer.lr=$LIN_LR optimizer.weight_decay=$LIN_WD optimizer.warmup_epochs=10" \
         "trainer.epochs=$LIN_EPOCHS trainer.eval_frequency=5 trainer.early_stopping_patience=15"
}

echo "🚀 Starting hyperbolic curvature sweep"
echo "   curvatures:        ${CURVATURES[*]}"
echo "   pretrain on:       ${PRETRAIN_DATASETS[*]}"
echo "   linear eval on:    ${LIN_DATASETS[*]}"
echo "   fast_dev_run=$FAST_DEV_RUN"

for CURV in "${CURVATURES[@]}"; do
    CTAG="c${CURV}"

    ### ----- HypViT: pretraining + linear evaluation -----
    if [ "$RUN_HYPVIT" = "1" ]; then
        for PRETRAIN_DATASET in "${PRETRAIN_DATASETS[@]}"; do
            PRETRAIN_EXP="HypViT_${CTAG}_OCTHeavy_${PRETRAIN_DATASET}"

            run "$PRETRAIN_EXP" \
                data=$PRETRAIN_DATASET \
                model=$MODEL \
                space=$SPACE \
                $CURV_KEY=$CURV \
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

            for LIN_DATASET in "${LIN_DATASETS[@]}"; do
                # shellcheck disable=SC2046
                run "${PRETRAIN_EXP}_LINEVAL_${LIN_DATASET}_${LIN_AUG}" \
                    ++pretrain_experiment=$PRETRAIN_EXP \
                    model=$MODEL \
                    $CURV_KEY=$CURV \
                    $(lin_args "$LIN_DATASET")
            done
        done
    fi

    ### ----- Hyperbolic RETFound: linear evaluation -----
    if [ "$RUN_RETFOUND" = "1" ]; then
        for LIN_DATASET in "${LIN_DATASETS[@]}"; do
            # shellcheck disable=SC2046
            run "HypRETFound_${CTAG}_LINEVAL_${LIN_DATASET}_${LIN_AUG}" \
                model=$RETFOUND_MODEL \
                $CURV_KEY=$CURV \
                $(lin_args "$LIN_DATASET") \
                "${RETFOUND_ARGS[@]}"
        done
    fi
done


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