#!/usr/bin/env bash
# Evaluate all checkpoints (saving per-sample test predictions), then bootstrap BA / F1 / AUC
# with paired p-values. Everything is logged to .private/logs/bootstrap_<timestamp>.log
#
#   bash bin/bootstrap.sh                 # evaluate + bootstrap (100 resamples)
#   bash bin/bootstrap.sh --skip-eval     # bootstrap only, reuse results/evaluation/preds
#   N_BOOT=100 bash bin/bootstrap.sh      # less resamples
#   DEVICE=cpu bash bin/bootstrap.sh      # override the device of evaluate.py
#
# Needs the two small edits in src/evaluator.py ("probs" in results["raw"]) and evaluate.py
# (np.savez into results/evaluation/preds), and bootstrap_metrics.py in the repo root.
set -euo pipefail

# ---------------- settings ----------------
PYTHON="${PYTHON:-python}"
N_BOOT="${N_BOOT:-1000}"
SEED="${SEED:-0}"
DEVICE="${DEVICE:-}"
DATASETS=(kermany octdl nineclasses)
MODELS=(SupervisedE2E RETFound-Euc EucViT-pre-kermany SphViT-pre-kermany HypViT-pre-kermany
        RETFound-Sph RETFound-Hyp)
REFERENCES=(HypViT-pre-kermany RETFound-Euc)   # one bootstrap table per reference model
PREDS_DIR="results/evaluation/preds"
OUT_DIR="results/evaluation/bootstrap"
# ------------------------------------------

SKIP_EVAL=0
for arg in "$@"; do
    case "$arg" in
        --skip-eval) SKIP_EVAL=1 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

# Run from the repo root (this script lives in bin/)
cd "$(dirname "$(readlink -f "$0")")/.."

LOG_DIR=".private/logs"
mkdir -p "$LOG_DIR" "$OUT_DIR"
LOG="$LOG_DIR/bootstrap_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "=== bootstrap run $(date '+%F %T') on $(hostname) ==="
echo "repo: $(pwd)   git: $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
echo "python: $($PYTHON --version 2>&1)   n_boot=$N_BOOT   seed=$SEED   log: $LOG"

# Sanity checks
[[ -f bootstrap_metrics.py ]] || { echo "ERROR: bootstrap_metrics.py not found in repo root"; exit 1; }
grep -q '"probs"' src/evaluator.py || { echo "ERROR: src/evaluator.py does not store \"probs\" in results[\"raw\"]"; exit 1; }
grep -q 'preds' evaluate.py || { echo "ERROR: evaluate.py does not save per-sample predictions"; exit 1; }

# 1) Evaluation (inference only, writes $PREDS_DIR/<model>_<dataset>.npz)
if [[ $SKIP_EVAL -eq 0 ]]; then
    echo; echo "=== [1/2] evaluate.py $(date '+%T') ==="
    EVAL_ARGS=(--datasets "${DATASETS[@]}")
    [[ -n "$DEVICE" ]] && EVAL_ARGS+=(--device "$DEVICE")
    # evaluate.py exits 1 if a single model failed: keep going, the check below drops missing models
    "$PYTHON" evaluate.py "${EVAL_ARGS[@]}" || echo "WARNING: evaluate.py reported failures (see above)"
else
    echo; echo "=== [1/2] evaluation skipped (--skip-eval) ==="
fi

# Keep only models that have predictions for every dataset
AVAILABLE=()
for m in "${MODELS[@]}"; do
    ok=1
    for ds in "${DATASETS[@]}"; do
        [[ -f "$PREDS_DIR/${m}_${ds}.npz" ]] || { echo "WARNING: missing $PREDS_DIR/${m}_${ds}.npz"; ok=0; }
    done
    [[ $ok -eq 1 ]] && AVAILABLE+=("$m") || echo "WARNING: dropping $m from the bootstrap"
done
[[ ${#AVAILABLE[@]} -ge 2 ]] || { echo "ERROR: fewer than two models with predictions"; exit 1; }

# 2) Bootstrap, one table per reference model
echo; echo "=== [2/2] bootstrap $(date '+%T') — models: ${AVAILABLE[*]} ==="
for ref in "${REFERENCES[@]}"; do
    if [[ ! " ${AVAILABLE[*]} " =~ " $ref " ]]; then
        echo "WARNING: reference $ref has no predictions, skipped"; continue
    fi
    echo; echo "--- reference: $ref ---"
    "$PYTHON" bootstrap_metrics.py --preds "$PREDS_DIR" \
        --datasets "${DATASETS[@]}" --models "${AVAILABLE[@]}" \
        --reference "$ref" --n-boot "$N_BOOT" --seed "$SEED" \
        --out "$OUT_DIR/bootstrap_ref-${ref}_B${N_BOOT}.csv"
done

echo; echo "=== done $(date '+%F %T') — tables in $OUT_DIR, log in $LOG ==="