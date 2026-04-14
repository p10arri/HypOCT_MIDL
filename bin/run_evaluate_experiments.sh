#!/bin/bash

# Define the list of experiments you want to evaluate
# You can add or remove names here. 
# The python script will handle the "baseline-first" sorting automatically.
EXPS_TO_EVAL=(
    "baseline_euclidean_normal_LR1e-4_WD0"
    "euclidean_heavy_LR1e-4_WD1e-2_LINEVAL_normal_LR1e-3_WD1e-4"
    "spherical_heavy_LR1e-4_WD1e-2"
    "hyperbolic_heavy_LR1e-4_WD1e-2"
    "euclidean_oct_heavy_LR1e-4_WD0_LINEVAL_normal_LR1e-3_WD1e-4"
    "hyperbolic_oct_heavy_LR1e-3_WD1e-2_linear_eval3d"
)

echo "--------------------------------------------------------"
echo "📊 Starting Bulk Evaluation"
echo "Experiments: ${EXPS_TO_EVAL[*]}"
echo "--------------------------------------------------------"

# Call evaluate.py passing the entire array as arguments to --experiments
python evaluate.py --experiments "${EXPS_TO_EVAL[@]}"

echo "🎉 Evaluation process finished."
