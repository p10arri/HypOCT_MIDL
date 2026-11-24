# Curvature sweep: evaluation report

Test-split results of the hyperbolic models trained with five curvatures
(`evaluation_summary.csv` and `curvature_*.csv`). 45 models, each run once.

Produced by `bin/run_curvature_sweep.sh` (training) and `python evaluate_curvature.py`
(evaluation; same metrics, calibration and plots as `evaluate.py`).

> [!WARNING] 
>
> **Incomplete: c = 0.1 is missing.** The standard hyperbolic models of the main experiment
> (HypViT-9C, HypViT-KER, RETFound-Hyp) were trained with **c = 0.1**, which is not part of
> this sweep. They are being evaluated and will be added as the c = 0.1 column of every table and plot. 
> Until then, "best curvature" and findings 1–3 and 11 may change.
>

## Setup

| Model | Pretraining | Training on the target dataset |
|---|---|---|
| HypViT-9C | contrastive on NINECLASSES (9C) in hyperbolic space with curvature c | Linear evaluation: backbone and projector frozen, only the classifier trained, with the same c. |
| HypViT-KER | contrastive on KERMANY in hyperbolic space with curvature c | Linear evaluation, as above. |
| RETFound-Hyp | RETFound foundation model (not retrained) | Linear evaluation on the frozen RETFound backbone, hyperbolic classifier with curvature c. |

- **Curvatures:** c ∈ {0.01, 0.05, 0.3, 0.5, 1.0}. For HypViT, c changes both the pretraining
  and the classifier; for RETFound-Hyp it only changes the classifier.
- **Datasets:** `nineclasses` (9C; 9 classes; 1,430 test volumes), `kermany` (KERMANY; 4
  classes; 685 test samples), `octdl` (OCTDL; 7 classes; 567 test samples).
- **Metrics:** accuracy; balanced accuracy (mean per-class recall); macro-F1; macro one-vs-rest
  ROC AUC; per-class recall and ROC AUC; retrieval R@K (*head*: classifier logits, *body*:
  embeddings).

## Effect of curvature

![Balanced accuracy vs. curvature](plots/curvature_balanced_accuracy.png)
![ROC AUC vs. curvature](plots/curvature_roc_auc.png)

Also in `plots/`: `curvature_accuracy.png`, `curvature_f1_macro.png`.

**Mean over all 9 model/dataset combinations**

| c | Balanced acc. | Macro-F1 | ROC AUC | Balanced acc. (logitadj) |
|---:|---:|---:|---:|---:|
| 0.01 | 0.493 | 0.484 | 0.935 | 0.619 |
| 0.05 | 0.559 | 0.555 | 0.944 | 0.669 |
| **0.3** | **0.648** | **0.663** | **0.957** | **0.722** |
| 0.5 | 0.546 | 0.553 | 0.922 | 0.641 |
| 1.0 | 0.512 | 0.507 | 0.904 | 0.629 |

## Overall results

Bold: best curvature within each model, per metric.

**9C (`nineclasses`)**

| Model | c | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| HypViT-9C | 0.01 | 0.702 | 0.511 | 0.528 | 0.946 |
| HypViT-9C | 0.05 | **0.743** | **0.593** | **0.593** | **0.954** |
| HypViT-9C | 0.3 | 0.730 | 0.565 | 0.570 | 0.948 |
| HypViT-9C | 0.5 | 0.678 | 0.505 | 0.518 | 0.919 |
| HypViT-9C | 1.0 | 0.641 | 0.423 | 0.436 | 0.909 |
| HypViT-KER | 0.01 | 0.724 | 0.550 | 0.567 | 0.954 |
| HypViT-KER | 0.05 | **0.766** | **0.612** | **0.618** | **0.961** |
| HypViT-KER | 0.3 | 0.735 | 0.570 | 0.576 | 0.950 |
| HypViT-KER | 0.5 | 0.669 | 0.467 | 0.490 | 0.890 |
| HypViT-KER | 1.0 | 0.623 | 0.401 | 0.416 | 0.861 |
| RETFound-Hyp | 0.01 | 0.635 | 0.401 | 0.404 | 0.914 |
| RETFound-Hyp | 0.05 | **0.833** | **0.699** | **0.715** | **0.980** |
| RETFound-Hyp | 0.3 | 0.732 | 0.564 | 0.585 | 0.952 |
| RETFound-Hyp | 0.5 | 0.656 | 0.446 | 0.462 | 0.927 |
| RETFound-Hyp | 1.0 | 0.673 | 0.480 | 0.501 | 0.909 |

**KERMANY**

| Model | c | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| HypViT-9C | 0.01 | 0.728 | 0.725 | 0.688 | 0.962 |
| HypViT-9C | 0.05 | 0.771 | 0.768 | 0.745 | **0.962** |
| HypViT-9C | 0.3 | **0.772** | **0.770** | **0.753** | 0.947 |
| HypViT-9C | 0.5 | 0.699 | 0.696 | 0.666 | 0.921 |
| HypViT-9C | 1.0 | 0.644 | 0.641 | 0.584 | 0.893 |
| HypViT-KER | 0.01 | 0.787 | 0.784 | 0.757 | 0.982 |
| HypViT-KER | 0.05 | 0.816 | 0.814 | 0.799 | **0.984** |
| HypViT-KER | 0.3 | 0.810 | 0.808 | 0.790 | 0.981 |
| HypViT-KER | 0.5 | **0.823** | **0.821** | **0.804** | 0.973 |
| HypViT-KER | 1.0 | 0.774 | 0.771 | 0.727 | 0.959 |
| RETFound-Hyp | 0.01 | 0.743 | 0.738 | 0.718 | 0.971 |
| RETFound-Hyp | 0.05 | **0.771** | **0.766** | **0.752** | 0.972 |
| RETFound-Hyp | 0.3 | 0.762 | 0.757 | 0.743 | **0.975** |
| RETFound-Hyp | 0.5 | 0.651 | 0.644 | 0.596 | 0.962 |
| RETFound-Hyp | 1.0 | 0.622 | 0.615 | 0.554 | 0.958 |

**OCTDL**

| Model | c | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| HypViT-9C | 0.01 | 0.654 | 0.233 | 0.209 | 0.910 |
| HypViT-9C | 0.05 | 0.649 | 0.228 | 0.205 | 0.904 |
| HypViT-9C | 0.3 | **0.760** | **0.485** | **0.527** | **0.924** |
| HypViT-9C | 0.5 | 0.728 | 0.395 | 0.429 | 0.880 |
| HypViT-9C | 1.0 | 0.714 | 0.358 | 0.374 | 0.880 |
| HypViT-KER | 0.01 | 0.697 | 0.287 | 0.293 | 0.947 |
| HypViT-KER | 0.05 | 0.730 | 0.346 | 0.370 | 0.949 |
| HypViT-KER | 0.3 | **0.840** | **0.650** | **0.714** | **0.967** |
| HypViT-KER | 0.5 | 0.776 | 0.437 | 0.459 | 0.899 |
| HypViT-KER | 1.0 | 0.762 | 0.416 | 0.415 | 0.837 |
| RETFound-Hyp | 0.01 | 0.621 | 0.207 | 0.192 | 0.831 |
| RETFound-Hyp | 0.05 | 0.624 | 0.210 | 0.194 | 0.826 |
| RETFound-Hyp | 0.3 | **0.832** | **0.660** | **0.707** | **0.965** |
| RETFound-Hyp | 0.5 | 0.790 | 0.501 | 0.551 | 0.926 |
| RETFound-Hyp | 1.0 | 0.781 | 0.502 | 0.552 | 0.932 |

## Comparison with the main experiment

> [!NOTE]
> **Pending:** the main-experiment models are the c = 0.1 point of the sweep. This table uses
> their values from `results/evaluation/` and will be replaced by the c = 0.1 rows of the
> overall results once the evaluation has finished.

Balanced accuracy of the best sweep curvature vs. the same model in the main experiment
(`results/evaluation/`, trained with c = 0.1).

| Model | Evaluated on | Best sweep (c) | Main experiment | Difference |
|---|---|---:|---:|---:|
| HypViT-9C | 9C | 0.593 (0.05) | 0.687 | -9.4 |
| HypViT-9C | KERMANY | 0.770 (0.3) | 0.843 | -7.3 |
| HypViT-9C | OCTDL | 0.485 (0.3) | 0.504 | -1.9 |
| HypViT-KER | 9C | 0.612 (0.05) | 0.679 | -6.7 |
| HypViT-KER | KERMANY | 0.821 (0.5) | 0.877 | -5.6 |
| HypViT-KER | OCTDL | 0.650 (0.3) | 0.674 | -2.4 |
| RETFound-Hyp | 9C | 0.699 (0.05) | 0.778 | -7.9 |
| RETFound-Hyp | KERMANY | 0.766 (0.05) | 0.754 | +1.2 |
| RETFound-Hyp | OCTDL | 0.660 (0.3) | 0.387 | +27.3 |

## Per-class results (curvature-sensitive classes)

Per-class ROC AUC / recall for each curvature (c = 0.01 / 0.05 / 0.3 / 0.5 / 1.0). The other
classes stay at AUC ≈ 0.92–1.00 for every curvature (see the figures below).

| Dataset | Class (n test) | Model | ROC AUC | Recall |
|---|---|---|---|---|
| 9C | CNV1 (30) | HypViT-KER | 0.955 / 0.966 / 0.967 / 0.724 / 0.667 | 0.00 / 0.10 / 0.00 / 0.00 / 0.00 |
| 9C | CNV1 (30) | RETFound-Hyp | 0.868 / 0.972 / 0.925 / 0.893 / 0.871 | 0.00 / 0.23 / 0.13 / 0.03 / 0.00 |
| 9C | CNV2 (25) | HypViT-KER | 0.935 / 0.923 / 0.875 / 0.747 / 0.593 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| 9C | CNV2 (25) | RETFound-Hyp | 0.854 / 0.970 / 0.934 / 0.858 / 0.674 | 0.00 / 0.16 / 0.00 / 0.00 / 0.04 |
| 9C | CNV3 (83) | HypViT-KER | 0.947 / 0.952 / 0.943 / 0.880 / 0.840 | 0.54 / 0.65 / 0.59 / 0.23 / 0.13 |
| KERMANY | DRUSEN (169) | HypViT-9C | 0.932 / 0.917 / 0.893 / 0.839 / 0.749 | 0.21 / 0.32 / 0.39 / 0.23 / 0.08 |
| KERMANY | DRUSEN (169) | HypViT-KER | 0.971 / 0.973 / 0.956 / 0.937 / 0.886 | 0.30 / 0.40 / 0.37 / 0.40 / 0.20 |
| KERMANY | DME (167) | RETFound-Hyp | 0.961 / 0.960 / 0.954 / 0.933 / 0.931 | 0.35 / 0.41 / 0.43 / 0.20 / 0.24 |
| OCTDL | DME (48) | HypViT-KER | 0.928 / 0.934 / 0.964 / 0.911 / 0.852 | 0.10 / 0.25 / 0.60 / 0.50 / 0.21 |
| OCTDL | RAO (8) | HypViT-KER | 0.957 / 0.960 / 0.998 / 0.850 / 0.655 | 0.00 / 0.00 / 0.50 / 0.00 / 0.00 |
| OCTDL | RAO (8) | RETFound-Hyp | 0.831 / 0.811 / 0.996 / 0.956 / 0.954 | 0.00 / 0.00 / 0.75 / 0.50 / 0.50 |
| OCTDL | VID (18) | HypViT-KER | 0.967 / 0.958 / 0.986 / 0.810 / 0.681 | 0.00 / 0.00 / 0.44 / 0.11 / 0.00 |
| OCTDL | VID (18) | RETFound-Hyp | 0.719 / 0.720 / 0.983 / 0.914 / 0.959 | 0.00 / 0.00 / 0.33 / 0.06 / 0.11 |

## Retrieval (body R@1)

| Model | 9C | KERMANY | OCTDL |
|---|---|---|---|
| HypViT-9C | 0.662 / 0.653 / 0.661 / 0.636 / 0.644 | 0.828 / 0.810 / 0.826 / 0.816 / 0.797 | 0.727 / 0.732 / 0.713 / 0.730 / 0.704 |
| HypViT-KER | 0.693 / 0.691 / 0.689 / 0.678 / 0.663 | 0.847 / 0.867 / 0.867 / 0.848 / 0.819 | 0.795 / 0.776 / 0.787 / 0.801 / 0.757 |
| RETFound-Hyp | 0.664 (all c) | 0.797 (all c) | 0.739 (all c) |

Values for c = 0.01 / 0.05 / 0.3 / 0.5 / 1.0.

## Findings

**Choice of curvature**

1. **c = 0.3 is the best single curvature.** Averaged over all models and datasets it has the
   highest balanced accuracy (0.648), macro-F1 (0.663) and ROC AUC (0.957), also after
   calibration (0.722). It is the best curvature, or within 3 points of it, in 7 of the 9
   model/dataset combinations.
2. **The optimum depends on the dataset.** On 9C, all three models are best at c = 0.05. On
   OCTDL, all three are best at c = 0.3, by a large margin (balanced accuracy +25 to +45 points
   over c ≤ 0.05). KERMANY is the least sensitive: for HypViT-KER, c = 0.05 to 0.5 are within
   about 2 points of each other.

   > [!NOTE]
   > **Hypothesis: optimal curvature follows the branching of the pathological taxonomy.**
   > Higher curvature suits data with more tree-like, branching structure.
   > Ordered from least to most branching: KERMANY < 9C < OCTDL, which matches the
   > order of their optimal curvatures.
   >
   > This is not tested directly here, and it rests on a single run per model and five
   > curvature values (c = 0.1 still pending).
3. **Large curvature hurts.** c = 1.0 is the worst curvature for both HypViT models on 9C and
   KERMANY, and for RETFound-Hyp on KERMANY; on OCTDL only c ≤ 0.05 is worse. It is below the
   optimum for every model on every dataset (balanced accuracy 0.358 to 0.771), and c = 0.5 is
   already clearly below the optimum except for HypViT-KER on KERMANY.
4. **Very small curvature collapses on OCTDL.** At c ≤ 0.05, balanced accuracy is 0.21 to 0.35
   while accuracy is 0.62 to 0.73: the classifier predicts almost only AMD (54% of the test
   set) and finds no RAO or VID sample. For HypViT the ranking is still good (AUC 0.90 to 0.95),
   so this is mainly a decision problem, and calibration recovers part of it (logitadj balanced
   accuracy 0.49 to 0.64). For RETFound-Hyp the ranking also drops (AUC 0.83).

**Models**

5. **RETFound-Hyp is the most curvature-sensitive model.** Its balanced accuracy spans 0.401 to
   0.699 on 9C and 0.207 to 0.660 on OCTDL. Since the RETFound features are identical for every
   c (body R@1 is the same for all curvatures), the whole effect comes from the hyperbolic
   classifier.
6. **KERMANY pretraining beats 9C pretraining at almost every curvature.** On KERMANY and OCTDL,
   HypViT-KER is better than HypViT-9C at all five curvatures. On 9C it is better for
   c ≤ 0.3 and slightly worse at c = 0.5 and 1.0.
7. **The representation changes less than the classifier.** For HypViT, body R@1 varies by at
   most 0.05 across curvatures on each dataset, while balanced accuracy varies by up to 0.36.
   Curvature mostly affects how well the hyperbolic classifier separates the classes, not which
   samples are neighbours.

**Per class**

8. **Curvature matters most for the hard and rare classes.** The classes that change with c are
   the 9C CNV subtypes, KERMANY DRUSEN, and OCTDL DME, RAO and VID. The easy classes (9C GA,
   HEALTHY, STARGARDT; KERMANY CNV, NORMAL; OCTDL NO, AMD) stay at AUC ≥ 0.92 for every c.
9. **9C CNV1 and CNV2 are almost never predicted.** At every curvature, every sweep model has a
   recall of at most 0.23 on CNV1 and 0.16 on CNV2, and mostly 0, even where their AUC is high
   (HypViT-KER CNV1 AUC 0.967 at c = 0.3, recall 0). The hyperbolic main-experiment models find 9
   to 16 of the 30 CNV1 samples, so this is a weakness of the sweep runs, not of the data.
10. **At c = 0.3 the rare OCTDL classes are ranked almost perfectly.** HypViT-KER and
    RETFound-Hyp reach RAO AUC 0.998 / 0.996 and VID AUC 0.986 / 0.983, against 0.66 to 0.81 at
    the worst curvature.

**Comparison with the main experiment**

11. **The sweep models are below the main experiment on 9C and KERMANY.** Even at the best
    curvature, HypViT is 5.6 to 9.4 points of balanced accuracy below the main-experiment model
    on 9C and KERMANY, and RETFound-Hyp is 7.9 points below on 9C. Only RETFound-Hyp on OCTDL is
    much better in the sweep (0.660 at c = 0.3 vs 0.387). The main-experiment RETFound-Hyp on
    OCTDL (AUC 0.841, balanced accuracy 0.387) looks like the sweep's c ≤ 0.05 runs (AUC 0.83,
    0.21), consistent with its curvature c = 0.1 lying between 0.05 and 0.3. *(Pending the c = 0.1
    evaluation.)*

## Caveats

- For HypViT, c changes both the pretraining and the classifier, so the two effects can't be
  separated. For RETFound-Hyp, only the classifier changes.
- **c = 0.1 is not yet included** (see the warning at the top).
- Rare classes have very few test samples (OCTDL RAO n = 8, VID n = 18; 9C CNV2 n = 25, CNV1
  n = 30), so their recall and AUC are unstable.
- Per-class recall depends on the classifier's decision and on class imbalance; AUC does not.
  Read both, and see the `logitadj_` / `biasoff_` metrics for the calibrated decisions.
- *head* R@K uses the classifier logits; use *body* R@K for representation quality.

## ROC AUC comparison figures

**9C**

![9C, HypViT-9C](plots/nineclasses/roc_auc_comparison_pre-nineclasses.png)
![9C, HypViT-KER](plots/nineclasses/roc_auc_comparison_pre-kermany.png)
![9C, RETFound-Hyp](plots/nineclasses/roc_auc_comparison_retfound.png)

**KERMANY**

![KERMANY, HypViT-9C](plots/kermany/roc_auc_comparison_pre-nineclasses.png)
![KERMANY, HypViT-KER](plots/kermany/roc_auc_comparison_pre-kermany.png)
![KERMANY, RETFound-Hyp](plots/kermany/roc_auc_comparison_retfound.png)

**OCTDL**

![OCTDL, HypViT-9C](plots/octdl/roc_auc_comparison_pre-nineclasses.png)
![OCTDL, HypViT-KER](plots/octdl/roc_auc_comparison_pre-kermany.png)
![OCTDL, RETFound-Hyp](plots/octdl/roc_auc_comparison_retfound.png)