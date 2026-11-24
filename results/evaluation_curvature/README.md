# Curvature sweep: evaluation report

Test-split results of the hyperbolic models trained with six curvatures
(`evaluation_summary.csv` and `curvature_*.csv`). 54 models, each run once: the five sweep
curvatures plus the standard models of the main experiment, which use c = 0.1.

Produced by `bin/run_curvature_sweep.sh` (training) and `python evaluate_curvature.py`
(evaluation; same metrics, calibration and plots as `evaluate.py`).

## Setup

| Model | Pretraining | Training on the target dataset |
|---|---|---|
| HypViT-9C | contrastive on NINECLASSES (9C) in hyperbolic space with curvature c | Linear evaluation: backbone and projector frozen, only the classifier trained, with the same c. |
| HypViT-KER | contrastive on KERMANY in hyperbolic space with curvature c | Linear evaluation, as above. |
| RETFound-Hyp | RETFound foundation model (not retrained) | Linear evaluation on the frozen RETFound backbone, hyperbolic classifier with curvature c. |

- **Curvatures:** c ∈ {0.01, 0.05, **0.1 ★**, 0.3, 0.5, 1.0}. ★ = standard model of the main
  experiment (`HypViT_OCTHeavy_*`, `RETFound_Hyp_*`), trained with c = 0.1. For HypViT, c changes
  both the pretraining and the classifier; for RETFound-Hyp it only changes the classifier.
- **Datasets:** `nineclasses` (9C; 9 classes; 1,430 test volumes), `kermany` (KERMANY; 4
  classes; 685 test samples), `octdl` (OCTDL; 7 classes; 567 test samples).
- **Metrics:** accuracy; balanced accuracy (mean per-class recall); macro-F1; macro one-vs-rest
  ROC AUC; per-class recall and ROC AUC; retrieval R@K (*head*: classifier logits, *body*:
  embeddings). `logitadj_` / `biasoff_` columns: the same metrics after re-calibrating the
  classifier's decision on the validation split (`src/calibration.py`).
- The standard `HypViT-pre-octdl` model (evaluated on KERMANY only) is in the CSV but left out of
  the tables and plots.

> [!IMPORTANT]
> **The main experiment's report uses calibrated metrics.** Its balanced accuracies for the
> hyperbolic models are exactly the `logitadj_balanced_accuracy` of the c = 0.1 models here
> (e.g. HypViT-9C on 9C: 0.687; RETFound-Hyp on OCTDL: 0.387). Compare it with the
> **calibrated** table below, not with the uncalibrated overall results.

### Calibrated vs. uncalibrated

Both use the same trained model. The difference is how the predicted class is chosen from the
classifier's scores (logits).

- **Uncalibrated:** the prediction is the class with the highest logit. The datasets are
  imbalanced (AMD is 54% of OCTDL; CNV1 and CNV2 about 2% each of 9C), and the classifier learns
  to favour the frequent classes, so rare classes seldom get the highest score and their recall
  drops, sometimes to 0.
- **Calibrated:** the decision is re-adjusted on the **validation** split after training, without
  retraining the model; the test split is only used for reporting (`src/calibration.py`).
  - `logitadj` (logit adjustment): subtracts a class-frequency term from each logit, pushing
    frequent classes down and rare ones up; its strength τ is tuned on the validation split.
  - `biasoff` (bias offsets): learns one additive offset per class on the validation split.

| | Uncalibrated | Calibrated |
|---|---|---|
| Model and embeddings | same | same |
| ROC AUC, retrieval R@K | same | same (the ranking of samples does not change) |
| Accuracy, balanced accuracy, F1, per-class recall | affected by class imbalance | usually higher on rare classes |

ROC AUC measures how well a model ranks the classes; calibrated balanced accuracy measures its
decisions. The two can differ a lot, e.g. HypViT-KER CNV1 on 9C at c = 0.3 has AUC 0.967 but an uncalibrated recall of 0, and RETFound-Hyp
on OCTDL at c = 0.1 has balanced accuracy 0.232 uncalibrated vs 0.387 calibrated.

## Effect of curvature

![Balanced accuracy vs. curvature](plots/curvature_balanced_accuracy.png)
![ROC AUC vs. curvature](plots/curvature_roc_auc.png)

Also in `plots/`: `curvature_accuracy.png`, `curvature_f1_macro.png`.

**Mean balanced accuracy per curvature**

| c | All 9 combinations | 9C + KERMANY (6) | OCTDL (3) | All, calibrated (logitadj) | Mean ROC AUC |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.493 | 0.618 | 0.242 | 0.619 | 0.935 |
| 0.05 | 0.559 | **0.709** | 0.261 | 0.669 | 0.944 |
| **0.1 ★** | 0.575 | 0.708 | 0.309 | 0.687 | 0.945 |
| **0.3** | **0.648** | 0.672 | **0.598** | **0.722** | **0.957** |
| 0.5 | 0.546 | 0.597 | 0.444 | 0.641 | 0.922 |
| 1.0 | 0.512 | 0.555 | 0.425 | 0.629 | 0.904 |

## Overall results

Uncalibrated. Bold: best curvature within each model, per metric. ★ = standard model (c = 0.1).

**9C (`nineclasses`)**

| Model | c | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| HypViT-9C | 0.01 | 0.702 | 0.511 | 0.528 | 0.946 |
| HypViT-9C | 0.05 | 0.743 | 0.593 | 0.593 | **0.954** |
| HypViT-9C | 0.1 ★ | **0.752** | **0.612** | **0.629** | 0.950 |
| HypViT-9C | 0.3 | 0.730 | 0.565 | 0.570 | 0.948 |
| HypViT-9C | 0.5 | 0.678 | 0.505 | 0.518 | 0.919 |
| HypViT-9C | 1.0 | 0.641 | 0.423 | 0.436 | 0.909 |
| HypViT-KER | 0.01 | 0.724 | 0.550 | 0.567 | 0.954 |
| HypViT-KER | 0.05 | 0.766 | 0.612 | 0.618 | 0.961 |
| HypViT-KER | 0.1 ★ | **0.776** | **0.620** | **0.627** | **0.961** |
| HypViT-KER | 0.3 | 0.735 | 0.570 | 0.576 | 0.950 |
| HypViT-KER | 0.5 | 0.669 | 0.467 | 0.490 | 0.890 |
| HypViT-KER | 1.0 | 0.623 | 0.401 | 0.416 | 0.861 |
| RETFound-Hyp | 0.01 | 0.635 | 0.401 | 0.404 | 0.914 |
| RETFound-Hyp | 0.05 | **0.833** | 0.699 | 0.715 | 0.980 |
| RETFound-Hyp | 0.1 ★ | 0.831 | **0.699** | **0.718** | **0.980** |
| RETFound-Hyp | 0.3 | 0.732 | 0.564 | 0.585 | 0.952 |
| RETFound-Hyp | 0.5 | 0.656 | 0.446 | 0.462 | 0.927 |
| RETFound-Hyp | 1.0 | 0.673 | 0.480 | 0.501 | 0.909 |

**KERMANY**

| Model | c | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| HypViT-9C | 0.01 | 0.728 | 0.725 | 0.688 | 0.962 |
| HypViT-9C | 0.05 | 0.771 | 0.768 | 0.745 | **0.962** |
| HypViT-9C | 0.1 ★ | **0.790** | **0.787** | **0.772** | 0.960 |
| HypViT-9C | 0.3 | 0.772 | 0.770 | 0.753 | 0.947 |
| HypViT-9C | 0.5 | 0.699 | 0.696 | 0.666 | 0.921 |
| HypViT-9C | 1.0 | 0.644 | 0.641 | 0.584 | 0.893 |
| HypViT-KER | 0.01 | 0.787 | 0.784 | 0.757 | 0.982 |
| HypViT-KER | 0.05 | 0.816 | 0.814 | 0.799 | **0.984** |
| HypViT-KER | 0.1 ★ | **0.835** | **0.833** | **0.825** | 0.983 |
| HypViT-KER | 0.3 | 0.810 | 0.808 | 0.790 | 0.981 |
| HypViT-KER | 0.5 | 0.823 | 0.821 | 0.804 | 0.973 |
| HypViT-KER | 1.0 | 0.774 | 0.771 | 0.727 | 0.959 |
| RETFound-Hyp | 0.01 | 0.743 | 0.738 | 0.718 | 0.971 |
| RETFound-Hyp | 0.05 | **0.771** | **0.766** | **0.752** | 0.972 |
| RETFound-Hyp | 0.1 ★ | 0.704 | 0.698 | 0.673 | 0.974 |
| RETFound-Hyp | 0.3 | 0.762 | 0.757 | 0.743 | **0.975** |
| RETFound-Hyp | 0.5 | 0.651 | 0.644 | 0.596 | 0.962 |
| RETFound-Hyp | 1.0 | 0.622 | 0.615 | 0.554 | 0.958 |

**OCTDL**

| Model | c | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| HypViT-9C | 0.01 | 0.654 | 0.233 | 0.209 | 0.910 |
| HypViT-9C | 0.05 | 0.649 | 0.228 | 0.205 | 0.904 |
| HypViT-9C | 0.1 ★ | 0.681 | 0.260 | 0.236 | 0.898 |
| HypViT-9C | 0.3 | **0.760** | **0.485** | **0.527** | **0.924** |
| HypViT-9C | 0.5 | 0.728 | 0.395 | 0.429 | 0.880 |
| HypViT-9C | 1.0 | 0.714 | 0.358 | 0.374 | 0.880 |
| HypViT-KER | 0.01 | 0.697 | 0.287 | 0.293 | 0.947 |
| HypViT-KER | 0.05 | 0.730 | 0.346 | 0.370 | 0.949 |
| HypViT-KER | 0.1 ★ | 0.785 | 0.436 | 0.463 | 0.955 |
| HypViT-KER | 0.3 | **0.840** | **0.650** | **0.714** | **0.967** |
| HypViT-KER | 0.5 | 0.776 | 0.437 | 0.459 | 0.899 |
| HypViT-KER | 1.0 | 0.762 | 0.416 | 0.415 | 0.837 |
| RETFound-Hyp | 0.01 | 0.621 | 0.207 | 0.192 | 0.831 |
| RETFound-Hyp | 0.05 | 0.624 | 0.210 | 0.194 | 0.826 |
| RETFound-Hyp | 0.1 ★ | 0.651 | 0.232 | 0.212 | 0.841 |
| RETFound-Hyp | 0.3 | **0.832** | **0.660** | **0.707** | **0.965** |
| RETFound-Hyp | 0.5 | 0.790 | 0.501 | 0.551 | 0.926 |
| RETFound-Hyp | 1.0 | 0.781 | 0.502 | 0.552 | 0.932 |

## Calibrated balanced accuracy (logitadj)

Comparable with the main experiment's report. Values for c = 0.01 / 0.05 / **0.1 ★** / 0.3 /
0.5 / 1.0; the best curvature in bold.

| Model | 9C | KERMANY | OCTDL |
|---|---|---|---|
| HypViT-9C | 0.607 / 0.658 / **0.687** / 0.621 / 0.596 / 0.591 | 0.803 / 0.829 / **0.843** / 0.837 / 0.783 / 0.732 | 0.486 / 0.487 / 0.504 / **0.618** / 0.509 / 0.542 |
| HypViT-KER | 0.632 / 0.665 / **0.679** / 0.643 / 0.599 / 0.557 | 0.826 / 0.851 / **0.877** / 0.842 / 0.869 / 0.830 | 0.582 / 0.642 / 0.674 / **0.753** / 0.495 / 0.432 |
| RETFound-Hyp | 0.526 / 0.737 / **0.778** / 0.658 / 0.608 / 0.631 | 0.721 / 0.793 / 0.754 / **0.812** / 0.754 / 0.778 | 0.383 / 0.355 / 0.387 / **0.716** / 0.558 / 0.565 |

## Per-class results (curvature-sensitive classes)

Per-class ROC AUC / recall (uncalibrated) for c = 0.01 / 0.05 / 0.1 ★ / 0.3 / 0.5 / 1.0. The
other classes stay at AUC ≈ 0.92–1.00 for every curvature (see the figures below).

| Dataset | Class (n test) | Model | ROC AUC | Recall |
|---|---|---|---|---|
| 9C | CNV1 (30) | HypViT-KER | 0.955 / 0.966 / 0.965 / 0.967 / 0.724 / 0.667 | 0.00 / 0.10 / 0.03 / 0.00 / 0.00 / 0.00 |
| 9C | CNV1 (30) | RETFound-Hyp | 0.868 / 0.972 / 0.979 / 0.925 / 0.893 / 0.871 | 0.00 / 0.23 / 0.23 / 0.13 / 0.03 / 0.00 |
| 9C | CNV2 (25) | HypViT-KER | 0.935 / 0.923 / 0.924 / 0.875 / 0.747 / 0.593 | 0.00 / 0.00 / 0.04 / 0.00 / 0.00 / 0.00 |
| 9C | CNV2 (25) | RETFound-Hyp | 0.854 / 0.970 / 0.973 / 0.934 / 0.858 / 0.674 | 0.00 / 0.16 / 0.20 / 0.00 / 0.00 / 0.04 |
| 9C | CNV3 (83) | HypViT-KER | 0.947 / 0.952 / 0.951 / 0.943 / 0.880 / 0.840 | 0.54 / 0.65 / 0.72 / 0.59 / 0.23 / 0.13 |
| KERMANY | DRUSEN (169) | HypViT-9C | 0.932 / 0.917 / 0.903 / 0.893 / 0.839 / 0.749 | 0.21 / 0.32 / 0.40 / 0.38 / 0.23 / 0.08 |
| KERMANY | DRUSEN (169) | HypViT-KER | 0.971 / 0.973 / 0.966 / 0.956 / 0.937 / 0.886 | 0.30 / 0.40 / 0.50 / 0.37 / 0.40 / 0.20 |
| KERMANY | DME (167) | RETFound-Hyp | 0.961 / 0.960 / 0.979 / 0.954 / 0.933 / 0.931 | 0.35 / 0.41 / 0.32 / 0.43 / 0.20 / 0.24 |
| OCTDL | DME (48) | HypViT-KER | 0.928 / 0.934 / 0.944 / 0.964 / 0.911 / 0.852 | 0.10 / 0.25 / 0.46 / 0.60 / 0.50 / 0.21 |
| OCTDL | RAO (8) | HypViT-KER | 0.957 / 0.960 / 0.969 / 0.998 / 0.850 / 0.655 | 0.00 / 0.00 / 0.00 / 0.50 / 0.00 / 0.00 |
| OCTDL | RAO (8) | RETFound-Hyp | 0.831 / 0.811 / 0.818 / 0.996 / 0.956 / 0.954 | 0.00 / 0.00 / 0.00 / 0.75 / 0.50 / 0.50 |
| OCTDL | VID (18) | HypViT-KER | 0.967 / 0.958 / 0.962 / 0.986 / 0.810 / 0.681 | 0.00 / 0.00 / 0.06 / 0.44 / 0.11 / 0.00 |
| OCTDL | VID (18) | RETFound-Hyp | 0.719 / 0.720 / 0.736 / 0.983 / 0.914 / 0.959 | 0.00 / 0.00 / 0.00 / 0.33 / 0.06 / 0.11 |

## Retrieval (body R@1)

Values for c = 0.01 / 0.05 / 0.1 ★ / 0.3 / 0.5 / 1.0.

| Model | 9C | KERMANY | OCTDL |
|---|---|---|---|
| HypViT-9C | 0.662 / 0.653 / 0.655 / 0.661 / 0.636 / 0.644 | 0.828 / 0.810 / 0.818 / 0.826 / 0.816 / 0.797 | 0.727 / 0.732 / 0.755 / 0.713 / 0.730 / 0.704 |
| HypViT-KER | 0.693 / 0.691 / 0.683 / 0.689 / 0.678 / 0.663 | 0.847 / 0.867 / 0.861 / 0.867 / 0.848 / 0.819 | 0.795 / 0.776 / 0.822 / 0.787 / 0.801 / 0.757 |
| RETFound-Hyp | 0.664 (all c) | 0.797 (all c) | 0.739 (all c) |

## Findings

**Choice of curvature**

1. **The best curvature is c = 0.1 on 9C and KERMANY and c = 0.3 on OCTDL.**
   The standard c = 0.1 has the best balanced accuracy in 5 of the 6 model/dataset combinations
   on 9C and KERMANY (all but RETFound-Hyp on KERMANY), both uncalibrated and calibrated. On
   OCTDL, c = 0.3 is best for all three models. Averaged over all 9 combinations, c = 0.3 has the
   highest balanced accuracy (0.648 vs 0.575 for c = 0.1). This average is driven by OCTDL.
   On 9C and KERMANY, c = 0.05 and 0.1 are best (0.709 / 0.708) and c = 0.3 is lower (0.672).
2. **The optimum depends on the dataset.** On 9C, c = 0.05 and 0.1 are within 2 points of each
   other for all three models and clearly above the rest. On OCTDL, c = 0.3 is better
   (balanced accuracy +21 to +43 points over c = 0.1). KERMANY is the least sensitive: for
   HypViT-KER, c = 0.05 to 0.5 are within about 3 points of each other.

   > [!NOTE]
   > **Hypothesis: optimal curvature follows the branching of the pathological taxonomy.**
   > Higher curvature suits data with more tree-like, branching structure.
   > Ordered from least to most branching: KERMANY < 9C < OCTDL, which matches the
   > order of their optimal curvatures.
   >
   > This is not tested directly here, and it rests on a single run per model and six
   > curvature values.
3. **Large curvature hurts.** c = 1.0 is the worst curvature for both HypViT models on 9C and
   KERMANY, and for RETFound-Hyp on KERMANY; on OCTDL only the small curvatures are worse
   (c ≤ 0.05, and c = 0.1 except for HypViT-KER). It is below the
   optimum for every model on every dataset (balanced accuracy 0.358 to 0.771), and c = 0.5 is
   already clearly below the optimum except for HypViT-KER on KERMANY.
4. **Small curvatures (c ≤ 0.1) perform poorly on OCTDL.** At c ≤ 0.1, balanced
   accuracy is 0.21 to 0.44 while accuracy is 0.62 to 0.79: the classifier predicts almost only
   AMD (54% of the test set; AMD recall 0.97 to 0.99) and finds no RAO sample and at most one VID
   sample. For HypViT the ranking is still good (AUC 0.90 to 0.96), so this is mainly a decision
   problem, and calibration recovers part of it (logitadj balanced accuracy 0.49 to 0.67). For
   RETFound-Hyp the ranking also drops (AUC 0.83 to 0.84).

**Models**

5. **RETFound-Hyp is the most curvature-sensitive model.** Its balanced accuracy spans 0.401 to
   0.699 on 9C and 0.207 to 0.660 on OCTDL. Since the RETFound features are identical for every
   c (body R@1 is the same for all curvatures), the differences are caused by the hyperbolic classifier.
   On KERMANY, c = 0.1 is lower than both c = 0.05 and c = 0.3 (0.698 vs 0.766 at c = 0.05
   and 0.757 at c = 0.3), mainly from a lower DME recall (0.32).
6. **KERMANY pretraining beats 9C pretraining at almost every curvature.** On KERMANY and OCTDL,
   HypViT-KER is better than HypViT-9C at all six curvatures. On 9C it is better for
   c ≤ 0.3 and slightly worse at c = 0.5 and 1.0.
7. **The representation changes less than the classifier.** For HypViT, body R@1 varies by at
   most 0.07 across curvatures on each dataset, while balanced accuracy varies by up to 0.36.
   Curvature therefore mainly affects how well the hyperbolic classifier separates the classes;
   the nearest neighbours of each sample change little.

**Per class**

8. **Curvature matters most for the hard and rare classes.** The classes that change with c are
   the 9C CNV subtypes, KERMANY DRUSEN, and OCTDL DME, RAO and VID. The easy classes (9C GA,
   HEALTHY, STARGARDT; KERMANY CNV, NORMAL; OCTDL NO, AMD) stay at AUC ≥ 0.92 for every c.
9. **Without calibration, 9C CNV1 and CNV2 are almost never predicted.** At every curvature,
   every model has an uncalibrated recall of at most 0.23 on CNV1 and 0.20 on CNV2, even where
   their AUC is high (HypViT-KER CNV1 AUC 0.967 at c = 0.3, recall 0). Calibration improves this:
   at c = 0.1 the logitadj recall is 0.53 (HypViT-9C), 0.30 (HypViT-KER) and 0.53
   (RETFound-Hyp) on CNV1, and 0.40 / 0.28 / 0.56 on CNV2.
10. **At c = 0.3 the rare OCTDL classes are ranked almost perfectly.** HypViT-KER and
    RETFound-Hyp reach RAO AUC 0.998 / 0.996 and VID AUC 0.986 / 0.983, against 0.66 to 0.81 at
    the worst curvature. At c = 0.1, RETFound-Hyp has only RAO 0.818 and VID 0.736.

**Relation to the main experiment**

11. **The weak OCTDL results of the main experiment are related to the curvature.** With calibration (the
    metrics of the main report), c = 0.1 is the best curvature for HypViT on 9C and KERMANY and
    for RETFound-Hyp on 9C. On OCTDL, c = 0.3 would
    improve the calibrated balanced accuracy of every model: HypViT-9C 0.504 → 0.618 (+11.4),
    HypViT-KER 0.674 → 0.753 (+7.9), and RETFound-Hyp 0.387 → 0.716 (+32.9). RETFound-Hyp's
    poor OCTDL result in the main report (0.387) is therefore likely due to the choice of
    curvature.

## Caveats

- One run per model, and only six curvature values. Differences of a few points between
  neighbouring curvatures, and AUC differences of about 0.01, are not established.
- For HypViT, c changes both the pretraining and the classifier, so the two effects can't be
  separated. For RETFound-Hyp, only the classifier changes.
- Rare classes have very few test samples (OCTDL RAO n = 8, VID n = 18; 9C CNV2 n = 25, CNV1
  n = 30), so their recall and AUC are unstable.
- Per-class recall depends on the classifier's decision and on class imbalance; AUC does not.
  Both should be reported; the `logitadj_` / `biasoff_` metrics give the calibrated decisions.
- *head* R@K uses the classifier logits; use *body* R@K for representation quality.

## ROC AUC comparison figures

**9C**

GA, HEALTHY, IAMD and STARGARDT stay at AUC ≥ 0.92 for every model and curvature. The **CNV
subtypes** are the classes most affected by curvature: for HypViT-KER, CNV1 / CNV2 fall from 0.92–0.97 at
c ≤ 0.1 to 0.72 / 0.75 at c = 0.5 and 0.67 / 0.59 at c = 1.0; HypViT-9C drops less (0.82 / 0.80
at c = 1.0). RETFound-Hyp is best at c = 0.05–0.1 on every class (CNV2 0.97, against 0.67 at
c = 1.0) and clearly weaker at c = 0.01 (0.85–0.97).

![9C, HypViT-9C](plots/nineclasses/roc_auc_comparison_pre-nineclasses.png)
![9C, HypViT-KER](plots/nineclasses/roc_auc_comparison_pre-kermany.png)
![9C, RETFound-Hyp](plots/nineclasses/roc_auc_comparison_retfound.png)

**KERMANY**

CNV and NORMAL are ≥ 0.93 everywhere. **DRUSEN** is the only class with a clear trend: for both
HypViT models its AUC falls steadily as c grows (HypViT-KER 0.97 → 0.89, HypViT-9C 0.93 → 0.75
from c = 0.01 to 1.0). RETFound-Hyp is the most stable model here (DRUSEN 0.93–0.99); its DME
AUC is highest at c = 0.1 (0.98) and lowest at c ≥ 0.5 (0.93).

![KERMANY, HypViT-9C](plots/kermany/roc_auc_comparison_pre-nineclasses.png)
![KERMANY, HypViT-KER](plots/kermany/roc_auc_comparison_pre-kermany.png)
![KERMANY, RETFound-Hyp](plots/kermany/roc_auc_comparison_retfound.png)

**OCTDL**

c = 0.3 gives the best or near-best AUC on almost every class for all three models. The rare
classes react most: for HypViT-KER, RAO / VID reach 1.00 / 0.99 at c = 0.3 but fall to
0.65 / 0.68 at c = 1.0. HypViT-9C is flatter (0.82–0.99), with its peak also at c = 0.3 (RAO
0.99). RETFound-Hyp has the lowest AUC at c ≤ 0.1 on every class (0.72–0.93, VID 0.72–0.74)
and reaches 0.90–1.00 at c = 0.3. This explains the poor performance of the standard c = 0.1 on
this dataset.

![OCTDL, HypViT-9C](plots/octdl/roc_auc_comparison_pre-nineclasses.png)
![OCTDL, HypViT-KER](plots/octdl/roc_auc_comparison_pre-kermany.png)
![OCTDL, RETFound-Hyp](plots/octdl/roc_auc_comparison_retfound.png)