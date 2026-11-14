# Evaluation report

Test-split results of four models on three datasets (`evaluation_summary.csv` and `summary_*.csv`). Each model was run once.

## Setup

| Model | Training |
|---|---|
| SupervisedE2E | Euclidean ViT trained end-to-end with labels on the train split of each target dataset (used as reference baseline). |
| EucViT, SphViT, HypViT | ViT pretrained contrastively on 9C in Euclidean, spherical, or hyperbolic space, then linear evaluation: backbone and projector frozen, only the classifier trained. |

- **Datasets:** `nineclasses` (9C; 9 classes: CNV1, CNV2, CNV3, DME, GA, HEALTHY, IAMD, RVO, STARGARDT; 1,430 test volumes), `kermany` (4 classes: CNV, DME, DRUSEN, NORMAL; 685 test samples), `octdl` (7 classes: AMD, DME, ERM, NO, RAO, RVO, VID; 567 test samples). 
- **Transfer:** the KERMANY and OCTDL rows of EucViT, SphViT, and HypViT use the 9C-pretrained backbones (`pretrain_dataset = nineclasses`).
- **Metrics:** accuracy; balanced accuracy (mean per-class recall); macro-F1; macro one-vs-rest ROC AUC from the classifier softmax; per-class recall (argmax) and ROC AUC.
- **Retrieval R@K:** fraction of test samples with at least one same-class sample among their K nearest neighbours (self excluded). *head* uses the classifier logits, *body* the embeddings.

## Overall results

Bold: best of the three frozen models. All models are evaluated on the test split. SupervisedE2E is trained end-to-end on the train split of each target dataset; the other three only train a linear head on that split.

**9C (`nineclasses`)**

| Model | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---:|---:|---:|---:|
| SupervisedE2E (reference) | 0.792 | 0.703 | 0.698 | 0.966 |
| EucViT | 0.683 | 0.477 | 0.488 | 0.941 |
| SphViT | 0.683 | 0.598 | 0.602 | 0.892 |
| HypViT | **0.752** | **0.612** | **0.629** | **0.950** |

**KERMANY**

| Model | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---:|---:|---:|---:|
| SupervisedE2E (reference) | 0.869 | 0.867 | 0.866 | 0.986 |
| EucViT | 0.657 | 0.653 | 0.601 | 0.937 |
| SphViT | 0.501 | 0.497 | 0.451 | 0.836 |
| HypViT | **0.790** | **0.787** | **0.772** | **0.960** |

**OCTDL**

| Model | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---:|---:|---:|---:|
| SupervisedE2E (reference) | 0.813 | 0.680 | 0.700 | 0.951 |
| EucViT | 0.661 | 0.238 | 0.209 | 0.891 |
| SphViT | 0.679 | **0.292** | **0.274** | 0.828 |
| HypViT | **0.681** | 0.260 | 0.236 | **0.898** |

## 9C: per-class results


| Class | n | Recall: Sup | Euc | Sph | Hyp | AUC: Sup | Euc | Sph | Hyp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNV1 | 30 | 0.433 | 0.000 | 0.200 | 0.200 | 0.956 | 0.933 | 0.768 | 0.931 |
| CNV2 | 25 | 0.320 | 0.000 | 0.360 | 0.040 | 0.925 | 0.902 | 0.804 | 0.905 |
| CNV3 | 83 | 0.590 | 0.446 | 0.506 | 0.639 | 0.966 | 0.938 | 0.895 | 0.935 |
| DME | 327 | 0.847 | 0.755 | 0.654 | 0.826 | 0.959 | 0.912 | 0.873 | 0.947 |
| GA | 136 | 0.860 | 0.757 | 0.757 | 0.831 | 0.985 | 0.974 | 0.973 | 0.980 |
| HEALTHY | 223 | 0.812 | 0.713 | 0.646 | 0.776 | 0.984 | 0.953 | 0.933 | 0.967 |
| IAMD | 338 | 0.855 | 0.852 | 0.843 | 0.849 | 0.975 | 0.946 | 0.899 | 0.961 |
| RVO | 229 | 0.716 | 0.590 | 0.620 | 0.633 | 0.955 | 0.926 | 0.913 | 0.938 |
| STARGARDT | 39 | 0.897 | 0.179 | 0.795 | 0.718 | 0.986 | 0.989 | 0.974 | 0.989 |

## 9C: retrieval

| Model | head R@1 | body R@1 | body R@8 | body R@32 |
|---|---:|---:|---:|---:|
| SupervisedE2E | 0.722 | 0.754 | 0.941 | 0.979 |
| EucViT | 0.583 | 0.634 | 0.942 | 0.987 |
| SphViT | 0.631 | 0.640 | 0.934 | 0.984 |
| HypViT | 0.673 | 0.655 | 0.941 | 0.986 |

## Transfer: per-class recall

**KERMANY**

| Model | CNV | DME | DRUSEN | NORMAL |
|---|---:|---:|---:|---:|
| SupervisedE2E | 0.983 | 0.886 | 0.604 | 0.994 |
| EucViT | 0.893 | 0.617 | 0.118 | 0.982 |
| SphViT | 0.640 | 0.293 | 0.059 | 0.994 |
| HypViT | 0.938 | 0.838 | 0.402 | 0.971 |
| *n (test)* | 178 | 167 | 169 | 171 |

**OCTDL**

| Model | AMD | DME | ERM | NO | RAO | RVO | VID |
|---|---:|---:|---:|---:|---:|---:|---:|
| SupervisedE2E | 0.931 | 0.646 | 0.510 | 0.815 | 0.750 | 0.500 | 0.611 |
| EucViT | 0.984 | 0.000 | 0.000 | 0.685 | 0.000 | 0.000 | 0.000 |
| SphViT | 0.912 | 0.083 | 0.020 | 0.898 | 0.000 | 0.133 | 0.000 |
| HypViT | 0.977 | 0.042 | 0.020 | 0.778 | 0.000 | 0.000 | 0.000 |
| *n (test)* | 306 | 48 | 49 | 108 | 8 | 30 | 18 |

## Findings

1. **9C.** HypViT is the best frozen model on all four metrics. Against EucViT it gains +7.0 points accuracy, +13.5 balanced accuracy, +14.1 macro-F1, and +0.9 AUC. Against SphViT the balanced-accuracy and F1 gaps are small (+1.4 and +2.7), the AUC gap is large (+5.8). The gap to SupervisedE2E is -4.0 accuracy, -9.1 balanced accuracy, and -1.5 AUC.
2. **Where the AUC gain comes from.** The gain over EucViT is on DME (+0.035), IAMD (+0.015), HEALTHY (+0.013), RVO (+0.012), and GA (+0.005). For CNV1, CNV2, and CNV3 the AUC is within 0.003 of EucViT, so the aggregate gain is not specific to the CNV subtypes.
3. **Rare CNV subtypes.** Recall on CNV1 and CNV2 is low for every model. EucViT finds 0/30 and 0/25, SphViT 6/30 and 9/25, HypViT 6/30 and 1/25. On CNV3 HypViT reaches 53/83, against 42/83 (SphViT), 37/83 (EucViT), and 49/83 for SupervisedE2E.
4. **AUC and recall disagree.** EucViT has a STARGARDT AUC of 0.989 (as high as HypViT, 0.989) but finds only 7/39 volumes (SphViT 31/39, HypViT 28/39): the ranking is good, the argmax decision is biased towards frequent classes.
5. **Retrieval.** Body R@1 is close for the three frozen models (0.634 / 0.640 / 0.655 for Euc / Sph / Hyp) and below SupervisedE2E (0.754). At R@8 they are within one point (0.934 to 0.942).
6. **KERMANY (transfer).** HypViT > EucViT > SphViT on every metric. HypViT is 7.9 points accuracy and 2.6 points AUC below SupervisedE2E, which is trained end-to-end on the KERMANY train split. DRUSEN is the hardest class (recall 0.604 / 0.402 / 0.118 / 0.059 for Sup / Hyp / Euc / Sph).
7. **OCTDL (transfer).** Accuracy (0.66 to 0.68) hides a collapse: balanced accuracy is 0.24 to 0.29 and macro-F1 0.21 to 0.27, against 0.68 and 0.70 for SupervisedE2E. The frozen models recover almost only AMD and NO; recall on DME, ERM, RAO, RVO, and VID is at most 0.133. AUC still separates them: HypViT 0.898, EucViT 0.891, SphViT 0.828, SupervisedE2E 0.951.

## Caveats

- One run per model and no confidence intervals. AUC differences of about 0.01 and differences of a few samples in CNV1 (n = 30) and CNV2 (n = 25) are not established.
- The hyperbolic model was pretrained with temperature 0.2, the Euclidean and spherical ones with 0.1, so the geometry comparison is not fully controlled.
- SupervisedE2E is a separate model per dataset, with all weights trained on that dataset's train split, so it is not directly comparable to the transfer rows.
- Per-class recall uses the argmax of a linear head on frozen features and is sensitive to class imbalance; AUC is not. Read both.
- *head* R@K uses the metric of each model's space on the classifier logits. Use *body* R@K for representation quality.
- The KERMANY test split has 685 samples from 635 unique `PatientID`s, so some patients contribute several samples; the OCTDL test CSV has no patient identifier, so patient-level independence cannot be checked there. 9C has one sample per volume (1,430 unique `FileSetId`s).
- OCTDL has few test samples in its rare classes (RAO n = 8, VID n = 18, RVO n = 30, DME n = 48, ERM n = 49), so their recalls are unstable.

## ROC AUC Comparison Figures

Per-class ROC AUC:

![9C](plots/nineclasses/roc_auc_comparison.png)
![KERMANY](plots/kermany/roc_auc_comparison.png)
![OCTDL](plots/octdl/roc_auc_comparison.png)


## Confusion Matrices and Embedding Projection Report
- [Confusion matrices and embeddings](confusion_embeddings_report.md): per-class analysis with plots