# Evaluation report

Test-split results of ten models on three datasets (`evaluation_summary.csv` and `summary_*.csv`). Each model was run once.

## Setup

| Model | Pretraining | Training on the target dataset |
|---|---|---|
| SupervisedE2E | none | Euclidean ViT trained end-to-end with labels on the train split of each target dataset (reference baseline). |
| EucViT-9C, SphViT-9C, HypViT-9C | contrastive on 9C, in Euclidean, spherical, or hyperbolic space | Linear evaluation: backbone and projector frozen, only the classifier trained. |
| EucViT-KER, SphViT-KER, HypViT-KER | contrastive on KERMANY, in Euclidean, spherical, or hyperbolic space | Linear evaluation, as above. |
| RETFound-Euc, RETFound-Sph, RETFound-Hyp | RETFound foundation model | Linear evaluation on the frozen RETFound backbone, classifier in Euclidean, spherical, or hyperbolic space. |

- **Datasets:** `nineclasses` (9C; 9 classes: CNV1, CNV2, CNV3, DME, GA, HEALTHY, IAMD, RVO, STARGARDT; 1,430 test volumes), `kermany` (KERMANY; 4 classes: CNV, DME, DRUSEN, NORMAL; 685 test samples), `octdl` (OCTDL; 7 classes: AMD, DME, ERM, NO, RAO, RVO, VID; 567 test samples).
- **In-domain vs. transfer:** the 9C-pretrained ViTs are in-domain on 9C and transfer to KERMANY and OCTDL. The KERMANY-pretrained ViTs are in-domain on KERMANY and transfer to 9C and OCTDL. OCTDL is a transfer target for every pretrained model.
- **Metrics:** accuracy; balanced accuracy (mean per-class recall); macro-F1; macro one-vs-rest ROC AUC from the classifier softmax; per-class recall and ROC AUC.
- **Retrieval R@K:** fraction of test samples with at least one same-class sample among their K nearest neighbours (self excluded). *head* uses the classifier logits, *body* the embeddings.

## Overall results

Bold: best of the three geometries within each pretraining group (9C-pretrained, KERMANY-pretrained, RETFound). SupervisedE2E is trained end-to-end on the train split of each target dataset; all other models only train a linear head on that split.

**9C (`nineclasses`)**

| Model | Pretraining | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---|---:|---:|---:|---:|
| SupervisedE2E (reference) | none | 0.746 | 0.702 | 0.642 | 0.966 |
| EucViT-9C | 9C (in-domain) | 0.655 | 0.578 | 0.538 | 0.941 |
| SphViT-9C | 9C (in-domain) | 0.662 | 0.593 | 0.566 | 0.892 |
| HypViT-9C | 9C (in-domain) | **0.737** | **0.687** | **0.656** | **0.950** |
| EucViT-KER | KERMANY | 0.682 | 0.618 | 0.577 | 0.949 |
| SphViT-KER | KERMANY | 0.604 | 0.501 | 0.496 | 0.851 |
| HypViT-KER | KERMANY | **0.766** | **0.679** | **0.656** | **0.961** |
| RETFound-Euc | RETFound | 0.814 | 0.773 | 0.729 | **0.981** |
| RETFound-Sph | RETFound | 0.361 | 0.246 | 0.230 | 0.731 |
| RETFound-Hyp | RETFound | **0.836** | **0.778** | **0.752** | 0.980 |

**KERMANY**

| Model | Pretraining | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---|---:|---:|---:|---:|
| SupervisedE2E (reference) | none | 0.874 | 0.873 | 0.876 | 0.986 |
| EucViT-9C | 9C | 0.726 | 0.723 | 0.720 | 0.937 |
| SphViT-9C | 9C | 0.635 | 0.637 | 0.634 | 0.836 |
| HypViT-9C | 9C | **0.844** | **0.843** | **0.840** | **0.960** |
| EucViT-KER | KERMANY (in-domain) | 0.828 | 0.826 | 0.828 | 0.980 |
| SphViT-KER | KERMANY (in-domain) | 0.815 | 0.814 | 0.811 | 0.955 |
| HypViT-KER | KERMANY (in-domain) | **0.879** | **0.877** | **0.878** | **0.983** |
| RETFound-Euc | RETFound | 0.723 | 0.717 | 0.697 | **0.988** |
| RETFound-Sph | RETFound | 0.577 | 0.579 | 0.567 | 0.757 |
| RETFound-Hyp | RETFound | **0.759** | **0.754** | **0.746** | 0.974 |

**OCTDL**

| Model | Pretraining | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---|---:|---:|---:|---:|
| SupervisedE2E (reference) | none | 0.808 | 0.688 | 0.691 | 0.951 |
| EucViT-9C | 9C | 0.660 | 0.479 | 0.403 | 0.891 |
| SphViT-9C | 9C | 0.571 | 0.390 | 0.330 | 0.828 |
| HypViT-9C | 9C | **0.704** | **0.504** | **0.442** | **0.898** |
| EucViT-KER | KERMANY | 0.758 | 0.615 | 0.563 | 0.937 |
| SphViT-KER | KERMANY | 0.653 | 0.371 | 0.348 | 0.870 |
| HypViT-KER | KERMANY | **0.802** | **0.674** | **0.681** | **0.955** |
| RETFound-Euc | RETFound | **0.663** | **0.706** | **0.540** | **0.962** |
| RETFound-Sph | RETFound | 0.404 | 0.231 | 0.174 | 0.764 |
| RETFound-Hyp | RETFound | 0.596 | 0.387 | 0.300 | 0.841 |

## 9C-pretrained vs. KERMANY-pretrained

Difference KERMANY-pretrained vs. 9C-pretrained, same geometry, in percentual points. Positive means KERMANY pretraining is better.

| Evaluated on | Geometry | Accuracy | Balanced acc. | Macro-F1 | ROC AUC |
|---|---|---:|---:|---:|---:|
| 9C | Euc | +2.7 | +4.0 | +3.9 | +0.8 |
| 9C | Sph | -5.7 | -9.3 | -7.0 | -4.1 |
| 9C | Hyp | +2.9 | -0.8 | 0.0 | +1.1 |
| KERMANY | Euc | +10.2 | +10.3 | +10.8 | +4.3 |
| KERMANY | Sph | +18.0 | +17.7 | +17.7 | +11.9 |
| KERMANY | Hyp | +3.5 | +3.5 | +3.7 | +2.3 |
| OCTDL | Euc | +9.9 | +13.6 | +16.0 | +4.6 |
| OCTDL | Sph | +8.1 | -1.8 | +1.8 | +4.2 |
| OCTDL | Hyp | +9.9 | +17.0 | +23.9 | +5.7 |

## 9C: per-class results

**Recall**

| Model | CNV1 | CNV2 | CNV3 | DME | GA | HEALTHY | IAMD | RVO | STARGARDT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SupervisedE2E | 0.600 | 0.440 | 0.494 | 0.786 | 0.794 | 0.834 | 0.731 | 0.712 | 0.923 |
| EucViT-9C | 0.233 | 0.160 | 0.554 | 0.609 | 0.794 | 0.753 | 0.683 | 0.624 | 0.795 |
| SphViT-9C | 0.267 | 0.400 | 0.410 | 0.612 | 0.706 | 0.673 | 0.808 | 0.620 | 0.846 |
| HypViT-9C | 0.533 | 0.400 | 0.651 | 0.765 | 0.816 | 0.789 | 0.760 | 0.646 | 0.821 |
| EucViT-KER | 0.300 | 0.200 | 0.627 | 0.661 | 0.750 | 0.839 | 0.678 | 0.611 | 0.897 |
| SphViT-KER | 0.067 | 0.040 | 0.566 | 0.471 | 0.654 | 0.422 | **0.867** | 0.677 | 0.744 |
| HypViT-KER | 0.300 | 0.280 | **0.723** | 0.783 | 0.801 | 0.861 | 0.808 | 0.681 | 0.872 |
| RETFound-Euc | **0.633** | **0.560** | 0.602 | 0.841 | 0.875 | **0.897** | 0.811 | **0.764** | **0.974** |
| RETFound-Sph | 0.000 | 0.160 | 0.000 | 0.734 | 0.397 | 0.574 | 0.101 | 0.245 | 0.000 |
| RETFound-Hyp | 0.533 | **0.560** | 0.675 | **0.893** | **0.890** | **0.897** | 0.840 | **0.764** | 0.949 |
| *n (test)* | 30 | 25 | 83 | 327 | 136 | 223 | 338 | 229 | 39 |

**ROC AUC**

| Model | CNV1 | CNV2 | CNV3 | DME | GA | HEALTHY | IAMD | RVO | STARGARDT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SupervisedE2E | 0.956 | 0.925 | 0.966 | 0.959 | 0.985 | 0.984 | 0.975 | 0.955 | 0.986 |
| EucViT-9C | 0.933 | 0.902 | 0.938 | 0.912 | 0.974 | 0.953 | 0.946 | 0.926 | 0.989 |
| SphViT-9C | 0.768 | 0.804 | 0.895 | 0.873 | 0.973 | 0.933 | 0.899 | 0.913 | 0.974 |
| HypViT-9C | 0.931 | 0.905 | 0.935 | 0.947 | 0.980 | 0.967 | 0.961 | 0.938 | 0.989 |
| EucViT-KER | 0.942 | 0.924 | 0.948 | 0.930 | 0.971 | 0.973 | 0.957 | 0.924 | 0.976 |
| SphViT-KER | 0.715 | 0.698 | 0.855 | 0.845 | 0.944 | 0.926 | 0.823 | 0.899 | 0.956 |
| HypViT-KER | 0.965 | 0.924 | 0.951 | 0.958 | 0.978 | 0.975 | 0.968 | 0.938 | 0.993 |
| RETFound-Euc | 0.975 | 0.971 | **0.976** | **0.976** | **0.993** | **0.989** | 0.984 | **0.971** | **0.999** |
| RETFound-Sph | 0.456 | 0.513 | 0.786 | 0.728 | 0.856 | 0.792 | 0.781 | 0.848 | 0.822 |
| RETFound-Hyp | **0.979** | **0.973** | 0.966 | **0.976** | **0.993** | **0.989** | **0.985** | 0.961 | **0.999** |

## KERMANY: per-class results

| Model | Recall: CNV | DME | DRUSEN | NORMAL | // ROC AUC: CNV | DME | DRUSEN | NORMAL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SupervisedE2E | 0.983 | 0.892 | 0.704 | 0.912 | 0.984 | 0.988 | 0.976 | 0.998 |
| EucViT-9C | 0.893 | 0.790 | 0.414 | 0.795 | 0.942 | 0.944 | 0.893 | 0.969 |
| SphViT-9C | 0.539 | 0.677 | **0.811** | 0.520 | 0.922 | 0.820 | 0.749 | 0.855 |
| HypViT-9C | 0.927 | 0.886 | 0.621 | 0.936 | 0.969 | 0.985 | 0.903 | 0.983 |
| EucViT-KER | 0.955 | 0.844 | 0.604 | 0.901 | 0.979 | 0.991 | 0.965 | 0.985 |
| SphViT-KER | 0.904 | **0.958** | 0.645 | 0.749 | 0.961 | 0.988 | 0.901 | 0.970 |
| HypViT-KER | 0.966 | 0.892 | 0.680 | 0.971 | 0.985 | **0.993** | 0.966 | 0.990 |
| RETFound-Euc | **1.000** | 0.257 | 0.633 | **0.977** | **0.992** | 0.988 | **0.979** | **0.993** |
| RETFound-Sph | 0.506 | 0.952 | 0.373 | 0.485 | 0.886 | 0.639 | 0.666 | 0.836 |
| RETFound-Hyp | 0.994 | 0.389 | 0.680 | 0.953 | 0.977 | 0.979 | 0.971 | 0.970 |
| *n (test)* | 178 | 167 | 169 | 171 | | | | |

## OCTDL: per-class results

**Recall**

| Model | AMD | DME | ERM | NO | RAO | RVO | VID |
|---|---:|---:|---:|---:|---:|---:|---:|
| SupervisedE2E | 0.925 | 0.625 | 0.531 | 0.787 | 0.750 | 0.533 | 0.667 |
| EucViT-9C | 0.748 | 0.146 | 0.571 | 0.824 | 0.500 | 0.567 | 0.000 |
| SphViT-9C | 0.647 | 0.104 | 0.245 | 0.907 | 0.625 | 0.200 | 0.000 |
| HypViT-9C | 0.853 | 0.250 | 0.286 | 0.833 | 0.750 | 0.500 | 0.056 |
| EucViT-KER | 0.840 | 0.479 | 0.653 | 0.861 | **0.875** | **0.600** | 0.000 |
| SphViT-KER | 0.804 | 0.104 | 0.224 | **0.926** | 0.375 | 0.167 | 0.000 |
| HypViT-KER | **0.889** | **0.604** | 0.551 | 0.889 | 0.750 | 0.533 | 0.500 |
| RETFound-Euc | 0.637 | 0.521 | **0.735** | 0.741 | **0.875** | **0.600** | **0.833** |
| RETFound-Sph | 0.592 | 0.000 | 0.000 | 0.398 | 0.625 | 0.000 | 0.000 |
| RETFound-Hyp | 0.745 | 0.000 | 0.367 | 0.778 | 0.750 | 0.067 | 0.000 |
| *n (test)* | 306 | 48 | 49 | 108 | 8 | 30 | 18 |

**ROC AUC**

| Model | AMD | DME | ERM | NO | RAO | RVO | VID |
|---|---:|---:|---:|---:|---:|---:|---:|
| SupervisedE2E | 0.965 | 0.935 | 0.930 | 0.976 | 0.993 | 0.909 | 0.944 |
| EucViT-9C | 0.918 | 0.824 | 0.875 | 0.952 | 0.938 | 0.855 | 0.878 |
| SphViT-9C | 0.864 | 0.847 | 0.851 | 0.937 | 0.723 | 0.839 | 0.735 |
| HypViT-9C | 0.932 | 0.897 | 0.852 | 0.958 | 0.865 | 0.891 | 0.894 |
| EucViT-KER | 0.946 | 0.912 | 0.924 | 0.972 | 0.966 | **0.929** | 0.913 |
| SphViT-KER | 0.874 | 0.894 | 0.898 | 0.960 | 0.772 | 0.862 | 0.827 |
| HypViT-KER | 0.963 | 0.944 | 0.944 | 0.981 | 0.969 | 0.921 | 0.962 |
| RETFound-Euc | **0.971** | **0.949** | **0.956** | **0.984** | **0.980** | 0.928 | **0.967** |
| RETFound-Sph | 0.750 | 0.740 | 0.836 | 0.907 | 0.706 | 0.799 | 0.612 |
| RETFound-Hyp | 0.841 | 0.867 | 0.861 | 0.934 | 0.818 | 0.831 | 0.736 |

## Retrieval

| Model | 9C head R@1 | 9C body R@1 | 9C body R@8 | KER head R@1 | KER body R@1 | OCTDL head R@1 | OCTDL body R@1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SupervisedE2E | 0.722 | 0.754 | 0.941 | 0.902 | 0.927 | 0.755 | 0.748 |
| EucViT-9C | 0.583 | 0.634 | 0.942 | 0.615 | 0.804 | 0.540 | 0.702 |
| SphViT-9C | 0.631 | 0.640 | 0.934 | 0.660 | 0.812 | 0.635 | 0.734 |
| HypViT-9C | 0.673 | 0.655 | 0.941 | 0.791 | 0.818 | 0.672 | 0.755 |
| EucViT-KER | 0.528 | 0.666 | **0.953** | 0.790 | **0.869** | 0.552 | 0.794 |
| SphViT-KER | 0.602 | 0.672 | 0.945 | 0.782 | 0.823 | 0.698 | 0.772 |
| HypViT-KER | 0.716 | **0.683** | 0.945 | 0.879 | 0.861 | **0.788** | **0.822** |
| RETFound-Euc | 0.628 | 0.457 | 0.899 | 0.655 | 0.724 | 0.683 | 0.642 |
| RETFound-Sph | 0.583 | 0.664 | 0.945 | 0.622 | 0.797 | 0.653 | 0.739 |
| RETFound-Hyp | **0.792** | 0.664 | 0.945 | **0.898** | 0.797 | 0.718 | 0.739 |

## Findings

**Geometry**

1. **Hyperbolic is the best ViT geometry.** HypViT is the best of the three geometries on all four metrics on all three datasets, with both 9C and KERMANY pretraining.
2. **Spherical is unstable.** SphViT-9C is the weakest ViT on KERMANY (accuracy 0.635, AUC 0.836) and SphViT-KER the weakest ViT on 9C (accuracy 0.604, AUC 0.851). On OCTDL both spherical models have the lowest balanced accuracy of the ViTs (0.390 and 0.371). Its ROC-AUC is the lowest of the three ViT geometries in every dataset/pretraining combination.

**9C pretraining vs. KERMANY pretraining**

3. **In-domain pretraining helps on KERMANY, not on 9C.** On KERMANY, KERMANY pretraining beats 9C pretraining for every geometry (accuracy +10.2 Euc, +18.0 Sph, +3.5 Hyp). On 9C, the KERMANY-pretrained Euclidean and hyperbolic models are as good as or better than their in-domain 9C-pretrained counterparts: HypViT-KER vs HypViT-9C is +2.9 accuracy, -0.8 balanced accuracy, 0.0 macro-F1, +1.1 AUC; EucViT-KER vs EucViT-9C is +2.7, +4.0, +3.9, +0.8. Only SphViT gets worse (-5.7 accuracy, -9.3 balanced accuracy, -4.1 AUC).
4. **KERMANY pretraining transfers better to OCTDL.** For the Euclidean and hyperbolic ViTs, KERMANY pretraining gains about 10 points accuracy on OCTDL. HypViT-KER gains +17.0 balanced accuracy, +23.9 macro-F1, and +5.7 AUC over HypViT-9C, and its OCTDL AUC (0.955) is above SupervisedE2E (0.951).
5. **HypViT-KER matches the supervised reference.** It is within 2.3 points of SupervisedE2E on every metric on all three datasets: on 9C +2.0 accuracy, -2.3 balanced accuracy, +1.4 macro-F1, -0.5 AUC; on KERMANY (in-domain) +0.4, +0.4, +0.2, -0.3; on OCTDL -0.5, -1.4, -1.1, +0.4.
6. **Rare 9C CNV subtypes suffer under KERMANY pretraining.** KERMANY has a single CNV class. With KERMANY pretraining, HypViT finds 9/30 CNV1 and 7/25 CNV2, against 16/30 and 10/25 with 9C pretraining; SphViT drops from 8/30 and 10/25 to 2/30 and 1/25. EucViT is low with both (7/30 and 4/25 vs 9/30 and 5/25). CNV3 is the opposite: HypViT-KER finds 60/83, HypViT-9C 54/83, SupervisedE2E 41/83. The per-class AUC does not drop: HypViT-KER ranks CNV1 and CNV2 better than HypViT-9C (0.965 vs 0.931, 0.924 vs 0.905), so the loss is in the decision between the CNV subtypes, not in the ranking (see finding 15).

**RETFound**

7. **RETFound is the strongest frozen backbone on 9C.** RETFound-Hyp has the highest accuracy (0.836), balanced accuracy (0.778), and macro-F1 (0.752) of all models, +9.0, +7.6, and +11.0 points above SupervisedE2E; RETFound-Euc is close (0.814 / 0.773 / 0.729) and has the highest AUC (0.981). RETFound-Euc finds the most CNV1 (19/30) and, with RETFound-Hyp, the most CNV2 (14/25) of all models, including SupervisedE2E (18/30, 11/25).
8. **RETFound on KERMANY: high AUC, poor DME recall.** RETFound-Euc has the highest KERMANY AUC (0.988, DME AUC 0.988) but finds only 43/167 DME samples (recall 0.257), so accuracy is 0.723, below all KERMANY-pretrained ViTs and HypViT-9C. RETFound-Hyp has the same pattern (65/167 DME). Both have CNV recall of 0.99 to 1.00, which suggests DME is absorbed into CNV; the confusion matrices would confirm this.
9. **RETFound on OCTDL: best balance, low accuracy.** RETFound-Euc has the highest balanced accuracy of all models (0.706 vs 0.688 for SupervisedE2E) and the highest recall on ERM (36/49) and VID (15/18), but its accuracy is only 0.663 because it finds 195/306 AMD samples (AMD is 54% of the test set). RETFound-Hyp is close to RETFound-Euc on 9C but much weaker on OCTDL (balanced accuracy 0.387; no DME or VID found).
10. **RETFound-Sph failed to train.** It uses the same frozen RETFound features as RETFound-Euc and RETFound-Hyp, yet its AUC is 0.73 to 0.76 (vs 0.97 to 0.99) and its balanced accuracy 0.246 / 0.579 / 0.231 on 9C / KERMANY / OCTDL. With identical features, this is a failure of the spherical classifier, not a property of the representation.

**Per-class ROC AUC**

11. **The hyperbolic gain is spread over classes.** With KERMANY pretraining, HypViT has a higher per-class AUC than EucViT on 9 of 9 classes on 9C, 4 of 4 on KERMANY, and 6 of 7 on OCTDL (RVO is the exception, -0.007); the largest gains are on 9C DME (+0.028), CNV1 (+0.023), and STARGARDT (+0.018), and on OCTDL VID (+0.049) and DME (+0.032). With 9C pretraining the 9C gain is on DME (+0.035), IAMD (+0.015), HEALTHY (+0.013), and RVO (+0.012), while CNV1 to CNV3 are within 0.003 of EucViT; on OCTDL, HypViT-9C is below EucViT-9C on ERM (-0.023) and RAO (-0.072, n = 8).
12. **Spherical loses most on the rare and fine-grained classes.** The AUC gap between SphViT and HypViT is largest on 9C CNV1 (0.163 with 9C pretraining, 0.250 with KERMANY pretraining) and CNV2 (0.101, 0.226), and on OCTDL RAO (0.142, 0.197) and VID (0.159, 0.135). It is smallest on GA (0.006, 0.035), the most separable 9C class.
13. **Hardest classes.** Averaged over the non-spherical frozen models, the lowest per-class AUC is CNV2 (0.933) and RVO (0.943) on 9C, DRUSEN (0.946) on KERMANY, and RVO and VID (0.892) on OCTDL; the highest is STARGARDT (0.991) on 9C. SupervisedE2E has the same weakest class on each dataset (CNV2 0.925, DRUSEN 0.976, RVO 0.909), so these are properties of the data, not of the frozen backbones.
14. **Where frozen models reach the reference per class.** RETFound-Euc matches or exceeds SupervisedE2E on 9 of 9 classes on 9C, 3 of 4 on KERMANY (all but NORMAL, 0.993 vs 0.998), and 6 of 7 on OCTDL (all but RAO, 0.980 vs 0.993). HypViT-KER does so on 5 of 7 OCTDL classes (DME, ERM, NO, RVO, VID), 2 of 4 on KERMANY (CNV, DME), and 2 of 9 on 9C (CNV1, STARGARDT). The 9C-pretrained ViTs reach it only on 9C STARGARDT (0.989 vs 0.986).
15. **KERMANY pretraining improves the ranking of every OCTDL class.** HypViT-KER has a higher AUC than HypViT-9C on all 7 OCTDL classes, most on RAO (+0.104), ERM (+0.092), and VID (+0.068); on KERMANY the largest gain is DRUSEN (+0.063 Hyp, +0.072 Euc). On 9C the per-class changes are small (-0.002 to +0.033), and the largest are on CNV1 (+0.033) and CNV2 (+0.019), the classes whose recall drops with KERMANY pretraining (finding 6).
16. **RETFound-Hyp loses ranking quality only on OCTDL.** On 9C, RETFound-Hyp is within 0.01 of RETFound-Euc on every class. On OCTDL it is below RETFound-Euc on every class, by 0.050 (NO) to 0.231 (VID). The features are identical, so the hyperbolic head is the cause, and only on this dataset.

**Other**

17. **AUC and recall disagree.** HypViT-KER has a CNV1 AUC of 0.965 (above SupervisedE2E, 0.956) but finds 9/30 (SupervisedE2E 18/30); RETFound-Euc has a KERMANY DME AUC of 0.988 but finds 43/167; EucViT-KER has an OCTDL VID AUC of 0.913 but finds 0/18. One-vs-rest AUC measures how well a class is ranked against all other classes pooled; the class can still lose the decision to one similar class.
18. **OCTDL rare classes.** VID is the hardest class for the frozen models: only HypViT-KER (9/18) and RETFound-Euc (15/18) find more than one VID sample (SupervisedE2E 12/18). On DME, HypViT-KER (29/48) is close to SupervisedE2E (30/48). Every model finds at least 3 of the 8 RAO samples, too few to rank them.
19. **Retrieval.** On 9C, body R@1 is higher for the KERMANY-pretrained ViTs (0.666 / 0.672 / 0.683 for Euc / Sph / Hyp) than for the 9C-pretrained ones (0.634 / 0.640 / 0.655), all below SupervisedE2E (0.754). On OCTDL, HypViT-KER has the highest body R@1 of all models (0.822 vs 0.748 for SupervisedE2E). RETFound-Euc has the lowest body R@1 on all three datasets.

## Caveats

- One run per model. AUC differences of about 0.01 and differences of a few samples in CNV1 (n = 30), CNV2 (n = 25), and the rare OCTDL classes are not established.
- The 9C and KERMANY pretraining sets differ in size, and label granularity, so the pretraining comparison does not isolate any single factor.
- Differences between the RETFound variants come from the classifier only.
- RETFound-Sph should be treated as a failed run (see finding 10) and not as evidence about spherical geometry.
- Per-class recall depends on the classifier's decision and on class imbalance; AUC does not. Read both.
- *head* R@K uses the metric of each model's space on the classifier logits. Use *body* R@K for representation quality.
- OCTDL has few test samples in its rare classes (RAO n = 8, VID n = 18, RVO n = 30, DME n = 48, ERM n = 49), so their recalls are unstable.

## ROC AUC comparison figures

Per-class ROC AUC, one figure per pretraining group (each with SupervisedE2E as reference).

**9C**

![9C, 9C-pretrained](plots/nineclasses/roc_auc_comparison_pre-nineclasses.png)
![9C, KERMANY-pretrained](plots/nineclasses/roc_auc_comparison_pre-kermany.png)
![9C, RETFound](plots/nineclasses/roc_auc_comparison_retfound.png)

**KERMANY**

![KERMANY, 9C-pretrained](plots/kermany/roc_auc_comparison_pre-nineclasses.png)
![KERMANY, KERMANY-pretrained](plots/kermany/roc_auc_comparison_pre-kermany.png)
![KERMANY, RETFound](plots/kermany/roc_auc_comparison_retfound.png)

**OCTDL**

![OCTDL, 9C-pretrained](plots/octdl/roc_auc_comparison_pre-nineclasses.png)
![OCTDL, KERMANY-pretrained](plots/octdl/roc_auc_comparison_pre-kermany.png)
![OCTDL, RETFound](plots/octdl/roc_auc_comparison_retfound.png)

## Confusion matrices and embedding projection report

- [Confusion matrices and embeddings](confusion_embeddings_report.md): per-class analysis with plots

### AUC vs. confusion matrix

- **Confusion matrix:** one hard decision per sample, the class with the highest score (argmax).
  Rows are the true class, columns the predicted class, and the diagonal is the per-class recall.
  It depends on where the decision boundary lies, so class imbalance and calibration change it.
- **ROC AUC (one-vs-rest):** for each class, the probability that a random sample of that class
  gets a higher score for it than a random sample of any other class. It uses no threshold and
  no argmax, so it measures the ranking only and is not changed by calibration.

A class can therefore have a high AUC and a low recall at the same time: its samples are ranked
above the others, but they still lose the argmax to a frequent or similar class (e.g. RETFound-Euc
on KERMANY: DME AUC 0.988 but recall 0.257; see finding 17).

> [!NOTE]
> **Calibrated vs. uncalibrated numbers.** The accuracy, balanced accuracy, macro-F1 and per-class
> recall in this report are the **calibrated** (`logitadj_`) values: the classifier's decision is
> re-adjusted on the validation split to correct for class imbalance (`src/calibration.py`).
>
> For the hyperbolic models this was checked against `results/evaluation_curvature/` (e.g. HypViT-9C on
> 9C: 0.687 calibrated vs 0.612 uncalibrated). The confusion matrices in
> [confusion_embeddings_report.md](confusion_embeddings_report.md) show the **uncalibrated** argmax,
> so their diagonal is lower for rare classes than the recall here (e.g. HypViT-9C CNV1: 0.20 in
> the matrix vs 0.533 in this report). ROC AUC and retrieval are the same in both.