# Confusion matrices and embedding projections

This report covers only the row-normalised confusion matrices and the 2D embedding projections of EucViT, HypViT, SphViT and SupervisedE2E.

Figures are in `plots/<dataset>/<model>/`: `cm_<dataset>_<model>.png` for the confusion matrix and `emb_<dataset>_<model>.png` for the projection.

## How to read the figures

**Confusion matrices.**
- Rows are the true class, columns the predicted class (argmax of the head).
- Diagonal cell is that class's recall and matches the per-class recall in `evaluation_report.md`.
- Counts are not shown. With small classes one sample moves a cell a lot: CNV1 n=30 (1 sample = 0.03), CNV2 n=25 (0.04), STARGARDT n=39 (0.03), OCTDL RAO n=8 (0.13), VID n=18 (0.06), RVO n=30 (0.03).

**Test embedding projections.**
- UMAP of the test embeddings, one point per sample, coloured by true class.
- EucViT and SupervisedE2E are plotted in the Euclidean plane (axes are UMAP coordinates).
- HypViT is plotted on a Poincaré disk and SphViT on a disk for the sphere. Both have a dashed circle.

---

## 1. 9C (9 classes, test n = 1,430)

### 1.1 Confusion matrices

<table>
<tr>
<td align="center"><b>EucViT</b><br><img src="plots/nineclasses/EucViT/cm_nineclasses_EucViT.png" width="100%"></td>
<td align="center"><b>HypViT</b><br><img src="plots/nineclasses/HypViT/cm_nineclasses_HypViT.png" width="100%"></td>
</tr>
<tr>
<td align="center"><b>SphViT</b><br><img src="plots/nineclasses/SphViT/cm_nineclasses_SphViT.png" width="100%"></td>
<td align="center"><b>SupervisedE2E</b><br><img src="plots/nineclasses/SupervisedE2E/cm_nineclasses_SupervisedE2E.png" width="100%"></td>
</tr>
</table>

Per-class recall (diagonal of the matrices above):

| Class | n (test) | EucViT | HypViT | SphViT | SupervisedE2E |
|---|---|---|---|---|---|
| CNV1 | 30 | 0.00 | 0.20 | 0.20 | **0.43** |
| CNV2 | 25 | 0.00 | 0.04 | **0.36** | 0.32 |
| CNV3 | n/a | 0.45 | **0.64** | 0.51 | 0.59 |
| DME | n/a | 0.76 | 0.83 | 0.65 | **0.85** |
| GA | n/a | 0.76 | 0.83 | 0.76 | **0.86** |
| HEALTHY | n/a | 0.71 | 0.78 | 0.65 | **0.81** |
| IAMD | n/a | **0.85** | **0.85** | 0.84 | **0.86** |
| RVO | 30 | 0.59 | 0.63 | 0.62 | **0.72** |
| STARGARDT | 39 | 0.18 | 0.72 | 0.79 | **0.90** |


Main off-diagonal confusions (fraction of the true class sent to the predicted class):

| True → predicted | EucViT | HypViT | SphViT | SupervisedE2E |
|---|---|---|---|---|
| CNV1 → IAMD | 0.50 | 0.40 | 0.27 | 0.20 |
| CNV1 → CNV3 | 0.20 | 0.23 | 0.13 | 0.17 |
| CNV2 → CNV3 | 0.28 | 0.40 | 0.16 | 0.28 |
| CNV2 → IAMD | 0.28 | 0.16 | 0.24 | 0.00 |
| CNV3 → DME | 0.14 | 0.16 | 0.11 | 0.04 |
| RVO → DME | 0.34 | 0.30 | 0.26 | 0.23 |
| HEALTHY → IAMD | 0.26 | 0.18 | 0.31 | 0.13 |
| STARGARDT → DME / GA / HEALTHY | 0.28 / 0.26 / 0.23 | 0.03 / 0.15 / 0.08 | 0.00 / 0.08 / 0.08 | 0.03 / 0.08 / 0.00 |

Observations:
- **EucViT never predicts CNV1 or CNV2.** Both columns are 0.00 in every row. CNV1 samples go mostly to IAMD (0.50) and CNV3 (0.20), and CNV2 samples are spread over CNV3, IAMD and GA.
- **HypViT recovers part of CNV1 (0.20) and most of STARGARDT (0.72 vs 0.18).** It also gains on CNV3 (0.64 vs 0.45), DME, GA and HEALTHY relative to EucViT. IAMD is the same (0.85).
- **HypViT does not recover CNV2** (0.04, which is 1 of 25 samples). Its CNV2 errors go mostly to CNV3 (0.40). The CNV2 recall is therefore not better than EucViT in any useful sense, and SphViT (0.36) and SupervisedE2E (0.32) are clearly higher.
- **The CNV subtypes are mainly confused with each other and with IAMD**, and CNV3 also leaks into DME (0.11 to 0.16) and GA (0.08 to 0.11) in the three non-supervised models. The CNV1 and CNV2 rows are the weakest for every model, including the supervised reference.
- **RVO → DME (0.23 to 0.34) is the largest error for RVO** in all four models, and the error shrinks only slightly across models. HEALTHY → IAMD (0.13 to 0.31) is the largest error for HEALTHY.
- **SphViT is the weakest on the large classes** (DME 0.65, HEALTHY 0.65), but best-or-close on CNV2 and STARGARDT.
- **SupervisedE2E is the highest on 7 of 9 classes**, but not on CNV2 (SphViT) or CNV3 (HypViT). On IAMD all four models are within 0.02.

### 1.2 Embedding projections

<table>
<tr>
<td align="center"><b>EucViT</b> (Euclidean)<br><img src="plots/nineclasses/EucViT/emb_nineclasses_EucViT.png" width="100%"></td>
<td align="center"><b>HypViT</b> (Poincaré disk)<br><img src="plots/nineclasses/HypViT/emb_nineclasses_HypViT.png" width="100%"></td>
</tr>
<tr>
<td align="center"><b>SphViT</b> (spherical)<br><img src="plots/nineclasses/SphViT/emb_nineclasses_SphViT.png" width="100%"></td>
<td align="center"><b>SupervisedE2E</b> (Euclidean)<br><img src="plots/nineclasses/SupervisedE2E/emb_nineclasses_SupervisedE2E.png" width="100%"></td>
</tr>
</table>

Observations:
- **EucViT.** HEALTHY and IAMD form one continuous band, DME and RVO share one region, GA is a separate group at the bottom. The three CNV subtypes sit together in the middle-bottom region, intermixed with each other and touching IAMD. STARGARDT points are few and scattered (near HEALTHY and near GA), which agrees with its recall of 0.18.
- **HypViT.** The embeddings form a few narrow, elongated groups lying along the dashed circle instead of filling the disk. HEALTHY and IAMD form one arm (HEALTHY at the far end, IAMD toward the other). GA and STARGARDT are two neighbouring but distinct strands. DME and RVO overlap in one group. The CNV subtypes form one separate group that is clearly apart from IAMD, but CNV1, CNV2 and CNV3 overlap inside it. This matches the matrix: CNV forms its own group, but is not resolved into its subtypes (CNV1 0.20, CNV2 0.04).
- **SphViT.** Classes spread over a large area with fewer tight clusters. IAMD and HEALTHY are adjacent, DME and RVO overlap at the bottom, GA is at the top, STARGARDT is a diffuse strand, and CNV3 is at the top right with CNV1 and CNV2 interspersed. CNV2 recall is the best here, but CNV2 points are still scattered among CNV3 and CNV1 in the plot.
- **SupervisedE2E.** The most clearly separated layout: HEALTHY, IAMD, DME/RVO, GA, CNV and a tight STARGARDT strand are each their own region. CNV1, CNV2 and CNV3 are still intermixed, which agrees with CNV1 0.43, CNV2 0.32, CNV3 0.59.

---

## 2. KERMANY (4 classes, test n = 685, transfer from 9C-pretrained backbones except SupervisedE2E)

### 2.1 Confusion matrices

<table>
<tr>
<td align="center"><b>EucViT</b><br><img src="plots/kermany/EucViT/cm_kermany_EucViT.png" width="100%"></td>
<td align="center"><b>HypViT</b><br><img src="plots/kermany/HypViT/cm_kermany_HypViT.png" width="100%"></td>
</tr>
<tr>
<td align="center"><b>SphViT</b><br><img src="plots/kermany/SphViT/cm_kermany_SphViT.png" width="100%"></td>
<td align="center"><b>SupervisedE2E</b><br><img src="plots/kermany/SupervisedE2E/cm_kermany_SupervisedE2E.png" width="100%"></td>
</tr>
</table>

Per-class recall:

| Class | EucViT | HypViT | SphViT | SupervisedE2E |
|---|---|---|---|---|
| CNV | 0.89 | 0.94 | 0.64 | **0.98** |
| DME | 0.62 | 0.84 | 0.29 | **0.89** |
| DRUSEN | 0.12 | 0.40 | 0.06 | **0.60** |
| NORMAL | 0.98 | 0.97 | **0.99** | **0.99** |

Main off-diagonal confusions:

| True → predicted | EucViT | HypViT | SphViT | SupervisedE2E |
|---|---|---|---|---|
| DRUSEN → CNV | 0.50 | 0.30 | 0.07 | 0.33 |
| DRUSEN → NORMAL | 0.38 | 0.29 | 0.87 | 0.06 |
| DME → NORMAL | 0.26 | 0.05 | 0.66 | 0.01 |
| DME → CNV | 0.10 | 0.07 | 0.02 | 0.11 |
| CNV → NORMAL | 0.05 | 0.01 | 0.27 | 0.01 |

Observations:
- **DRUSEN is the hard class for every model.** Even SupervisedE2E reaches only 0.60 (one third of DRUSEN goes to CNV). HypViT (0.40) is clearly above EucViT (0.12) and SphViT (0.06).
- **HypViT is above EucViT on CNV (+0.05), DME (+0.22) and DRUSEN (+0.28)** and equal on NORMAL (0.97 vs 0.98). It is closest to SupervisedE2E on DME (0.84 vs 0.89) and CNV (0.94 vs 0.98).
- **The two clinically relevant error types differ by model.** EucViT and HypViT mix DRUSEN with both CNV and NORMAL. SupervisedE2E mixes DRUSEN with CNV only (a neighbouring AMD stage, 0.33), and rarely with NORMAL (0.06).
- **SphViT collapses toward NORMAL**: 0.87 of DRUSEN, 0.66 of DME and 0.27 of CNV are predicted NORMAL, so its high NORMAL recall (0.99) is largely bought by over-predicting NORMAL.

### 2.2 Embedding projections

<table>
<tr>
<td align="center"><b>EucViT</b> (Euclidean)<br><img src="plots/kermany/EucViT/emb_kermany_EucViT.png" width="100%"></td>
<td align="center"><b>HypViT</b> (Poincaré disk)<br><img src="plots/kermany/HypViT/emb_kermany_HypViT.png" width="100%"></td>
</tr>
<tr>
<td align="center"><b>SphViT</b> (spherical)<br><img src="plots/kermany/SphViT/emb_kermany_SphViT.png" width="100%"></td>
<td align="center"><b>SupervisedE2E</b> (Euclidean)<br><img src="plots/kermany/SupervisedE2E/emb_kermany_SupervisedE2E.png" width="100%"></td>
</tr>
</table>

Observations:
- **EucViT.** CNV (left), DME (bottom) and NORMAL (right) are separate regions. DRUSEN lies between CNV and NORMAL and overlaps both, which is the pattern in its DRUSEN row (0.50 to CNV, 0.38 to NORMAL).
- **HypViT.** NORMAL is at the left, CNV at the top right and DME at the bottom right, each compact. DRUSEN is split into several pieces: one tight group next to CNV, one group next to NORMAL, and a strand at the top that also holds a few CNV and NORMAL points. This fits a DRUSEN recall of 0.40 with errors going to both CNV (0.30) and NORMAL (0.29).
- **SphViT.** CNV (bottom left) and DME (top) are spread thinly along the edge, while NORMAL and DRUSEN occupy one dense overlapping area on the right. DRUSEN and NORMAL are not separable in this view, which agrees with DRUSEN → NORMAL 0.87. DME, however, looks fairly separate in the plot but is classified as NORMAL 0.66 of the time, so the projection overstates how well the head separates DME (see Caveats).
- **SupervisedE2E.** Four clear clusters; DRUSEN and CNV touch along one boundary, which matches the DRUSEN → CNV confusion (0.33).

---

## 3. OCTDL (7 classes, test n = 567, transfer from 9C-pretrained backbones except SupervisedE2E)

### 3.1 Confusion matrices

<table>
<tr>
<td align="center"><b>EucViT</b><br><img src="plots/octdl/EucViT/cm_octdl_EucViT.png" width="100%"></td>
<td align="center"><b>HypViT</b><br><img src="plots/octdl/HypViT/cm_octdl_HypViT.png" width="100%"></td>
</tr>
<tr>
<td align="center"><b>SphViT</b><br><img src="plots/octdl/SphViT/cm_octdl_SphViT.png" width="100%"></td>
<td align="center"><b>SupervisedE2E</b><br><img src="plots/octdl/SupervisedE2E/cm_octdl_SupervisedE2E.png" width="100%"></td>
</tr>
</table>

Per-class recall:

| Class | n (test) | EucViT | HypViT | SphViT | SupervisedE2E |
|---|---|---|---|---|---|
| AMD | n/a | **0.98** | **0.98** | 0.91 | 0.93 |
| DME | n/a | 0.00 | 0.04 | 0.08 | **0.65** |
| ERM | n/a | 0.00 | 0.02 | 0.02 | **0.51** |
| NO | n/a | 0.69 | 0.78 | **0.90** | 0.81 |
| RAO | 8 | 0.00 | 0.00 | 0.00 | **0.75** |
| RVO | 30 | 0.00 | 0.00 | 0.13 | **0.50** |
| VID | 18 | 0.00 | 0.00 | 0.00 | **0.61** |
| Mean of the diagonal (balanced accuracy, from the rounded cells) | | 0.24 | 0.26 | 0.29 | 0.68 |

Main off-diagonal confusions (fraction of the true class sent to the predicted class):

| True → predicted | EucViT | HypViT | SphViT | SupervisedE2E |
|---|---|---|---|---|
| DME → AMD | 0.90 | 0.88 | 0.69 | 0.17 |
| DME → NO | 0.10 | 0.08 | 0.23 | 0.00 |
| ERM → AMD | 0.61 | 0.57 | 0.37 | 0.16 |
| ERM → NO | 0.39 | 0.33 | 0.59 | 0.22 |
| NO → AMD | 0.31 | 0.22 | 0.10 | 0.06 |
| RAO → AMD | 0.62 | 0.62 | 0.38 | 0.12 |
| RAO → NO | 0.38 | 0.38 | 0.62 | 0.00 |
| RVO → AMD | 0.87 | 0.87 | 0.67 | 0.13 |
| RVO → DME | 0.00 | 0.00 | 0.00 | 0.23 |
| VID → AMD | 0.83 | 0.89 | 0.72 | 0.11 |
| VID → NO | 0.17 | 0.11 | 0.22 | 0.06 |

Observations:
- **All three frozen models essentially predict only AMD and NO.** In EucViT every other column is 0.00 in every row. HypViT and SphViT have a few non-zero entries in other columns (HypViT DME 0.04 and ERM 0.02; SphViT DME 0.08, ERM 0.02 and RVO 0.13), but RAO and VID are never recovered by any of them.
- **The frozen models differ mainly in how they split AMD against NO.** From EucViT to HypViT to SphViT, NO recall rises (0.69, 0.78, 0.90) and the share of NO sent to AMD falls (0.31, 0.22, 0.10). SphViT also pushes ERM (0.59), RAO (0.62) and VID (0.22) toward NO. The balanced accuracy computed from the matrices follows the same order (0.24, 0.26, 0.29), but the AUC in the main report does not (HypViT 0.898, EucViT 0.891, SphViT 0.828), so the argmax decisions and the ranking disagree here.
- **The recall gains of HypViT and SphViT on DME, ERM and RVO are small** (at most 0.13) and rest on a handful of samples, with per-class n not given here for DME and ERM. They do not change the picture that the frozen linear heads do not separate the minority classes.
- **SupervisedE2E recovers all seven classes** (recall 0.50 to 0.93), which is where it differs from every frozen model. Its weakest classes are RVO (0.50, mostly sent to DME 0.23 and AMD 0.13) and ERM (0.51, sent to NO 0.22 and AMD 0.16). It pays for this with a lower AMD recall (0.93 vs 0.98 for EucViT and HypViT).
- **The small classes rest on very few samples.** RAO 0.75 is 6 of 8, VID 0.61 is 11 of 18, RVO 0.50 is 15 of 30, and SphViT's RVO 0.13 is 4 of 30. One sample is 0.13, 0.06 and 0.03 of the row.
- OCTDL is a weak transfer target for the frozen models: the matrices show a mostly two-class predictor, not a model that separates the seven classes.

### 3.2 Embedding projections

<table>
<tr>
<td align="center"><b>EucViT</b> (Euclidean)<br><img src="plots/octdl/EucViT/emb_octdl_EucViT.png" width="100%"></td>
<td align="center"><b>HypViT</b> (Poincaré disk)<br><img src="plots/octdl/HypViT/emb_octdl_HypViT.png" width="100%"></td>
</tr>
<tr>
<td align="center"><b>SphViT</b> (spherical)<br><img src="plots/octdl/SphViT/emb_octdl_SphViT.png" width="100%"></td>
<td align="center"><b>SupervisedE2E</b> (Euclidean)<br><img src="plots/octdl/SupervisedE2E/emb_octdl_SupervisedE2E.png" width="100%"></td>
</tr>
</table>

Observations:
- **EucViT.** AMD forms a large group on the right and NO a group at the upper left, with ERM next to NO. DME, RVO, VID and RAO are scattered between them and are not grouped by class.
- **HypViT.** AMD forms one broad group on the left and NO a tight group on the far right, close to the dashed circle. A narrow strand at the top holds DME, RVO, ERM and VID together, and RAO points are scattered. The minority classes share one region and are not separated from one another, which is consistent with their zero recall.
- **SphViT.** AMD is a dense group at the upper left and NO a looser group at the lower right. ERM, DME, RVO and VID lie in a band between them and overlap with both. The layout is one gradient from AMD to NO more than separate clusters, and the few RAO points are scattered along it. This agrees with the predictions concentrating on AMD and NO.
- **SupervisedE2E.** AMD is a large region on the right, NO an arc at the upper left, and ERM sits between them. DME, RVO, VID and RAO share the bottom middle, partly grouped by class (RAO as a small group, DME as a band) but overlapping each other. It is the only OCTDL projection in which the minority classes form recognisable, if overlapping, groups. This agrees with their recalls of 0.50 to 0.75.

---

## 4. Caveats

- **One run per model.** Differences of a few points, and any difference in a small class, are within what one sample or one seed can change.
- **Small classes.** CNV1 (n=30), CNV2 (n=25), STARGARDT (n=39), RVO (n=30), OCTDL RAO (8) and VID (18). One sample is 0.03 to 0.13 of the row. The CNV2 value of 0.04 for HypViT is one sample.
- **Row-normalised only.** Large classes (IAMD, HEALTHY) may dominate the predicted columns.
- **UMAP embedding projection.**
  - Distances and cluster sizes are distorted, and the layout depends on the UMAP settings and the seed.
  - Separation in the plot does not imply separation by the linear head (SphViT DME on KERMANY is the example above). Overlap in the plot does not prove the classes are inseparable in the full space.
  - It only serves as a visualization tool.
- **Hyperbolic and spherical plots.**
  - The dashed circle is the maximum point radius used to scale the plot, not the true boundary of the ball.
  - Radial position in these plots is not the embedding norm, thus do not use these plots as evidence for or against a norm-as-depth interpretation. 
- **Which split is plotted** is not stated in the figure titles. Confirm it (test split assumed) before quoting.
- **Transfer datasets.** KERMANY and OCTDL are transfer evaluations of 9C-pretrained backbones, so their matrices are not comparable in difficulty with 9C. SupervisedE2E is trained on the train split of each dataset itself.
- **Intro claim to check.** An advantage of hyperbolic embeddings "concentrated on the rare CNV subtypes" is only partly supported here: HypViT gains on CNV3 and CNV1 over EucViT, but CNV2 is 0.04 and SphViT is better on CNV2. The statement should be limited to what these matrices show.