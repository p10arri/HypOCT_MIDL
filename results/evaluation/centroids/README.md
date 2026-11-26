# Class centroids across datasets

Test samples of KERMANY, NINECLASSES (9C) and OCTDL embedded by one frozen hyperbolic encoder, with one centroid per class. Encoders: **HypViT-pre-kermany** (main model) and **RETFound** (Hyp head, same frozen features for every head). HypViT-pre-nineclasses appears only in the CNV table. All models use c = 0.1, one run each.

Produced by `python evaluate.py --centroids-only`, with tables in `centroids.csv` and `cnv_centroid_distances.csv`.

## Method

| Space | Points | Centroid | Projection in the figures |
|---|---|---|---|
| Tangent space at the origin | projector input after clipping (‖v‖ ≤ 2.3), before `expmap0` | arithmetic mean of the class | PCA (linear: a star is the 2D mean of its points) |
| Embedding space | Poincaré-ball embeddings | Fréchet mean under the hyperbolic distance | UMAP to the Poincaré disk (star placed through the same UMAP fit, so only approximate) |

Distances in the tables are computed in the full space, not in the plots:

- `ball_dist_origin`: hyperbolic distance of the ball centroid to the origin.
- `ball_dist_to_kermany_cnv`: hyperbolic distance between two ball centroids.
- `spread`: mean distance of a class's samples to its tangent centroid.
- `rel_*`: tangent-space distances divided by the mean sample distance to the centre.

> [!IMPORTANT]
> **All samples lie at the same hyperbolic radius.** Every tangent vector reaches the clipping radius 2.3, so every embedding sits at distance 2 · 2.3 = 4.6 from the origin (`mean_hyp_depth`). A centroid's distance to the origin therefore measures how concentrated a class is (directional agreement of its samples), not the depth of single samples. Closer to the origin means more spread.

## CNV across datasets

Hyperbolic distances on the ball. Lower distance to Kermany CNV means more similar.

| Encoder | Class | n | to origin | to Kermany CNV |
|---|---|---:|---:|---:|
| HypViT-pre-kermany | KERMANY.CNV | 178 | 2.88 | 0 |
| | 9C.CNV1 | 30 | 2.60 | 1.99 |
| | 9C.CNV2 | 25 | 2.57 | 2.03 |
| | 9C.CNV3 | 83 | 2.54 | 1.89 |
| | OCTDL.AMD | 306 | 2.82 | 2.67 |
| RETFound | KERMANY.CNV | 178 | 3.51 | 0 |
| | 9C.CNV1 | 30 | 3.36 | 1.99 |
| | 9C.CNV2 | 25 | 3.36 | 1.90 |
| | 9C.CNV3 | 83 | 3.37 | 1.96 |
| | OCTDL.AMD | 306 | 3.68 | 2.50 |
| HypViT-pre-nineclasses | KERMANY.CNV | 178 | 3.71 | 0 |
| | 9C.CNV1 / CNV2 / CNV3 | 30 / 25 / 83 | 3.41 / 3.39 / 3.33 | 1.54 / 1.56 / 1.50 |
| | OCTDL.AMD | 306 | 3.64 | 2.08 |

## Findings

1. **The 9C CNV subtypes are closer to Kermany CNV than OCTDL AMD is.** This holds for all three encoders: 1.9–2.0 vs 2.5–2.7 for the two main encoders. This fits the labels, since OCTDL AMD includes non-neovascular AMD while 9C CNV1–3 and Kermany CNV are all neovascular.
2. **The three CNV subtypes are not separated relative to Kermany CNV.** Their distances to Kermany CNV differ by at most 0.14 within an encoder, and their distances to the origin by at most 0.06. The encoders place CNV1, CNV2 and CNV3 in the same region, which is consistent with their low recall in the classification results. CNV3 is the closest to Kermany CNV for both HypViTs.
3. **The 9C subtypes are less concentrated than Kermany CNV.** Their centroids are closer to the origin than Kermany CNV's for every encoder (e.g. 2.54–2.60 vs 2.88 for HypViT-pre-kermany). Two causes are likely:
   - Kermany is the in-domain dataset for HypViT-pre-kermany.
   - The 9C classes are bimodal (see 6), and averaging two lobes shrinks the centroid toward the origin.
4. **Distance to the origin follows class spread, not a disease hierarchy.**
   - **Spread:** in `centroids.csv` (HypViT-pre-kermany), the most compact classes are the farthest out, e.g. KERMANY.NORMAL (spread 1.19, distance 3.19). The most spread-out are the closest to the origin, e.g. 9C.HEALTHY (spread 1.71, distance 2.20).
   - **Hierarchy:** no consistent ordering of healthy vs. diseased classes appears. In Kermany, NORMAL is the farthest out (3.19 > DME 3.14 > DRUSEN 3.00 > CNV 2.88). In 9C, HEALTHY is the closest to the origin.
5. **Pretraining on 9C brings the CNV classes of the two datasets closer.** With HypViT-pre-nineclasses, the 9C subtypes are 1.50–1.56 from Kermany CNV, against 1.89–2.03 with Kermany pretraining. All of its centroids also lie farther from the origin, i.e. its classes are more concentrated.
6. **The dataset is the dominant structure.**
   - **Separate regions:** in both spaces, and for both main encoders, each dataset occupies its own region (`centroid_projection.png`, `embedding_projection.png`). For RETFound the three datasets form almost disjoint clusters on the disk. Cross-dataset distances therefore include a domain gap as well as the disease difference.
   - **9C lobes:** within 9C, most classes split into two lobes along PC1, which points to acquisition (device or site) rather than disease.
7. **Within one dataset the layout is clinically plausible.** In Kermany (HypViT-pre-kermany, `kermany/`), DME is a separate cluster. DRUSEN lies between NORMAL and CNV, which matches early AMD between healthy and neovascular AMD.

## Figures

| | HypViT-pre-kermany | RETFound |
|---|---|---|
| Tangent space, centroids | ![](HypViT-pre-kermany/centroid_projection.png) | ![](RETFound/centroid_projection.png) |
| Embedding space, centroids | ![](HypViT-pre-kermany/centroid_embedding_projection.png) | ![](RETFound/centroid_embedding_projection.png) |

The same plots without centroids, and per dataset, are in `<encoder>/` and `<encoder>/<dataset>/`.

## Caveats

- **Clipping:** because every sample sits at radius 4.6, distances to the origin describe class concentration only (see the IMPORTANT note above).
- **Curvature mismatch:** `mean_hyp_depth` should be exactly 4.6, but it is 4.63 for HypViT-pre-kermany and 4.57 for HypViT-pre-nineclasses. The curvature used for the distances is therefore slightly off for the HypViTs. Rerun after the curvature fix and check with `check_centroids.py`. The RETFound values (exactly 4.6) are unaffected.
- **Bimodal classes:** a centroid of a bimodal class (9C) lies between its lobes and represents neither of them.
- **Disk plots:** UMAP does not preserve distances, so the star positions on the disk are approximate. Only the tables are quantitative.
- **Small classes and single runs:** CNV1 n = 30, CNV2 n = 25, OCTDL RAO n = 8. Every model was run once, so differences of about 0.1 are not established.