# δ-hyperbolicity of the backbone features: RETFound vs the ImageNet-initialised ViT

`measure_hyperbolicity.py --sampling balanced` → `results/hyperbolicity/hyperbolicity_retfound.csv`

## Setup

- **Features:**
  - RETFound-pretrained: 1024-d backbone.
  - ImageNet ViT-Base: 384-d backbone. No checkpoint of ours is loaded.
  - All distances are Euclidean on the backbone features. No projector or classifier is used.
- **Data:** test transforms (no augmentation). 9C and KERMANY use the train split (2,502 and 5,585 images). OCTDL uses train + val pooled (1,051 images), because its train split alone has only 485 samples.
- **Class-balanced subsets:** every subset takes the same number of points from each class. A class with fewer points than its share contributes all of them, and the rest of the budget goes to the other classes. Per subset this gives:
  - 9C: 52 CNV1, 43 CNV2, 69 STARGARDT (all of each), about 139 for each of the other six classes.
  - KERMANY: 250 per class.
  - OCTDL: 528 AMD, 176 NO, 95 DME, 84 ERM, 63 RVO, 40 VID, 14 RAO. All classes except AMD are taken in full, so the subset is the whole pool minus 51 AMD images and keeps the pool's imbalance.
- **Method:** Gromov δ (Khrulkov et al., 2020). Each repeat draws a subset of 1,000 points, computes δ with respect to one base point, and reports the scale-free δ_rel = 2δ / diam. The suggested curvature is c = (0.144 / δ_rel)². 20 repeats, one seed.
- **Reference:** random Gaussian points with the same dimension and size: 1024-d for RETFound (δ_rel 0.130 ± 0.006) and 384-d for the ImageNet ViT (0.199 ± 0.011).

## Results

δ_rel, mean ± std over 20 subsets, and the ratio to the Gaussian reference of the same dimension.

| Dataset | Split (pool size) | RETFound (1024-d) | ImageNet ViT (384-d) |
|---|---|---|---|
| 9C | train (2,502) | 0.260 ± 0.015 (2.0×) | 0.287 ± 0.015 (1.4×) |
| KERMANY | train (5,585) | 0.240 ± 0.016 (1.9×) | 0.215 ± 0.027 (1.1×) |
| OCTDL | train + val (1,051) | 0.344 ± 0.014 (2.7×) | 0.261 ± 0.008 (1.3×) |

Suggested curvature c:

| Dataset | RETFound | ImageNet ViT |
|---|---|---|
| 9C | 0.31 | 0.25 |
| KERMANY | 0.36 | 0.45 |
| OCTDL | 0.18 | 0.30 |

The absolute δ and diameter are of the same order for both models (for example on 9C, δ = 3.31 and diameter 25.5 for RETFound, δ = 3.62 and diameter 25.3 for the ImageNet ViT), but only δ_rel is meant to be compared.

## Findings

The reference point is the Hyperbolic Vision Transformer paper (Hyp-ViT, Ermolov et al., 2022). Its Table 1 reports δ_rel of 0.270 to 0.343 for ViT-S, DeiT-S and DINO embeddings on CUB-200, Cars-196, SOP and In-Shop, the four retrieval benchmarks on which the hyperbolic head gave state-of-the-art results. Its ViT-S is a 384-d ViT-S pretrained on ImageNet-21k, the same size as our ImageNet ViT.

| Encoder | CUB-200 | Cars-196 | SOP | In-Shop | | 9C | KERMANY | OCTDL |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| ViT-S (Hyp-ViT) | 0.280 | 0.339 | 0.271 | 0.313 | ImageNet ViT (ours) | 0.287 | 0.215 | 0.261 |
| DeiT-S (Hyp-ViT) | 0.294 | 0.343 | 0.270 | 0.323 | RETFound (ours) | 0.260 | 0.240 | 0.344 |
| DINO (Hyp-ViT) | 0.315 | 0.327 | 0.301 | 0.318 | | | | |

- **By the Hyp-ViT standard, the OCT features are as hyperbolic as the retrieval benchmarks.** The ImageNet ViT gives 0.215 on KERMANY and 0.261 on OCTDL, below every Hyp-ViT value, and 0.287 on 9C, inside the Hyp-ViT ViT-S range (0.271 to 0.339). RETFound gives 0.240 to 0.344, also inside or below that range; its OCTDL value (0.344) matches the highest Hyp-ViT value (Cars-196, 0.343). On this measure, OCT data is no less suited to a hyperbolic head than the datasets where Hyp-ViT helped.
- **c = 0.1 follows Hyp-ViT practice and lies inside its robust range.** Applied to the Hyp-ViT values, c = (0.144 / δ_rel)² gives 0.18 to 0.28, yet Hyp-ViT trains with c = 0.1. Its In-Shop ablation (Table 5) shows Recall@1 flat from c = 0.01 to 0.3 (92.3 to 92.4 on the encoder, 92.0 to 92.6 on the head) and dropping at c = 0.5 (91.8 / 91.0) and c = 1.0 (90.0 / 89.2). Our suggested values, 0.25 to 0.45 for the ImageNet ViT and 0.18 to 0.36 for RETFound, are of the same order as Hyp-ViT's, so the heuristic gives no reason to depart from c = 0.1. The ablation is on In-Shop, so whether OCT data degrades at the same curvature is not tested.
- **The comparison is approximate.** Hyp-ViT does not state the number of points, the base point, the exact rescaling of δ, or whether the embeddings come from the pretrained or the fine-tuned encoder. δ_rel depends on the number of points (in an earlier run, RETFound on OCTDL gave 0.328 with 485 points and 0.350 with 1,000), and our subsets are class-balanced. Differences of a few hundredths between the two studies are therefore not meaningful; only the overall range is.

## What does this show?

By Gromov δ on the backbone features, the OCT datasets fall in the same range as the retrieval benchmarks used to motivate Hyp-ViT, for both the ImageNet ViT that HypViT starts from and RETFound. 

## What does it not show?

- It does not measure the space where the hyperbolic loss acts. The loss is applied to the projector output (Poincaré ball), while δ here is computed on the backbone features with Euclidean distances.
- It does not show how contrastive pretraining changes the backbone. Only the starting point of HypViT is measured here.
- It does not show that OCT data has no hierarchical structure, or that a hyperbolic head cannot help. That is what the classification results test.
- It does not explain why OCTDL gives a higher value for RETFound. The cause was not tested.

## Caveats

- **Different dimensions.** RETFound (1024-d) and the ImageNet ViT (384-d) have different dimensions, so compare ratios, not raw values, across the two models.
- **OCTDL subsets overlap almost completely and are not balanced.** Each subset takes 1,000 of the 1,051 pooled images, so any two subsets share at least 949 points. The std across repeats (0.008 to 0.014) only reflects which 51 AMD images are left out, and AMD still makes up 53% of every subset.
- **Differences of about 0.02 are not established.** The std across subsets is 0.008 to 0.027, with one seed and one run per row.
- **Each δ uses one base point per subset.** This gives a lower bound on the true δ, which is at most twice the base-point value. It is the standard shortcut.
- **The 0.144 constant** is the effective δ_rel of the Poincaré ball from the paper. The c formula is a heuristic, and the paper notes that other values, such as 0.05, sometimes work better.
- **The exact timm weights of the ImageNet ViT were not recorded in this run,** so "ImageNet" follows from the timm defaults for this architecture.

Sources: [Khrulkov et al., Hyperbolic Image Embeddings](https://arxiv.org/pdf/1904.02239); [Ermolov et al., Hyperbolic Vision Transformers: Combining Improvements in Metric Learning](https://arxiv.org/abs/2203.10833)