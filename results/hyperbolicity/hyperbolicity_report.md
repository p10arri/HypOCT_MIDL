# δ-hyperbolicity of the backbone features: RETFound vs trained EucViT, SphViT, HypViT

`measure_hyperbolicity.py` → `results/hyperbolicity/hyperbolicity_retfound.csv`

## Setup

- **Features:**
  - RETFound-pretrained: 1024-d backbone output of the RETFound weights (`RETFound_mae_natureOCT.pth`), no fine-tuning.
  - EucViT, SphViT, HypViT: 384-d backbone output of the trained models (the backbone weights loaded from the linear-eval checkpoints). The projector and classifier are not used.
  - All distances are Euclidean on the backbone features, before the projector. The Poincaré or spherical geometry of the projector output is not measured here.
- **Data:** test transforms (no augmentation). 9C and KERMANY use the train split (2,502 and 5,585 images). OCTDL uses train + val pooled (1,051 images), because its train split alone has only 485 samples. No labels are used.
- **Method:** Gromov δ (Khrulkov et al., 2020). Each repeat draws a random subset, computes δ with respect to one base point, and reports the scale-free δ_rel = 2δ / diam. The suggested curvature is c = (0.144 / δ_rel)².
- **Settings:** 1,000 points per subset, drawn without replacement from the pools above, 20 repeats, one seed, for all rows. A subset therefore covers 40% of the 9C pool, 18% of KERMANY and 95% of OCTDL (train + val).
- **Reference:** random Gaussian points with the same dimension and size. There are two references, because the features have two dimensions: 1024-d (for RETFound) and 384-d (for the trained models).

## Results

δ_rel, mean ± std over 20 subsets. The ratio is to the Gaussian reference of the same dimension (1024-d: 0.130 ± 0.006; 384-d: 0.199 ± 0.011).

| Dataset | Split (pool size) | RETFound (1024-d) | EucViT (384-d) | SphViT (384-d) | HypViT (384-d) |
|---|---|---|---|---|---|
| 9C | train (2,502) | 0.261 ± 0.021 (2.0×) | 0.372 ± 0.021 (1.9×) | 0.397 ± 0.015 (2.0×) | 0.385 ± 0.017 (1.9×) |
| KERMANY | train (5,585) | 0.245 ± 0.017 (1.9×) | 0.390 ± 0.016 (2.0×) | 0.431 ± 0.014 (2.2×) | 0.419 ± 0.014 (2.1×) |
| OCTDL | train + val (1,051) | 0.350 ± 0.016 (2.7×) | 0.393 ± 0.018 (2.0×) | 0.400 ± 0.011 (2.0×) | 0.398 ± 0.016 (2.0×) |

Suggested curvature c:

| Dataset | RETFound | EucViT | SphViT | HypViT |
|---|---|---|---|---|
| 9C | 0.31 | 0.15 | 0.13 | 0.14 |
| KERMANY | 0.35 | 0.14 | 0.11 | 0.12 |
| OCTDL | 0.17 | 0.13 | 0.13 | 0.13 |

The absolute δ and diameter differ by an order of magnitude between models (for example on 9C, δ = 0.50 and diameter 2.7 for EucViT, against δ = 3.88 and diameter 20.2 for HypViT), because the feature scale differs. Only δ_rel is comparable across rows.

## Findings

- **Hyperbolic training does not make the backbone features more tree-like.** HypViT is not lower than EucViT on any dataset. On OCTDL the two are indistinguishable (0.398 vs 0.393, with a std of 0.016 to 0.018 across subsets). On 9C (0.385 vs 0.372) and KERMANY (0.419 vs 0.390) HypViT is higher, by about one std on 9C and about two on KERMANY. HypViT is slightly below SphViT on 9C and KERMANY (by 0.012 each) and level with it on OCTDL (0.398 vs 0.400).
- **No model is more tree-like than random noise of its own dimension.** All trained backbones sit at 1.9 to 2.2 times the 384-d Gaussian reference, and RETFound at 1.9 to 2.7 times the 1024-d one. In high dimensions random points are almost equidistant, which already gives a low δ_rel, so a value near the Gaussian row would be needed to suggest hierarchy. None is close.
- **Trained backbones have a higher δ_rel than RETFound on 9C and KERMANY, and a similar one on OCTDL.** The raw values rise from 0.26 and 0.24 (RETFound) to 0.37 to 0.43 (trained). Part of this is the dimension, since the 384-d Gaussian reference is itself higher (0.199 vs 0.130). Relative to the reference the picture is flatter: about 2× for every model on 9C and KERMANY. OCTDL is the exception, where RETFound is at 2.7× and the trained models at 2.0×.
- **Dataset ordering differs between RETFound and the trained models.** RETFound has OCTDL highest (0.35) and 9C and KERMANY about equal (0.26, 0.24). For the trained models 9C is lowest and KERMANY is highest for SphViT and HypViT (EucViT has KERMANY and OCTDL about level, 0.390 and 0.393). The spread between datasets (0.02 to 0.03 for the trained models) is small next to the std across subsets, so I would not read much into the ordering.
- **Suggested curvature for the trained backbones is 0.11 to 0.15,** lower than the RETFound values (0.17 to 0.35) and lower than the c ≈ 0.33 reported by Khrulkov et al. HypViT was trained with a fixed curvature of c = 0.1, which is close to its suggested values (0.12 to 0.14). Under the same formula, c = 0.1 corresponds to δ_rel ≈ 0.46, slightly above the measured 0.39 to 0.42. This only shows that the chosen curvature is in the range the heuristic suggests. It does not show that c = 0.1 is optimal, and the suggested values come from the backbone features, not from the projector input where the curvature is used.

## What does this show?

By Gromov δ on the backbone features, hyperbolic pretraining leaves the backbone no more tree-like than Euclidean or spherical pretraining. None of the learned or pretrained feature spaces is clearly more tree-like than a Gaussian of the same dimension.

## What does it not show?

- It does not measure the space where the hyperbolic loss acts. The loss is applied to the projector output (Poincaré ball), and δ here is computed on the 384-d features before it, with Euclidean distances. A hyperbolic projector can organise its output hierarchically without the backbone features showing it. Measuring δ on the projector output with the Poincaré distance (and on the Euclidean and spherical outputs with their own metrics) would test this directly.
- It does not show that OCT data has no hierarchical structure, or that a hyperbolic head cannot help. That is what the classification results test.
- It does not explain why OCTDL gives a higher value for RETFound. The cause was not tested.

## Caveats

- **The three trained models share the settings above but not the dimension of RETFound.** RETFound (1024-d) and the trained models (384-d) have different Gaussian references, so compare ratios, not raw values, across the two groups.
- **OCTDL subsets overlap almost completely.** The pool has 1,051 images and each subset takes 1,000, so any two subsets share at least 949 points. The std across the 20 repeats (0.011 to 0.018) then only reflects which 51 images are left out, not the variation between independent samples of OCTDL, and it is not comparable with the std of 9C and KERMANY, whose subsets cover 40% and 18% of their pools. The OCTDL values are close to what the full pool would give. An earlier run on the 485-sample train split alone gave 0.328 for RETFound, so the value also depends on the number and choice of points.
- **Differences between models are small relative to the std.** The std across subsets is 0.011 to 0.021. I treat gaps below about 0.02 as indistinguishable, and one seed and one run per row cannot say more. The subsets may be shared across models with the same seed, which I did not check, so the std across subsets is not a proper test of a difference.
- **Each δ uses one base point per subset.** This gives a lower bound on the true δ, which is at most twice the base-point value. It is the standard shortcut.
- **The 0.144 constant** is the effective δ_rel of the Poincaré ball from the paper. The c formula is a heuristic, and the paper notes that other values, such as 0.05, sometimes work better.

Sources: [Khrulkov et al., Hyperbolic Image Embeddings](https://arxiv.org/pdf/1904.02239)