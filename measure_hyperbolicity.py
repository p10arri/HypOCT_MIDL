"""
Gromov delta-hyperbolicity of OCT backbone features (Khrulkov et al., CVPR 2020).

Models (--models): RETFound-pretrained & ViT-B-ImageNet

Sampling (--sampling):
  balanced  (default) every subset takes the same number of points from each class. Classes with
            fewer points than their share contribute all of them, and the remaining budget is
            split evenly over the other classes. 
  random    uniform subsets.

delta_rel close to 0  -> tree-like (hyperbolic) structure
larger delta_rel      -> less tree-like
Curvature estimate from Khrulkov et al., c ~ (0.144 / delta_rel)^2 is reported

    python measure_hyperbolicity.py --dry-run
    python measure_hyperbolicity.py                                  # both models, all datasets
    python measure_hyperbolicity.py --models ViT-B-ImageNet          # only the ImageNet ViT-Base
    python measure_hyperbolicity.py --models ViT-B-ImageNet --dataset kermany --dry-run
    python measure_hyperbolicity.py --models ViT-B-ImageNet --random-init  # random-init ViT-Base
    python measure_hyperbolicity.py --n-samples 1500 --repeats 20
    python measure_hyperbolicity.py --dataset octdl --split train val
    python measure_hyperbolicity.py --sampling random                # unbalanced subsets, as before
"""
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from hydra import compose, initialize
from loguru import logger
from omegaconf import DictConfig

from evaluate import load_run_config, register_custom_resolvers, suite_runs
from src.data.augmentations import get_augmentations
from src.data.factory import build_loader, num_classes
from src.model.builder import build_model
from src.model.external_weights import load_external_weights
from src.model.transformer import Transformer

EMB_DIR = Path("results/embeddings")
OUT_CSV = Path("results/hyperbolicity/hyperbolicity_retfound.csv")
DEFAULT_WEIGHTS = "checkpoints/external/RETFound_mae_natureOCT.pth"
RETFOUND = "RETFound-pretrained"
VIT_IMAGENET = "ViT-B-ImageNet"  # HypViT's ViT-Base without pretraining
VIT_RANDOM = "ViT-B-random"      # HypViT's ViT-Base without pretraining with random initialization
SOURCE_FAMILY = "HypViT"         # runs whose config defines the ViT-Base backbone

# Splits pooled per dataset (default: train only)
DEFAULT_SPLITS = ["train"]
DATASET_SPLITS = {"octdl": ["train", "val"]} # OCTDL's train + val split to get closer to --n-samples.


def gromov_delta(dist: np.ndarray, base: int = 0, chunk: int = 32) -> float:
    """delta w.r.t. a base point via the (max, min) matrix product of Gromov products."""
    g = 0.5 * (dist[base][:, None] + dist[base][None, :] - dist)  # Gromov products (x|y)_base
    maxmin = np.empty_like(g)
    for i in range(0, len(g), chunk):
        maxmin[i:i + chunk] = np.minimum(g[i:i + chunk, :, None], g[None, :, :]).max(axis=1)
    return float((maxmin - g).max())


def pairwise_euclidean(x: np.ndarray) -> np.ndarray:
    sq = (x * x).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * x @ x.T, 0.0)
    np.fill_diagonal(d2, 0.0)
    return np.sqrt(d2)


def balanced_allocation(labels: np.ndarray, n_samples: int, rng: np.random.Generator):
    """Points to take per class, classes that are too small give their unused share to the others."""
    classes, counts = np.unique(labels, return_counts=True)
    take = np.zeros(len(classes), dtype=int)
    remaining = min(n_samples, len(labels))
    open_ = take < counts
    while remaining > 0 and open_.any():
        idx = np.flatnonzero(open_)
        share = remaining // len(idx)
        if share == 0:
            take[rng.choice(idx, size=remaining, replace=False)] += 1
            break
        for j in idx:
            add = min(share, counts[j] - take[j])
            take[j] += add
            remaining -= add
        open_ = take < counts
    return classes, take


def sample_indices(labels: Optional[np.ndarray], n_points: int, n_samples: int, sampling: str,
                   rng: np.random.Generator) -> np.ndarray:
    if sampling == "random" or labels is None:
        return rng.choice(n_points, size=min(n_samples, n_points), replace=False)
    classes, take = balanced_allocation(labels, n_samples, rng)
    parts = [rng.choice(np.flatnonzero(labels == c), size=t, replace=False) for c, t in zip(classes, take) if t > 0]
    return np.concatenate(parts)


def class_counts_str(labels: Optional[np.ndarray], idx: np.ndarray) -> str:
    if labels is None:
        return "-"
    classes, counts = np.unique(labels[idx], return_counts=True)
    return ";".join(f"{int(c)}:{int(n)}" for c, n in zip(classes, counts))


def delta_hyperbolicity(x: np.ndarray, n_samples: int, repeats: int, labels: Optional[np.ndarray] = None,
                        sampling: str = "balanced", seed: int = 42) -> Dict[str, float]:
    """delta_rel over `repeats` subsets of up to n_samples points; class-balanced if labels are given."""
    rng = np.random.default_rng(seed)
    deltas, rels, diams = [], [], []
    counts = "-"
    for r in range(repeats):
        idx = sample_indices(labels, len(x), n_samples, sampling, rng)
        if r == 0:
            counts = class_counts_str(labels, idx)
        dist = pairwise_euclidean(x[idx].astype(np.float64))
        delta, diam = gromov_delta(dist), float(dist.max())
        deltas.append(delta)
        diams.append(diam)
        rels.append(2.0 * delta / diam if diam > 0 else np.nan)
    rel = float(np.mean(rels))
    return {
        "delta_rel_mean": rel,
        "delta_rel_std": float(np.std(rels)),
        "delta_mean": float(np.mean(deltas)),
        "diam_mean": float(np.mean(diams)),
        "c_suggested": (0.144 / rel) ** 2 if rel > 0 else np.nan,
        "n_samples": int(len(idx)),
        "repeats": repeats,
        "class_counts": counts,
    }


def compose_cfg(dataset: str, model_config: str, weights: Path) -> DictConfig:
    """Config for the external RETFound weights (no trained run exists for them)."""
    overrides = [
        "experiment=hyperbolicity",
        f"data={dataset}",
        f"model={model_config}",
        f"++model.external_weights={weights}",
        "model_path=results/hyperbolicity/unused",
        "logs_path=results/hyperbolicity/unused",
        "wandb.notes=none",
        "wandb.mode=disabled",
    ]
    with initialize(version_base="1.3", config_path="config"):
        return compose(config_name="config", overrides=overrides)


def build_retfound_backbone(cfg: DictConfig, weights: Path, device: str) -> torch.nn.Module:
    backbone = Transformer(encoder_version=cfg.model.encoder_version, pretrained=cfg.model.pretrained)
    load_external_weights(backbone, str(weights))
    return backbone.to(device).eval()


def build_vit_backbone(cfg: DictConfig, n_classes: int, random_init: bool, device: str) -> torch.nn.Module:
    """HypViT's backbone as build_model() creates it, before any training. No checkpoint is loaded."""
    backbone = build_model(cfg, n_classes).backbone
    if not isinstance(backbone, Transformer):
        raise TypeError(f"expected a Transformer backbone, got {type(backbone).__name__}")
    if random_init:
        backbone = Transformer(encoder_version=backbone.encoder_version, pretrained=False)
    init = "random init" if random_init else f"model.pretrained={cfg.model.get('pretrained', '?')}"
    logger.info(f"ViT-Base backbone {backbone.encoder_version} ({init}), {backbone.num_features}-d features, no checkpoint loaded")
    return backbone.to(device).eval()


def source_run(dataset: str, runs: Dict):
    """A HypViT linear-eval run of this dataset: only its config is used (model, data, transforms)."""
    candidates = [r for (_, ds), r in sorted(runs.items()) if ds == dataset and r.family == SOURCE_FAMILY]
    for run in candidates:
        if run.checkpoint.exists():  # load_run_config locates the config from the checkpoint path
            return run
    raise FileNotFoundError(f"no {SOURCE_FAMILY} run with a config for {dataset} "
                            f"(found: {[r.experiment for r in candidates]})")


def prepare(model_name: str, dataset: str, args, runs: Dict, weights: Path):
    """cfg, split loaders and backbone of one (model, dataset) pair."""
    if model_name == RETFOUND:
        cfg = compose_cfg(dataset, args.model_config, weights)
    else:
        run = source_run(dataset, runs)
        cfg, _ = load_run_config(run.checkpoint)
        logger.info(f"[{model_name} | {dataset}] config from {run.experiment} (its weights are NOT loaded)")
    device = args.device or cfg.device
    splits = args.split or DATASET_SPLITS.get(dataset, DEFAULT_SPLITS)
    loader, loaders = split_loaders(cfg, splits)
    if model_name == RETFOUND:
        backbone = build_retfound_backbone(cfg, weights, device)
    else:
        backbone = build_vit_backbone(cfg, num_classes(loader), random_init=(model_name == VIT_RANDOM), device=device)
    return cfg, splits, loaders, backbone, device


def split_loaders(cfg: DictConfig, splits: List[str]):
    """The loader and one non-shuffled dataloader per requested split, all with the test transforms."""
    _, test_aug = get_augmentations(cfg)
    loader = build_loader(cfg, test_transform=test_aug)
    loader.build_datasets()
    datasets = dict(zip(["train", "val", "test"], [loader.train_dataset, loader.val_dataset, loader.test_dataset]))
    out = []
    for split in splits:
        if datasets.get(split) is None:
            raise ValueError(f"{cfg.data.dataset} has no '{split}' split")
        datasets[split].transform = test_aug
        out.append((split, len(datasets[split]), loader._loader(datasets[split], shuffle=False)))
    return loader, out


def batch_images(batch) -> torch.Tensor:
    return batch["img"][0] if isinstance(batch["img"], (list, tuple)) else batch["img"]


@torch.no_grad()
def extract_features(model_name: str, dataset: str, args, runs: Dict, weights: Path):
    splits = args.split or DATASET_SPLITS.get(dataset, DEFAULT_SPLITS)
    out = EMB_DIR / dataset / f"{model_name}_{'_'.join(splits)}.npz"
    if out.exists():
        data = np.load(out)
        logger.info(f"Using cached features: {out}")
        return data["features"], data["labels"], splits

    cfg, splits, loaders, backbone, device = prepare(model_name, dataset, args, runs, weights)
    feats, labels = [], []
    for split, n, dl in loaders:
        logger.info(f"[{model_name} | {dataset}] extracting '{split}' ({n} samples)")
        for batch in dl:
            feats.append(backbone(batch_images(batch).to(device)).float().cpu())
            labels.append(batch["label"])
    feats, labels = torch.cat(feats).numpy(), torch.cat(labels).numpy()
    if feats.ndim != 2:
        raise ValueError(f"Expected [N, D] backbone features, got {feats.shape}")

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, features=feats, labels=labels)
    logger.info(f"[{model_name} | {dataset}] saved {feats.shape} features to {out}")
    return feats, labels, splits


@torch.no_grad()
def dry_run(model_name: str, dataset: str, args, runs: Dict, weights: Path) -> None:
    """Check config, data, weights and one forward pass. Writes nothing and ignores the cache."""
    cfg, splits, loaders, backbone, device = prepare(model_name, dataset, args, runs, weights)
    sizes = {split: n for split, n, _ in loaders}
    x = batch_images(next(iter(loaders[0][2])))
    feats = backbone(x.to(device))
    logger.info(
        f"Dry run OK | {model_name} | {dataset} splits={sizes} total={sum(sizes.values())} | "
        f"batch {tuple(x.shape)} -> features {tuple(feats.shape)} on {device}. Nothing was written."
    )


def merge_into_csv(new_rows: List[dict]) -> pd.DataFrame:
    new = pd.DataFrame(new_rows)
    if OUT_CSV.exists():
        old = pd.read_csv(OUT_CSV)
        if "sampling" not in old.columns:  # rows written before the implementation of class-balanced sampling
            old["sampling"] = "random"
        keys = ["model", "dataset", "sampling"]
        new_keys = set(zip(*(new[k] for k in keys)))
        old = old[[key not in new_keys for key in zip(*(old[k] for k in keys))]]
        new = pd.concat([old, new], ignore_index=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(OUT_CSV, index=False)
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=[RETFOUND, VIT_IMAGENET], choices=[RETFOUND, VIT_IMAGENET],
                        help="models whose backbone features are measured")
    parser.add_argument("--random-init", action="store_true",
                        help=f"build {VIT_IMAGENET} with random weights instead of its config's init (stored as {VIT_RANDOM})")
    parser.add_argument("--dataset", nargs="+", default=["nineclasses", "kermany", "octdl"],
                        help="one or more names of the config/data group")
    parser.add_argument("--model-config", default="retfound_mae", help="config/model group of the external RETFound weights")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="RETFound checkpoint (.pth)")
    parser.add_argument("--split", nargs="+", default=None, choices=["train", "val", "test"],
                        help="split(s) to pool for every dataset (default: DATASET_SPLITS, i.e. train; octdl: train + val)")
    parser.add_argument("--n-samples", type=int, default=1000, help="max points per random subset")
    parser.add_argument("--repeats", type=int, default=20, help="random subsets per (model, dataset)")
    parser.add_argument("--sampling", default="balanced", choices=["balanced", "random"],
                        help="balanced: equal number of points per class in every subset (default); "
                             "random: uniform subsets with the class proportions of the pool")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry-run", action="store_true", help="build config, data and backbone, run one batch, write nothing")
    args = parser.parse_args()
    if args.random_init:
        args.models = [VIT_RANDOM if m == VIT_IMAGENET else m for m in args.models]

    weights = Path(args.weights)
    if RETFOUND in args.models and not weights.exists():
        siblings = sorted(p.name for p in weights.parent.glob("*")) if weights.parent.exists() else []
        raise FileNotFoundError(f"RETFound weights not found: {weights} (files in {weights.parent}: {siblings})")

    register_custom_resolvers()
    runs = {}
    if any(m != RETFOUND for m in args.models):
        runs = {(r.model, r.dataset): r for r in suite_runs(args.dataset)}

    rows, failed, refs = [], [], {}
    for dataset in args.dataset:
        for model_name in args.models:
            logger.info(f"===== {model_name} | {dataset} =====")
            try:
                if args.dry_run:
                    dry_run(model_name, dataset, args, runs, weights)
                    continue

                feats, labels, splits = extract_features(model_name, dataset, args, runs, weights)
                stats = delta_hyperbolicity(feats, args.n_samples, args.repeats,
                                            labels=labels, sampling=args.sampling)
                dim = feats.shape[1]
                if len(feats) < args.n_samples:
                    logger.warning(f"[{model_name} | {dataset}] only {len(feats)} samples (< {args.n_samples}): every repeat uses all of them")
                logger.info(f"[{model_name} | {dataset}] delta_rel = {stats['delta_rel_mean']:.3f} ± {stats['delta_rel_std']:.3f} "
                            f"({args.sampling}, per-class counts {stats['class_counts']})")
                rows.append({"model": model_name, "dataset": dataset, "split": "+".join(splits), "sampling": args.sampling,
                             "dim": dim, "n_pool": len(feats), **stats})
                refs[(dataset, dim, stats["n_samples"])] = None
            except Exception:
                logger.exception(f"{model_name} | {dataset} failed, continuing")
                failed.append(f"{model_name}|{dataset}")

    # Random Gaussian points of the same dimension and size. 
    # The features are only "more tree-like" if they are clearly below this baseline.
    for dataset, dim, n_ref in refs:
        rng = np.random.default_rng(0)
        ref = delta_hyperbolicity(rng.standard_normal((n_ref, dim)), n_ref, args.repeats, sampling="random")
        # Unlabelled, so always uniform; it carries the sampling of the run so it is matched to its rows
        rows.append({"model": f"Random Gaussian ({dim}-d)", "dataset": dataset, "split": "-",
                     "sampling": args.sampling, "dim": dim, **ref})

    if rows:
        df = merge_into_csv(rows)
        cols = ["model", "dataset", "split", "sampling", "dim", "n_samples", "repeats",
                "delta_rel_mean", "delta_rel_std", "c_suggested"]
        logger.info(f"\n{df[cols].round(3).to_string(index=False)}")
    if failed:
        logger.error(f"Failed: {failed}")


if __name__ == "__main__":
    main()