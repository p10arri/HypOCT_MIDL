"""
Evaluate every model found in checkpoints/ on its own test set.

    python evaluate.py                                # everything that exists
    python evaluate.py --datasets kermany octdl       # only these evaluation datasets
    python evaluate.py --pretrain kermany retfound    # only models with this pretraining
    python evaluate.py --models HypViT RETFound       # substring match on the model name
    python evaluate.py --device cpu

Models are discovered from the folder names in checkpoints/ (no hard-coded list) and
named <model>-pre-<pretraining dataset>.

    folder in checkpoints/                              model name              pretrain_dataset
    SupervisedE2E_<aug>_<ds>                            SupervisedE2E           none
    <Euc|Sph|Hyp>ViT_OCTHeavy_<pre>_LINEVAL_<ds>_<aug>  <Euc|Sph|Hyp>ViT-pre-<pre>   <pre>
    RETFound_<Euc|Sph|Hyp>_LINEVAL_<ds>_<aug>           RETFound-<Euc|Sph|Hyp>      retfound

<ds> is the evaluation dataset (nineclasses, kermany, octdl). Folders that match no pattern
(pretraining-only runs, dev_*, smoke tests, external/) are listed and skipped.

Outputs (in results/evaluation/):
    evaluation_summary.csv   one row per (model, dataset) with all metrics
    summary_<metric>.csv     model x dataset table, ready for the paper
                             (also logitadj_* / biasoff_*: test metrics after recalibrating the
                             head on the validation split, see src/calibration.py)
    plots/<dataset>/<model>/ embeddings, confusion matrix, per-class ROC AUC
    plots/<dataset>/roc_auc_comparison.png            all models of the dataset
    plots/<dataset>/roc_auc_comparison_<group>.png    one group per pretraining (+ SupervisedE2E)
Missing checkpoints are skipped with a warning. Exit code 1 if any model failed.
"""
import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from loguru import logger
from omegaconf import OmegaConf
import numpy as np


from src.calibration import METHODS as CALIBRATION_METHODS, calibrate
from src.data.augmentations import get_augmentations
from src.data.factory import build_loader, class_names, num_classes
from src.evaluator import Evaluator
from src.model.builder import build_model
from src.utils.enums import Space, TrainingMode
from src.visualizer import Visualizer

# ==========================================
# Folder-name conventions of bin/*.sh
# ==========================================
RESULTS_ROOT = Path("checkpoints")
DATASETS = ["nineclasses", "kermany", "octdl"]  # evaluation datasets (= possible pretraining datasets)
ARCHS = ["EucViT", "SphViT", "HypViT"]          # in-domain contrastive backbones
GEOS = ["Euc", "Sph", "Hyp"]                    # read-out geometry of the RETFound runs

_DS = "|".join(DATASETS)
_ARCH = "|".join(ARCHS)
_GEO = "|".join(GEOS)
RE_E2E = re.compile(r"^SupervisedE2E_(?P<aug>[A-Za-z0-9]+)_(?P<ds>" + _DS + r")$")
RE_VIT = re.compile(r"^(?P<arch>" + _ARCH + r")_OCTHeavy_(?P<pre>" + _DS + r")_LINEVAL_(?P<ds>" + _DS
                    + r")_(?P<aug>[A-Za-z0-9]+)$")
RE_RETFOUND = re.compile(r"^RETFound_(?P<geo>" + _GEO + r")_LINEVAL_(?P<ds>" + _DS + r")_(?P<aug>[A-Za-z0-9]+)$")
RE_PRETRAIN = re.compile(r"^(?:" + _ARCH + r")_OCTHeavy_(?:" + _DS + r")$")  # pretraining only, no classifier

EVAL_DIR = Path("results/evaluation")
SUMMARY_CSV = EVAL_DIR / "evaluation_summary.csv"
PLOTS_DIR = EVAL_DIR / "plots"
K_LIST = [1, 2, 4, 8, 16, 32]
TABLE_METRICS = ["roc_auc", "balanced_accuracy", "f1_macro", "accuracy",
                 *[f"{m}_{k}" for m in CALIBRATION_METHODS for k in ["balanced_accuracy", "f1_macro", "accuracy"]]]

CENTROID_DIR = EVAL_DIR / "centroids"
FEATURES_FILE = "tangent_features.npz"
DS_LABEL = {"nineclasses": "NINECLASSES", "kermany": "KERMANY", "octdl": "OCTDL"}
CNV_REFERENCE = "KERMANY.CNV"
CNV_CLASSES = ["KERMANY.CNV", "NINECLASSES.CNV1", "NINECLASSES.CNV2", "NINECLASSES.CNV3", "OCTDL.AMD"]
# ==========================================


@dataclass
class ModelRun:
    model: str                  # e.g. "HypViT-pre-kermany", "RETFound-Sph", "SupervisedE2E"
    dataset: str                # evaluation dataset
    experiment: str             # folder name in checkpoints/
    stage: str                  # "end-to-end" | "linear_eval"
    family: str = ""            # SupervisedE2E | EucViT | SphViT | HypViT | RETFound
    pretrain_dataset: str = ""  # nineclasses | kermany | octdl | retfound | none

    @property
    def checkpoint(self) -> Path:
        # Layout: <results>/<experiment>/<stage>/<stage>/models/best_model.pt
        return RESULTS_ROOT / self.experiment / self.stage / self.stage / "models" / "best_model.pt"

    @property
    def display_name(self) -> str:
        return f"{self.model}@{self.dataset}"

    @property
    def geometry(self) -> str:
        if self.family == "RETFound":
            return self.model.split("-")[-1]
        if self.family in ARCHS:
            return self.family[:3]
        return ""

    @property
    def backbone_group(self) -> Optional[str]:
        if self.family in ARCHS:
            return self.model
        if self.family == "RETFound":
            return "RETFound"
        return None

def parse_experiment(name: str) -> Optional[ModelRun]:
    """Folder name -> ModelRun, or None if the folder is not an evaluable model."""
    m = RE_E2E.match(name)
    if m:
        return ModelRun("SupervisedE2E", m["ds"], name, "end-to-end",
                        family="SupervisedE2E", pretrain_dataset="none")
    m = RE_VIT.match(name)
    if m:
        return ModelRun(f"{m['arch']}-pre-{m['pre']}", m["ds"], name, "linear_eval",
                        family=m["arch"], pretrain_dataset=m["pre"])
    m = RE_RETFOUND.match(name)
    if m:
        return ModelRun(f"RETFound-{m['geo']}", m["ds"], name, "linear_eval",
                        family="RETFound", pretrain_dataset="retfound")
    return None


def model_sort_key(run: ModelRun) -> Tuple[int, int]:
    """SupervisedE2E, then in-domain backbones by pretraining dataset, then RETFound; Euc, Sph, Hyp inside."""
    if run.family == "SupervisedE2E":
        group = 0
    elif run.family in ARCHS:
        group = 1 + DATASETS.index(run.pretrain_dataset)
    else:
        group = 1 + len(DATASETS)
    geo = GEOS.index(run.geometry) if run.geometry in GEOS else 0
    return group, geo


def suite_runs(datasets: Optional[List[str]] = None) -> List[ModelRun]:
    """All evaluable models found in checkpoints/ (also used by measure_hyperbolicity.py)."""
    datasets = datasets or DATASETS
    runs = []
    if RESULTS_ROOT.is_dir():
        for d in RESULTS_ROOT.iterdir():
            run = parse_experiment(d.name) if d.is_dir() else None
            if run is not None and run.dataset in datasets:
                runs.append(run)
    return sorted(runs, key=lambda r: (DATASETS.index(r.dataset), *model_sort_key(r)))


def unmatched_dirs() -> Tuple[List[str], List[str]]:
    """Folders of checkpoints/ that are not evaluated: (pretraining-only runs, everything else)."""
    pretrain_only, other = [], []
    if RESULTS_ROOT.is_dir():
        for d in sorted(RESULTS_ROOT.iterdir()):
            if d.is_dir() and parse_experiment(d.name) is None:
                (pretrain_only if RE_PRETRAIN.match(d.name) else other).append(d.name)
    return pretrain_only, other


def register_custom_resolvers():
    if not OmegaConf.has_resolver("hydra"):
        OmegaConf.register_new_resolver("hydra", lambda x: f"hydra_placeholder_{x}")


def load_run_config(model_path: Path):
    """Load the Hydra config saved in the run directory (<run_dir>/.hydra/config.yaml)."""
    run_dir = model_path.parent.parent.parent
    config_path = run_dir / ".hydra" / "config.yaml"
    if not config_path.exists():
        found = list(run_dir.glob("config.yaml"))
        if not found:
            return None, None
        config_path = found[0]

    cfg = OmegaConf.load(config_path)
    try:
        OmegaConf.resolve(cfg)
    except Exception as e:
        logger.warning(f"Resolution partially failed: {e}")

    # Nest augmentations in case the config has flattened values
    if "augmentations" in cfg and "parameters" not in cfg.augmentations:
        params = {k: v for k, v in cfg.augmentations.items() if k not in ["name", "_transform_class_"]}
        aug_dict = OmegaConf.to_container(cfg.augmentations, resolve=True)
        cfg.augmentations = OmegaConf.create({
            "name": aug_dict.get("name"),
            "_transform_class_": aug_dict.get("_transform_class_"),
            "parameters": params,
        })

    if "dataset" not in cfg.data:  # runs from before multi-dataset support
        cfg.data.dataset = "nineclasses"
    return cfg, config_path


def _safe(label: str, fn, *args, **kwargs) -> bool:
    """A failing plot must not drop the model from the CSV and the comparison plots."""
    try:
        fn(*args, **kwargs)
        return True
    except Exception as e:
        logger.exception(f"{label} failed: {e}")
        return False

def prepare_run(run, device_override=None) -> Optional[dict]:
    register_custom_resolvers()
    model_path = run.checkpoint
    if not model_path.exists():
        logger.warning(f"[{run.display_name}] checkpoint not found, skipping: {model_path}")
        return None
    cfg, config_path = load_run_config(model_path)
    if cfg is None:
        logger.error(f"[{run.display_name}] no config.yaml next to {model_path}")
        return None
    if cfg.data.dataset != run.dataset:
        logger.error(f"[{run.display_name}] config says dataset={cfg.data.dataset}, expected {run.dataset}")
        return None
    device = device_override or cfg.device
    _, test_aug = get_augmentations(cfg)
    loader = build_loader(cfg, test_transform=test_aug)
    loader.build_datasets()
    _, val_loader, test_loader = loader.build_dataloaders()
    n_classes = num_classes(loader)
    model = build_model(cfg, n_classes)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device); model.eval()
    return {"cfg": cfg, "model_path": model_path, "device": device, "model": model,
            "val_loader": val_loader, "test_loader": test_loader,
            "names": class_names(loader), "n_classes": n_classes}

@torch.no_grad()
def extract_tangent_features(model, evaluator, loader) -> Tuple[np.ndarray, np.ndarray]:
    """Tangent vectors at the origin: projector input after the Euclidean clipping, before expmap0."""
    hyp = model.projector.projector  # HyperbolicProjector
    captured = []

    def hook(_module, inputs, _output):
        x = inputs[0]
        x_norm = x.norm(dim=-1, keepdim=True).clamp_min(hyp.eps)
        captured.append((x * torch.clamp(hyp.clip_r / x_norm, max=1.0)).float().cpu())

    handle = model.projector.register_forward_hook(hook)
    try:
        _, _, labels = evaluator._collect_results(model, loader)
    finally:
        handle.remove()

    feats = torch.cat(captured).numpy()
    labels = np.asarray(labels)
    if len(feats) != len(labels):
        raise RuntimeError(f"{len(feats)} tangent vectors for {len(labels)} labels")
    return feats, labels


def features_path(run):
    return PLOTS_DIR / run.dataset / run.model / FEATURES_FILE


def save_features(path, feats, labels, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, features=feats, labels=labels, class_names=np.array(names))


def load_features(run, device_override=None):
    path = features_path(run)
    if path.exists():
        d = np.load(path)
        return d["features"], d["labels"], [str(n) for n in d["class_names"]]
    p = prepare_run(run, device_override)
    if p is None:
        return None
    cfg = p["cfg"]
    evaluator = Evaluator(device=p["device"], space=Space(cfg.space.name),
                          training_mode=TrainingMode(cfg.training_mode),
                          hyp_c=cfg.space.get("curvature", 0.0))
    feats, labels = extract_tangent_features(p["model"], evaluator, p["test_loader"])
    save_features(path, feats, labels, p["names"])
    return feats, labels, p["names"]

def run_evaluation(run: ModelRun, device_override: Optional[str] = None) -> Optional[dict]:
    register_custom_resolvers()
    model_path = run.checkpoint
    if not model_path.exists():
        logger.warning(f"[{run.display_name}] checkpoint not found, skipping: {model_path}")
        return None

    cfg, config_path = load_run_config(model_path)
    if cfg is None:
        logger.error(f"[{run.display_name}] no config.yaml next to {model_path}")
        return None
    if cfg.data.dataset != run.dataset:
        logger.error(f"[{run.display_name}] config says dataset={cfg.data.dataset}, expected {run.dataset}")
        return None
    logger.info(f"[{run.display_name}] config: {config_path}")

    device = device_override or cfg.device
    space = Space(cfg.space.name)
    training_mode = TrainingMode(cfg.training_mode)
    curvature = cfg.space.get("curvature", 0.0)  # same fallback as training

    # Data: same dataset and label mapping the model was trained with
    _, test_aug = get_augmentations(cfg)
    loader = build_loader(cfg, test_transform=test_aug)
    loader.build_datasets()
    _, val_loader, test_loader = loader.build_dataloaders()
    names = class_names(loader)

    # Model
    model = build_model(cfg, num_classes(loader))
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    evaluator = Evaluator(device=device, space=space, training_mode=training_mode, hyp_c=curvature)
    with torch.no_grad():
        results = evaluator.evaluate_full_diagnostics(model, test_loader, training_mode=training_mode)

    # Recalibrate the head's decision on the validation split (fit on val, report on test)
    if training_mode == TrainingMode.SUPERVISED and val_loader is not None:
        try:
            with torch.no_grad():
                val_logits, _, val_labels = evaluator._collect_results(model, val_loader)
            results["calibration"] = calibrate(
                val_logits.numpy(), val_labels.numpy(),
                results["raw"]["logits"].numpy(), results["raw"]["labels"].numpy(),
                n_classes=num_classes(loader))
            cal = results["calibration"]
            logger.info(f"[{run.display_name}] val counts {cal['val_class_counts'].tolist()} | "
                        f"test bal. acc {results['balanced_accuracy']:.3f} -> "
                        f"logitadj {cal['logitadj']['test']['balanced_accuracy']:.3f} "
                        f"(tau={cal['logitadj']['tau']:.2f}), "
                        f"biasoff {cal['biasoff']['test']['balanced_accuracy']:.3f}")
        except Exception as e:
            logger.exception(f"[{run.display_name}] calibration failed: {e}")
    else:
        logger.warning(f"[{run.display_name}] no validation loader or not supervised: calibration skipped")

    # CSV (written before the plots, so a plotting error never loses the metrics)
    metadata = {
        "model": run.model,
        "family": run.family,
        "dataset": run.dataset,
        "pretrain_dataset": run.pretrain_dataset,
        "experiment_name": run.experiment,
        "space": cfg.space.name,
        "stage": run.stage,
        "model_path": str(model_path),
    }
    save_results_to_csv(results, metadata, names, SUMMARY_CSV)

    # Plots
    viz_dir = PLOTS_DIR / run.dataset / run.model
    viz_dir.mkdir(parents=True, exist_ok=True)
    visualizer = Visualizer(space=space, hyp_c=curvature, encoder_variant=cfg.model.name,
                            experiment=run.display_name, class_names=names)
    embs_np = results["raw"]["logits"].cpu().numpy()
    labels_np = results["raw"]["labels"].cpu().numpy()

    _safe(f"[{run.display_name}] embedding plot", visualizer.plot_embeddings,
          embs_np, labels_np, path=str(viz_dir / "embedding_projection.png"))
    if run.dataset == "nineclasses":  # AMD grouping only exists for nine-classes labels
        _safe(f"[{run.display_name}] AMD-grouped embedding plot", visualizer.plot_embeddings_amd_grouped,
              embs_np, labels_np, path=str(viz_dir / "embedding_projection_amd_grouped.png"))
    _safe(f"[{run.display_name}] ROC plot", visualizer.plot_roc_auc,
          {run.display_name: results}, path=str(viz_dir / "roc_auc_per_class.png"))
    _safe(f"[{run.display_name}] confusion matrix plot", visualizer.plot_confusion_matrix,
          cm_norm=results["confusion_matrix"], class_names=names, path=str(viz_dir / "confusion_matrix.png"))
    if run.model == "SupervisedE2E":
        _safe(f"[{run.display_name}] save confusion matrix", evaluator.save_supervised_metrics,
              results, path=viz_dir / "confusion_matrix.npy")

    results["_class_names"] = names

    # Tangent space at the origin (before expmap0), hyperbolic models only
    if space == Space.HYPERBOLIC:
        try:
            feats, feat_labels = extract_tangent_features(model, evaluator, test_loader)
            save_features(viz_dir / FEATURES_FILE, feats, feat_labels, names)
            _safe(f"[{run.display_name}] tangent-space plot", visualizer.plot_tangent_embeddings,
                  feats, feat_labels, path=str(viz_dir / "tangent_projection.png"),
                  title="Tangent Space at the Origin (before expmap0)")
        except Exception as e:
            logger.exception(f"[{run.display_name}] tangent features failed: {e}")

    logger.success(f"[{run.display_name}] done")
    return results


def save_results_to_csv(results: dict, metadata: dict, names: list, output_path: Path):
    """One row per checkpoint folder; re-evaluating overwrites that row (also rows saved under an old model name)."""
    row = {**metadata}

    for k in K_LIST:
        for prefix in ["head", "body"]:
            key = f"{prefix}_recall@{k}"
            if key in results:
                row[f"{prefix}_R@{k}"] = results[key]

    for key in ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "roc_auc"]:
        if key in results:
            row[key] = float(results[key])

    for i, rec in enumerate(results.get("recall_per_class", [])):
        row[f"recall_{names[i] if i < len(names) else i}"] = float(rec)
    for key, value in results.items():
        if key.startswith("roc_auc_class_"):
            i = int(key.rsplit("_", 1)[-1])
            row[f"roc_auc_{names[i] if i < len(names) else i}"] = value

    # Recalibrated decisions (ROC AUC is not recomputed: the offsets only move the argmax)
    cal = results.get("calibration", {})
    for method in CALIBRATION_METHODS:
        if method not in cal:
            continue
        test = cal[method]["test"]
        for key in ["accuracy", "balanced_accuracy", "f1_macro"]:
            row[f"{method}_{key}"] = test[key]
        for i, rec in enumerate(test["recall_per_class"]):
            row[f"{method}_recall_{names[i] if i < len(names) else i}"] = float(rec)
        row[f"{method}_val_balanced_accuracy"] = cal[method]["val_balanced_accuracy"]
        if "tau" in cal[method]:
            row[f"{method}_tau"] = cal[method]["tau"]
    if "val_class_counts" in cal:
        row["val_balanced_accuracy"] = cal["val_balanced_accuracy_uncalibrated"]
        for i, n in enumerate(cal["val_class_counts"]):
            row[f"val_n_{names[i] if i < len(names) else i}"] = int(n)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        df = pd.read_csv(output_path)
        if "experiment_name" in df.columns:
            match = (df["experiment_name"] == row["experiment_name"]) & (df["dataset"] == row["dataset"])
        else:
            match = (df["model"] == row["model"]) & (df["dataset"] == row["dataset"])
        df = df[~match]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(output_path, index=False)


def write_summary_tables(summary_csv: Path):
    """model x dataset tables (one per metric) for the paper."""
    if not summary_csv.exists():
        return
    df = pd.read_csv(summary_csv)
    by_model = {r.model: r for r in suite_runs(DATASETS)}
    order = [r.model for r in sorted(by_model.values(), key=model_sort_key)]
    order += [m for m in df["model"].unique() if m not in order]  # rows saved under an old name
    for metric in TABLE_METRICS:
        if metric not in df.columns:
            continue
        table = df.pivot_table(index="model", columns="dataset", values=metric)
        table = table.reindex(index=[m for m in order if m in table.index],
                              columns=[d for d in DATASETS if d in table.columns])
        table.round(4).to_csv(summary_csv.parent / f"summary_{metric}.csv")
        logger.info(f"\n{metric}:\n{table.round(4)}")


def comparison_groups(models: Dict[str, ModelRun]) -> Dict[str, List[str]]:
    """Which models go in which comparison plot: all, and per pretraining (+ SupervisedE2E as reference)."""
    e2e = [m for m, r in models.items() if r.family == "SupervisedE2E"]
    groups = {"all": list(models)}
    for pre in DATASETS:
        g = [m for m, r in models.items() if r.family in ARCHS and r.pretrain_dataset == pre]
        if g:
            groups[f"pre-{pre}"] = e2e + g
    g = [m for m, r in models.items() if r.family == "RETFound"]
    if g:
        groups["retfound"] = e2e + g
    return groups


def compute_centroids(per_ds):
    dims = {f.shape[1] for f, _, _ in per_ds.values()}
    if len(dims) != 1:
        raise ValueError(f"feature dimensions differ: {dims}")
    center = np.mean([f.mean(axis=0) for f, _, _ in per_ds.values()], axis=0)   # datasets weighted equally
    all_feats = np.concatenate([f for f, _, _ in per_ds.values()])
    scale = float(np.linalg.norm(all_feats - center, axis=1).mean())            # mean sample-centre distance
    _, _, vt = np.linalg.svd(all_feats - center, full_matrices=False)           # PCA around the centre
    basis = vt[:2].T
    rows, vectors = [], {}
    for ds, (feats, labels, names) in per_ds.items():
        for k, name in enumerate(names):
            mask = labels == k
            if not mask.any():
                continue
            c = feats[mask].mean(axis=0)
            c2 = (c - center) @ basis
            label = f"{DS_LABEL.get(ds, ds.upper())}.{name.upper()}"
            vectors[label] = c
            dist = float(np.linalg.norm(c - center))
            rows.append({"dataset": ds, "cls": name.upper(), "label": label, "n": int(mask.sum()),
                         "dist_center": dist, "rel_dist_center": dist / scale,
                         "dist_origin": float(np.linalg.norm(c)),
                         "spread": float(np.linalg.norm(feats[mask] - c, axis=1).mean()),
                         "dist_center_2d": float(np.linalg.norm(c2)), "x": float(c2[0]), "y": float(c2[1])})
    points = {ds: (f - center) @ basis for ds, (f, _, _) in per_ds.items()}
    return pd.DataFrame(rows), vectors, points, scale

def cnv_comparison(group, df, vectors, scale):
    if CNV_REFERENCE not in vectors:
        return pd.DataFrame()
    idx = df.set_index("label")
    ref = idx.loc[CNV_REFERENCE]
    rows = []
    for label in CNV_CLASSES:
        if label not in vectors:
            continue
        r = idx.loc[label]
        d_ref = float(np.linalg.norm(vectors[label] - vectors[CNV_REFERENCE]))
        rows.append({"backbone": group, "label": label, "n": int(r["n"]),
                     "dist_center": r["dist_center"], "rel_dist_center": r["rel_dist_center"],
                     "diff_vs_kermany_cnv": r["dist_center"] - ref["dist_center"],
                     "rel_diff_vs_kermany_cnv": r["rel_dist_center"] - ref["rel_dist_center"],
                     "dist_to_kermany_cnv": d_ref, "rel_dist_to_kermany_cnv": d_ref / scale,
                     "spread": r["spread"]})
    return pd.DataFrame(rows)

def run_centroid_analysis(runs, device_override=None):
    groups = {}
    for r in runs:
        if r.geometry != "Hyp" or r.backbone_group is None:  # tangent space only for hyperbolic models
            continue
        groups.setdefault(r.backbone_group, {}).setdefault(r.dataset, r)
    summary = []
    for group, by_ds in groups.items():
        if any(d not in by_ds for d in DATASETS):
            logger.warning(f"[centroids] {group}: not evaluated on all datasets, skipped")
            continue
        per_ds = {}
        for ds in DATASETS:
            out = load_features(by_ds[ds], device_override)
            if out is None:
                break
            per_ds[ds] = out
        if len(per_ds) != len(DATASETS):
            continue
        df, vectors, points, scale = compute_centroids(per_ds)
        out_dir = CENTROID_DIR / group
        out_dir.mkdir(parents=True, exist_ok=True)
        df.round(4).to_csv(out_dir / "centroids.csv", index=False)
        cnv = cnv_comparison(group, df, vectors, scale)
        if not cnv.empty:
            cnv.round(4).to_csv(out_dir / "cnv_centroid_distances.csv", index=False)
            summary.append(cnv)
            logger.info(f"[centroids] {group}\n" + cnv[["label", "n", "rel_dist_center",
                        "rel_diff_vs_kermany_cnv", "rel_dist_to_kermany_cnv"]].round(3).to_string(index=False))
        _safe(f"[centroids] {group} plot",
              Visualizer(space=Space.EUCLIDEAN, experiment=group).plot_centroid_projection,
              points, df, path=str(out_dir / "centroid_projection.png"), highlight=CNV_CLASSES)
    if summary:
        pd.concat(summary, ignore_index=True).round(4).to_csv(CENTROID_DIR / "cnv_centroid_distances.csv", index=False)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--pretrain", nargs="+", default=None, choices=[*DATASETS, "retfound", "none"],
                        help="only models with this pretraining dataset (none = SupervisedE2E)")
    parser.add_argument("--models", nargs="+", default=None, help="only model names containing one of these")
    parser.add_argument("--device", default=None, help="override the device saved in each run's config")
    parser.add_argument("--centroids", action="store_true", help="compare class centroids of the three datasets per backbone")
    parser.add_argument("--centroids-only", action="store_true", help="only the centroid analysis")
    args = parser.parse_args()

    def select(runs):
        if args.pretrain:
            runs = [r for r in runs if r.pretrain_dataset in args.pretrain]
        if args.models:
            runs = [r for r in runs if any(s in r.model for s in args.models)]
        return runs

    if args.centroids_only:
        run_centroid_analysis(select(suite_runs(DATASETS)), args.device)
        return

    runs = select(suite_runs(args.datasets))

    pretrain_only, other = unmatched_dirs()
    logger.info(f"Found {len(runs)} models to evaluate in {RESULTS_ROOT}/")
    if pretrain_only:
        logger.info(f"Pretraining-only runs (not evaluated here): {', '.join(pretrain_only)}")
    if other:
        logger.info(f"Ignored folders (no naming pattern): {', '.join(other)}")

    per_dataset: Dict[str, Dict[str, dict]] = {}
    runs_by_dataset: Dict[str, Dict[str, ModelRun]] = {}
    evaluated, skipped, failed = [], [], []
    for run in runs:
        logger.info(f"{'=' * 20} {run.display_name} {'=' * 20}")
        try:
            res = run_evaluation(run, args.device)
        except Exception as e:
            logger.exception(f"[{run.display_name}] failed: {e}")
            failed.append(run.display_name)
            continue
        if res:
            per_dataset.setdefault(run.dataset, {})[run.model] = res
            runs_by_dataset.setdefault(run.dataset, {})[run.model] = run
            evaluated.append(run.display_name)
        else:
            skipped.append(run.display_name)

    # Per-dataset comparison of the models (same classes within a dataset)
    for ds, results in per_dataset.items():
        names = next(iter(results.values()))["_class_names"]
        for group, members in comparison_groups(runs_by_dataset[ds]).items():
            subset = {m: results[m] for m in members}
            if len(subset) < 2:
                continue
            suffix = "" if group == "all" else f"_{group}"
            title = f"Per-Class ROC AUC - {ds}" + ("" if group == "all" else f" ({group})")
            _safe(f"comparison plot {ds}/{group}",
                  Visualizer(space=Space.EUCLIDEAN, experiment=f"Comparison {ds}", class_names=names).plot_roc_auc,
                  subset, path=str(PLOTS_DIR / ds / f"roc_auc_comparison{suffix}.png"), title=title)

    write_summary_tables(SUMMARY_CSV)

    if args.centroids:
        run_centroid_analysis(select(suite_runs(DATASETS)), args.device)
        
    logger.info(f"Evaluated {len(evaluated)}, skipped {len(skipped)}, failed {len(failed)}. Outputs in {EVAL_DIR}")
    if skipped:
        logger.warning("Skipped (no checkpoint/config): " + ", ".join(skipped))
    if failed:
        logger.error("Failed: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()