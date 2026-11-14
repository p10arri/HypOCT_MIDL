"""
Evaluate every model trained by bin/run_experiment_suite.sh on its own test set.

    python run_evaluation.py                          # all models that exist
    python run_evaluation.py --datasets kermany octdl # only these evaluation datasets
    python run_evaluation.py --device cpu

Models:
    - Supervised end-to-end baseline, one per dataset
    - Linear evaluation of each nineclasses-pretrained geometry (Euc/Sph/Hyp) on each dataset
    - Linear evaluation of frozen RETFound with each geometry read-out on each dataset

Outputs (in results/evaluation/):
    evaluation_summary.csv   one row per (model, dataset) with all metrics
    summary_<metric>.csv     model x dataset table, ready for the paper
    plots/<dataset>/<model>/ embeddings, confusion matrix, per-class ROC AUC
    plots/<dataset>/roc_auc_comparison.png
Missing checkpoints are skipped with a warning.
"""
import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import torch
from loguru import logger
from omegaconf import OmegaConf

from src.data.augmentations import get_augmentations
from src.data.factory import build_loader, class_names, num_classes
from src.evaluator import Evaluator
from src.model.builder import build_model
from src.utils.enums import Space, TrainingMode
from src.visualizer import Visualizer

# ==========================================
# MUST MATCH bin/run_midl_experiments.sh
# ==========================================
RESULTS_ROOT = Path("checkpoints")
DATASETS = ["nineclasses", "kermany", "octdl"]
PRETRAIN_DATASET = "nineclasses"
E2E_AUG = "Normal"
LIN_AUG = "normal"
GEOMETRIES = {"EucViT": "euclidean", "SphViT": "spherical", "HypViT": "hyperbolic"}
# MUST MATCH bin/run_retfound_linear_eval.sh: RETFound_<Geo>_LINEVAL_<dataset>_${LIN_AUG}
RETFOUND = {"RETFound-Euc": "Euc", "RETFound-Sph": "Sph", "RETFound-Hyp": "Hyp"}

EVAL_DIR = Path("results/evaluation")
SUMMARY_CSV = EVAL_DIR / "evaluation_summary.csv"
PLOTS_DIR = EVAL_DIR / "plots"
K_LIST = [1, 2, 4, 8, 16, 32]
TABLE_METRICS = ["roc_auc", "balanced_accuracy", "f1_macro", "accuracy"]
# ==========================================


@dataclass
class ModelRun:
    model: str
    dataset: str
    experiment: str
    stage: str

    @property
    def checkpoint(self) -> Path:
        # Layout: <results>/<experiment>/<stage>/<stage>/models/best_model.pt
        return RESULTS_ROOT / self.experiment / self.stage / self.stage / "models" / "best_model.pt"

    @property
    def display_name(self) -> str:
        return f"{self.model}@{self.dataset}"


def suite_runs(datasets: List[str]) -> List[ModelRun]:
    """All evaluable checkpoints produced by the experiment suite."""
    runs = []
    for ds in datasets:
        runs.append(ModelRun("SupervisedE2E", ds, f"SupervisedE2E_{E2E_AUG}_{ds}", "end-to-end"))
        for prefix in GEOMETRIES:
            pretrain = f"{prefix}_OCTHeavy_{PRETRAIN_DATASET}"
            runs.append(ModelRun(prefix, ds, f"{pretrain}_LINEVAL_{ds}_{LIN_AUG}", "linear_eval"))
        for model, geo in RETFOUND.items():
            runs.append(ModelRun(model, ds, f"RETFound_{geo}_LINEVAL_{ds}_{LIN_AUG}", "linear_eval"))
    return runs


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
    _, _, test_loader = loader.build_dataloaders()
    names = class_names(loader)

    # Model
    model = build_model(cfg, num_classes(loader))
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    evaluator = Evaluator(device=device, space=space, training_mode=training_mode, hyp_c=curvature)
    with torch.no_grad():
        results = evaluator.evaluate_full_diagnostics(model, test_loader, training_mode=training_mode)

    # CSV
    metadata = {
        "model": run.model,
        "dataset": run.dataset,
        "experiment_name": run.experiment,
        "space": cfg.space.name,
        "stage": run.stage,
        "pretrain_dataset": ("retfound" if run.model.startswith("RETFound")
                             else PRETRAIN_DATASET if run.stage == "linear_eval" else run.dataset),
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

    visualizer.plot_embeddings(embs_np, labels_np, path=str(viz_dir / "embedding_projection.png"))
    if run.dataset == "nineclasses":  # AMD grouping only exists for nine-classes labels
        visualizer.plot_embeddings_amd_grouped(
            embs_np, labels_np, path=str(viz_dir / "embedding_projection_amd_grouped.png"))
    visualizer.plot_roc_auc({run.display_name: results}, path=str(viz_dir / "roc_auc_per_class.png"))
    visualizer.plot_confusion_matrix(cm_norm=results["confusion_matrix"], class_names=names,
                                     path=str(viz_dir / "confusion_matrix.png"))
    if run.model == "SupervisedE2E":
        evaluator.save_supervised_metrics(results, path=viz_dir / "confusion_matrix.npy")

    results["_class_names"] = names
    logger.success(f"[{run.display_name}] done")
    return results


def save_results_to_csv(results: dict, metadata: dict, names: list, output_path: Path):
    """One row per (model, dataset); re-evaluating overwrites that row."""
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

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        df = pd.read_csv(output_path)
        match = (df["model"] == row["model"]) & (df["dataset"] == row["dataset"])
        if match.any():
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
    order = ["SupervisedE2E", *GEOMETRIES, *RETFOUND]
    for metric in TABLE_METRICS:
        if metric not in df.columns:
            continue
        table = df.pivot_table(index="model", columns="dataset", values=metric)
        table = table.reindex(index=[m for m in order if m in table.index],
                              columns=[d for d in DATASETS if d in table.columns])
        table.round(4).to_csv(summary_csv.parent / f"summary_{metric}.csv")
        logger.info(f"\n{metric}:\n{table.round(4)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--device", default=None, help="override the device saved in each run's config")
    args = parser.parse_args()

    per_dataset: Dict[str, Dict[str, dict]] = {}
    for run in suite_runs(args.datasets):
        logger.info(f"{'=' * 20} {run.display_name} {'=' * 20}")
        try:
            res = run_evaluation(run, args.device)
            if res:
                per_dataset.setdefault(run.dataset, {})[run.model] = res
        except Exception as e:
            logger.exception(f"[{run.display_name}] failed: {e}")

    # Per-dataset comparison of all models (same classes within a dataset)
    for ds, results in per_dataset.items():
        if len(results) > 1:
            names = next(iter(results.values()))["_class_names"]
            Visualizer(space=Space.EUCLIDEAN, experiment=f"Comparison {ds}", class_names=names).plot_roc_auc(
                results, path=str(PLOTS_DIR / ds / "roc_auc_comparison.png"),
                title=f"Per-Class ROC AUC - {ds}")

    write_summary_tables(SUMMARY_CSV)
    logger.info(f"Evaluation finished. Outputs in {EVAL_DIR}")


if __name__ == "__main__":
    main()