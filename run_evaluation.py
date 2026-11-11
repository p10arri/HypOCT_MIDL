import os
from pathlib import Path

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
# CONFIGURATION DICTIONARY
# ==========================================
# Keys: Display names for legends/CSV
# Values: Path to the specific .pt file
EXPERIMENTS_TO_EVAL = {
    "SupervisedE2E_Normal": "results_final/SupervisedE2E_Normal/end-to-end/end-to-end/models/best_model.pt",
    "SupervisedE2E_OCTNormal": "results_final/SupervisedE2E_OCTNormal/end-to-end/end-to-end/models/best_model.pt",
    "EucViT": "results_final/EucViT_OCTHeavy_DotProduct/EucViT_OCTHeavy_DotProduct_LINEVAL_normal_LR1e-3/linear_eval/linear_eval/models/best_model.pt",
    "SphViT": "results_final/SphViT_OCTHeavy/SphViT_OCTHeavy_LINEVAL_normal_LR1e-3/linear_eval/linear_eval/models/best_model.pt",
    "HypViT": "results_final/HypViT_OCTHeavy/HypViT_OCTHeavy_LINEVAL_normal_LR1e-3/linear_eval/linear_eval/models/best_model.pt",
    "HypViT_RiemanAdam": "results_final/HypViT_OCTHeavy/HypViT_OCTHeavy_LINEVAL_normal_LR1e-3_Riemannian/linear_eval/linear_eval/models/best_model.pt",
}
SUMMARY_CSV = "results/evaluation_summary.csv"
PLOTS_DIR = Path("results/plots")
K_LIST = [1, 2, 4, 8, 16, 32]
# ==========================================


def register_custom_resolvers():
    if not OmegaConf.has_resolver("hydra"):
        OmegaConf.register_new_resolver("hydra", lambda x: f"hydra_placeholder_{x}")


def load_run_config(model_path: Path):
    """Load the Hydra config saved next to a run (<run_dir>/.hydra/config.yaml)."""
    # Current layout: <run_dir>/<stage>/models/best_model.pt
    stage_root = model_path.parent.parent.parent
    config_path = stage_root / ".hydra" / "config.yaml"
    if not config_path.exists():
        logger.warning(f"Config not found at {config_path}, searching parent folder...")
        found = list(stage_root.glob("config.yaml"))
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

    # Runs from before multi-dataset support have no data.dataset
    if "dataset" not in cfg.data:
        cfg.data.dataset = "nineclasses"
    return cfg, config_path


def run_evaluation(display_name: str, model_path: Path, summary_csv_path: str = SUMMARY_CSV):
    register_custom_resolvers()
    model_path = Path(model_path)
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return None

    cfg, config_path = load_run_config(model_path)
    if cfg is None:
        logger.error(f"Could not find config.yaml for model {model_path}")
        return None
    logger.info(f"[{display_name}] Using config: {config_path}")

    device = cfg.device
    space = Space(cfg.space.name)
    training_mode = TrainingMode(cfg.training_mode)
    dataset = cfg.data.dataset
    # Same fallback as training (get_loss / Trainer), so evaluation uses the training geometry
    curvature = cfg.space.get("curvature", 0.0)

    # Data: same dataset and label mapping as the run was trained with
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
    visualizer = Visualizer(space=space, hyp_c=curvature, encoder_variant=cfg.model.name,
                            experiment=display_name, class_names=names)

    with torch.no_grad():
        results = evaluator.evaluate_full_diagnostics(model, test_loader, training_mode=training_mode)

    # Baseline confusion matrices (supervised end-to-end runs)
    if "supervised" in display_name.lower():
        cm_path = Path("results_final/supervised_cm") / f"supervisede2e_cm_{display_name}.npy"
        evaluator.save_supervised_metrics(results, path=cm_path)

    metadata = {
        "experiment_name": display_name,
        "dataset": dataset,
        "space": cfg.space.name,
        "training_mode": training_mode.value,
        "model_path": str(model_path),
    }
    save_results_to_csv(results, metadata, names, summary_csv_path)

    # Visualization
    viz_dir = PLOTS_DIR / display_name
    viz_dir.mkdir(parents=True, exist_ok=True)
    embs_np = results["raw"]["logits"].cpu().numpy()
    labels_np = results["raw"]["labels"].cpu().numpy()

    visualizer.plot_embeddings(embs_np, labels_np, path=str(viz_dir / "embedding_projection.png"))
    if dataset == "nineclasses":  # AMD grouping only exists for the nine-classes labels
        visualizer.plot_embeddings_amd_grouped(
            embs_np, labels_np, path=str(viz_dir / "embedding_projection_amd_grouped.png"))
    visualizer.plot_roc_auc({display_name: results}, path=str(viz_dir / "roc_auc_per_class.png"))
    visualizer.plot_confusion_matrix(
        cm_norm=results["confusion_matrix"],
        class_names=names,
        path=str(viz_dir / "confusion_matrix.png"),
    )

    logger.success(f"Completed evaluation for {display_name}")
    return results


def save_results_to_csv(results: dict, metadata: dict, names: list, output_path: str):
    """One row per (experiment, dataset); re-running an experiment overwrites its row."""
    row = {**metadata}

    for k in K_LIST:
        for prefix in ["head", "body"]:
            key = f"{prefix}_recall@{k}"
            if key in results:
                row[f"{prefix}_R@{k}"] = results[key]

    # Global metrics, using the keys the Evaluator actually returns
    for key in ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "roc_auc"]:
        if key in results:
            row[key] = float(results[key])

    # Per-class recall and ROC AUC, named by class
    for i, rec in enumerate(results.get("recall_per_class", [])):
        row[f"recall_{names[i] if i < len(names) else i}"] = float(rec)
    for key, value in results.items():
        if key.startswith("roc_auc_class_"):
            i = int(key.rsplit("_", 1)[-1])
            row[f"roc_auc_{names[i] if i < len(names) else i}"] = value

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(output_path):
        df = pd.read_csv(output_path)
        if "dataset" not in df.columns:
            df["dataset"] = "nineclasses"
        match = (df["experiment_name"] == row["experiment_name"]) & (df["dataset"] == row["dataset"])
        if match.any():
            idx = df[match].index[0]
            for key, value in row.items():
                df.at[idx, key] = value
        else:
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(output_path, index=False)


if __name__ == "__main__":
    all_exp_results = {}

    for display_name, model_path in EXPERIMENTS_TO_EVAL.items():
        logger.info(f"{'=' * 20} Starting: {display_name} {'=' * 20}")
        try:
            res = run_evaluation(display_name, Path(model_path), SUMMARY_CSV)
            if res:
                all_exp_results[display_name] = res
        except Exception as e:
            logger.exception(f"Failed {display_name}: {e}")

    if len(all_exp_results) > 1:
        logger.info("Generating multi-experiment comparison plot...")
        comp_viz = Visualizer(space=Space.EUCLIDEAN, experiment="Comparison")
        comp_viz.plot_roc_auc(
            all_exp_results,
            path=str(PLOTS_DIR / "roc_auc_comparison.png"),
            title="Global Per-Class ROC AUC Comparison",
        )

    logger.info("Evaluation process finished.")
