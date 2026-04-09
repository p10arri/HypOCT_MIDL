import os
import sys
import torch
import argparse
from pathlib import Path
from loguru import logger
from omegaconf import OmegaConf
import pandas as pd
import numpy as np

from src.data.dataset_builder import NineClassesDatasetLoader
from src.data.augmentations import get_augmentations
from src.model.builder import build_model
from src.evaluator import Evaluator
from src.visualizer import Visualizer
from src.utils.enums import Space, TrainingMode, NineClassesLabel

def register_custom_resolvers():
    if not OmegaConf.has_resolver("hydra"):
        OmegaConf.register_new_resolver("hydra", lambda x: f"hydra_placeholder_{x}")

def find_experiment_path(root_path: Path, experiment_name: str) -> Path:
    """
    Finds the experiment folder regardless of nesting depth.
    """
    logger.info(f"Searching for {experiment_name} inside {root_path}")
    
    # Use rglob to find all directories matching the name
    matches = list(root_path.rglob(f"{experiment_name}"))
    
    for candidate in matches:
        if candidate.is_dir():
            # Simply check if there is ANY config file anywhere inside this folder tree
            config_search = list(candidate.rglob("config.yaml"))
            if config_search:
                logger.success(f"Found valid experiment folder: {candidate}")
                return candidate
            else:
                logger.warning(f"Found folder {candidate}, but no config.yaml found recursively inside.")
                    
    return None

def run_evaluation(experiment_name: str, summary_csv_path: str = "results/evaluation_summary.csv"):
    register_custom_resolvers()

    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    results_root = Path("results")
    base_path = find_experiment_path(results_root, experiment_name)
    
    if base_path is None:
        logger.error(f"Experiment '{experiment_name}' not found or missing config.")
        return

    # RECURSIVE SEARCH FOR CONFIG
    config_matches = list(base_path.rglob("config.yaml"))
    if not config_matches:
        logger.error(f"No config.yaml found recursively inside {base_path}")
        return
    # Prefer the one in .hydra if multiple exist, otherwise take the first
    config_path = next((p for p in config_matches if ".hydra" in str(p)), config_matches[0])
    logger.info(f"Using config: {config_path}")

    # RECURSIVE SEARCH FOR MODEL
    model_matches = list(base_path.rglob("best_model.pt"))
    if not model_matches:
        logger.error(f"No best_model.pt found recursively inside {base_path}")
        return
    model_path = model_matches[0]
    logger.info(f"Using model: {model_path}")
    
    baseline_dir = results_root / "baselines_cm"

    cfg = OmegaConf.load(config_path)
    try:
        OmegaConf.resolve(cfg)
    except Exception as e:
        logger.warning(f"Resolution partially failed: {e}")
    
    device = cfg.device
    space = Space(cfg.space.name)
    encoder_variant = "ViT"
    training_mode = TrainingMode(cfg.training_mode) 
    is_baseline = (training_mode == TrainingMode.SUPERVISED)
    aug_type = cfg.augmentations

    # Dataloader & Model Setup
    _, test_aug = get_augmentations(transform_size=cfg.data.image_size)
    loader = NineClassesDatasetLoader(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        test_transform=test_aug,
    )
    _, _, test_loader = loader.build_dataloaders()

    num_classes = NineClassesLabel.num_classes()
    model = build_model(cfg, num_classes)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Evaluator & Visualizer
    evaluator = Evaluator(device=device, space=space,training_mode=training_mode, hyp_c=cfg.space.get("curvature", 0.0))
    visualizer = Visualizer(
        space=space,
        hyp_c=cfg.optimizer.get("hyp_c", 1.0),
        encoder_variant=encoder_variant,
        simsiam=(training_mode.value == "simsiam"),
        experiment=experiment_name,
    )

    with torch.no_grad():
        results = evaluator.evaluate_full_diagnostics(model, test_loader, is_baseline)
    
    if is_baseline:
        baseline_path = baseline_dir / f"baseline_cm_{encoder_variant}-{aug_type.name}.npy"
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        evaluator.save_baseline_metrics(results, path=baseline_path)

    metadata = {
        "experiment_name": experiment_name,
        "space": cfg.space.name,
        "training_mode": training_mode.value,
    }
    save_results_to_csv(results, metadata, summary_csv_path)

    # --- VISUALIZATION SECTION ---
    # Centralized plots directory: results/plots/<experiment_name>
    viz_dir = Path("results/plots") / experiment_name
    viz_dir.mkdir(parents=True, exist_ok=True)
    
    class_names = [c.name for c in NineClassesLabel]

    raw_embs = results["raw"]["logits"]
    raw_labels = results["raw"]["labels"]
    
    embs_np = raw_embs.cpu().numpy() if isinstance(raw_embs, torch.Tensor) else raw_embs
    labels_np = raw_labels.cpu().numpy() if isinstance(raw_labels, torch.Tensor) else raw_labels

    visualizer.plot_embeddings(
        embs_np, 
        labels_np, 
        path=str(viz_dir / "embedding_projection.png")
    )
    visualizer.plot_embeddings_amd_grouped(
        embs_np, 
        labels_np, 
        path=str(viz_dir / "embedding_projection_amd_grouped.png")
    )
    visualizer.plot_confusion_matrix(
        cm_norm=results["confusion_matrix"], # Note: prefix was stripped in previous step
        class_names=class_names,
        path=str(viz_dir / "confusion_matrix.png")
    )
    visualizer.plot_roc_auc(
        {experiment_name: results}, 
        path=str(viz_dir / "roc_auc_per_class.png")
    )

    logger.info(f"Visualizations completed for {experiment_name} in {viz_dir}")
    
    return results

def save_results_to_csv(results: dict, metadata: dict, output_path: str):
    row = {**metadata}
    for k in [1, 2, 4, 8, 16, 32]:
        for prefix in ["head", "body"]:
            key = f"{prefix}_recall@{k}"
            if key in results:
                row[f"{prefix}_R@{k}"] = results[key]

    row["mean_roc_auc"] = results.get("mean_roc_auc", 0.0)
    row["mean_accuracy"] = results.get("mean_accuracy", 0.0)

    for i, acc in enumerate(results.get("accuracy_per_class", [])):
        row[f"class_{i}_accuracy"] = acc
    
    for key, value in results.items():
        if key.startswith("roc_auc_class_"):
            row[key] = value

    if os.path.exists(output_path):
        df = pd.read_csv(output_path)
        if row["experiment_name"] in df["experiment_name"].values:
            idx = df[df["experiment_name"] == row["experiment_name"]].index[0]
            for key, value in row.items():
                df.at[idx, key] = value
        else:
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(output_path, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate multiple experiments")
    parser.add_argument("--experiments", type=str, nargs='+', default=["all"])
    args = parser.parse_args()

    results_path = Path("results")
    csv_summary_path = "results/evaluation_summary.csv"
    all_exp_results = {}

    if "all" in args.experiments:
        exp_folders = [f.name for f in results_path.iterdir() if f.is_dir() and f.name != "baselines_cm" and not f.name.startswith(".")]
    else:
        exp_folders = args.experiments

    if not exp_folders:
        logger.error("No valid experiment folders found.")
        sys.exit(1)

    def sort_priority(name):
        return 0 if "baseline" in name.lower() else 1
    
    exp_folders.sort(key=sort_priority)
    for folder_name in exp_folders:
        logger.info(f"{'='*20} Starting: {folder_name} {'='*20}")
        try:
            res = run_evaluation(folder_name, csv_summary_path)
            all_exp_results[folder_name] = res
        except Exception as e:
            logger.error(f"Failed {folder_name}: {e}")

    # Multi experiment comparison
    if len(all_exp_results) > 1:
        logger.info("Generating multi-experiment comparison plot...")

        # Dummy visualizer to plot
        comp_viz = Visualizer(space=Space.EUCLIDEAN, experiment="Global Comparison")
        comp_viz.plot_roc_auc(
            all_exp_results, 
            path="results/plots/roc_auc_comparison.png",
            title="Global Per-Class ROC AUC Comparison"
        )
    logger.info("Evaluation complete. Individual plots saved in experiment folders.")