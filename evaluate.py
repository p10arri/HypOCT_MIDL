import os
import sys
import torch
import argparse
from pathlib import Path
from loguru import logger
from omegaconf import OmegaConf, DictConfig
import monai
import pandas as pd

from src.data.dataset_builder import NineClassesDatasetLoader
from src.data.augmentations import get_augmentations
from src.model.factory import get_model

from src.evaluator import Evaluator
from src.visualizer import Visualizer

from src.utils.enums import Space, Augmentation, TrainingMode, NineClassesLabel


# Prevent the UnsupportedInterpolationType error
def register_custom_resolvers():
    if not OmegaConf.has_resolver("hydra"):
        OmegaConf.register_new_resolver("hydra", lambda x: f"hydra_placeholder_{x}")


def run_evaluation(experiment_name: str, path:str| Path = "results/evaluation_summary.csv"):
    register_custom_resolvers()

    # Force disable deterministic algorithms to avoid the CuBLAS crash
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


    base_path = Path("results") / experiment_name
    config_path = base_path / ".hydra" / "config.yaml"
    model_path = base_path / "models" / "best_model.pt"

    baseline_dir = Path("results/baselines_cm")

    if not config_path.exists():
        logger.error(f"Config not found at {config_path}. Is the experiment name correct?")
        sys.exit(1)
    if not model_path.exists():
        logger.error(f"Model checkpoint not found at {model_path}")
        sys.exit(1)

    cfg = OmegaConf.load(config_path)
    try:
        OmegaConf.resolve(cfg)
    except Exception as e:
        logger.warning(f"Resolution partially failed, but proceeding: {e}")
    
    logger.info(f"Loaded config for experiment: {cfg.experiment}")

    device = cfg.device
    space = Space(cfg.space.name)
    encoder_variant = cfg.model.encoder.params.encoder_variant.lower()

    # Get training mode
    training_mode = TrainingMode(cfg.space.training_mode)
    is_baseline = (training_mode == TrainingMode.CLASSIFICATION)
    aug_type = cfg.augmentations.name



    # Test Dataloader
    _, test_aug = get_augmentations(
        transform_size=cfg.data.image_size,
    )

    loader = NineClassesDatasetLoader(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        test_transform=test_aug,
    )
    
    _, _, test_loader = loader.build_dataloaders()

    # Load model
    model = get_model(cfg, training_mode=training_mode).to(device)
    
    logger.info(f"Restoring weights from {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Evaluator & Visualizer
    evaluator = Evaluator(
        device=device,
        space=space,
        hyp_c=cfg.space.curvature
    )
    
    visualizer = Visualizer(
        space=space,
        hyp_c=cfg.space.curvature,
        encoder_variant=encoder_variant,
        simsiam=cfg.get("simsiam", False),
        experiment=experiment_name,
    )

    # Get full diagnostic
    with torch.no_grad():
        results = evaluator.evaluate_full_diagnostics(model, test_loader, is_baseline)
    
    # Baseline generation
    if is_baseline:
        baseline_path = baseline_dir / f"baseline_cm_{encoder_variant.lower()}-{aug_type}.npy"
        evaluator.save_baseline_metrics(results, path=baseline_path)
        logger.success(f"Saved baseline: {baseline_path}")

    # Prepare metadata for the CSV
    metadata = {
        "experiment_name": experiment_name,
        "model": cfg.model.name,
        "space": cfg.space.name,
        "training_mode": training_mode.value,
        "train_augmentations": aug_type,
    }

    logger.success(f"Evaluation finished for: {experiment_name}")
    if is_baseline:
        logger.success(
            f"Final Metrics: \n"
            f"\t Body R@1: {results.get('body_recall@1', 0.0):.4f}\n"
            f"\t Mean ROC AUC: {results.get('mean_roc_auc', 0.0):.4f}\n"
            f"\t Mean Accuracy: {results.get('mean_accuracy', 0.0):.4f}\n"
        )
    else:
        logger.success(
            f"Final Metrics: \n"
            f"\t Head R@1: {results.get('head_recall@1', 0.0):.4f}\n"
            f"\t Body R@1: {results.get('body_recall@1', 0.0):.4f}\n"
            f"\t Mean ROC AUC: {results.get('mean_roc_auc', 0.0):.4f}\n"
            f"\t Mean Accuracy: {results.get('mean_accuracy', 0.0):.4f}\n"
        )

    save_results_to_csv(results, metadata, "results/test_results_summary.csv")

    # VISUALIZATION

    # Save visualizations back into the experiment's result folder
    viz_dir = base_path / "plots"
    viz_dir.mkdir(parents=True, exist_ok=True)
    class_names = [c.name for c in NineClassesLabel]

    # Plot 1: Embedding projection
    viz_path = viz_dir / "embedding_projection.png"
    
    embeddings = results["raw"]["embs"] if is_baseline else results["raw"]["logits"]
    labels = results["raw"]["labels"]

    visualizer.plot_embeddings(
        embeddings, 
        labels,
        path=str(viz_path),
    )

    
    # Plot 1.1: AMD grouped projection
    visualizer.plot_embeddings_amd_grouped(
        embeddings, 
        labels,
        path=str(viz_dir / "embedding_projection_amd_grouped.png"),
    )

    # Plot 2: Standard Confusion matrix
    cm_path = viz_dir / "confusion_matrix.png"
    # use argmax on logits for predictions
    visualizer.plot_confusion_matrix(
        cm_norm=results["confusion_matrix"],
        class_names=class_names,
        path=str(cm_path)
    )

    # Plot 3: Inter-Class distance
    dist_enc_path = viz_dir / "class_distances_encoder.png"
    visualizer.plot_interclass_distances(
        embs=embeddings.cpu().numpy(),
        labels=labels.cpu().numpy(),
        class_names=class_names,
        path=str(dist_enc_path),
    )

    
    # Plot 4: Delta Confusion Matrix
    if space != Space.EUCLIDEAN:
        cm_baseline_file = baseline_dir / f"baseline_cm_{encoder_variant}-{aug_type}.npy"
        try:
            visualizer.plot_delta_confusion_matrix(
                cm_baseline_path=cm_baseline_file, 
                cm_experimental=results["confusion_matrix"],
                class_names=class_names,
                path=str(viz_dir / "delta_geometric_gain.png"),
            )
            logger.success("Delta Confusion Matrix generated.")
        except FileNotFoundError as e:
            logger.warning(f"Could not generate Delta CM: {e}")
    
    logger.info(f"All plots saved to: {viz_dir}")



def save_results_to_csv(results: dict, metadata: dict, output_path: str):
    row = {**metadata}

    # Add Recall Metrics (Mapping head_recall@k to head_R@k)
    for k in [1, 2, 4, 8, 16, 32]:
        h_key = f"head_recall@{k}"
        if h_key in results:
            row[f"head_R@{k}"] = results[h_key]
        
        b_key = f"body_recall@{k}"
        if b_key in results:
            row[f"body_R@{k}"] = results[b_key]

    # Add Global & Per-Class Metrics
    row["mean_roc_auc"] = results.get("mean_roc_auc", 0.0)
    row[f"mean_accuracy"] = results.get("mean_accuracy", 0.0)

    # Add class accuracy
    for i, acc in enumerate(results.get("accuracy_per_class", [])):
        row[f"class_{i}_accuracy"] = acc
    # Add class recall
    for i, rec in enumerate(results.get("recall_per_class", [])):
        row[f"class_{i}_recall"] = rec

    # Add class ROC Auc
    for key, value in results.items():
        if key.startswith("roc_auc_class_"):
            row[key] = value

    # Add Mann-Whitney Results
    stat_tests = results.get("statistical_tests", {})
    for class_id, test_res in stat_tests.items():
        row[f"{class_id}_u_stat"] = test_res["u_statistic"]
        row[f"{class_id}_p_val"] = test_res["p_value"]

    # Append to CSV or update values if experiment exists
    if os.path.exists(output_path):
        df = pd.read_csv(output_path)
        # Check if experiment_name is already in the CSV
        if row["experiment_name"] in df["experiment_name"].values:
            logger.info(f"Experiment '{row['experiment_name']}' already exists. Updating row.")
            
            # Find the index
            idx = df[df["experiment_name"] == row["experiment_name"]].index[0]
            
            # Update the existing row
            for key, value in row.items():
                df.at[idx, key] = value
        else:
            # Append new results
            df_new_row = pd.DataFrame([row])
            df = pd.concat([df, df_new_row], ignore_index=True)
    else:
        # Create new file if it doesn't exist
        df = pd.DataFrame([row])

    df.to_csv(output_path, index=False)
    logger.info(f"Results saved in {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a experiment")
    parser.add_argument("--experiment", type=str, default="all", help="Experiment folder name or 'all' to process the entire results directory."
    )
    args = parser.parse_args()

    results_path = Path("results")
    csv_summary_path = "results/evaluation_summary.csv"

    if args.experiment != "all":
        # Run a single specified experiment
        run_evaluation(args.experiment)
    else:
        exp_folders = [
            f.name for f in results_path.iterdir() 
            if f.is_dir() and f.name != "baselines_cm" and not f.name.startswith(".")
        ]

        if not exp_folders:
            logger.error("No experiment folders found in /results")
            sys.exit(1)

        # Sort: Process Baseline first so baselines exist for Delta CMs
        def sort_priority(name):
            return 0 if "baseline" in name.lower() else 1
            
        exp_folders.sort(key=sort_priority)
        
        logger.info(f"Found {len(exp_folders)} experiments. Starting bulk evaluation...")
        
        for folder_name in exp_folders:
            logger.info(f"{'='*20} Evaluating: {folder_name} {'='*20}")
            try:
                run_evaluation(folder_name, csv_summary_path)
            except Exception as e:
                logger.error(f"Failed to evaluate {folder_name}: {e}")
                continue

        logger.info("Generating Global Class-wise Accuracy Comparison...")
        try:
            # Use a default visualizer instance to access the plotting utility
            comparison_viz = Visualizer(space=Space.EUCLIDEAN, experiment=exp_folders) 

            # Plot accuracies
            comparison_viz.plot_class_accuracies(
                csv_path=csv_summary_path,
                output_path="results/global_class_accuracy_comparison.png",
                title="Class Accuracy Comparison"
            )

            logger.success("Plot saved to results/global_class_accuracy_comparison.png")

            # Get Basline Class Accuracy comparison
            csv_baseline_summary_path = "results/baseline_evaluation_summary.csv"
            if not os.path.exists(csv_baseline_summary_path):
                comparison_viz_aux = Visualizer(space=Space.EUCLIDEAN, experiment=exp_folders) 
                comparison_viz_aux.plot_class_accuracies(
                    csv_path=csv_baseline_summary_path,
                    output_path="results/baseline_class_accuracy_comparison.png",
                    title="Class Accuracy Comparison"
                )
                logger.success("Baselines comparison plot saved to results/baseline_class_accuracy_comparison.png")

            # Plot Radar ROC AUC
            comparison_viz.plot_roc_auc_radar(
                csv_path="results/test_results_summary.csv",
                output_path="results/global_roc_auc_radar_comparison.png",
                title="Geometric Performance: Per-Class ROC AUC"
            )
            logger.success("Global Radar plot saved to results/global_roc_auc_radar_comparison.png")
            
        except Exception as e:
            logger.error(f"Failed to generate global comparison plot: {e}")

        logger.success("Bulk evaluation complete!")