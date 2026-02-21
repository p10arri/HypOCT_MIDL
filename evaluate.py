import os
import sys
import torch
import argparse
from pathlib import Path
from loguru import logger
from omegaconf import OmegaConf, DictConfig
import monai

from src.data.dataset_builder import NineClassesDatasetLoader
from src.data.augmentations import get_augmentations
from src.model.factory import get_model

from src.evaluator import Evaluator
from src.visualizer import EmbeddingVisualizer

from src.utils.enums import Space, Augmentation, TrainingMode, NineClassesLabel


# This prevents the UnsupportedInterpolationType error
def register_custom_resolvers():
    # If OmegaConf sees ${hydra:run.dir}, it will just return a placeholder or empty string
    if not OmegaConf.has_resolver("hydra"):
        OmegaConf.register_new_resolver("hydra", lambda x: f"hydra_placeholder_{x}")


def run_evaluation(experiment_name: str):
    register_custom_resolvers()

    # Force disable deterministic algorithms to avoid the CuBLAS crash
    torch.use_deterministic_algorithms(False)
    # This undoes what trainer.py did to the global state
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


    base_path = Path("results") / experiment_name
    config_path = base_path / ".hydra" / "config.yaml"
    model_path = base_path / "models" / "best_model.pt"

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
    training_mode = TrainingMode(cfg.simsiam)

    _, test_aug = get_augmentations(
        aug_mode=Augmentation.NORMAL.value, 
        transform_size=cfg.data.image_size,
        two_views=False 
    )

    loader = NineClassesDatasetLoader(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        train_transform=test_aug, 
        test_transform=test_aug
    )
    
    _, _, test_ds = loader.build_datasets()
    _, _, test_loader = loader.build_dataloaders()

    model = get_model(cfg).to(device)
    
    logger.info(f"Restoring weights from {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    evaluator = Evaluator(
        device=device,
        space=space,
        hyp_c=cfg.space.curvature
    )
    
    visualizer = EmbeddingVisualizer(
        space=space,
        hyp_c=cfg.space.curvature
    )

    # Get full diagnostic
    results = evaluator.evaluate_full_diagnostics(model, test_loader)
    # Prepare metadata for the CSV
    metadata = {
        "experiment_name": experiment_name,
        "model": cfg.model.name,
        "space": cfg.space.name,
        "augmentations": Augmentation.NORMAL.value,
    }

    logger.success(f"Evaluation finished for: {experiment_name}")
    logger.success(
        f"Final Metrics: \n"
        f"\t Head R@1: {results.get('head_recall@1', 0.0):.4f}\n"
        f"\t Body R@1: {results.get('body_recall@1', 0.0):.4f}\n"
        f"\t Mean ROC AUC: {results.get('mean_roc_auc', 0.0):.4f}"
    )
    save_results_to_csv(results, metadata, "results/evaluation_summary.csv")

    # Save visualizations back into the experiment's result folder
    viz_dir = base_path / "plots"
    viz_dir.mkdir(parents=True, exist_ok=True)

    class_names = [c.name for c in NineClassesLabel]

    # Plot 1: Embedding projection
    viz_path = viz_dir / "embedding_projection.png"
    
    visualizer.plot_embeddings(
        results["raw"]["embs"], 
        results["raw"]["labels"], 
        path=str(viz_path),
        title=f"Final Eval: {experiment_name}"
    )

    # Plot 2: Normalized Confusion matrix
    cm_path = viz_dir / "confusion_matrix.png"
    # use argmax on logits for predictions
    preds = torch.argmax(results["raw"]["logits"], dim=1).numpy()
    visualizer.plot_confusion_matrix(
        y_true=results["raw"]["labels"].numpy(),
        y_pred=preds,
        class_names=class_names,
        path=str(cm_path)
    )

    # Plot 3: Inter-Class distance
    dist_enc_path = viz_dir / "class_distances_encoder.png"
    visualizer.plot_interclass_distances(
        embs=results["raw"]["embs"].numpy(),
        labels=results["raw"]["labels"].numpy(),
        class_names=class_names,
        path=str(dist_enc_path),
    )

    logger.info(f"All plots saved to: {viz_path}")



def save_results_to_csv(results: dict, metadata: dict, output_path: str):
    import pandas as pd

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

    for i, acc in enumerate(results.get("accuracy_per_class", [])):
        row[f"class_{i}_accuracy"] = acc
    for i, rec in enumerate(results.get("recall_per_class", [])):
        row[f"class_{i}_recall"] = rec

    row[f"mean_accuracy"] = results.get("mean_accuracy", 0.0)
    # Add Mann-Whitney Results
    stat_tests = results.get("statistical_tests", {})
    for class_id, test_res in stat_tests.items():
        row[f"{class_id}_u_stat"] = test_res["u_statistic"]
        row[f"{class_id}_p_val"] = test_res["p_value"]

    # Append to CSV
    df_new = pd.DataFrame([row])
    if os.path.exists(output_path):
        df_existing = pd.read_csv(output_path)
        df_final = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_final = df_new

    df_final.to_csv(output_path, index=False)
    logger.info(f"Results appended to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a experiment")
    parser.add_argument("experiment", type=str, help="The name of the experiment folder in /results")
    args = parser.parse_args()

    run_evaluation(args.experiment)