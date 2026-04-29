import os
import sys
import torch
from pathlib import Path
from loguru import logger
from omegaconf import OmegaConf
import pandas as pd
import numpy as np

from src.data.dataset_builder import NineClassesDatasetLoader, NineClasses3DDatasetLoader  
from src.data.augmentations import get_augmentations
from src.model.builder import build_model, build_model3d
from src.evaluator import Evaluator
from src.visualizer import Visualizer
from src.utils.enums import Space, TrainingMode, NineClassesLabel

# ==========================================
# CONFIGURATION DICTIONARY
# ==========================================
# Keys: Display names for legends/CSV
# Values: Path to the specific .pt file
# Baseline experiment are treated differently to others
EXPERIMENTS_TO_EVAL = {
    "SupervisedE2E_Normal": "results_final/SupervisedE2E_Normal/end-to-end/end-to-end/models/best_model.pt",
    "SupervisedE2E_OCTNormal": "results_final/SupervisedE2E_OCTNormal/end-to-end/end-to-end/models/best_model.pt",
    "EucViT": "results_final/EucViT_OCTHeavy_DotProduct/EucViT_OCTHeavy_DotProduct_LINEVAL_normal_LR1e-3/linear_eval/linear_eval/models/best_model.pt",
    "SphViT": "results_final/SphViT_OCTHeavy/SphViT_OCTHeavy_LINEVAL_normal_LR1e-3/linear_eval/linear_eval/models/best_model.pt",
    "HypViT": "results_final/HypViT_OCTHeavy/HypViT_OCTHeavy_LINEVAL_normal_LR1e-3/linear_eval/linear_eval/models/best_model.pt",
    "HypViT_RiemanAdam": "results_final/HypViT_OCTHeavy/HypViT_OCTHeavy_LINEVAL_normal_LR1e-3_Riemannian/linear_eval/linear_eval/models/best_model.pt",
    "SupervisedE2E_3D": "results_final/SupervisedE2E_Normal3D/end-to-end/end-to-end/models/best_model.pt",
 }
# ==========================================

def register_custom_resolvers():
    if not OmegaConf.has_resolver("hydra"):
        OmegaConf.register_new_resolver("hydra", lambda x: f"hydra_placeholder_{x}")

def run_evaluation(display_name: str, model_path: Path, summary_csv_path: str = "results_final/evaluation_summary.csv"):
    register_custom_resolvers()
    model_path = Path(model_path)
    
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return None

    # Find the config relative to the model path
    stage_root = model_path.parent.parent.parent
    config_path = stage_root / ".hydra" / "config.yaml"
    
    # Fallback if it's not in .hydra
    if not config_path.exists():
        logger.warning(f"Config not found at {config_path}, searching parent folder...")
        config_search = list(stage_root.glob("config.yaml"))
        if config_search:
            config_path = config_search[0]
        else:
            logger.error(f"Could not find config.yaml for model {model_path}")
            return None

    logger.info(f"[{display_name}] Using config: {config_path}")

    cfg = OmegaConf.load(config_path)
    try:
        OmegaConf.resolve(cfg)
    except Exception as e:
        logger.warning(f"Resolution partially failed: {e}")
    try:
        OmegaConf.resolve(cfg)
    except Exception as e:
        logger.warning(f"Resolution partially failed: {e}")

    # Neste augmentations in case the config has flattened values
    if "augmentations" in cfg and "parameters" not in cfg.augmentations:
        params = {k: v for k, v in cfg.augmentations.items() if k not in ["name", "_transform_class_"]}
        aug_dict = OmegaConf.to_container(cfg.augmentations, resolve=True)
        cfg.augmentations = OmegaConf.create({
            "name": aug_dict.get("name"),
            "_transform_class_": aug_dict.get("_transform_class_"),
            "parameters": params
        })

    device = cfg.device
    space = Space(cfg.space.name)
    training_mode = TrainingMode(cfg.training_mode)
    
    
    # Dataloader Setup
    _, test_aug = get_augmentations(cfg)
    loader = NineClassesDatasetLoader(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        test_transform=test_aug,
    )
    _, _, test_loader = loader.build_dataloaders()

    # Model Setup
    num_classes = NineClassesLabel.num_classes()
    model = build_model(cfg, num_classes)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    # EVALUATE IN SUPERVISED MODE NOT SUPERVISED3D
    if training_mode == TrainingMode.SUPERVISED3D:
        training_mode =  TrainingMode.SUPERVISED
        
    # Evaluator & Visualizer
    evaluator = Evaluator(
        device=device, 
        space=space, 
        training_mode=training_mode, 
        hyp_c=cfg.space.get("curvature", 0.0)
    )
    
    visualizer = Visualizer(
        space=space,
        hyp_c=cfg.space.get("curvature", 1.0),
        encoder_variant=cfg.model.name,
        simsiam=(training_mode.value == "simsiam"),
        experiment=display_name,
    )

    with torch.no_grad():
        results = evaluator.evaluate_full_diagnostics(model, test_loader, training_mode=training_mode)
    
    
    # Baseline
    results_root = Path("results_final")
    supervised_dir = results_root / "supervised_cm"
    is_supervised = ("supervised" in display_name.lower())
    if is_supervised:
        supervised_path = supervised_dir / f"supervisede2e_cm_{display_name}.npy"
        supervised_path.parent.mkdir(parents=True, exist_ok=True)
        evaluator.save_supervised_metrics(results, path=supervised_path)

    # Save results to CSV
    metadata = {
        "experiment_name": display_name,
        "space": cfg.space.name,
        "training_mode": training_mode.value,
        "model_path": str(model_path)
    }

    save_results_to_csv(results, metadata, summary_csv_path)

    # Visualization
    viz_dir = Path("results_final/plots") / display_name
    viz_dir.mkdir(parents=True, exist_ok=True)
    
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
        cm_norm=results["confusion_matrix"],
        class_names=[c.name for c in NineClassesLabel],
        path=str(viz_dir / "confusion_matrix.png")
    )
    visualizer.plot_roc_auc(
        {display_name: results}, 
        path=str(viz_dir / "roc_auc_per_class.png")
    )

    logger.success(f"Completed evaluation for {display_name}")
    return results

def save_results_to_csv(results: dict, metadata: dict, output_path: str):
    row = {**metadata}
    for k in [1, 2, 4, 8, 16, 32]:
        for prefix in ["head", "body"]:
            key = f"{prefix}_recall@{k}"
            if key in results: row[f"{prefix}_R@{k}"] = results[key]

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



### ------- 3d test -----------
def run_evaluation3d(display_name: str, model_path: Path, summary_csv_path: str = "results/evaluation_summary.csv"):
    register_custom_resolvers()
    model_path = Path(model_path)

    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return None

    # Find the config relative to the model path
    stage_root = model_path.parent.parent.parent
    config_path = stage_root / ".hydra" / "config.yaml"

    if not config_path.exists():
        logger.warning(f"Config not found at {config_path}, searching parent folder...")
        config_search = list(stage_root.glob("config.yaml"))
        if config_search:
            config_path = config_search[0]
        else:
            logger.error(f"Could not find config.yaml for model {model_path}")
            return None

    logger.info(f"[{display_name}] Using config: {config_path}")

    cfg = OmegaConf.load(config_path)
    try:
        OmegaConf.resolve(cfg)
    except Exception as e:
        logger.warning(f"Resolution partially failed: {e}")

    device = cfg.device
    space = Space(cfg.space.name)
    training_mode = TrainingMode(cfg.training_mode)

    if training_mode != TrainingMode.SUPERVISED3D:
        logger.warning(f"[{display_name}] Model is not SUPERVISED3D, switching to SUPERVISED3D TrainingMode.")
        training_mode = TrainingMode.SUPERVISED3D

    # Dataloader Setup (3D loader)
    _, test_aug = get_augmentations(cfg)
    loader = NineClasses3DDatasetLoader(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        test_transform=test_aug,
    )
    _, _, test_loader = loader.build_dataloaders()

    # Model Setup (3D model)
    num_classes = NineClassesLabel.num_classes()
    model = build_model3d(cfg, num_classes) 
    
    info = model.load_2d_weights(checkpoint_path=str(model_path), device=device, strict_backbone=True)

    logger.debug(f"[{display_name}] Loaded 2D->3D transfer summary:")
    logger.debug(f"Missing backbone keys: {len(info['backbone']['missing'])}")
    logger.debug(f"Unexpected backbone keys: {len(info['backbone']['unexpected'])}")
    logger.debug(f"Missing projector keys: {len(info['projector']['missing'])}")
    logger.debug(f"Unexpected projector keys: {len(info['projector']['unexpected'])}")
    logger.debug(f"Missing classifier keys: {len(info['classifier']['missing'])}")
    logger.debug(f"Unexpected classifier keys: {len(info['classifier']['unexpected'])}")
    
    model.to(device)

    evaluator = Evaluator(
        device=device,
        space=space,
        training_mode=training_mode,
        hyp_c=cfg.space.get("curvature", 1.0)
    )

    visualizer = Visualizer(
        space=space,
        hyp_c=cfg.space.get("curvature", 1.0),
        encoder_variant=cfg.model.name,
        simsiam=(training_mode.value == "simsiam"),
        experiment=display_name,
    )

    with torch.no_grad():
        results = evaluator.evaluate_full_diagnostics3d(model, test_loader)

    # Save results to CSV
    metadata = {
        "experiment_name": display_name,
        "space": cfg.space.name,
        "training_mode": training_mode.value,
        "model_path": str(model_path)
    }
    save_results_to_csv(results, metadata, summary_csv_path)

    # Visualization
    viz_dir = Path("results_final/plots") / display_name
    viz_dir.mkdir(parents=True, exist_ok=True)

    raw_embs = results["raw"]["logits"]
    raw_labels = results["raw"]["labels"]
    embs_np = raw_embs.cpu().numpy() if isinstance(raw_embs, torch.Tensor) else raw_embs
    labels_np = raw_labels.cpu().numpy() if isinstance(raw_labels, torch.Tensor) else raw_labels

    visualizer.plot_embeddings(
        embs_np,
        labels_np,
        path=str(viz_dir / "embedding_projection3d.png")
    )
    visualizer.plot_embeddings_amd_grouped(
        embs_np,
        labels_np,
        path=str(viz_dir / "embedding_projection_amd_grouped3d.png")
    )
    visualizer.plot_confusion_matrix(
        cm_norm=results["confusion_matrix"],
        class_names=[c.name for c in NineClassesLabel],
        path=str(viz_dir / "confusion_matrix3d.png")
    )
    visualizer.plot_roc_auc(
        {display_name: results},
        path=str(viz_dir / "roc_auc_per_class3d.png")
    )

    logger.success(f"Completed 3D evaluation for {display_name}")
    return results

if __name__ == "__main__":
    # csv_summary_path = "results_final/evaluation_summary.csv"
    # all_exp_results = {}

    # for display_name, model_path in EXPERIMENTS_TO_EVAL.items():
    #     logger.info(f"{'='*20} Starting: {display_name} {'='*20}")
    #     try:
    #         res = run_evaluation(display_name, Path(model_path), csv_summary_path)
    #         if res:
    #             all_exp_results[display_name] = res
    #     except Exception as e:
    #         logger.exception(f"Failed {display_name}: {e}")

    # # Multi experiment comparison
    # if len(all_exp_results) > 1:
    #     logger.info("Generating multi-experiment comparison plot...")
    #     comp_viz = Visualizer(space=Space.EUCLIDEAN, experiment="Comparison")
    #     comp_viz.plot_roc_auc(
    #         all_exp_results, 
    #         path="results_final/plots/roc_auc_comparison.png",
    #         title="Global Per-Class ROC AUC Comparison"
    #     )

    # logger.info("Evaluation process finished.")


    ### ----- 3d -----------
    csv_summary_path3d = "results_final/evaluation_summary3d.csv"
    all_exp_results3d = {}

    for display_name, model_path in EXPERIMENTS_TO_EVAL.items():
        logger.info(f"{'='*20} Starting: {display_name} {'='*20}")
        try:
            res = run_evaluation3d(display_name, Path(model_path), csv_summary_path3d)
            if res:
                all_exp_results3d[display_name] = res
        except Exception as e:
            logger.exception(f"Failed {display_name}: {e}")

    # Multi experiment comparison
    if len(all_exp_results3d) > 1:
        logger.info("Generating multi-experiment comparison plot...")
        comp_viz = Visualizer(space=Space.EUCLIDEAN, experiment="Comparison")
        comp_viz.plot_roc_auc(
            all_exp_results3d, 
            path="results_final/plots/roc_auc_comparison3d.png",
            title="Global Per-Class ROC AUC Comparison - Volumetric Data"
        )
    logger.info("3D Evaluation process finished.")