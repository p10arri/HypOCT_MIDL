import os
import sys
import torch
import argparse
from pathlib import Path
from loguru import logger
from omegaconf import OmegaConf, DictConfig

from src.data.dataset_builder import NineClassesDatasetLoader
from src.data.augmentations import get_augmentations
from src.model.factory import get_model

from src.evaluator import Evaluator
from src.visualizer import EmbeddingVisualizer

from src.utils.enums import Space, Augmentation, TrainingMode


# This prevents the UnsupportedInterpolationType error
def register_custom_resolvers():
    # If OmegaConf sees ${hydra:run.dir}, it will just return a placeholder or empty string
    if not OmegaConf.has_resolver("hydra"):
        OmegaConf.register_new_resolver("hydra", lambda x: f"hydra_placeholder_{x}")
    
def run_evaluation(experiment_name: str):
    register_custom_resolvers()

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
    
    # Save visualizations back into the experiment's result folder
    viz_dir = base_path / "plots"
    viz_dir.mkdir(parents=True, exist_ok=True)
    viz_path = viz_dir / "embedding_projection.png"
    
    visualizer.plot_embeddings(
        results["raw"]["embs"], 
        results["raw"]["labels"], 
        path=str(viz_path),
        title=f"Final Eval: {experiment_name}"
    )

    logger.success(f"Evaluation finished. Recall@1: {results.get('recall@1', 'N/A')}")
    logger.info(f"Plots saved to: {viz_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a experiment")
    parser.add_argument("experiment", type=str, help="The name of the experiment folder in /results")
    args = parser.parse_args()

    run_evaluation(args.experiment)