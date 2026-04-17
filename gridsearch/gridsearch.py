import sys
from pathlib import Path

# project root parent of gridsearch
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

import os
import torch
import hydra
import numpy as np
import wandb
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from sklearn.model_selection import StratifiedKFold

from src.data.dataset_builder import NineClassesDatasetLoader
from src.data.augmentations import get_augmentations
from src.trainer import Trainer, seed_all
from src.model.builder import build_model
from src.losses import get_loss
from src.utils.enums import Space, TrainingMode, NineClassesLabel

class CrossValidator:
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.training_mode = TrainingMode(cfg.training_mode)
        self.num_classes = NineClassesLabel.num_classes()
        
    def run_fold(self, fold_idx, train_idx, val_idx, full_dataset):
        logger.info(f"🚩 Starting Fold {fold_idx + 1}/5")
        
        # Augmentations
        train_aug, test_aug = get_augmentations(self.cfg)

        logger.info(f"Train Augmentations: \n {self.cfg.augmentations}")
        # Loader for Fold
        loader = NineClassesDatasetLoader(
            batch_size=self.cfg.data.batch_size,
            num_workers=self.cfg.data.num_workers,
            pin_memory=self.cfg.data.pin_memory,
            train_transform=train_aug,
            test_transform=test_aug,
        )
        
        # Create subsets from the pooled dataset
        train_loader, val_loader = loader.build_fold_loaders(full_dataset, train_idx, val_idx)

        # Model, Loss, Optimizer
        model = build_model(self.cfg, self.num_classes).to(self.cfg.device)
        loss_fn = get_loss(self.cfg, training_mode=self.training_mode)
        
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=self.cfg.optimizer.lr, 
            weight_decay=self.cfg.optimizer.weight_decay
        )

        trainer = Trainer(
            cfg=self.cfg,
            model=model,
            loss_fn=loss_fn,
            optimizer=optimizer,
            train_loader=train_loader,
            eval_loader=val_loader,
            wandb_prefix=f"fold_{fold_idx}",
        )

        # Return the best validation metric to be averaged
        best_score = trainer.fit(self.cfg.trainer.epochs, finish_wandb_run=False)
        
        # Cleanup  GPU memory leaks between folds
        del model, optimizer, trainer
        torch.cuda.empty_cache()
        
        return best_score

@hydra.main(config_path="../config", config_name="config.yaml", version_base="1.3")
def main(cfg: DictConfig) -> float:
    seed_all(cfg.seed)
    
    # Unique Trial Identification 
    hydra_cfg = hydra.core.hydra_config.HydraConfig.get()
    trial_num = hydra_cfg.job.num  # Current trial index (0, 1, 2...)
    
    logger.info(f"Running Experiment: {cfg.experiment}_trial_{trial_num}")

    #  WandB Trial 
    # All 5 folds log to the SAME WandB run
    trial_run = wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        group=cfg.experiment,                      
        name=f"{cfg.wandb.run_name}_trial_{trial_num}",
        job_type="hpo_trial",
        mode=cfg.wandb.mode,
        config=OmegaConf.to_container(cfg, resolve=True),
        reinit=True
    )  
    trial_run.define_metric("fold_idx")
    trial_run.define_metric("fold/score", step_metric="fold_idx")
    trial_run.define_metric("fold/avg_performance", step_metric="fold_idx")

    # Dataset Pooling
    base_loader = NineClassesDatasetLoader(batch_size=cfg.data.batch_size)
    
    full_dataset = base_loader.build_full_dataset() 
    labels = full_dataset.get_labels()

    # Stratified K-Fold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.seed)
    orchestrator = CrossValidator(cfg)
    
    fold_results = []

    # Cross-Validation
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        
        fold_score = orchestrator.run_fold(fold_idx, train_idx, val_idx, full_dataset)
        fold_results.append(fold_score)
        trial_run.log({
            "fold/score": fold_score, 
            "fold_idx": fold_idx
        })
        
        logger.info(f"Fold {fold_idx + 1} Score: {fold_score:.4f}")

        # # Fast Dev Run: Check pipeline for one fold
        # if cfg.get("fast_dev_run", False):
        #     logger.warning("Fast dev run enabled: breaking CV loop after 1 fold.")
        #     break
        # if fold_idx <1: # Only on fold multiple trial run
        #     break

    # Report Mean Performance to Optuna
    avg_performance = sum(fold_results) / len(fold_results)
    
    for i in range(len(fold_results)):
        trial_run.log({
            "fold/avg_performance": avg_performance,
            "fold_idx": i
        })

    logger.success(f"✅ Trial {trial_num} Result | Mean Score: {avg_performance:.4f}")
    
    trial_run.summary["mean_cv_score"] = avg_performance
    trial_run.log({"status": "completed",
                   "mean_cv_score": avg_performance,
                   "trial_num": trial_num,
                   })
    
    trial_run.finish()

    return avg_performance

if __name__ == "__main__":
    main()