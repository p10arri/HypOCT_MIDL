import os
from pathlib import Path

import hydra
import torch
from loguru import logger
from omegaconf import DictConfig

from src.data.augmentations import get_augmentations
from src.data.factory import build_loader, class_names, num_classes
from src.data.sampler import SamplerFactory
from src.losses import get_loss
from src.model.builder import build_model
from src.trainer import Trainer, seed_all
from src.utils.enums import Space, TrainingMode


def pretrained_checkpoint(cfg: DictConfig) -> Path:
    """Checkpoint of the pretraining run that linear evaluation starts from.

    Set `pretrain_experiment=<name>` when the linear-eval run has a different
    experiment name than its pretraining run; otherwise `experiment` is used.
    Paths follow the current layout: <checkpoints>/<exp>/pretrain/pretrain/models.
    """
    pretrain_exp = cfg.get("pretrain_experiment") or cfg.experiment
    return Path(cfg.checkpoints_path) / pretrain_exp / "pretrain" / "pretrain" / "models" / "best_model.pt"


@hydra.main(config_path="config", config_name="config.yaml", version_base="1.3")
def main(cfg: DictConfig):
    space = Space(cfg.space.name)
    training_mode = TrainingMode(cfg.training_mode)
    stage_name = cfg.stage_name
    fast_dev_run = cfg.get("fast_dev_run", False)

    # Redirect outputs BEFORE anything is written, so dev runs never touch real checkpoints
    if fast_dev_run:
        cfg.wandb.mode = "disabled"
        cfg.checkpoints_path = "checkpoints/dev_trash"
        cfg.model_path = "checkpoints/dev_trash/models"
        cfg.logs_path = "checkpoints/dev_trash/logs"

    # Logging
    os.makedirs(cfg.logs_path, exist_ok=True)
    logger.add(os.path.join(cfg.logs_path, "runtime.log"), rotation="500 MB", backtrace=True, diagnose=True)

    seed_all(cfg.seed)
    logger.info(f"🚀 Experiment: {cfg.experiment}")
    logger.info(f" Stage: {stage_name} | Mode: {training_mode.name} | Space: {space.value} "
                f"| Dataset: {cfg.data.dataset}")

    # Data
    train_aug, test_aug = get_augmentations(cfg)
    loader = build_loader(cfg, train_transform=train_aug, test_transform=test_aug)
    train_ds, val_ds, _ = loader.build_datasets()

    n_classes = num_classes(loader)
    logger.info(f"Classes ({n_classes}): {class_names(loader)}")

    if fast_dev_run:
        logger.warning("⚠️ FAST DEV RUN: Using stratified subset")
        train_ds, val_ds = loader.build_stratified_subsets(samples_per_class=2)
        epochs = 10
        loader.batch_size = 2
        loader.drop_last = False
        logger.info(f"Subset Stats | Train: {len(train_ds)} samples | Val: {len(val_ds)} samples")
    else:
        epochs = cfg.trainer.epochs

    sampler, batch_sampler = SamplerFactory.get_sampler(cfg, train_ds)
    train_loader, val_loader, _ = loader.build_dataloaders(sampler=sampler, batch_sampler=batch_sampler)

    # Model, loss, optimizer
    model = build_model(cfg, n_classes)
    loss_fn = get_loss(cfg, training_mode=training_mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)

    trainer = Trainer(
        cfg=cfg,
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        train_loader=train_loader,
        eval_loader=val_loader,
        class_names=class_names(loader),
    )

    # Run the stage
    if stage_name == "linear_eval":
        path = None if cfg.model.get("external_weights") else pretrained_checkpoint(cfg)
        logger.info(f"Linear evaluation from: {path or cfg.model.external_weights}")
        trainer.linear_eval(pretrained_path=path, num_epochs=epochs)
    else:
        trainer.fit(epochs)


if __name__ == "__main__":
    main()
