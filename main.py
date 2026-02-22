import hydra
from omegaconf import DictConfig, OmegaConf
from loguru import logger
import torch

from src.data.dataset_builder import NineClassesDatasetLoader
from src.data.augmentations import get_augmentations
from src.data.sampler import SamplerFactory

from src.trainer import Trainer, seed_all
from src.model.factory import get_model

from src.losses import get_loss
from src.utils.enums import (
    Space,
    EncoderVariant,
    TrainingMode,
    Augmentation,
)

@hydra.main(config_path="config", config_name="config.yaml", version_base="1.3")
def main(cfg: DictConfig):
    seed_all(cfg.seed)
    logger.info(f"Starting Training of Experiment: {cfg.experiment}")

    space = Space(cfg.space.name)
    model_variant = EncoderVariant(cfg.model.name)
    aug_mode = Augmentation(cfg.augmentations.name)
    training_mode = TrainingMode(cfg.simsiam)

    logger.info(f"Config: {training_mode.name} | Space: {space.value} | Model: {model_variant.value}")


    train_aug, test_aug = get_augmentations(
        aug_mode=aug_mode.value, 
        transform_size=cfg.data.image_size,
        two_views=training_mode.value
    )

    loader = NineClassesDatasetLoader(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        train_transform=train_aug, 
        test_transform=test_aug
    )
    
    # Build datasets first to get labels for the sampler
    train_ds, val_ds, test_ds = loader.build_datasets()
    sampler, batch_sampler = SamplerFactory.get_sampler(cfg, train_ds)

    train_loader, val_loader, test_loader = loader.build_dataloaders(
        sampler=sampler,
        batch_sampler=batch_sampler
    )

    model = get_model(cfg)

    loss_fn = get_loss(cfg)

    mode_key = training_mode.name.lower()

    # Get learning rate
    try:
        mode_key = training_mode.name.lower() 
        space_key = space.value 
        
        lr = cfg.model.optimizer_params[mode_key][space_key]
        
    except Exception:
        available_params = OmegaConf.to_container(cfg.model.optimizer_params)
        raise KeyError(
            f"Could not find LR for mode='{mode_key}' and space='{space_key}' "
            f"in {cfg.model.name}.yaml. Available optimizer_params: {available_params}"
            )

    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=lr, 
        weight_decay=cfg.optimizer.weight_decay
    )
    trainer = Trainer(
        cfg=cfg,
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        train_loader=train_loader,
        eval_loader=val_loader
    )

    trainer.train(num_epochs=cfg.epochs)

if __name__ == "__main__":
    main()