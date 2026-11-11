"""
Build the right DataLoader factory from the Hydra config, and get the number
of classes / class names the model actually sees (after any label remapping).

Config:
    data:
      dataset: "kermany"          # nineclasses | kermany | octdl
      loader_kwargs:              # optional, passed to the dataset's loader
        exclude_classes: []       # e.g. [CNV] or [RAO]; labels are then remapped to 0..K-1
"""
from typing import List

from omegaconf import DictConfig, OmegaConf

from src.data.datasets import LOADERS, BaseDatasetLoader


def build_loader(cfg: DictConfig, train_transform=None, test_transform=None) -> BaseDatasetLoader:
    dataset = str(cfg.data.get("dataset", "nineclasses")).lower()
    if dataset not in LOADERS:
        raise ValueError(f"Unknown data.dataset '{dataset}'. Options: {sorted(LOADERS)}")

    extra = cfg.data.get("loader_kwargs", None)
    extra = OmegaConf.to_container(extra, resolve=True) if extra is not None else {}

    return LOADERS[dataset](
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        train_transform=train_transform,
        test_transform=test_transform,
        **extra,
    )


def _check_built(loader: BaseDatasetLoader) -> None:
    if loader.remap_to_contiguous and loader.label_remap is None:
        raise RuntimeError("Call loader.build_datasets() before asking for num_classes / class_names.")


def num_classes(loader: BaseDatasetLoader) -> int:
    """Classes the model must predict: the remapped set if labels were remapped, else the full enum."""
    _check_built(loader)
    if loader.label_remap:
        return len(loader.label_remap)
    return loader.label_enum.num_classes()


def class_names(loader: BaseDatasetLoader) -> List[str]:
    """Class names in model-output order (index i = name of class i)."""
    _check_built(loader)
    enum = loader.label_enum
    if loader.label_remap:
        inv = {new: old for old, new in loader.label_remap.items()}
        return [enum(inv[i]).name for i in range(len(inv))]
    return [c.name for c in enum]
