from copy import deepcopy
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

import numpy as np
import pandas as pd
import torch
from loguru import logger
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.data.paths import PROCESSED_DATA_DIR
from src.utils.enums import DatasetSplit, KermanyLabel, NineClassesLabel, OCTDLLabel

Transform = Optional[Union[Callable, transforms.Compose]]


def default_transform(size: Tuple[int, int] = (224, 224)) -> transforms.Compose:
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Resize(size=size, interpolation=InterpolationMode.BICUBIC, antialias=True),
    ])


# =============================================================================
# Datasets
# =============================================================================
class ImageDataset(Dataset):
    """One processed .npz image per CSV row."""

    label_enum: Type[Enum]

    def __init__(self, data: pd.DataFrame, transform: Transform = None,
                 label_remap: Optional[Dict[int, int]] = None):
        self.data = data.reset_index(drop=True)
        self.transform = transform if transform else self.get_transform()
        self.label_remap = label_remap

    def get_transform(self):
        return default_transform()

    def __len__(self):
        return len(self.data)

    def _extra(self, row: pd.Series) -> dict:
        """Dataset-specific fields added to each sample."""
        return {}

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        raw_label = int(row["label_int"])
        label = self.label_remap[raw_label] if self.label_remap else raw_label

        sample = self.transform(np.load(row["img"])["img"])
        return {
            "img": sample,
            "label": torch.tensor(label, dtype=torch.long),
            "label_name": self.label_enum(raw_label).name.lower(),
            "idx": idx,
            "path": row["img"],
            **self._extra(row),
        }

    def get_labels(self) -> np.ndarray:
        raw = self.data["label_int"].to_numpy()
        if self.label_remap:
            return np.array([self.label_remap[int(l)] for l in raw], dtype=np.int64)
        return raw


class FlexDataset(ImageDataset):
    label_enum = NineClassesLabel

    def _extra(self, row):
        return {"fileset": row["FileSetId"]}


class KermanyFlexDataset(ImageDataset):
    label_enum = KermanyLabel

    def _extra(self, row):
        return {"patient_id": row["PatientID"], "n_frames": row["n_frames"]}


class OCTDLFlexDataset(ImageDataset):
    label_enum = OCTDLLabel

    def _extra(self, row):
        return {"patient_id": row["PatientID"]}


# =============================================================================
# Loaders
# =============================================================================
class BaseDatasetLoader:
    """
    exclude_classes: class names to drop from all splits, e.g. ["RAO"].
    remap_to_contiguous: relabel to 0..K-1. Default (None): only when classes are excluded.
    """
    dataset_cls: Type[Dataset] = ImageDataset
    collate_fn: Optional[Callable] = None
    label_enum: Optional[Type[Enum]] = None
    processed_dir: str = ""

    def __init__(
        self,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        base_dir: Optional[Union[str, Path]] = None,
        train_transform: Transform = None,
        test_transform: Transform = None,
        drop_last: bool = True,
        exclude_classes: Optional[Sequence[str]] = None,
        seed: int = 42,
        remap_to_contiguous: Optional[bool] = None,
    ):
        self.base_dir = Path(base_dir) if base_dir else PROCESSED_DATA_DIR / self.processed_dir
        self.exclude_ids = {self.label_enum[c.upper()].value for c in (exclude_classes or [])}
        if remap_to_contiguous is None:
            remap_to_contiguous = bool(self.exclude_ids)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.train_transform = train_transform
        self.test_transform = test_transform
        self.drop_last = drop_last
        self.seed = int(seed)
        self.remap_to_contiguous = remap_to_contiguous
        self.label_remap: Optional[Dict[int, int]] = None

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def filter_split(self, df: pd.DataFrame, split: DatasetSplit) -> pd.DataFrame:
        """Drop excluded classes; everything else is kept."""
        if self.exclude_ids:
            n_before = len(df)
            df = df[~df["label_int"].isin(self.exclude_ids)].reset_index(drop=True)
            logger.info(f"[{type(self).__name__}] {split.value}: {n_before} -> {len(df)} rows "
                        f"(excluded {sorted(self.exclude_ids)})")
        return df

    def load_csvs(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        missing = [s.value for s in DatasetSplit if not (self.base_dir / f"{s.value}.csv").exists()]
        if missing:
            raise FileNotFoundError(
                f"{self.base_dir} has no {missing} CSV(s). Build it first: "
                f"python -m src.data.build_datasets --dataset <name>"
            )
        dfs = {s: self.filter_split(pd.read_csv(self.base_dir / f"{s.value}.csv"), s) for s in DatasetSplit}

        if self.remap_to_contiguous:
            present = sorted({int(l) for df in dfs.values() for l in df["label_int"].unique()})
            self.label_remap = {old: new for new, old in enumerate(present)}
            logger.info(f"[{type(self).__name__}] label remap: {self.label_remap}")

        return dfs[DatasetSplit.TRAIN], dfs[DatasetSplit.VAL], dfs[DatasetSplit.TEST]

    def _make(self, df: pd.DataFrame, transform: Transform) -> Dataset:
        return self.dataset_cls(df, transform, label_remap=self.label_remap)

    def build_datasets(self):
        train_df, val_df, test_df = self.load_csvs()
        self.train_dataset = self._make(train_df, self.train_transform)
        self.val_dataset = self._make(val_df, self.test_transform)
        self.test_dataset = self._make(test_df, self.test_transform)
        return self.train_dataset, self.val_dataset, self.test_dataset

    def build_full_dataset(self):
        """All splits in one dataset (test transform), e.g. for K-fold CV."""
        full = pd.concat(self.load_csvs(), ignore_index=True)
        return self._make(full, self.test_transform)

    def _loader(self, dataset, shuffle: bool, drop_last: bool = False, **kwargs) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self.collate_fn,
            **kwargs,
        )

    def build_dataloaders(self, sampler=None, batch_sampler=None):
        if self.train_dataset is None:
            self.build_datasets()

        if batch_sampler is not None:
            train_loader = DataLoader(
                self.train_dataset, batch_sampler=batch_sampler, num_workers=self.num_workers,
                pin_memory=self.pin_memory, collate_fn=self.collate_fn,
            )
        else:
            train_loader = self._loader(self.train_dataset, shuffle=sampler is None,
                                        drop_last=self.drop_last, sampler=sampler)

        val_loader = self._loader(self.val_dataset, shuffle=False)
        test_loader = self._loader(self.test_dataset, shuffle=False)
        return train_loader, val_loader, test_loader

    def build_fold_loaders(self, full_dataset, train_idx, val_idx):
        """Loaders for one CV fold; train/val get independent copies (different transforms)."""
        train_ds, val_ds = deepcopy(full_dataset), deepcopy(full_dataset)
        train_ds.transform = self.train_transform
        val_ds.transform = self.test_transform
        assert train_ds is not val_ds, "Dataset leakage detected!"

        return (
            self._loader(Subset(train_ds, train_idx), shuffle=True, drop_last=self.drop_last),
            self._loader(Subset(val_ds, val_idx), shuffle=False),
        )

    def build_stratified_subsets(self, samples_per_class: int = 2):
        """Small class-balanced train/val subsets for fast dev runs (replaces self.train/val_dataset)."""
        if self.train_dataset is None:
            self.build_datasets()

        def subset(ds, name):
            labels = ds.get_labels()
            rng = np.random.default_rng(self.seed)
            chosen: List[int] = []
            for cls in np.unique(labels):
                idx = np.flatnonzero(labels == cls)
                chosen.extend(rng.choice(idx, size=min(samples_per_class, len(idx)), replace=False).tolist())
            if self.label_enum is not None and not self.remap_to_contiguous:
                absent = set(int(m.value) for m in self.label_enum) - set(int(l) for l in np.unique(labels))
                if absent:
                    logger.warning(f"{name}: classes {sorted(absent)} missing from split.")
            rng.shuffle(chosen)
            return Subset(ds, chosen)

        self.train_dataset = subset(self.train_dataset, "train")
        self.val_dataset = subset(self.val_dataset, "val")
        logger.info(f"[{type(self).__name__}] stratified subsets: train={len(self.train_dataset)} "
                    f"val={len(self.val_dataset)} (<= {samples_per_class}/class)")
        return self.train_dataset, self.val_dataset


class NineClassesDatasetLoader(BaseDatasetLoader):
    dataset_cls = FlexDataset
    label_enum = NineClassesLabel
    processed_dir = "nineclasses"


class KermanyDatasetLoader(BaseDatasetLoader):
    dataset_cls = KermanyFlexDataset
    label_enum = KermanyLabel
    processed_dir = "kermany"


class OCTDLDatasetLoader(BaseDatasetLoader):
    dataset_cls = OCTDLFlexDataset
    label_enum = OCTDLLabel
    processed_dir = "octdl"


LOADERS = {
    "nineclasses": NineClassesDatasetLoader,
    "kermany": KermanyDatasetLoader,
    "octdl": OCTDLDatasetLoader,
}
