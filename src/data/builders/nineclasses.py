"""
OPTIMA nine-classes dataset (private DICOM volumes).

Raw index: a CSV with at least `sample_path`, `FileSetId`, `label`, `label_int`, `n_frames`.
Split:     stratified 75/25 train/val (seed 42), then 10% of train is moved to test.
2D:        the centre B-scan of each volume.
3D:        the central 3 mm of each volume, one .npz per B-scan.
"""
import os
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd
import pydicom
from loguru import logger
from sklearn.model_selection import StratifiedKFold

from src.data.builders.base import DatasetBuilder, Sample, to_uint8
from src.utils.enums import DatasetSplit


def merge_csv_parts(output_path: Path) -> None:
    """Concatenate `*<stem>*` CSV parts next to `output_path` into one file."""
    if output_path.exists():
        return
    parts = sorted(p for p in output_path.parent.glob(f"*{output_path.stem}*") if p != output_path)
    if not parts:
        raise FileNotFoundError(f"Neither {output_path} nor any part files to merge were found.")
    pd.concat(map(pd.read_csv, parts), ignore_index=True).to_csv(output_path, index=False)
    logger.info(f"Merged {len(parts)} CSV parts into {output_path}")


def read_dicom_volume(path: str):
    """Return (volume [N, H, W], slice spacing in mm)."""
    ds = pydicom.dcmread(path)
    # Some vendors omit these tags, which pydicom needs to decode pixels
    if "SamplesPerPixel" not in ds:
        ds.SamplesPerPixel = 1
    if "PhotometricInterpretation" not in ds:
        ds.PhotometricInterpretation = "MONOCHROME2"
    spacing = float(ds.get("SpacingBetweenSlices", 0.12))
    volume = ds.pixel_array
    if volume.ndim == 2:
        volume = volume[None]
    return volume, spacing


class NineClassesBuilder(DatasetBuilder):
    name = "nineclasses"
    output_columns = ["img", "FileSetId", "label", "label_int", "n_frames"]

    def __init__(self, source: Path, output_dir: Path = None):
        super().__init__(source, output_dir)
        merge_csv_parts(self.source)

    def load_splits(self) -> Dict[DatasetSplit, pd.DataFrame]:
        df = pd.read_csv(self.source)
        exists = df["sample_path"].apply(os.path.exists)
        if (~exists).any():
            logger.warning(f"[{self.name}] {int((~exists).sum())} files listed in the CSV are missing - dropped.")
        df = df[exists].reset_index(drop=True)

        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=self.seed)
        train_idx, val_idx = next(skf.split(df, y=df["label_int"]))
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)

        # 10% of the train part becomes the test set
        test_df = train_df.sample(int(0.1 * len(train_df)), random_state=self.seed)
        train_df = train_df.drop(test_df.index)

        return {
            DatasetSplit.TRAIN: train_df.reset_index(drop=True),
            DatasetSplit.VAL: val_df,
            DatasetSplit.TEST: test_df.reset_index(drop=True),
        }

    def process_row(self, row: pd.Series) -> Iterable[Sample]:
        volume, _ = read_dicom_volume(row["sample_path"])
        yield to_uint8(volume[volume.shape[0] // 2]), row.to_dict()


class NineClasses3DBuilder(NineClassesBuilder):
    name = "nineclasses3D"
    output_columns = ["img", "FileSetId", "label", "label_int", "n_frames", "slice_idx", "spacing"]
    target_depth_mm = 3.0

    def process_row(self, row: pd.Series) -> Iterable[Sample]:
        volume, spacing = read_dicom_volume(row["sample_path"])
        n_needed = int(np.round(self.target_depth_mm / spacing))
        start = max(0, volume.shape[0] // 2 - n_needed // 2)
        sub = volume[start:start + n_needed]

        for slice_idx, bscan in enumerate(sub):
            meta = {**row.to_dict(), "n_frames": len(sub), "slice_idx": slice_idx, "spacing": spacing}
            yield to_uint8(bscan), meta
