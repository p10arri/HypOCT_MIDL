"""
Shared logic for turning a raw dataset into `data/processed/<name>/`:
"""
import csv
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

from src.data.paths import PROCESSED_DATA_DIR
from src.utils.enums import DatasetSplit

Sample = Tuple[np.ndarray, dict]


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Min-max normalise any 2D array to the full uint8 range."""
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return np.uint8(img)


class DatasetBuilder(ABC):
    #: folder name under data/processed/
    name: str
    #: columns written to the split CSVs (missing keys are left empty)
    output_columns: List[str]
    seed: int = 42

    def __init__(self, source: Path, output_dir: Optional[Path] = None):
        self.source = Path(source)
        self.output_dir = Path(output_dir) if output_dir else PROCESSED_DATA_DIR / self.name

    @abstractmethod
    def load_splits(self) -> Dict[DatasetSplit, pd.DataFrame]:
        """Read the raw index and return one DataFrame per split."""

    @abstractmethod
    def process_row(self, row: pd.Series) -> Iterable[Sample]:
        """Yield (image, metadata) for every image this raw row produces."""

    def is_built(self) -> bool:
        return all((self.output_dir / f"{s.value}.csv").exists() for s in DatasetSplit)

    def build(self, limit_per_split: Optional[int] = None, overwrite: bool = False) -> None:
        if self.is_built() and not overwrite:
            logger.info(f"[{self.name}] already built at {self.output_dir} - skipping.")
            return
        if overwrite and self.output_dir.exists():
            shutil.rmtree(self.output_dir)

        splits = self.load_splits()
        for split in DatasetSplit:
            df = splits[split]
            if limit_per_split is not None:
                df = df.sample(min(limit_per_split, len(df)), random_state=self.seed)
            self._save_split(split, df.reset_index(drop=True))
        logger.info(f"[{self.name}] done -> {self.output_dir}")

    def _save_split(self, split: DatasetSplit, df: pd.DataFrame) -> None:
        img_dir = self.output_dir / split.value
        img_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.output_dir / f"{split.value}.csv"

        n_saved, failures = 0, []
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.output_columns)

            for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{self.name}/{split.value}"):
                try:
                    samples = list(self.process_row(row))
                except Exception as e:
                    failures.append(f"{e}")
                    continue
                for img, meta in samples:
                    n_saved += 1
                    img_path = img_dir / f"img_{n_saved}.npz"
                    np.savez(img_path, img=img)
                    meta = {**meta, "img": str(img_path)}
                    writer.writerow([meta.get(c, "") for c in self.output_columns])

        logger.info(f"[{self.name}] {split.value}: {len(df)} rows -> {n_saved} images")
        if failures:
            logger.warning(f"[{self.name}] {split.value}: {len(failures)} rows failed, e.g. {failures[0]}")
