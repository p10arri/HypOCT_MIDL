"""
Kermany OCT dataset

Raw index: `train.csv`, `val.csv`, `test.csv` in the dataset folder, with columns
`FullPath`, `Filename`, `Class`, `PatientID`, `Bscan`.
Only the middle B-scan of every (Class, PatientID) group is kept.
Bright registration artifacts touching the image corners are blacked out.

Labels come from `KermanyLabel` (src/utils/enums.py): 
    CNV=0, DME=1, DRUSEN=2, NORMAL=3
"""
from typing import Dict, Iterable

import cv2
import numpy as np
import pandas as pd
from loguru import logger
from PIL import Image

from src.data.builders.base import DatasetBuilder, Sample, to_uint8
from src.utils.enums import DatasetSplit, KermanyLabel

KERMANY_CLASS_MAP = {label.name: label.value for label in KermanyLabel}


def remove_registration_artifacts(
    gray: np.ndarray,
    threshold: int = 254,
    dilation_kernel_size: int = 7,
    dilation_iterations: int = 2,
) -> np.ndarray:
    """Black out saturated (white) regions that touch an image corner."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError(f"Expected a 2D uint8 image, got shape={gray.shape} dtype={gray.dtype}")

    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2:]

    H, W = mask.shape
    corner = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        left, top, right, bottom = x == 0, y == 0, x + w == W, y + h == H
        if (left and top) or (right and top) or (right and bottom) or (left and bottom):
            corner.append(c)
    if not corner:
        return gray

    artifact = np.zeros_like(mask)
    cv2.drawContours(artifact, corner, -1, 255, thickness=cv2.FILLED)
    kernel = np.ones((dilation_kernel_size, dilation_kernel_size), np.uint8)
    artifact = cv2.dilate(artifact, kernel, iterations=dilation_iterations)
    return cv2.bitwise_and(gray, gray, mask=cv2.bitwise_not(artifact))


def RemoveRegistrationArtifactsPIL(img: Image.Image, **kwargs) -> Image.Image:
    """Backwards-compatible PIL wrapper (used by older augmentation code)."""
    return Image.fromarray(remove_registration_artifacts(np.array(img.convert("L")), **kwargs))


class KermanyBuilder(DatasetBuilder):
    name = "kermany"
    output_columns = ["img", "PatientID", "label", "label_int", "n_frames"]

    def load_splits(self) -> Dict[DatasetSplit, pd.DataFrame]:
        splits = {}
        for split in DatasetSplit:
            df = pd.read_csv(self.source / f"{split.value}.csv")
            df["Class"] = df["Class"].str.strip().str.upper()

            unknown = set(df["Class"]) - set(KermanyLabel.__members__)
            if unknown:
                raise ValueError(f"Unknown Kermany classes in {split.value}.csv: {sorted(unknown)}")

            df = self._middle_slices(df)
            df["label_int"] = KermanyLabel.to_id(df["Class"].tolist())
            splits[split] = df

            counts = df["Class"].value_counts().reindex(KermanyLabel.__members__, fill_value=0).to_dict()
            logger.info(f"[{self.name}] {split.value}: {len(df)} images, {df['PatientID'].nunique()} patients {counts}")
        return splits

    @staticmethod
    def _middle_slices(df: pd.DataFrame) -> pd.DataFrame:
        """Keep the middle B-scan (by filename order) of every (Class, PatientID) group."""
        rows = []
        for _, group in df.groupby(["Class", "PatientID"]):
            group = group.sort_values("Filename").reset_index(drop=True)
            rows.append(group.iloc[len(group) // 2])
        return pd.DataFrame(rows).reset_index(drop=True)

    def process_row(self, row: pd.Series) -> Iterable[Sample]:
        gray = cv2.imread(str(row["FullPath"]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Failed to read image: {row['FullPath']}")
        yield to_uint8(remove_registration_artifacts(gray)), {
            "PatientID": row["PatientID"],
            "label": row["Class"],
            "label_int": row["label_int"],
            "n_frames": row["Bscan"],
        }