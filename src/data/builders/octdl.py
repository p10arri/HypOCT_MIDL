"""
OCTDL: Optical Coherence Tomography Dataset for Image-Based Deep Learning Methods
(Kulyabin et al., Scientific Data 2024; Mendeley Data doi:10.17632/sncdhf53xc).

Expected layout (already split, label = parent folder name):
    OCTDL/
    ├── train/
    │   ├── AMD/amd_1047099_1.jpg ...
    │   ├── DME/  ERM/  NO/  RAO/  RVO/  VID/
    ├── val/
    └── test/

The split is used as given

Patient IDs parsed from filename which looks like amd_1047099_1.jpg (<disease>_<patient>_<n>),
so PatientID is left empty and patient leakage cannot be checked, but non is assumed.

Labels come from `OCTDLLabel` (src/utils/enums.py):
    AMD=0, DME=1, ERM=2, NO=3, RAO=4, RVO=5, VID=6
"""
import re
from pathlib import Path
from typing import Dict, Iterable, Optional

import cv2
import pandas as pd
from loguru import logger

from src.data.builders.base import DatasetBuilder, Sample, to_uint8
from src.utils.enums import DatasetSplit, OCTDLLabel

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLIT_FOLDER_NAMES = {
    DatasetSplit.TRAIN: ("train", "training"),
    DatasetSplit.VAL: ("val", "valid", "validation"),
    DatasetSplit.TEST: ("test", "testing"),
}
# Only the original naming scheme: a numeric patient ID of several digits
PATIENT_ID_PATTERN = re.compile(r"^[a-z]+_(?P<pid>\d{4,})_\d+\.", re.IGNORECASE)


def patient_id_from_name(file_name: str) -> Optional[str]:
    """'amd_1047099_1.jpg' -> '1047099'; 'amd_e_102.jpg' -> None (no patient ID in the name)."""
    m = PATIENT_ID_PATTERN.match(file_name)
    return m.group("pid") if m else None


class OCTDLBuilder(DatasetBuilder):
    name = "octdl"
    output_columns = ["img", "PatientID", "label", "label_int", "file_name"]

    def _split_dir(self, split: DatasetSplit) -> Path:
        for folder in SPLIT_FOLDER_NAMES[split]:
            if (self.source / folder).is_dir():
                return self.source / folder
        raise FileNotFoundError(
            f"No {split.value} folder in {self.source} (looked for {SPLIT_FOLDER_NAMES[split]})"
        )

    def load_splits(self) -> Dict[DatasetSplit, pd.DataFrame]:
        splits = {}
        for split in DatasetSplit:
            split_dir = self._split_dir(split)
            rows = []
            for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                disease = class_dir.name.strip().upper()
                if disease not in OCTDLLabel.__members__:
                    raise ValueError(f"Unknown OCTDL class folder: {class_dir}")
                for img in sorted(class_dir.iterdir()):
                    if img.suffix.lower() in IMAGE_SUFFIXES:
                        rows.append({
                            "path": img,
                            "file_name": img.name,
                            "disease": disease,
                            "PatientID": patient_id_from_name(img.name),
                        })

            df = pd.DataFrame(rows)
            if df.empty:
                raise FileNotFoundError(f"No images found in {split_dir}")
            df["label_int"] = OCTDLLabel.to_id(df["disease"].tolist())
            splits[split] = df

            counts = df["disease"].value_counts().reindex(OCTDLLabel.__members__, fill_value=0).to_dict()
            n_patients = df["PatientID"].nunique() if df["PatientID"].notna().any() else "unknown"
            logger.info(f"[{self.name}] {split.value}: {len(df)} images, {n_patients} patients {counts}")

        unparsed = sum(int(d["PatientID"].isna().sum()) for d in splits.values())
        if unparsed:
            logger.warning(f"[{self.name}] {unparsed} file names carry no patient ID "
                           f"(e.g. amd_e_102.jpg) - patient leakage between splits cannot be checked.")
        return splits

    def process_row(self, row: pd.Series) -> Iterable[Sample]:
        gray = cv2.imread(str(row["path"]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Failed to read image: {row['path']}")
        yield to_uint8(gray), {
            "PatientID": row["PatientID"],
            "label": row["disease"],
            "label_int": row["label_int"],
            "file_name": row["file_name"],
        }