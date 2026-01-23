from abc import ABC, abstractmethod
from typing import Tuple
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
import pydicom as dicom
import cv2
import numpy as np
from tqdm import tqdm
import csv
import os

from torchvision import transforms
from torchvision.transforms import InterpolationMode
from sklearn.model_selection import StratifiedGroupKFold

PROJ_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/optima/data")
PROCESSED_DATA_DIR = PROJ_ROOT / "OPTIMA" / "processed"

CSV_FILE = PROJ_ROOT / "src" / ".private" / "OPTIMA_6jun23_all.csv"

OUTPUT_COLUMNS = [
    "FileSetId", "Study", "Site", "VRCPatId", "Vendor", "VRCTicket",
    "VRCScan", "StudyEye", "VisitType", "DayInStudy", "NrBScans",
    "VisitTime", "ScanSpacing_mus", "Position",
    "Class", "Image"
]

# Folders to ignore during scanning
IGNORED_FOLDERS = set()  # Currently empty dictionary needs to be filled


def resolve_study_folder(study: str, fileset_id: str) -> Path:
    study_lower = str(study).lower()
    candidates = [p for p in DATA_ROOT.iterdir() if p.is_dir() and p.name not in IGNORED_FOLDERS and study_lower in p.name.lower()]
    if not candidates:
        raise RuntimeError(f"No dataset folder matches Study='{study}'")
    valid = [p for p in candidates if (p / fileset_id).exists()]
    if not valid:
        raise RuntimeError(f"Study matched datasets but FileSetId not found: Study={study}, FileSetId={fileset_id}, Candidates={[p.name for p in candidates]}")
    if len(valid) > 1:
        raise RuntimeError(f"Ambiguous dataset resolution: Study={study}, FileSetId={fileset_id}, Valid datasets={[p.name for p in valid]}")
    return valid[0]


def resolve_by_fileset_id(fileset_id: str) -> Path:
    """Scan all folders (except ignored) to find DICOM by FileSetId."""
    matches = []
    for dataset_root in DATA_ROOT.iterdir():
        if not dataset_root.is_dir() or dataset_root.name in IGNORED_FOLDERS:
            continue
        candidate = dataset_root / fileset_id / "bscan.dcm"
        try:
            if candidate.exists():
                matches.append(candidate)
        except PermissionError:
            continue

    if not matches:
        raise RuntimeError(f"No accessible DICOM found for FileSetId='{fileset_id}'")

    if len(matches) > 1:
        # Pick the first valid match (optional: raise error instead)
        return matches[0]

    return matches[0]


def build_image_path(row: pd.Series) -> str:
    """Resolve image path for a row. Returns 'PERMISSION_DENIED' if inaccessible."""
    fileset_id = row["FileSetId"]

    # 1) Try DataLocation
    data_location = row.get("DataLocation")
    if pd.notna(data_location) and str(data_location).strip():
        folder = DATA_ROOT / str(data_location).strip()
        path = folder / fileset_id / "bscan.dcm"
        if path.exists():
            return str(path)

    # 2) Try study-based resolution
    try:
        folder = resolve_study_folder(row["Study"], fileset_id)
        path = folder / fileset_id / "bscan.dcm"
        if path.exists():
            return str(path)
    except RuntimeError:
        pass

    # 3) Global scan
    try:
        path = resolve_by_fileset_id(fileset_id)
        return str(path)
    except RuntimeError:
        pass

    # If none worked, assume PERMISSION_DENIED
    return "PERMISSION_DENIED"


class DatasetSaver(ABC):
    def __init__(self):
        self.dataset_name = self._get_dataset_name()
        self.transforms_npz = self._get_transform()
        
    def check_preprocessed_data_saved(self) -> bool:
        base = PROCESSED_DATA_DIR / self.dataset_name
        return all((base / split / "data.csv").exists() for split in ["train", "val", "test"])

    def _make_new_csv_file(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        csv_path = folder / "data.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(OUTPUT_COLUMNS)
        return csv_path
    
    def _append_to_csv_file(self, csv_file: Path, row: pd.Series):
        with open(csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([row.get(col, "") for col in OUTPUT_COLUMNS])

    def _make_new_permission_denied_csv_file(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        csv_path = folder / "permission_denied.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Study", "VRCPatId", "FileSetId", "Class"])
        return csv_path

    def _append_to_permission_denied_csv_file(self, csv_file: Path, row: pd.Series):
        with open(csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([row.get(col, "") for col in ["Study", "VRCPatId", "FileSetId", "Class"]])

    def save_dataset(self):
        train_df, val_df, test_df, denied_df = self._load_raw_data()

        train_df, val_df, test_df, denied_df = self._standardize_column_names(
        (train_df, val_df, test_df, denied_df)
        )

        # track permission denied file:
        denied_save_path = self._get_save_path()
        os.makedirs(denied_save_path, exist_ok=True)
        denied_csv_file = self._make_new_permission_denied_csv_file(denied_save_path)

        for _, row in denied_df.iterrows():
            self._append_to_permission_denied_csv_file(denied_csv_file, row)

    
        for dataset_split, df in zip(["train", "val", "test"], 
                                    [train_df, val_df, test_df]):            
            
            save_path = self._get_save_path() / dataset_split
            os.makedirs(save_path, exist_ok=True)

            csv_file = self._make_new_csv_file(save_path)

            with tqdm(df.iterrows(), total=len(df), desc=f"Processing {dataset_split} set") as pbar:
                for i, row in pbar:
                    image_path = row["Image"]                   
                    img = self._get_image(image_path)
                    img = self.transforms_npz(img)

                    img_name = f"{save_path}/img_{i+1}.npz"
                    row_out = row.copy()
                    row_out["Image"] = str(img_name)

                    self._append_to_csv_file(csv_file,row_out)

                    # save one image to npz
                    np.savez(img_name, img=img)

    @abstractmethod
    def _get_transform(self):
        pass
    
    @abstractmethod
    def _get_dataset_name(self) -> str:
        pass

    @abstractmethod
    def _load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        pass

    @abstractmethod
    def _standardize_column_names(self, data: Tuple[pd.DataFrame, ...]) -> Tuple[pd.DataFrame, ...]:
        pass

    @abstractmethod
    def _get_image(self, path: str):
        pass

    @abstractmethod
    def _get_save_path(self):
        pass


class NineClassesDatasetSaver(DatasetSaver):
    def __init__(self, csv_path: str):
        self.csv_path = Path(csv_path)
        super().__init__()

    def _get_dataset_name(self) -> str:
        return "nineclasses"

    def _load_raw_data(self):
        """
        Load raw CSV and split into train/val/test using StratifiedGroupKFold patient-wise. -> TODO: Modify it to group based in VRCPatientId
        """

        df = pd.read_csv(self.csv_path)

        required = {"FileSetId", "Study", "Class", "VRCPatId"}
        if not required.issubset(df.columns):
            raise ValueError(f"Missing required columns: {required - set(df.columns)}")

        # Resolve image paths
        df["Image"] = df.apply(build_image_path, axis=1)
        df_valid = df[df["Image"] != "PERMISSION_DENIED"].reset_index(drop=True)
        df_denied = df[df["Image"] == "PERMISSION_DENIED"].reset_index(drop=True)


        # Stratified patient-wise split
        sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
        train_idx, val_idx = next(sgkf.split(df_valid, y=df_valid["Class"], groups=df_valid["VRCPatId"]))
        
        train_df = df_valid.iloc[train_idx].reset_index(drop=True)
        val_df = df_valid.iloc[val_idx].reset_index(drop=True)

        # 10% test 
        test_size = int(0.1 * len(train_df))
        test_df = train_df.sample(test_size, random_state=42)
        train_df = train_df.drop(test_df.index).reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

        return train_df, val_df, test_df, df_denied

    def _get_image(self, path: str):
        dicom_file = dicom.dcmread(path)
        if 'SamplesPerPixel' not in dicom_file:
            dicom_file.SamplesPerPixel = 1
        if 'PhotometricInterpretation' not in dicom_file:
            dicom_file.PhotometricInterpretation = 'MONOCHROME2'

        image = dicom_file.pixel_array
        if len(image.shape) > 2:
            image = image[image.shape[0] // 2]
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        return np.uint8(image)

    def _standardize_column_names(self, data):
        return data # not in use
         
    def _get_save_path(self):
        return Path(PROCESSED_DATA_DIR) / "nineclasses"
    
    def _get_transform(self):
        return lambda x: x    
    
    def _add_meta_column(self, data: Tuple[pd.DataFrame, ...]) -> Tuple[pd.DataFrame, ...]:
        # If you want a domain/vendor column
        return tuple(df.assign(Vendor="Optima") for df in data)
    
    


class FlexDataset(Dataset):
    def __init__(self, data):
        self.data = data
        self.transform = self.get_transform()

    def __len__(self):
        return len(self.data)

    def get_transform(self):
        return transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.ToTensor(),
                    transforms.Resize(size=(224, 224),
                                      interpolation=InterpolationMode.BICUBIC,
                                      antialias=True)
        ])

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        path = row["Image"]
        if path == "PERMISSION_DENIED":
            sample = np.zeros((224, 224), dtype=np.uint8)
        else:
            sample = np.load(path)["img"]

        sample = self.transform(sample)
        label = row["Class"]
        study = row["Study"]

        return {"img": sample, "label": label, "study": study, "idx": idx, "path": path}



if __name__ == "__main__":
    saver = NineClassesDatasetSaver(CSV_FILE)
    if not saver.check_preprocessed_data_saved():
        print("Preprocessed data not found. Building dataset...")
        saver.save_dataset()
    else:
        print("Preprocessed data already exists.")

    base = PROCESSED_DATA_DIR / "nineclasses"
    train_df = pd.read_csv(base / "train" / "data.csv")
    val_df = pd.read_csv(base / "val" / "data.csv")
    test_df = pd.read_csv(base / "test" / "data.csv")

    print(len(train_df), len(val_df), len(test_df))
