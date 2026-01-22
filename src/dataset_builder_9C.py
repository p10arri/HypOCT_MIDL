from abc import ABC, abstractmethod
from typing import Tuple
from pathlib import Path
import pandas as pd
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import torch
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
DATA_DIR = PROJ_ROOT / "OPTIMA"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

CSV_FILE = PROJ_ROOT / "src" / ".private" / "OPTIMA_15abr_all_vendors_central_bscans_nocompression_cnvtypes_filtered_9_classes_nodup.csv"


class DatasetSaver(ABC):
    def __init__(self):
        self.dataset_name = self._get_dataset_name()
        self.transforms_npz = self._get_transform()

    def check_preprocessed_data_saved(self):
        #  Returns True even if folder exist, CSVs are missing and/or partial runs occur
        # return os.path.exists(f"{PROCESSED_DATA_DIR}/{self.dataset_name}_npz")

        base = Path(PROCESSED_DATA_DIR) / f"{self.dataset_name}_npz"
        return all((base / split / "data.csv").exists()
               for split in ["train", "val", "test"])

    def _make_new_csv_file(self, folder: Path):
        csv_file = folder / "data.csv"
        with open(csv_file, mode='w') as file:
            writer = csv.writer(file)
            writer.writerow(["img", "label", "label_int", "domain"]) # include both label and label_int
        return csv_file


    def _append_to_csv_file(self, csv_file: Path, img: str, label: str, label_int:int, domain: str):
        with open(csv_file, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([img, label, label_int, domain])

    def save_dataset(self):

        data = self._load_raw_data()

        self.data = self._standardize_column_names(data)

        for dataset_split, df in zip(["train", "val", "test"], self.data):
            save_path = self._get_save_path() / dataset_split
            os.makedirs(save_path, exist_ok=True)

            csv_file = self._make_new_csv_file(save_path)
            
            with tqdm(df.iterrows(), total=len(df), desc=f"Processing {dataset_split} set") as pbar:

                for i, row in pbar:
                    img = self._get_image(row["img"])
                    img = self.transforms_npz(img)

                    label = row["label"]         # string label
                    label_int = row["label_int"] # integer label
                    domain = row["domain"]

                    img_name = f"{save_path}/img_{i+1}.npz"

                    self._append_to_csv_file(csv_file, img_name, label, label_int, domain)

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

    def _get_dataset_name(self):
        return "nineclasses"

    def _load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load raw CSV and split into train/val/test using StratifiedGroupKFold patient-wise. -> TODO: Modify it to group based in VRCPatientId
        """
        # base_csv = Path(RAW_DATA_DIR) / "nineclasses.csv"
        df = pd.read_csv(self.csv_path)

        # Ensure required columns exist
        assert {"sample_path", "label_int", "FileSetId"}.issubset(df.columns)

        # Add domain/vendor column
        df["domain"] = "Optima"

        # Stratified patient-wise KFold
        sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)

        # Take the first fold as validation, the rest as train
        train_idx, val_idx = list(sgkf.split(
            X=df,
            y=df["label_int"],
            groups=df["FileSetId"]
        ))[0]

        train_data = df.iloc[train_idx].reset_index(drop=True)
        val_data = df.iloc[val_idx].reset_index(drop=True)

        # Optional: reserve 10% of train as test
        test_frac = 0.1
        test_size = int(len(train_data) * test_frac)
        test_data = train_data.sample(test_size, random_state=42)
        train_data = train_data.drop(test_data.index).reset_index(drop=True)
        test_data = test_data.reset_index(drop=True)

        return train_data, val_data, test_data

    def _standardize_column_names(self, data):
        return tuple(df.rename(columns={
            "sample_path": "img",
            "label": "label",
            "label_int": "label_int",
            "domain": "domain"
        }) for df in data)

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

    def _get_save_path(self):
        return Path(PROCESSED_DATA_DIR) / "nineclasses_npz"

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
        path = row["img"]
        label_int = int(row["label_int"])
        domain = row["domain"]

        sample = np.load(path)["img"]
        sample = self.transform(sample)
        label = torch.tensor(label_int, dtype=torch.long)
        return {"img": sample, "label": label, "domain": domain, "idx": idx, "path": path}




def merge_dataloaders(dataloaders: list, cfg) -> DataLoader:
    """
    Merges multiple DataLoaders into a single DataLoader.
    """
    merged_dataset = ConcatDataset([dl.dataset for dl in dataloaders])
    return DataLoader(
        merged_dataset,
        batch_size=cfg.env.batch_size,
        num_workers=cfg.env.num_workers,
        pin_memory=cfg.env.pin_memory,
        shuffle=True
    )
    

if __name__ == "__main__":

    # Initialize the dataset saver
    dataset_saver = NineClassesDatasetSaver(csv_path = CSV_FILE)

    # Check if preprocessed NPZ data exists; if not, save it
    if not dataset_saver.check_preprocessed_data_saved():
        print("Preprocessed data not found. Saving dataset...")
        dataset_saver.save_dataset()
    else:
        print("Preprocessed data already exists. Skipping save.")

    # Load CSVs from processed folder
    base_dir = dataset_saver._get_save_path()
    train_csv = pd.read_csv(base_dir / "train" / "data.csv")
    val_csv   = pd.read_csv(base_dir / "val" / "data.csv")
    test_csv  = pd.read_csv(base_dir / "test" / "data.csv")

    print(f"Number of training samples: {len(train_csv)}")
    print(f"Number of validation samples: {len(val_csv)}")
    print(f"Number of test samples: {len(test_csv)}")

    # Create FlexDataset objects
    train_dataset = FlexDataset(train_csv)
    val_dataset = FlexDataset(val_csv)
    test_dataset = FlexDataset(test_csv)

    print(f"Train dataset length: {len(train_dataset)}")
    print(f"Validation dataset length: {len(val_dataset)}")
    print(f"Test dataset length: {len(test_dataset)}")

    # Example: create PyTorch dataloaders
    from types import SimpleNamespace
    cfg = SimpleNamespace(env=SimpleNamespace(batch_size=16, num_workers=2, pin_memory=True))

    train_loader = DataLoader(train_dataset, batch_size=cfg.env.batch_size,
                              shuffle=True, num_workers=cfg.env.num_workers,
                              pin_memory=cfg.env.pin_memory)

    val_loader = DataLoader(val_dataset, batch_size=cfg.env.batch_size,
                            shuffle=False, num_workers=cfg.env.num_workers,
                            pin_memory=cfg.env.pin_memory)

    test_loader = DataLoader(test_dataset, batch_size=cfg.env.batch_size,
                             shuffle=False, num_workers=cfg.env.num_workers,
                             pin_memory=cfg.env.pin_memory)

    # Print a batch example
    batch = next(iter(train_loader))
    print(f"Batch keys: {batch.keys()}")
    print(f"Images shape: {batch['img'].shape}, Labels shape: {batch['label'].shape}")
