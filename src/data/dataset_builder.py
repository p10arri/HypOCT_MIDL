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
from sklearn.model_selection import StratifiedKFold


PROJ_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("/optima/data")
PROCESSED_DATA_DIR = PROJ_ROOT / "OPTIMA" / "processed"
PRIVATE_FOLDER =  PROJ_ROOT / "src" / ".private"

CSV_FILE = PRIVATE_FOLDER / "OPTIMA_15abr_all_vendors.csv"

OUTPUT_COLUMNS = [
    "img","FileSetId","label","label_int","n_frames"
]



def merge_full_dataset(output_path=CSV_FILE):

    # Skip if file exists
    if os.path.exists(output_path):
        print(f"Dataset already exists: {output_path}")
        return

    # Merge train,val and test
    directory = output_path.parent
    basename = output_path.stem
    files = list(directory.glob(f"*{basename}*"))
    
    combined_df = pd.concat(map(pd.read_csv, files), ignore_index=True)
    combined_df.to_csv(output_path, index=False)

    print(f"Full merge dataset saved to: {output_path}")



class DatasetSaver(ABC):
    def __init__(self):
        self.dataset_name = self._get_dataset_name()
        self.transforms_npz = self._get_transform()

    def check_preprocessed_data_saved(self) -> bool:
        base = PROCESSED_DATA_DIR / self.dataset_name
        return all((base / f"{split}.csv").exists() for split in ["train", "val", "test"])

    def _make_new_csv_file(self, name: str):
        with open(f"{name}.csv", mode='w') as file:
            writer = csv.writer(file)
            writer.writerow(OUTPUT_COLUMNS)

    def _append_to_csv_file(self, name: str, row: pd.Series):
        with open(f"{name}.csv", mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([row.get(col, "") for col in OUTPUT_COLUMNS])

    def save_dataset(self):

        data = self._load_raw_data()
        self.data = self._standardize_column_names(data)

        for dataset_split, df in zip(["train", "val", "test"], self.data):
            save_path = self._get_save_path() / dataset_split
            os.makedirs(save_path, exist_ok=True)

            self._make_new_csv_file(save_path)
            with tqdm(df.iterrows(), total=len(df), desc=f"Processing {dataset_split} set") as pbar:
                for i, row in pbar:
                    image_path = row["sample_path"]

                    img = self._get_image(image_path)
                    img = self.transforms_npz(img)

                    img_name = f"{save_path}/img_{i+1}.npz"

                    row_out = row.copy()
                    row_out["img"] = str(img_name)


                    self._append_to_csv_file(save_path, row_out)

                    # save only image to npz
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
        Load raw CSV and split into train/val/test using StratifiedGroupKFold row-wise. -> TODO: if PatienID given use that to group
        """
        random_state = 42

        df = pd.read_csv(self.csv_path)

        # # Sanity check
        # if not set(OUTPUT_COLUMNS).issubset(df.columns):
        #     raise ValueError(f"Missing required columns: {set(OUTPUT_COLUMNS) - set(df.columns)}")

        # Check for missing files
        missing_mask = ~df["sample_path"].apply(os.path.exists)
        if missing_mask.any():
            missing_files = df.loc[missing_mask, "sample_path"]
            print(f"\nWARNING: {len(missing_files)} files were not found:")
            for path in missing_files:
                print(f"  - {path}")
        
        # Remove missing files
        df_valid = df.loc[~missing_mask].reset_index(drop=True)

       
        # Stratified NO GROUPING
        sgkf = StratifiedKFold(n_splits=4, shuffle=True, random_state=random_state)
        train_idx, val_idx = next(sgkf.split(df_valid, y=df_valid["label_int"]))
        
        train_df = df_valid.iloc[train_idx].reset_index(drop=True)
        val_df = df_valid.iloc[val_idx].reset_index(drop=True)

        # 10% test 
        test_size = int(0.1 * len(train_df))
        test_df = train_df.sample(test_size, random_state=random_state)
        train_df = train_df.drop(test_df.index).reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

        return train_df, val_df, test_df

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

        path = row["img"]
        label = row["label_int"]        # numeric class
        label_name = row["label"]       # string class
        fileset = row["FileSetId"]

        sample = np.load(path)["img"]
        sample = self.transform(sample)

        label = torch.tensor(int(label), dtype=torch.long)

        return {
            "img": sample,
            "label": label,
            "label_name": label_name,
            "fileset": fileset,
            "idx": idx,
            "path": path
        }

To handle the UniqueSubsetSampler logic professionally, you need to manage a specific constraint in PyTorch: shuffle=True and a sampler cannot be used at the same time. Here is the modified NineClassesDatasetLoader. I have updated the build_dataloaders method to automatically handle the logic based on whether a sampler is provided, ensuring it plays nicely with your configuration.

Updated NineClassesDatasetLoader
Python
from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader
from typing import Optional, Tuple

class NineClassesDatasetLoader:
    """
    Loads the preprocessed NineClasses dataset and returns PyTorch datasets and dataloaders.
    Integrated with sampler logic for batch-specific constraints.
    """
    def __init__(self, 
                 batch_size: int = 32,
                 num_workers: int = 4,
                 pin_memory: bool = True,
                 image_size: tuple[int,int] = (224, 224),
                 base_dir: str | Path = PROCESSED_DATA_DIR / "nineclasses"):

        self.base_dir = Path(base_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.image_size = image_size

        self.train_df = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def load_csvs(self):
        self.train_df = pd.read_csv(self.base_dir / "train.csv")
        self.val_df = pd.read_csv(self.base_dir / "val.csv")
        self.test_df = pd.read_csv(self.base_dir / "test.csv")
        return self.train_df, self.val_df, self.test_df

    def build_datasets(self):
        if self.train_df is None:
            self.load_csvs()

        # FlexDataset handles image loading and augmentation logic internally
        self.train_dataset = FlexDataset(self.train_df)
        self.val_dataset = FlexDataset(self.val_df)
        self.test_dataset = FlexDataset(self.test_df)

        return self.train_dataset, self.val_dataset, self.test_dataset

    def build_dataloaders(self, sampler=None, batch_sampler=None):
        """
        Returns DataLoader objects for train, val, test.
        Handles standard samplers and batch_samplers automatically.
        """
        if self.train_dataset is None:
            self.build_datasets()

        # Logic for Train Loader 
        # 1. If batch_sampler is used: batch_size and shuffle must be None/False
        # 2. If standard sampler is used: shuffle must be False
        # 3. Otherwise: default to shuffle=True
        
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size if batch_sampler is None else None,
            shuffle=(sampler is None and batch_sampler is None),
            sampler=sampler,
            batch_sampler=batch_sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )

        # Val and Test loaders remain standard
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )

        test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )

        return train_loader, val_loader, test_loader

if __name__ == "__main__":
    merge_full_dataset(CSV_FILE)

    saver = NineClassesDatasetSaver(CSV_FILE)
    if not saver.check_preprocessed_data_saved():
        print("Preprocessed data not found. Building dataset...")
        saver.save_dataset()
    else:
        print("Preprocessed data already exists.")

    base = PROCESSED_DATA_DIR / "nineclasses"
    train_df = pd.read_csv(base / "train.csv")
    val_df = pd.read_csv(base / "val.csv")
    test_df = pd.read_csv(base / "test.csv")

    print(len(train_df), len(val_df), len(test_df))
    

    