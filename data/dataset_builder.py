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
from src.utils.enums import DatasetSplit
from src.augmentations import RemoveRegistrationArtifacts
from torchvision import transforms
from torchvision.transforms import InterpolationMode

PROJ_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

class DatasetSaver(ABC):
    def __init__(self):
        self.dataset_name = self._get_dataset_name()
        self.transforms_npz = self._get_transform()

    def check_preprocessed_data_saved(self):
        return os.path.exists(f"{PROCESSED_DATA_DIR}/{self.dataset_name}_npz")

    def _make_new_csv_file(self, name: str):
        with open(f"{name}.csv", mode='w') as file:
            writer = csv.writer(file)
            writer.writerow(["img", "label", "domain"])

    def _append_to_csv_file(self, name: str, img: str, label: int, domain: str):
        with open(f"{name}.csv", mode='a') as file:
            writer = csv.writer(file)
            writer.writerow([img, label, domain])

    def save_dataset(self):

        data = self._load_raw_data()

        self.data = self._standardize_column_names(data)

        for dataset_split, df in zip(["train", "val", "test"], self.data):
            save_path = self._get_save_path() / dataset_split
            os.makedirs(save_path, exist_ok=True)

            self._make_new_csv_file(save_path)
            
            with tqdm(df.iterrows(), total=len(df), desc=f"Processing {dataset_split} set") as pbar:

                for i, row in pbar:
                    img = self._get_image(row["img"])

                    img = self.transforms_npz(img)

                    label = row["label"]
                    domain = row["domain"]

                    img_name = f"{save_path}/img_{i+1}.npz"

                    self._append_to_csv_file(save_path, img_name, label, domain)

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

class KermanyDatasetSaver(DatasetSaver):
    def _get_dataset_name(self):
        return "kermany"

    def _load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load raw data from CSV files.
        
        Returns:
            Tuple of train, validation, and test DataFrames
        """
        base_dir = Path(PROCESSED_DATA_DIR) / "kermany_csv"
        
        train_data = pd.read_csv(base_dir / "train.csv")[["FullPath", "Class"]]
        val_data = pd.read_csv(base_dir / "val.csv")[["FullPath", "Class"]]
        test_data = pd.read_csv(base_dir / "test.csv")[["FullPath", "Class"]]
        
        return self._add_meta_column((train_data, val_data, test_data))
    
    def _add_meta_column(self, data: Tuple[pd.DataFrame, ...]) -> Tuple[pd.DataFrame, ...]:
        return tuple(df.assign(Vendor="Spectralis") for df in data)
    
    def _standardize_column_names(self, data):
        if all(col in data[0].columns for col in ["FullPath", "Class", "Vendor"]
        ):
            return tuple(df.rename(columns={
                "FullPath": "img", 
                "Class": "label", 
                "Vendor": "domain"
            }) for df in data)
        
    def _get_image(self, path: str):
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype('uint8')
        return image
    
    def _get_save_path(self):
        return Path(PROCESSED_DATA_DIR) / "kermany_npz"
    
    def _get_transform(self):
        return RemoveRegistrationArtifacts()
    
class FiveClassesDatasetSaver(DatasetSaver):
    def _get_dataset_name(self):
        return "fiveclasses"
    
    def _load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load raw data from CSV files.
        
        Returns:
            Tuple of train, validation, and test DataFrames
        """
        fiveclasses_dir = Path(RAW_DATA_DIR) / "5c"

        train_data = pd.read_csv(fiveclasses_dir / "Train_complete.csv")[["sample_path", "label_int", "Vendor"]]
        val_data = pd.read_csv(fiveclasses_dir / "Val_complete.csv")[["sample_path", "label_int", "Vendor"]]
        test_data = pd.read_csv(fiveclasses_dir / "Test_split_complete.csv")[["sample_path", "label_int", "Vendor"]]
        
        return train_data, val_data, test_data
    
    def _standardize_column_names(self, data):
        if all(col in data[0].columns for col in ["sample_path", "label_int", "Vendor"]
        ):
            return tuple(df.rename(columns={
                "sample_path": "img", 
                "label_int": "label", 
                "Vendor": "domain"
            }) for df in data)
        
    def _get_image(self, path: str):
        dicom_file = dicom.dcmread(path)

        # Check and force the Samples per Pixel if missing
        if 'SamplesPerPixel' not in dicom_file:
            dicom_file.SamplesPerPixel = 1
        
        # Handle missing PhotometricInterpretation
        if 'PhotometricInterpretation' not in dicom_file:
            dicom_file.PhotometricInterpretation = 'MONOCHROME2'
        
        # Get raw pixel array with error handling
        image = dicom_file.pixel_array
        num_channels = image.shape[0]
        middle_channel = num_channels // 2
        image = image[middle_channel]

        if 'RescaleSlope' in dicom_file and 'RescaleIntercept' in dicom_file:
            slope = image.RescaleSlope
            intercept = image.RescaleIntercept
            image = image * slope + intercept

        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        image = np.uint8(image)

        return image
    
    def _get_save_path(self):
        return Path(PROCESSED_DATA_DIR) / "fiveclasses_npz"
    
    def _get_transform(self):
        return lambda x: x


    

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
        path, label, domain = self.data.iloc[idx, 0], self.data.iloc[idx, 1], self.data.iloc[idx, 2]
        sample = np.load(path)["img"]
        sample = self.transform(sample)
        label = torch.tensor(label, dtype=torch.long)
        return {"img": sample, "label": label, "domain": domain, "idx": idx, "path": path}

    

class KermanyDataset:
    def __init__(self, sample_frac = 1.0):

        self.sample_frac = sample_frac

        self._save_dataset()
        data = self._load_from_npz()

        train_data, val_data, test_data = data
        self.train_data, self.eval_data = pd.concat([train_data, val_data]), test_data

    def get_loader(self, cfg, shuffle, split: DatasetSplit):
        dataset = self.make_dataset(split)
        return DataLoader(
            dataset,
            batch_size=cfg.env.batch_size,
            num_workers=cfg.env.num_workers,
            pin_memory=cfg.env.pin_memory,
            shuffle=shuffle
        )

    def make_dataset(self, split: DatasetSplit):
        if split == DatasetSplit.KERMANY_TRAIN:
            self.train_data = self._size_dependent_sampling(self.train_data, sample_frac=self.sample_frac)
            return FlexDataset(self.train_data)
        
        elif split == DatasetSplit.KERMANY_EVAL:
            self.eval_data = self._size_dependent_sampling(self.eval_data, sample_frac=self.sample_frac)
            return FlexDataset(self.eval_data)
        else:
            raise ValueError(f"Unknown split: {split}")

    def _size_dependent_sampling(self, data: pd.DataFrame, sample_frac: float) -> pd.DataFrame:

        num_samples = len(data) * sample_frac
        data = data.sample(64) if num_samples < 64 else data.sample(frac=sample_frac)
        return data

    def _load_from_npz(self) -> Tuple[pd.DataFrame, ...]:
        base_dir = Path(PROCESSED_DATA_DIR) / "kermany_npz"
        
        train_data = pd.read_csv(base_dir / "train.csv")
        val_data = pd.read_csv(base_dir / "val.csv")
        test_data = pd.read_csv(base_dir / "test.csv")
        
        return train_data, val_data, test_data

    def __len__(self) -> int:
        return len(self.train_data) + len(self.eval_data)
    
    def _get_k_images(self, k: int):
        return self.train_data.img.sample(k).apply(lambda x: np.load(x)["img"]).to_numpy().tolist()
    
    def _save_dataset(self):
        dataset_saver = KermanyDatasetSaver()
        if not dataset_saver.check_preprocessed_data_saved():
            print("Preprocessed data not found. Saving preprocessed data...")
            dataset_saver.save_dataset()


class FiveClassesForTraining:
    def __init__(self, sample_frac = 1.0):
        self.sample_frac = sample_frac

        self._save_dataset()
        train_data, _, test_data = self._load_from_npz()

        self.train_data = pd.concat([train_data, test_data])

    def get_loader(self, cfg, shuffle, split):
        dataset = self.make_dataset(split)

        return DataLoader(
            dataset,
            batch_size=cfg.env.batch_size,
            num_workers=cfg.env.num_workers,
            pin_memory=cfg.env.pin_memory,
            shuffle=shuffle
        )

    def kermanify(self, data):
        """
        Remove the label "GA" or 1 from the dataset
        Map the remaining labels according to this mapping:
        mapping = {0: 1, 2: 3, 3: 2, 4: 0}
        """
        mapping = {0: 1, 2: 3, 3: 2, 4: 0}
        
        result = data[data["label"] != 1].copy()
        result["label"] = result["label"].map(mapping)
        
        return result

    def make_dataset(self, split: DatasetSplit):
        if split == DatasetSplit.FIVECLASSES_TRAIN:
            sampled_data = self._size_dependent_sampling(self.train_data, sample_frac=self.sample_frac)
            kermanified_data = self.kermanify(sampled_data)
            return FlexDataset(kermanified_data)

        else:
            raise ValueError(f"Unknown split: {split}")

    def _size_dependent_sampling(self, data: pd.DataFrame, sample_frac: float) -> pd.DataFrame:
        num_samples = len(data) * sample_frac
        data = data.sample(64) if num_samples < 64 else data.sample(frac=sample_frac)
        return data

    def _load_from_npz(self) -> Tuple[pd.DataFrame, ...]:
        base_dir = Path(PROCESSED_DATA_DIR) / "fiveclasses_npz"

        train_data = pd.read_csv(base_dir / "train.csv")
        val_data = pd.read_csv(base_dir / "val.csv")
        test_data = pd.read_csv(base_dir / "test.csv")

        return train_data, val_data, test_data

    def _save_dataset(self):
        dataset_saver = FiveClassesDatasetSaver()
        if not dataset_saver.check_preprocessed_data_saved():
            print("Preprocessed data not found. Saving preprocessed data...")
            dataset_saver.save_dataset()

    def __len__(self) -> int:
        return len(self.train_data) + len(self.test_data)
    

class FiveClassesForEval:
    def __init__(self, sample_frac = 1.0):
        self.sample_frac = sample_frac

        self._save_dataset()
        _, val_data, _ = self._load_from_npz()

        self.test_data = val_data
        

    def get_loader(self, cfg, shuffle, split, domain=None):
        dataset = self.make_dataset(split, domain=domain)

        return DataLoader(
            dataset,
            batch_size=cfg.env.batch_size,
            num_workers=cfg.env.num_workers,
            pin_memory=cfg.env.pin_memory,
            shuffle=shuffle
        )
    
    def filter_domain(self, dataset, domain):
        if not domain:
            return dataset
        
        assert domain in dataset["domain"].unique(), f"Domain {domain} not found in dataset"
        return dataset[dataset["domain"] == domain]

    def kermanify(self, data):
        """
        Remove the label "GA" or 1 from the dataset
        Map the remaining labels according to this mapping:
        mapping = {0: 1, 2: 3, 3: 2, 4: 0}
        """
        mapping = {0: 1, 2: 3, 3: 2, 4: 0}
        
        result = data[data["label"] != 1].copy()
        result["label"] = result["label"].map(mapping)
        
        return result

    def make_dataset(self, split: DatasetSplit, domain=None):

        if split in [DatasetSplit.FC_SPECTRALIS_TEST, DatasetSplit.FC_CIRRUS_TEST]:
            filtered_data = self.filter_domain(self.test_data, domain=domain)
            kermanified_data = self.kermanify(filtered_data)
            sampled_data = self._size_dependent_sampling(kermanified_data, sample_frac=self.sample_frac)

            if sampled_data.empty:
                raise ValueError(f"No data found for domain {domain} in split {split}")
            
            return FlexDataset(sampled_data)

        else:
            raise ValueError(f"Unknown split: {split}")

    def _size_dependent_sampling(self, data: pd.DataFrame, sample_frac: float) -> pd.DataFrame:
        num_samples = len(data) * sample_frac
        data = data.sample(64) if num_samples < 64 else data.sample(frac=sample_frac)
        return data

    def _load_from_npz(self) -> Tuple[pd.DataFrame, ...]:
        base_dir = Path(PROCESSED_DATA_DIR) / "fiveclasses_npz"

        train_data = pd.read_csv(base_dir / "train.csv")
        val_data = pd.read_csv(base_dir / "val.csv")
        test_data = pd.read_csv(base_dir / "test.csv")

        return train_data, val_data, test_data

    def _save_dataset(self):
        dataset_saver = FiveClassesDatasetSaver()
        if not dataset_saver.check_preprocessed_data_saved():
            print("Preprocessed data not found. Saving preprocessed data...")
            dataset_saver.save_dataset()

    def __len__(self) -> int:
        return len(self.train_data) + len(self.test_data)
    


class FiveClassesDataset:
    def __init__(self, sample_frac = 1.0, fewshot_mode=False):
        
        self.sample_frac = sample_frac
        self.fewshot_mode = fewshot_mode

        self._save_dataset()
        data = self._load_from_npz()

        self.data = pd.concat(data)

        if self.fewshot_mode:
            self._exclude_fewshot_samples()

    def _exclude_fewshot_samples(self):

        """
        Exclude samples in the folder from the dataset.
        """

        fewshot_targets = list((Path.cwd() / "data" / "few_shot_targets").glob("*.npz"))
        replacement_path = Path.cwd() / "data" / "processed" / "fiveclasses_npz" / "train"
        fewshot_targets = [str(target.name) for target in fewshot_targets]

        fewshot_samples = [img for img in self.data["img"] if Path(img).name in fewshot_targets]
        if len(fewshot_samples) == 0:
            raise ValueError("No fewshot samples found in the dataset. Please check the fewshot targets directory.")
        
        self.data = self.data[~self.data["img"].isin(fewshot_targets)]
        print(f"Excluded {len(fewshot_samples)} fewshot samples from the dataset.")

    def get_loader(self, cfg, shuffle, domain=None):
        filtered_dataset = self.filter_domain(domain)
        sampled_dataset = self._size_dependent_sampling(filtered_dataset, sample_frac=self.sample_frac)
        kermanified_dataset = self.kermanify(sampled_dataset)
        wrapped_dataset = self.make_dataset(kermanified_dataset)
        
        return DataLoader(
            wrapped_dataset,
            batch_size=cfg.env.batch_size,
            num_workers=cfg.env.num_workers,
            pin_memory=cfg.env.pin_memory,
            shuffle=shuffle
        )

    def _size_dependent_sampling(self, data: pd.DataFrame, sample_frac: float) -> pd.DataFrame:
        num_samples = len(data) * sample_frac
        data = data.sample(64) if num_samples < 64 else data.sample(frac=sample_frac)
        return data
    
    def filter_domain(self, domain=None):
        if not domain:
            return self.data
    
        assert domain in self.data["domain"].unique(), f"Domain {domain} not found in dataset"
        return self.data[self.data["domain"] == domain]
    
    def kermanify(self, data):
        '''
        Remove the label "GA" or 1 from the dataset
        Map the remaining labels according to this mapping:
        mapping = {0: 1, 2: 3, 3: 2, 4: 0}
        '''
        mapping = {0: 1, 2: 3, 3: 2, 4: 0}
        
        result = data[data["label"] != 1].copy()
        result["label"] = result["label"].map(mapping)
        
        return result

    def make_dataset(self, dataset):
        return FlexDataset(dataset)

    def __len__(self) -> int:
        return len(self.data)

    def _get_k_images(self, k: int):
        return self.data.img.sample(k).apply(lambda x: np.load(x)["img"]).to_numpy().tolist()

    def _load_from_npz(self) -> Tuple[pd.DataFrame, ...]:
        base_dir = Path(PROCESSED_DATA_DIR) / "fiveclasses_npz"
        
        train_data = pd.read_csv(base_dir / "train.csv")
        val_data = pd.read_csv(base_dir / "val.csv")
        test_data = pd.read_csv(base_dir / "test.csv")
        
        return train_data, val_data, test_data
    
    def _save_dataset(self):
        dataset_saver = FiveClassesDatasetSaver()
        if not dataset_saver.check_preprocessed_data_saved():
            print("Preprocessed data not found. Saving preprocessed data...")
            dataset_saver.save_dataset()

    def sample(self, n: int, frac: float = None):
        return self.data.sample(n=n, frac=frac)
    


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

    print(len(KermanyDataset().make_dataset()))
    print(len(KermanyDataset().make_dataset('eval')))
    print(len(FiveClassesDataset().make_dataset()))