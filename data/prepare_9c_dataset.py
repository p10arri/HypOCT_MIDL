import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from PIL import Image

CSV_PATH = "/data/.private/OPTIMA_6jun23_all.csv" 
OUT_DIR = "./OPTIMA-9C"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

# Use VRCPatId as the canonical patient ID
df["PatientId"] = df["VRCPatId"]

# Keep only relevant columns for analysis
cols_keep = [
    "volId", "bscanId", "Image", "PatientId", "Class", "StudyEye",
    "NrBScans", "DimX", "DimY", "DimZ", "ScanSpacing_mus"
]
df = df[cols_keep]

# Encode classes as integers for stratification
le = LabelEncoder()
df["label_idx"] = le.fit_transform(df["Class"])
class_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
print("Class mapping:", class_mapping)