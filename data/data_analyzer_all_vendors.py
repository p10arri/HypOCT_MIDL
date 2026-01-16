import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
import sys


# Paths
OUT_DIR = "./data_analysis/all_vendors"
os.makedirs(OUT_DIR, exist_ok=True)

CSV_PATH = "data/.private/OPTIMA_15abr_all_vendors_central_bscans_nocompression_cnvtypes_filtered_9_classes_nodup.csv"

# Logging

LOG_PATH = os.path.join(OUT_DIR, "dataset_analysis_all_vendors.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout)  # remove if you want file-only
    ],
)

# Load dataset
df = pd.read_csv(CSV_PATH)

logging.info("Dataset loaded")
logging.info(df.head())
logging.info("-" * 60)

# Basic dataset stats
n_volumes = len(df)
n_patients = df["FileSetId"].nunique()
n_classes = df["label"].nunique()

logging.info(f"Total volumes        : {n_volumes}")
logging.info(f"Unique patients      : {n_patients}")
logging.info(f"Number of classes    : {n_classes}")
logging.info("-" * 60)

# Class distribution
class_counts = df["label"].value_counts().sort_index()
class_percent = 100 * class_counts / n_volumes

class_table = pd.DataFrame({
    "samples": class_counts,
    "percentage (%)": class_percent.round(2)
})

logging.info("Class distribution:")
logging.info(class_table)
logging.info("-" * 60)

# Dataset distribution
df["dataset_name"] = df["sample_path"].apply(lambda x: x.split("/")[3])
dataset_counts = df["dataset_name"].value_counts()
dataset_percent = 100 * dataset_counts / len(df)
dataset_dist = pd.DataFrame({
    "counts": dataset_counts,
    "percentage": dataset_percent.round(2)
})

logging.info(f"Dataset distribution (counts): \n {dataset_counts}")
logging.info(f"Dataset distribution (percentage %): \n {dataset_percent.round(2)}")

# ---- Plot: dataset distribution
plt.figure(figsize=(8,5))
dataset_counts.plot(kind="bar")
plt.xlabel("Dataset")
plt.ylabel("Number of volumes")
plt.title("Distribution of volumes per dataset")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "dataset_distribution.png"), dpi=300)
plt.close()

# ---- Plot: class distribution
plt.figure()
class_counts.plot(kind="bar")
plt.xlabel("Class")
plt.ylabel("Number of volumes")
plt.title("Class distribution")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "class_distribution.png"), dpi=300)
plt.close()

# Patients per class
patients_per_class = (
    df.groupby("label")["FileSetId"]
    .nunique()
    .sort_index()
)

logging.info("Patients per class:")
logging.info(patients_per_class)
logging.info("-" * 60)

# ---- Plot: patients per class
plt.figure()
patients_per_class.plot(kind="bar")
plt.xlabel("Class")
plt.ylabel("Number of patients")
plt.title("Patients per class")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "patients_per_class.png"), dpi=300)
plt.close()

# Slice statistics (n_frames)
slice_stats = {
    "min": df["n_frames"].min(),
    "max": df["n_frames"].max(),
    "mean": df["n_frames"].mean(),
    "median": df["n_frames"].median(),
    "std": df["n_frames"].std(),
}

logging.info("Slice statistics (n_frames):")
for k, v in slice_stats.items():
    logging.info(f"{k:>8}: {v:.2f}")
logging.info("-" * 60)

# ---- Plot: histogram of n_frames
plt.figure()
plt.hist(df["n_frames"], bins=30)
plt.xlabel("Number of slices per volume")
plt.ylabel("Frequency")
plt.title("Distribution of slices per volume")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "n_frames_histogram.png"), dpi=300)
plt.close()

# Slice stats per class
slice_per_class = (
    df.groupby("label")["n_frames"]
    .agg(["min", "max", "mean", "median", "std"])
    .round(2)
)

logging.info("Slice statistics per class:")
logging.info(slice_per_class)
logging.info("-" * 60)

# ---- Plot: boxplot of n_frames per class
plt.figure(figsize=(10, 5))
df.boxplot(column="n_frames", by="label", grid=False)
plt.xlabel("Class")
plt.ylabel("Number of slices")
plt.title("Slices per volume by class")
plt.suptitle("")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "n_frames_by_class_boxplot.png"), dpi=300)
plt.close()

# ---- Plot: mean n_frames per class
plt.figure()
slice_per_class["mean"].plot(kind="bar")
plt.xlabel("Class")
plt.ylabel("Mean number of slices")
plt.title("Mean slices per volume by class")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "mean_n_frames_by_class.png"), dpi=300)
plt.close()


# Sanity checks
logging.info("Sanity checks:")
logging.info(f"- Expected ~4766 volumes → found {n_volumes}")
logging.info(f"- Expected ~4711 patients → found {n_patients}")
logging.info(
    f"- Slice range expected [25, 261] → "
    f"found [{slice_stats['min']}, {slice_stats['max']}]"
)
logging.info(f"- Average slices expected ~81 → found {slice_stats['mean']:.2f}")

# Save tables
class_table.to_csv(os.path.join(OUT_DIR, "class_distribution.csv"))
slice_per_class.to_csv(os.path.join(OUT_DIR, "slice_stats_per_class.csv"))
dataset_dist.to_csv(os.path.join(OUT_DIR, "dataset_distribution.csv"))

logging.info(f"Saved outputs to: {OUT_DIR}")

