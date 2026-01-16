import os
import sys
import logging
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
OUT_DIR = "./data_analysis/fulldataset"
os.makedirs(OUT_DIR, exist_ok=True)

CSV_PATH = "data/OPTIMA_6jun23_all.csv"

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
LOG_PATH = os.path.join(OUT_DIR, "dataset_analysis_fulldataset.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout),
    ],
)

# -----------------------------------------------------------------------------
# Load dataset
# -----------------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)

logging.info("Dataset loaded successfully")
logging.info(df.head())
logging.info("-" * 80)

# -----------------------------------------------------------------------------
# Basic dataset statistics
# -----------------------------------------------------------------------------
n_images = len(df)
n_patients = df["PatientId"].nunique()
n_volumes = df["volId"].nunique()
n_classes = df["Class"].nunique()

logging.info(f"Total images (B-scans) : {n_images}")
logging.info(f"Unique patients       : {n_patients}")
logging.info(f"Unique volumes        : {n_volumes}")
logging.info(f"Number of classes     : {n_classes}")
logging.info("-" * 80)

# -----------------------------------------------------------------------------
# Class distribution (image-level)
# -----------------------------------------------------------------------------
class_counts = df["Class"].value_counts().sort_index()
class_percent = 100 * class_counts / n_images

class_table = pd.DataFrame(
    {
        "samples": class_counts,
        "percentage (%)": class_percent.round(2),
    }
)

logging.info("Class distribution (image-level):")
logging.info(class_table)
logging.info("-" * 80)

# -----------------------------------------------------------------------------
# Dataset / site distribution
# -----------------------------------------------------------------------------
dataset_counts = df["Site"].value_counts()
dataset_percent = 100 * dataset_counts / n_images

dataset_dist = pd.DataFrame(
    {
        "samples": dataset_counts,
        "percentage (%)": dataset_percent.round(2),
    }
)

logging.info("Dataset (site) distribution:")
logging.info(dataset_dist)
logging.info("-" * 80)

# ---- Plot: dataset distribution
plt.figure(figsize=(8, 5))
dataset_counts.plot(kind="bar")
plt.xlabel("Site")
plt.ylabel("Number of images")
plt.title("Image distribution by site")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "site_distribution.png"), dpi=300)
plt.close()

# -----------------------------------------------------------------------------
# Volumes per class
# -----------------------------------------------------------------------------
volumes_per_class = (
    df.groupby("Class")["volId"]
    .nunique()
    .sort_index()
)

logging.info("Volumes per class:")
logging.info(volumes_per_class)
logging.info("-" * 80)

# ---- Plot: volumes per class
plt.figure()
volumes_per_class.plot(kind="bar")
plt.xlabel("Class")
plt.ylabel("Number of volumes")
plt.title("Volumes per class")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "volumes_per_class.png"), dpi=300)
plt.close()

# -----------------------------------------------------------------------------
# Patients per class
# -----------------------------------------------------------------------------
patients_per_class = (
    df.groupby("Class")["PatientId"]
    .nunique()
    .sort_index()
)

logging.info("Patients per class:")
logging.info(patients_per_class)
logging.info("-" * 80)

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

# -----------------------------------------------------------------------------
# B-scan (NrBScans) statistics
# -----------------------------------------------------------------------------
bscan_stats = {
    "min": df["NrBScans"].min(),
    "max": df["NrBScans"].max(),
    "mean": df["NrBScans"].mean(),
    "median": df["NrBScans"].median(),
    "std": df["NrBScans"].std(),
}

logging.info("B-scan statistics (NrBScans):")
for k, v in bscan_stats.items():
    logging.info(f"{k:>8}: {v:.2f}")
logging.info("-" * 80)

# ---- Plot: histogram of NrBScans
plt.figure()
plt.hist(df["NrBScans"], bins=30)
plt.xlabel("Number of B-scans per volume")
plt.ylabel("Frequency")
plt.title("Distribution of B-scans per volume")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "nr_bscans_histogram.png"), dpi=300)
plt.close()

# -----------------------------------------------------------------------------
# B-scan statistics per class
# -----------------------------------------------------------------------------
bscans_per_class = (
    df.groupby("Class")["NrBScans"]
    .agg(["min", "max", "mean", "median", "std"])
    .round(2)
)

logging.info("B-scan statistics per class:")
logging.info(bscans_per_class)
logging.info("-" * 80)

# ---- Plot: boxplot of NrBScans per class
plt.figure(figsize=(10, 5))
df.boxplot(column="NrBScans", by="Class", grid=False)
plt.xlabel("Class")
plt.ylabel("Number of B-scans")
plt.title("B-scans per volume by class")
plt.suptitle("")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "nr_bscans_by_class_boxplot.png"), dpi=300)
plt.close()

# -----------------------------------------------------------------------------
# Sanity checks
# -----------------------------------------------------------------------------
logging.info("Sanity checks:")
logging.info(f"- Total images           : {n_images}")
logging.info(f"- Unique volumes         : {n_volumes}")
logging.info(f"- Unique patients        : {n_patients}")
logging.info(
    f"- B-scan range           : "
    f"[{bscan_stats['min']}, {bscan_stats['max']}]"
)
logging.info(
    f"- Average B-scans/volume : {bscan_stats['mean']:.2f}"
)
logging.info("-" * 80)

# -----------------------------------------------------------------------------
# Save tables
# -----------------------------------------------------------------------------
class_table.to_csv(os.path.join(OUT_DIR, "class_distribution.csv"))
dataset_dist.to_csv(os.path.join(OUT_DIR, "site_distribution.csv"))
bscans_per_class.to_csv(os.path.join(OUT_DIR, "bscan_stats_per_class.csv"))

logging.info(f"All outputs saved to: {OUT_DIR}")
