import os
import sys
import logging
import pandas as pd
import matplotlib.pyplot as plt


# CONFIG
DATA_DIR = "OPTIMA/processed/nineclasses"

SPLITS = {
    "train": "train.csv",
    "val": "val.csv",
    "test": "test.csv"
}

FULL_DATASET_PATH = "src/.private/OPTIMA_15abr_all_vendors.csv"


OUT_DIR = "./OPTIMA/analysis"
os.makedirs(OUT_DIR, exist_ok=True)


LOG_PATH = os.path.join(OUT_DIR, "dataset_analysis.log")


# LOGGING
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout),
    ],
)

logger = logging.getLogger(__name__)



def load_split(name, path):
    logger.info(f"Loading {name}: {path}")
    df = pd.read_csv(path)
    logger.info(f"{name} samples: {len(df)}")
    return df

def load_full_dataset(path):
    logger.info(f"Loading FULL dataset: {path}")
    df = pd.read_csv(path)
    logger.info(f"Full dataset samples: {len(df)}")
    return df

def analyze_basic(df, name):
    """Basic dataset statistics"""

    logger.info(f"--- {name.upper()} : BASIC STATS ---")

    n_samples = len(df)
    n_patients = df["FileSetId"].nunique()
    n_classes = df["label"].nunique()

    logger.info(f"Samples   : {n_samples}")
    logger.info(f"Patients  : {n_patients}")
    logger.info(f"Classes   : {n_classes}")

    return {
        "samples": n_samples,
        "patients": n_patients,
        "classes": n_classes
    }


def analyze_classes(df, name):
    """Class distribution"""

    logger.info(f"--- {name.upper()} : CLASS DISTRIBUTION ---")

    counts = df["label"].value_counts().sort_index()
    percent = 100 * counts / len(df)

    table = pd.DataFrame({
        "samples": counts,
        "percentage": percent.round(2)
    })

    logger.info(f"\n{table}")

    # Save
    table.to_csv(
        os.path.join(OUT_DIR, f"{name}_class_distribution.csv")
    )

    # Plot
    plt.figure()
    counts.plot(kind="bar")
    plt.title(f"{name.capitalize()} - Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Samples")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUT_DIR, f"{name}_class_distribution.png"),
        dpi=300
    )
    plt.close()

    return table


def analyze_patients(df, name):
    """Patients per class"""

    logger.info(f"--- {name.upper()} : PATIENTS PER CLASS ---")

    patients = (
        df.groupby("label")["FileSetId"]
        .nunique()
        .sort_index()
    )

    logger.info(f"\n{patients}")

    patients.to_csv(
        os.path.join(OUT_DIR, f"{name}_patients_per_class.csv")
    )

    # Plot
    plt.figure()
    patients.plot(kind="bar")
    plt.title(f"{name.capitalize()} - Patients per Class")
    plt.xlabel("Class")
    plt.ylabel("Patients")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUT_DIR, f"{name}_patients_per_class.png"),
        dpi=300
    )
    plt.close()

    return patients


def analyze_slices(df, name):
    """n_frames statistics"""

    logger.info(f"--- {name.upper()} : SLICE STATS ---")

    stats = {
        "min": df["n_frames"].min(),
        "max": df["n_frames"].max(),
        "mean": df["n_frames"].mean(),
        "median": df["n_frames"].median(),
        "std": df["n_frames"].std()
    }

    for k, v in stats.items():
        logger.info(f"{k:>8}: {v:.2f}")

    # Histogram
    plt.figure()
    plt.hist(df["n_frames"], bins=30)
    plt.title(f"{name.capitalize()} - Slice Distribution")
    plt.xlabel("Slices")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUT_DIR, f"{name}_n_frames_hist.png"),
        dpi=300
    )
    plt.close()

    # Per-class stats
    per_class = (
        df.groupby("label")["n_frames"]
        .agg(["min", "max", "mean", "median", "std"])
        .round(2)
    )

    logger.info("\nSlice stats per class:")
    logger.info(f"\n{per_class}")

    per_class.to_csv(
        os.path.join(OUT_DIR, f"{name}_slice_stats_per_class.csv")
    )

    # Boxplot
    plt.figure(figsize=(10, 5))
    df.boxplot(column="n_frames", by="label", grid=False)
    plt.title(f"{name.capitalize()} - Slices by Class")
    plt.suptitle("")
    plt.xlabel("Class")
    plt.ylabel("Slices")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUT_DIR, f"{name}_n_frames_boxplot.png"),
        dpi=300
    )
    plt.close()

    return stats, per_class




def analyze_split(name, path):

    logger.info("=" * 70)
    logger.info(f"ANALYZING {name.upper()}")
    logger.info("=" * 70)

    df = load_split(name, path)
    analyze_basic(df, name)
    analyze_classes(df, name)
    analyze_patients(df, name)
    analyze_slices(df, name)

    logger.info(f"Finished {name}\n")


def main():
    logger.info("Starting dataset analysis")

    # Analyze splits
    for name, file in SPLITS.items():
        path = os.path.join(DATA_DIR, file)
        if not os.path.exists(path):
            logger.error(f"Missing file: {path}")
            continue
        analyze_split(name, path)

    # Analyze full dataset
    logger.info("=" * 70)
    logger.info("ANALYZING FULL DATASET")
    logger.info("=" * 70)

    if os.path.exists(FULL_DATASET_PATH):
        df_full = load_full_dataset(FULL_DATASET_PATH)
        analyze_basic(df_full, "full")
        analyze_classes(df_full, "full")
        analyze_patients(df_full, "full")
        analyze_slices(df_full, "full")

        logger.info("Finished full dataset")

    else:
        logger.error(f"Full dataset not found: {FULL_DATASET_PATH}")

    logger.info("All analyses completed")
    logger.info(f"Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
