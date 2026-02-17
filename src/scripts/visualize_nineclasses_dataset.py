import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from src.data.dataset_builder import FlexDataset, NineClassesDatasetLoader

PROJ_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJ_ROOT / "OPTIMA" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------
# Load datasets using loader
# ------------------------------
loader = NineClassesDatasetLoader(
    batch_size=8,
    num_workers=2,
    pin_memory=True
)

train_loader, val_loader, test_loader = loader.build_dataloaders()
train_dataset = loader.train_dataset
train_df = train_dataset.data  # pandas DataFrame

print("Columns in CSV:", train_df.columns.tolist())
print("Number of samples:", len(train_df))

# Validate columns
required = {"img", "label", "label_int"}
missing = required - set(train_df.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}")

# ------------------------------
# Class summary
# ------------------------------
class_counts = (
    train_df
    .groupby(["label_int", "label"])
    .size()
    .reset_index(name="count")
    .sort_values("label_int")
)
print(class_counts.to_string(index=False))

num_classes = train_df["label_int"].nunique()
print(f"\nNumber of classes: {num_classes}")

# ------------------------------
# Visualize batch
# ------------------------------
batch = next(iter(train_loader))
imgs = batch["img"]              # [B, C, H, W]
labels = batch["label"]          # int
label_names = batch["label_name"]
paths = batch["path"]

fig, axs = plt.subplots(2, 4, figsize=(14, 7))
for i, ax in enumerate(axs.flatten()):
    img = imgs[i].squeeze().cpu()
    ax.imshow(img, cmap="gray")
    file_name = Path(paths[i]).name
    ax.set_title(
        f"{file_name}\nClass: {label_names[i]}\nClassID: {labels[i].item()}",
        fontsize=9
    )
    ax.axis("off")

plt.suptitle("NineClasses – Training Batch", fontsize=16)
plt.tight_layout()
save_path = OUTPUT_DIR / "batch_visualization.png"
plt.savefig(save_path, dpi=300)
print(f"\nSaved batch visualization to {save_path}")
plt.show()

# ------------------------------
# Visualize one sample per class
# ------------------------------
unique_df = (
    train_df
    .sort_values("label_int")
    .groupby("label_int", as_index=False)
    .first()
)
print("Samples per class:")
print(unique_df[["label_int", "label"]])

num_classes = len(unique_df)
unique_dataset = FlexDataset(unique_df)
unique_loader = DataLoader(
    unique_dataset,
    batch_size=num_classes,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

batch = next(iter(unique_loader))
imgs = batch["img"]
labels = batch["label"]
label_names = batch["label_name"]
paths = batch["path"]

cols = 3
rows = (num_classes + cols - 1) // cols
fig, axs = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
axs = axs.flatten()

for i in range(num_classes):
    img = imgs[i].squeeze().cpu()
    axs[i].imshow(img, cmap="gray")
    axs[i].set_title(f"{label_names[i]}\nClassID: {labels[i].item()}", fontsize=10)
    axs[i].axis("off")

# Hide unused axes
for j in range(num_classes, len(axs)):
    axs[j].axis("off")

plt.suptitle("NineClasses – One Sample Per Class", fontsize=16)
plt.tight_layout()
save_path = OUTPUT_DIR / "unique_classes.png"
plt.savefig(save_path, dpi=300)
print(f"\nSaved unique class visualization to {save_path}")
plt.show()
