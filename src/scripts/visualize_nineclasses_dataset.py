import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import numpy as np

from HypOCT_MIDL.src.data.nineclasses_builder import FlexDataset, NineClassesDatasetLoader, VolumeFlexDataset, NineClasses3DDatasetLoader

PROJ_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJ_ROOT / "data" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

priority_class = "healthy" # Show this class always first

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
print("Number of samples in train dataset:", len(train_df))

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

# Priority class first
# unique_df['is_healthy'] = unique_df['label'].str.lower() == priority_class
# unique_df = unique_df.sort_values(by=['is_healthy', 'label_int'], ascending=[False, True]).drop(columns=['is_healthy'])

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


# ------------------------------
# Visualize 3D: Difference: Middle Slice vs. MIP
# ------------------------------

loader_3d = NineClasses3DDatasetLoader(
    batch_size=1,
    num_workers=2,
    )

train_ds_3d, _, _ = loader_3d.build_datasets()
train_df_3d = train_ds_3d.data

# Get unique FileSetId per class
target_ids = train_df_3d.groupby("label_int")["FileSetId"].first().values

# Filter to include all rows for that ID
unique_3d_df = train_df_3d[train_df_3d["FileSetId"].isin(target_ids)]

# Priority class first
# unique_3d_df['is_healthy'] = unique_3d_df['label'].str.lower() == priority_class
# unique_3d_df = unique_3d_df.sort_values(by=['is_healthy', 'label_int'], ascending=[False, True]).drop(columns=['is_healthy'])

unique_3d_dataset = VolumeFlexDataset(unique_3d_df)
num_classes = len(unique_3d_dataset)

cols = 3
rows = (num_classes + cols - 1) // cols
fig, axs = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
axs = axs.flatten()

for i in range(num_classes):
    sample = unique_3d_dataset[i]
    # Extract volume and ensure shape [D, H, W]
    # vol is typically [Slices, C, H, W] from the Dataset
    vol_tensor = sample["volume"]
    label_name = sample.get("label_name", f"Class {sample['label'].item()}")
    
    if vol_tensor.ndim == 4:
        vol = vol_tensor[:, 0, :, :].cpu().numpy().astype(np.float32) # [Slices, H, W]
    else:
        vol = vol_tensor.squeeze().cpu().numpy().astype(np.float32)

    # 2. DEBUG
    # print(f"Class {i} Volume Shape: {vol.shape}") 
    # Should be (Slices, 224, 224), NOT (224, 224, Slices)


    # 3D Calculation Logic 
    mid_idx = vol.shape[0] // 2
    mid_slice = vol[mid_idx]
    
    # Maximum Intensity Projection (MIP)
    mip = np.max(vol, axis=0)
    
    # Normalize
    mid_norm = (mid_slice - mid_slice.min()) / (mid_slice.max() - mid_slice.min() + 1e-8)
    mip_norm = (mip - mip.min()) / (mip.max() - mip.min() + 1e-8)
    
    # Volumetric Gain
    gain = np.clip(mip_norm - mid_norm, 0, 1)
    gain[gain < 0.2] = 0 # Denoising threshold
    
    # Create RGB Overlay
    # Gray base (Mid Slice) + Red highlights (Extra 3D context)
    r = np.clip(mid_norm + gain, 0, 1)
    g = mid_norm
    b = mid_norm
    
    rgb_overlay = np.stack([r, g, b], axis=-1)
    
    axs[i].imshow(rgb_overlay)
    axs[i].set_title(
        f"{label_name}\n({vol.shape[0]} slices)", 
        fontsize=11, fontweight='bold'
    )
    axs[i].axis("off")

# Hide unused axes
for j in range(num_classes, len(axs)):
    axs[j].axis("off")

plt.suptitle("3D Advantage: Volumetric Details (Red) vs. Middle Slice (Gray)", fontsize=18, y=0.98)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

save_path_diff = OUTPUT_DIR / "3d_context_difference.png"
plt.savefig(save_path_diff, dpi=300, bbox_inches='tight')
print(f"Saved Difference Map visualization to {save_path_diff}")
plt.show()