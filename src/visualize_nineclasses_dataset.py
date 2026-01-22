import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from dataset_builder_9C_v1 import FlexDataset

PROJ_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJ_ROOT / "OPTIMA" / "processed" / "nineclasses"
OUTPUT_DIR = PROJ_ROOT / "OPTIMA" / "visualizations"

# Ensure output folder exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = PROCESSED_DIR / "train" / "data.csv"

# Load CSV into DataFrame
train_df = pd.read_csv(TRAIN_CSV)

# Create dataset
dataset = FlexDataset(train_df)

def collate_convert(batch):
    # Convert each sample["img"] to a tensor
    for b in batch:
        b["img"] = torch.tensor(b["img"], dtype=torch.float32)
        # optionally scale 0-255 → 0-1
        b["img"] /= 255.0
    return torch.utils.data._utils.collate.default_collate(batch)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    num_workers=2,
    collate_fn=collate_convert
)

# DataLoader
loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

# Visualize a batch
batch = next(iter(loader))
imgs = batch["img"]      # [B, C, H, W]
labels = batch["label"]
paths = batch["path"] 

# Create figure
fig, axs = plt.subplots(2, 4, figsize=(12, 6))

for i, ax in enumerate(axs.flatten()):
    ax.imshow(imgs[i].squeeze().cpu(), cmap="gray")
    # Extract file name from path for reference
    file_name = Path(paths[i]).name
    ax.set_title(f"{file_name}\nLabel: {labels[i]}")
    ax.axis("off")

plt.tight_layout()

# Save the figure
save_path = OUTPUT_DIR / "batch_visualization.png"
plt.savefig(save_path, dpi=300)
print(f"Saved batch visualization to {save_path}")

# Optionally display as well
plt.show()
