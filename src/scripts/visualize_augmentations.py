import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.data.augmentations import (
    NormalAugmentations, HeavyAugmentations, 
    OCTNormalAugmentations, OCTHeavyAugmentations, TestTransform
)
from src.data.dataset_builder import NineClassesDatasetLoader

PROJ_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJ_ROOT / "OPTIMA" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def denormalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """Reverses the ImageNet normalization for visualization."""
    # Clone to avoid modifying the original tensor in-place
    res = tensor.clone()
    for t, m, s in zip(res, mean, std):
        t.mul_(s).add_(m)
    return torch.clamp(res, 0, 1)

def visualize_augmentation_comparison(dataset, num_samples=4):
    """
    Plots a comparison of different augmentation modes for the same input images
    using the 2D NineClassesDataset.
    """
    transform_size = 224
    
    modes = {
        "Original (Test)": TestTransform(transform_size=transform_size),
        "Normal": NormalAugmentations(transform_size=transform_size),
        "Heavy": HeavyAugmentations(transform_size=transform_size),
        "OCT Normal": OCTNormalAugmentations(transform_size=transform_size),
        "OCT Heavy": OCTHeavyAugmentations(transform_size=transform_size)
    }

    fig, axes = plt.subplots(num_samples, len(modes), figsize=(18, 4 * num_samples))
    plt.subplots_adjust(wspace=0.1, hspace=0.3)

    for row in range(num_samples):
        # Get a random sample
        idx = np.random.randint(len(dataset))
        sample = dataset[idx]
        
        # Extract the image. 

        img_tensor = sample["img"] 

        raw_img = denormalize(img_tensor)
        raw_np = (raw_img * 255).byte().permute(1, 2, 0).cpu().numpy()

        if raw_np.shape[2] == 1:
            raw_np = raw_np.squeeze()

        for col, (name, aug_fn) in enumerate(modes.items()):
            # Apply the augmentation
            augmented = aug_fn(raw_np)
            
            # Handle two_views logic (SimSiam/Contrastive)
            if isinstance(augmented, tuple):
                augmented = augmented[0]
            
            # Prepare for plotting
            if torch.is_tensor(augmented):
                img_display = denormalize(augmented)
                img_plot = img_display.permute(1, 2, 0).cpu().numpy()
            else:
                img_plot = np.array(augmented)

            ax = axes[row, col]
            ax.imshow(img_plot)
            
            if row == 0:
                ax.set_title(name, fontsize=14, fontweight='bold')
            ax.axis('off')
            
            if col == 0:
                # Attempt to get label info; use label_int if label_name isn't present
                label = sample.get('label_name', f"Class {sample.get('label', 'N/A')}")
                ax.text(-25, 112, label, rotation=90, va='center', fontweight='bold', fontsize=12)

    plt.suptitle("2D OCT Augmentation Strategy Comparison", fontsize=20, y=1.02)
    
    save_path = OUTPUT_DIR / "augmentation_comparison.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"Comparison saved to {save_path}")
    plt.show()


loader = NineClassesDatasetLoader(
    batch_size=8,
    num_workers=2,
    pin_memory=True
)

train_ds, val_ds, test_ds = loader.build_datasets()

visualize_augmentation_comparison(train_ds, num_samples=4)