import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
import random
from src.data.augmentations import (
    NormalAugmentations, HeavyAugmentations, 
    OCTNormalAugmentations, OCTHeavyAugmentations, TestTransform
)
from HypOCT_MIDL.src.data.nineclasses_builder import NineClassesDatasetLoader
from src.utils.enums import NineClassesLabel

PROJ_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJ_ROOT / "config" / "augmentations" / "variants"
OUTPUT_DIR = PROJ_ROOT / "data" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Ordered map folder names to Class objects
AUG_CLASS_MAP = {
    "normal": NormalAugmentations,
    "oct_normal": OCTNormalAugmentations,
    "heavy": HeavyAugmentations,
    "oct_heavy": OCTHeavyAugmentations
}
INTENSITY_ORDER = ["light", "medium", "strong", "heavy", "superheavy", "megaheavy"]

def denormalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """Reverses the ImageNet normalization for visualization."""
    res = tensor.clone()
    for t, m, s in zip(res, mean, std):
        t.mul_(s).add_(m)
    return torch.clamp(res, 0, 1)

def get_all_variants():
    """Parses the config directory to build a list of initialized augmentation objects."""
    variant_modes = [("Original", TestTransform(image_size=224))]
    
    if not CONFIG_DIR.exists():
        print(f"⚠️ Warning: Config directory {CONFIG_DIR} not found.")
        return variant_modes
    
    for aug_type_dir in CONFIG_DIR.iterdir():
        if not aug_type_dir.is_dir():
            continue
            
        aug_type = aug_type_dir.name
        aug_class = AUG_CLASS_MAP.get(aug_type)
        
        if not aug_class:
            print(f"⚠️ Skipping {aug_type}: No class mapping found.")
            continue

        for yaml_file in aug_type_dir.glob("*.yaml"):
            try:
                with open(yaml_file, 'r') as f:
                    config_data = yaml.safe_load(f) or {}
                params = config_data.get("parameters", config_data).copy()
                params["image_size"] = 224 # override the data.image_size value

                variant_name = f"{config_data['_transform_class_']}_{config_data['variant']}"

                instance = aug_class(**params)
                variant_modes.append((variant_name, instance))

            except Exception as e:
                print(f"❌ Error loading YAML {yaml_file.name}: {e}")
            
    return variant_modes

def get_grouped_variants():
    """Returns a dict mapping augmentation type to a list of (variant_name, instance, col_title)."""
    grouped_modes = {"original": [("Original", TestTransform(image_size=224), "ORIGINAL")]}
    
    for aug_type in AUG_CLASS_MAP.keys():
        aug_dir = CONFIG_DIR / aug_type
        if not aug_dir.exists(): continue
        
        grouped_modes[aug_type] = []
        aug_class = AUG_CLASS_MAP[aug_type]

        # Get all YAML files and map them by stem
        yaml_map = {f.stem: f for f in aug_dir.glob("*.yaml")}
        
        # Determine the order: defined intensity first, then any outliers
        sorted_keys = [k for k in INTENSITY_ORDER if k in yaml_map]
        sorted_keys += [k for k in yaml_map.keys() if k not in INTENSITY_ORDER]

        for key in sorted_keys:
            yaml_file = yaml_map[key]
            try:
                with open(yaml_file, 'r') as f:
                    config_data = yaml.safe_load(f) or {}
                
                params = config_data.get("parameters", {}).copy()
                params["image_size"] = 224 
                
                variant_label = config_data.get('variant', key)
                column_title = config_data.get('_transform_class_', aug_type.upper())
                
                grouped_modes[aug_type].append((variant_label, aug_class(**params), column_title))
            except Exception as e:
                print(f"Error loading {yaml_file.name}: {e}")
                
    return grouped_modes

def visualize_per_class(dataset, num_classes=5):
    grouped_modes = get_grouped_variants()
    max_variants = max(len(v) for v in grouped_modes.values())
    aug_categories = list(grouped_modes.keys())
    
    # Select unique classes present in the dataset
    present_labels = np.unique([item['label'] for item in dataset])
    selected_classes = random.sample(list(present_labels), min(num_classes, len(present_labels)))

    for cls_id in selected_classes:
        # Get class name
        try:
            class_name = NineClassesLabel(cls_id).name
        except:
            class_name = f"Class_{cls_id}"

        # Get one random sample for this class
        class_indices = [i for i, item in enumerate(dataset) if item['label'] == cls_id]
        if not class_indices:
            continue
        
        img_idx = random.choice(class_indices)
        sample = dataset[img_idx]
        raw_np = (denormalize(sample["img"]) * 255).byte().permute(1, 2, 0).cpu().numpy()

        fig = plt.figure(figsize=(4 * len(aug_categories), 3.2 * max_variants))
        gs = fig.add_gridspec(1, len(aug_categories), hspace=0.05, wspace=0.15)

        for c_idx, cat_name in enumerate(aug_categories):
            variants_info = grouped_modes[cat_name] # List of (label, instance, col_title)
            inner_gs = gs[0, c_idx].subgridspec(max_variants, 1, hspace=0.08)
            
            for v_idx, (v_label, aug_fn, col_title) in enumerate(variants_info):
                ax = fig.add_subplot(inner_gs[v_idx, 0])
                
                try:
                    augmented = aug_fn(raw_np)
                    if isinstance(augmented, tuple): 
                        augmented = augmented[0]
                    
                    img_plot = denormalize(augmented).permute(1, 2, 0).cpu().numpy() if torch.is_tensor(augmented) else np.array(augmented)
                    
                    ax.imshow(img_plot)
                    ax.set_axis_off()

                    # Header: Use the _transform_class_ extracted from YAML
                    if v_idx == 0:
                        display_header = class_name if cat_name == "original" else col_title.replace("_", " ")
                        ax.set_title(display_header, fontsize=14, fontweight='bold', pad=10)
                    
                    # Variant Label (inside image)
                    ax.text(5, 15, v_label, color='white', backgroundcolor='black', fontsize=8, weight='bold')
                except Exception as e:
                    print(f"Error transforming {class_name} with {v_label}: {e}")

        #  TITLING & SPACING
        plt.suptitle(f"Augmentation Variants Analysis for {class_name} class", 
                     fontsize=18, y=0.94, fontweight='bold')
        
        # Pull the plots up to eliminate  white gap
        plt.subplots_adjust(top=0.88)
        
        save_name = f"augmentation_variants_{class_name.lower()}.png"
        save_path = OUTPUT_DIR / save_name
        
        plt.savefig(save_path, bbox_inches='tight', dpi=120)
        plt.close(fig) 
        print(f"✅ Success: Plot saved for {class_name} to {save_path}")


if __name__ == "__main__":
    loader = NineClassesDatasetLoader(batch_size=1, num_workers=1)
    
    print("🔄 Building datasets and loading YAML configs...")
    train_ds, _, _ = loader.build_datasets()
    
    num_to_generate = 5
    visualize_per_class(train_ds, num_classes=num_to_generate)
    
    print(f"\n✨ All set! Check the output directory for your plots: {OUTPUT_DIR}")