import os
import numpy as np
import torch
from typing import Optional, Dict
from pathlib import Path
from loguru import logger

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix
import umap

from geoopt.manifolds import PoincareBall
from src.utils.enums import Space, NineClassesLabel

import warnings
# random seed fixed for UMAP reproducibility
warnings.filterwarnings("ignore", message="n_jobs value 1 overridden to 1 by setting random_state")

class Visualizer:
    def __init__(self, space: Space, encoder_variant: Optional[str] = None, hyp_c: float = 1.0, simsiam=False, experiment: str = None):
        self.space = space
        self.encoder_variant = encoder_variant
        self.experiment = experiment if experiment else self._get_experiment_basename(simsiam)
        self.hyp_c = hyp_c
        
        # Initialize the manifold helper for Hyperbolic operations
        if self.space == Space.HYPERBOLIC:
            self.manifold = PoincareBall(c=self.hyp_c)
        else:
            self.manifold = None

    def _get_experiment_basename(self, is_simsiam: bool) -> str:
        prefix = "Simsiam" if is_simsiam else ""
        geo_map = {
            Space.HYPERBOLIC: "Hyp",
            Space.SPHERICAL: "Sph",
            Space.EUCLIDEAN: "Euc"
        }
        geo = geo_map.get(self.space, "")
        return f"{prefix}{geo}{self.encoder_variant or ''}"

    def project_to_poincare(self, embs_2d: np.ndarray) -> np.ndarray:
        """Correctly maps UMAP Hyperboloid output to Poincare Disk."""
        x, y = embs_2d[:, 0], embs_2d[:, 1]
        # z (time component) for the hyperboloid model: sum(x_i^2) - z^2 = -1/c
        z = np.sqrt(1/self.hyp_c + x**2 + y**2)
        
        # Projection formula: point = x_spatial / (1/sqrt(c) * z)
        denom = (1 / np.sqrt(self.hyp_c)) + z
        disk_x = x / denom
        disk_y = y / denom
        
        projected = np.stack([disk_x, disk_y], axis=1)
        
        # Safety clip (ensure points are within the radius R = 1/sqrt(c))
        max_radius = (1 - 1e-4) / np.sqrt(self.hyp_c)
        norms = np.linalg.norm(projected, axis=1, keepdims=True)
        factors = np.clip(max_radius / (norms + 1e-8), a_min=None, a_max=1.0)
        return projected * factors

    def _prepare_2d_embeddings(self, embs: np.ndarray) -> np.ndarray:
        """Helper to handle UMAP logic."""
        if embs.shape[1] <= 2:
            return embs
        if self.space == Space.HYPERBOLIC:
            reducer = umap.UMAP(
                n_components=2, 
                output_metric='hyperboloid', 
                n_neighbors=50, 
                min_dist=0.1, 
                random_state=42
            )
        elif self.space == Space.SPHERICAL:
            reducer = umap.UMAP(
                n_components=2, 
                metric='cosine', 
                n_neighbors=50, 
                min_dist=0.3, 
                densmap=True, 
                random_state=42
            )
        else:
            reducer = umap.UMAP(n_components=2, metric='euclidean', random_state=42)
            
        return reducer.fit_transform(embs)

    def plot_embeddings(self, embs: np.ndarray, labels: np.ndarray, path: str, title: str = "Embedding Projection"):
        embs_2d = self._prepare_2d_embeddings(embs)
        fig, ax = plt.subplots(figsize=(12, 10))
        
        if self.space == Space.HYPERBOLIC:
            embs_2d = self.project_to_poincare(embs_2d)
            self._setup_circular_boundary(ax, is_poincare=True)
        elif self.space == Space.SPHERICAL:
            norms = np.linalg.norm(embs_2d, axis=1, keepdims=True)
            embs_2d = embs_2d / (norms + 1e-8) # Project to unit circle boundary
            self._setup_circular_boundary(ax, is_poincare=False)

        class_names_list = NineClassesLabel.to_name(labels)
        df_plot = pd.DataFrame({
            'x': embs_2d[:, 0], 'y': embs_2d[:, 1],
            'Label': [name.upper() for name in class_names_list]
        })

        sns.scatterplot(data=df_plot, x='x', y='y', hue='Label', palette='tab10', 
                        s=25, alpha=0.8, edgecolor='none', ax=ax)
        
        self._finalize_plot(ax, path, title)

    def plot_embeddings_amd_grouped(self, embs: np.ndarray, labels: np.ndarray, path: str, title: str = "AMD Grouped Projection"):
        embs_2d = self._prepare_2d_embeddings(embs)
        fig, ax = plt.subplots(figsize=(12, 10))
        
        if self.space == Space.HYPERBOLIC:
            embs_2d = self.project_to_poincare(embs_2d)
            self._setup_circular_boundary(ax, is_poincare=True)
        elif self.space == Space.SPHERICAL:
            norms = np.linalg.norm(embs_2d, axis=1, keepdims=True)
            embs_2d = embs_2d / (norms + 1e-8)
            self._setup_circular_boundary(ax, is_poincare=False)

        # Logic for AMD Merging
        original_names = NineClassesLabel.to_name(labels)
        to_merge = ["CNV1", "CNV2", "CNV3", "GA", "IAMD"]
        new_names = ["AMD" if n.upper() in to_merge else n.upper() for n in original_names]

        df_plot = pd.DataFrame({
            'x': embs_2d[:, 0], 'y': embs_2d[:, 1],
            'Group': new_names,
            'Original': original_names
        })

        sns.scatterplot(data=df_plot, x='x', y='y', hue='Group', style='Original',
                        palette='tab10', s=30, alpha=0.8, edgecolor='none', ax=ax)
        
        self._finalize_plot(ax, path, title)

    def _setup_circular_boundary(self, ax, is_poincare: bool = False):
        # Boundary is at 1/sqrt(c) for Poincare, 1.0 for Spherical
        radius = 1.0 / np.sqrt(self.hyp_c) if is_poincare else 1.0
        color = 'black' if is_poincare else 'gray'
        
        boundary = plt.Circle((0, 0), radius, color=color, fill=False, linewidth=2, 
                              linestyle='-' if is_poincare else '--', zorder=0)
        ax.add_patch(boundary)
        
        limit = radius * 1.1
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect('equal')
        ax.axis("off")

    def _finalize_plot(self, ax, path, title):
        subtitle = {Space.HYPERBOLIC: "Poincare Disk", Space.SPHERICAL: "Spherical", 
                    Space.EUCLIDEAN: "Euclidean"}.get(self.space, "")
        ax.set_title(f"{title}\n[{self.experiment}] Space: {subtitle}", fontsize=14, fontweight='bold')
        
        if self.space == Space.EUCLIDEAN:
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.axis("on")
            
        ax.legend(title='Classes', bbox_to_anchor=(1.05, 1), loc='upper left')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches='tight', dpi=300)
        plt.close()

    def plot_confusion_matrix(self, cm_norm: np.ndarray, class_names: list, path: str):
        df_cm = pd.DataFrame(cm_norm, index=class_names, columns=class_names)
        plt.figure(figsize=(10, 8))
        sns.heatmap(df_cm, annot=True, fmt=".2f", cmap="Blues")
        plt.title(f"Normalized CM: {self.experiment}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches='tight', dpi=300)
        plt.close()

    def plot_roc_auc(self, experiment_results: Dict[str, Dict[str, float]], path: str, title: str = "Per-Class ROC AUC"):
        """
        Plots ROC AUC per class. Handles both single and multi-experiment dictionaries.
        """
        data_list = []
        class_id_to_name = {i: name.upper() for i, name in enumerate(NineClassesLabel.class_names())}

        for exp_name, metrics in experiment_results.items():
            for key, value in metrics.items():
                if "roc_auc_class_" in key:
                    class_id = int(key.split("_")[-1])
                    class_name = class_id_to_name.get(class_id, f"Class {class_id}")
                    data_list.append({
                        "Experiment": exp_name,
                        "Class": class_name,
                        "Class_ID": class_id,
                        "ROC AUC": value
                    })

        if not data_list:
            return

        df = pd.DataFrame(data_list).sort_values("Class_ID")
        plt.figure(figsize=(12, 6))
        sns.set_style("whitegrid")
        
        # Lineplot for connection, Scatterplot for markers
        sns.lineplot(data=df, x="Class", y="ROC AUC", hue="Experiment", marker=None, alpha=0.5, legend=False)
        ax = sns.scatterplot(data=df, x="Class", y="ROC AUC", hue="Experiment", style="Experiment", s=100, zorder=3)

        plt.title(f"{title}\n{self.space.name if len(experiment_results) == 1 else 'Comparison'}", fontsize=14, fontweight='bold')
        plt.ylim(0.45, 1.02)
        plt.xticks(rotation=45)
        plt.legend(title="Experiments", bbox_to_anchor=(1.05, 1), loc='upper left')
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches='tight', dpi=300)
        plt.close()