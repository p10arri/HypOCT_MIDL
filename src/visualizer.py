import os
import numpy as np
import torch
from typing import Optional, Dict, List, Sequence
from pathlib import Path
from loguru import logger

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix
import umap

from geoopt.manifolds import PoincareBall
from src.utils.enums import Space, NineClassesLabel

import warnings
# random seed fixed for UMAP reproducibility
warnings.filterwarnings("ignore", message="n_jobs value 1 overridden to 1 by setting random_state")

DATASET_COLORS = {"kermany": "tab:blue", "nineclasses": "tab:orange", "octdl": "tab:green"}

class Visualizer:
    def __init__(self, space: Space, encoder_variant: Optional[str] = None, hyp_c: float = 1.0, simsiam=False,
                 experiment: str = None, class_names: Optional[List[str]] = None):
        self.space = space
        # Names in model-output order: class_names[i] is the name of label i (defaults to nine-classes)
        self.class_names = [n.upper() for n in (class_names or NineClassesLabel.class_names())]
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
            r = np.linalg.norm(embs_2d, axis=1)
            zoom_radius = np.max(r)
            self._setup_circular_boundary(ax, radius=zoom_radius)
        elif self.space == Space.SPHERICAL:
            # Min-Max Normalization
            min_vals = embs_2d.min(axis=0, keepdims=True)
            max_vals = embs_2d.max(axis=0, keepdims=True)

            embs_2d = 2 * (embs_2d - min_vals) / (max_vals - min_vals + 1e-8) - 1
            # Scale max
            max_norms = np.max(np.linalg.norm(embs_2d, axis=1, keepdims=True))
            embs_2d = embs_2d / (max_norms + 1e-8) 
            self._setup_circular_boundary(ax)

        df_plot = pd.DataFrame({
            'x': embs_2d[:, 0], 'y': embs_2d[:, 1],
            'Label': self._label_names(labels)
        })

        sns.scatterplot(data=df_plot, x='x', y='y', hue='Label', palette='tab10', 
                        s=25, alpha=0.8, edgecolor='none', ax=ax)
        
        self._finalize_plot(ax, path, title)

    def plot_embeddings_amd_grouped(self, embs: np.ndarray, labels: np.ndarray, path: str, title: str = "AMD Grouped Projection"):
        embs_2d = self._prepare_2d_embeddings(embs)
        fig, ax = plt.subplots(figsize=(12, 10))
        
        if self.space == Space.HYPERBOLIC:
            # print("[DEBUG] max norm before proj:", np.linalg.norm(embs_2d, axis=1).max())
            embs_2d = self.project_to_poincare(embs_2d)
            # print("[DEBUG] max norm after proj:", np.linalg.norm(embs_disk, axis=1).max())
            r = np.linalg.norm(embs_2d, axis=1)
            zoom_radius = np.max(r)
            self._setup_circular_boundary(ax, radius=zoom_radius)

        elif self.space == Space.SPHERICAL:
            # Min-Max Normalization
            min_vals = embs_2d.min(axis=0, keepdims=True)
            max_vals = embs_2d.max(axis=0, keepdims=True)

            embs_2d = 2 * (embs_2d - min_vals) / (max_vals - min_vals + 1e-8) - 1
            
            # Scale max
            max_norms = np.max(np.linalg.norm(embs_2d, axis=1, keepdims=True))
            embs_2d = embs_2d / (max_norms + 1e-8) 
            self._setup_circular_boundary(ax)

        # Logic for AMD Merging (nine-classes only)
        original_names = self._label_names(labels)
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

    def _label_names(self, labels: np.ndarray) -> List[str]:
        return [self.class_names[int(l)] for l in np.asarray(labels).ravel()]

    def _setup_circular_boundary(self, ax, radius=1.0):
        boundary = plt.Circle(
                (0, 0),
                radius,
                color="gray",
                fill=False,
                linewidth=2,
                linestyle="--",
                zorder=0
            )
        ax.add_patch(boundary)
        
        limit = radius * 1.1
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect('equal')
        ax.axis("off")

    def _finalize_plot(self, ax, path, title, subtitle: Optional[str] = None, euclidean_axes: Optional[bool] = None):
        if subtitle is None:
            subtitle = {Space.HYPERBOLIC: "Poincare Disk", Space.SPHERICAL: "Spherical",
                        Space.EUCLIDEAN: "Euclidean"}.get(self.space, "")
        if euclidean_axes is None:
            euclidean_axes = self.space == Space.EUCLIDEAN
        ax.set_title(f"{title}\n[{self.experiment}] Space: {subtitle}", fontsize=14, fontweight='bold')
        if euclidean_axes:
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
        class_id_to_name = dict(enumerate(self.class_names))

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
        
        # Histogram
        ax = sns.barplot(data=df, x="Class", y="ROC AUC", hue="Experiment", dodge=True)
        
        # Add values on top of bars
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9, rotation=45)

        plt.title(f"{title}", fontsize=18, fontweight="bold")
        plt.ylabel("ROC AUC Score")
        plt.xlabel("Class")
        plt.ylim(0.0, 1.1)
        plt.xticks(rotation=25)
        plt.subplots_adjust(top=0.9)

        plt.legend(title="Experiment", bbox_to_anchor=(1.02, 1), loc="upper left")

        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches="tight", dpi=300)
        plt.close()
    
    def plot_tangent_embeddings(self, feats, labels, path, title="Tangent Space Projection"):
        """Tangent vectors at the origin (before expmap0), Euclidean UMAP."""
        embs_2d = feats if feats.shape[1] <= 2 else \
            umap.UMAP(n_components=2, metric='euclidean', random_state=42).fit_transform(feats)
        fig, ax = plt.subplots(figsize=(12, 10))
        df_plot = pd.DataFrame({'x': embs_2d[:, 0], 'y': embs_2d[:, 1], 'Label': self._label_names(labels)})
        sns.scatterplot(data=df_plot, x='x', y='y', hue='Label', palette='tab10',
                        s=25, alpha=0.8, edgecolor='none', ax=ax)
        self._finalize_plot(ax, path, title, subtitle="Euclidean (tangent space at the origin)", euclidean_axes=True)

    def plot_centroid_projection(self, points, centroids, path, highlight=(),
                                 title="Class centroids in the tangent space at the origin (PCA)"):
        fig, ax = plt.subplots(figsize=(13, 11))
        palette = iter(sns.color_palette("tab10", 10)[3:])
        def color(ds):
            if ds not in DATASET_COLORS:
                DATASET_COLORS[ds] = next(palette)
            return DATASET_COLORS[ds]

        for ds, p in points.items():                       # samples, faint
            ax.scatter(p[:, 0], p[:, 1], s=6, alpha=0.15, color=color(ds), edgecolor='none')

        for _, r in centroids.iterrows():                  # centroids as stars
            hl = r["label"] in highlight
            ax.scatter(r["x"], r["y"], marker='*', s=450 if hl else 180, color=color(r["dataset"]),
                    edgecolor='black' if hl else 'white', linewidth=1.5 if hl else 0.6, zorder=4)
            ax.annotate(r["label"] if hl else r["cls"], (r["x"], r["y"]), xytext=(6, 6),
                        textcoords='offset points', fontsize=11 if hl else 8,
                        fontweight='bold' if hl else 'normal', zorder=5)
            if hl:                                         # line centre -> compared centroid
                ax.plot([0, r["x"]], [0, r["y"]], linestyle='--', linewidth=1.2, color=color(r["dataset"]), zorder=3)

        ax.scatter([0], [0], marker='+', s=400, color='black', linewidth=2.5, zorder=6)   # centre

        rows = centroids.set_index("label")
        lines = [f"{lab}: {rows.loc[lab, 'rel_dist_center']:.3f}" for lab in highlight if lab in rows.index]
        if lines:
            ax.text(0.02, 0.02, "Distance centroid - centre\n(full dim., / mean sample distance)\n" + "\n".join(lines),
                    transform=ax.transAxes, fontsize=10, va='bottom', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        handles = [Line2D([], [], marker='o', linestyle='', color=color(ds), alpha=0.6, label=f"{ds.upper()} samples")
                for ds in points]
        handles += [Line2D([], [], marker='*', linestyle='', color='gray', markersize=14, label="class centroid"),
                    Line2D([], [], marker='*', linestyle='', color='gray', markeredgecolor='black',
                        markersize=18, label="compared centroid"),
                    Line2D([], [], marker='+', linestyle='', color='black', markersize=14, markeredgewidth=2,
                        label="projection centre")]
        ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc='upper left')
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
        ax.set_title(f"{title}\n[{self.experiment}]", fontsize=14, fontweight='bold')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches='tight', dpi=300)
        plt.close()