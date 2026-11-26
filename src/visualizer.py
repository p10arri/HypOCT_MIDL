import os
import numpy as np
import torch
from typing import Optional, Dict, List, Sequence
from pathlib import Path
from loguru import logger

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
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

# Colour family of each dataset in the cross-dataset plots (one shade per class)
DATASET_CMAPS = {"kermany": "Blues", "nineclasses": "Oranges", "octdl": "Greens"}
# Marker of each dataset when several datasets share one plot
DATASET_MARKERS = {"kermany": "o", "nineclasses": "^", "octdl": "s"}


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

    def plot_tangent_embeddings(self, feats: np.ndarray, labels: np.ndarray, path: str,
                                title: str = "Tangent Space Projection"):
        """Tangent vectors at the origin (before expmap0), Euclidean UMAP."""
        if feats.shape[1] <= 2:
            embs_2d = feats
        else:
            embs_2d = umap.UMAP(n_components=2, metric='euclidean', random_state=42).fit_transform(feats)
        fig, ax = plt.subplots(figsize=(12, 10))

        df_plot = pd.DataFrame({
            'x': embs_2d[:, 0], 'y': embs_2d[:, 1],
            'Label': self._label_names(labels)
        })
        sns.scatterplot(data=df_plot, x='x', y='y', hue='Label', palette='tab10',
                        s=25, alpha=0.8, edgecolor='none', ax=ax)

        self._finalize_plot(ax, path, title, subtitle="Euclidean (backbone features)", euclidean_axes=True)

    @staticmethod
    def class_palette(labels_per_ds: Dict[str, List[str]]) -> Dict[str, tuple]:
        """One colour per class; all classes of a dataset share one colour family (shades)."""
        fallback = iter(["Purples", "Reds", "Greys"])
        palette = {}
        for ds, labels in labels_per_ds.items():
            cmap = plt.get_cmap(DATASET_CMAPS.get(ds) or next(fallback))
            shades = np.linspace(0.4, 0.95, len(labels)) if len(labels) > 1 else [0.7]
            for label, s in zip(labels, shades):
                palette[label] = cmap(s)
        return palette

    @staticmethod
    def distinct_palette(labels: List[str]) -> Dict[str, tuple]:
        """One clearly different colour per class (for plots of a single dataset)."""
        colors = sns.color_palette("tab10" if len(labels) <= 10 else "tab20", len(labels))
        return dict(zip(labels, colors))

    def plot_joint_projection(self, points: Dict[str, np.ndarray], labels: Dict[str, List[str]],
                              palette: Dict[str, tuple], path: str, title: str,
                              disk: bool = False, centroids: Optional[pd.DataFrame] = None):
        """Test samples of one or several datasets in one 2D projection, coloured by class.

        points     {dataset: (n, 2)} projected samples
        labels     {dataset: [class label of each sample]}, e.g. "KERMANY.CNV"
        palette    {class label: colour}; its order is the legend order
        disk       draw the Poincare disk boundary (embedding space) instead of PCA axes
        centroids  optional rows with dataset, label, cls, x, y: drawn as stars in the class colour
        With several datasets, each dataset gets its own marker shape.
        """
        several = len(points) > 1
        marker = lambda ds: DATASET_MARKERS.get(ds, "o") if several else "o"

        fig, ax = plt.subplots(figsize=(13, 11))
        if disk:
            radius = max(np.linalg.norm(p, axis=1).max() for p in points.values())
            self._setup_circular_boundary(ax, radius=radius)

        handles = []
        for ds, p in points.items():
            lab = np.asarray(labels[ds])
            for name in [n for n in palette if n in set(lab)]:   # legend order = palette order
                m = lab == name
                ax.scatter(p[m, 0], p[m, 1], s=22, alpha=0.5, marker=marker(ds), color=palette[name],
                           edgecolor='none', zorder=2)
                handles.append(Line2D([], [], marker=marker(ds), linestyle='', color=palette[name],
                                      markersize=8, label=name))

        if centroids is not None:
            for _, r in centroids.iterrows():
                col = palette[r["label"]]
                dark = tuple(0.6 * np.array(mcolors.to_rgb(col)))
                ax.scatter(r["x"], r["y"], marker='*', s=320, color=col, edgecolor=dark,
                           linewidth=1.0, zorder=4)
                ax.annotate(r["cls"], (r["x"], r["y"]), xytext=(6, 5), textcoords='offset points',
                            fontsize=9, color=dark, zorder=5,
                            path_effects=[pe.withStroke(linewidth=2.5, foreground='white')])
            handles.append(Line2D([], [], marker='*', linestyle='', color='gray', markeredgecolor='dimgray',
                                  markersize=14, label="class centroid"))
        if several:
            handles += [Line2D([], [], marker=marker(ds), linestyle='', color='gray', markersize=8,
                               label=f"{ds.upper()} samples") for ds in points]
        ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9, frameon=True)

        if not disk:
            ax.set_aspect('equal', adjustable='datalim')
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.set_xlabel("PC 1")
            ax.set_ylabel("PC 2")
        ax.set_title(f"{title}\n[{self.experiment}]", fontsize=14, fontweight='bold')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches='tight', dpi=300)
        plt.close()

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