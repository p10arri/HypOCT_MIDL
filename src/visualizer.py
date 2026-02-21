
import os
import numpy as np

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix

import umap

from src.utils.enums import Space

class EmbeddingVisualizer:
    def __init__(self, space: Space, hyp_c: float = 1.0):
        self.space = space
        self.hyp_c = hyp_c

    def plot_embeddings(self, embs: np.ndarray, labels: np.ndarray, path: str, title: str = "Embedding Projection"):
        """Main plotting entry point with support for Hyperbolic UMAP."""
        # Dimension reduction
        if embs.shape[1] > 2:
            if self.space == Space.HYPERBOLIC:
                # Use the specialized hyperboloid metric from old code
                reducer = umap.UMAP(n_components=2, output_metric='hyperboloid', random_state=1337)
            else:
                reducer = umap.UMAP(n_components=2, random_state=1337)
            
            embs_2d = reducer.fit_transform(embs)
        else:
            embs_2d = embs

        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Projections
        if self.space == Space.HYPERBOLIC:
            # Apply the Hyperboloid to Poincare mapping from old code
            # z = sqrt(1 + x^2 + y^2)
            # disk_x = x / (1 + z)
            embs_2d = self._project_hyperboloid_to_poincare(embs_2d)
            self._setup_poincare_disk(ax)
        
        elif self.space == Space.SPHERICAL:
            # Visualize on normalized unit circle for spherical
            norms = np.linalg.norm(embs_2d, axis=1, keepdims=True)
            embs_2d = embs_2d / (norms + 1e-7)

        # Render plot
        scatter = ax.scatter(embs_2d[:, 0], embs_2d[:, 1], c=labels, 
                            cmap='tab10', s=15, alpha=0.7, edgecolors='none')
        
        ax.set_title(f"{title}\n({self.space.name} Space)", fontsize=14, fontweight='bold')
        
        if self.space != Space.HYPERBOLIC:
            ax.grid(True, linestyle='--', alpha=0.6)
        else:
            ax.axis("off") 

        # Add colorbar for class identification
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Class Label')

        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches='tight', dpi=300)
        plt.close()

    def _project_hyperboloid_to_poincare(self, embs_2d: np.ndarray) -> np.ndarray:
        """
        Implements the math from the old code:
        Maps points from the Hyperboloid model to the Poincare Disk.
        """
        x, y = embs_2d[:, 0], embs_2d[:, 1]
        # In the hyperboloid model, z is constrained by z^2 - x^2 - y^2 = 1
        z = np.sqrt(1 + x**2 + y**2)
        
        disk_x = x / (1 + z)
        disk_y = y / (1 + z)
        
        return np.stack([disk_x, disk_y], axis=1)

    def _setup_poincare_disk(self, ax):
        """Draws the boundary of the Poincaré disk (Unit Circle)."""
        # The boundary in the Poincare disk is always 1.0 in standard mapping
        boundary = plt.Circle((0, 0), 1.0, color='black', fill=False, 
                             linewidth=2, linestyle='-', zorder=10)
        ax.add_patch(boundary)
        
        limit = 1.1
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect('equal')

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, class_names: list, path: str):
        """Plots a normalized confusion matrix heatmap."""
        cm = confusion_matrix(y_true, y_pred)
        # Normalize by row (true labels)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        df_cm = pd.DataFrame(cm_norm, index=class_names, columns=class_names)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(df_cm, annot=True, fmt=".2f", cmap="Blues", cbar=True)
        plt.title(f"Normalized Confusion Matrix\n({self.space.name})", fontsize=14, fontweight='bold')
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches='tight', dpi=300)
        plt.close()

    def plot_interclass_distances(self, embs: np.ndarray, labels: np.ndarray, class_names: list, path: str):
        """
        Plots a heatmap of average distances between classes.
        Uses the distance metric appropriate for the geometry.
        """
        n_classes = len(class_names)
        dist_matrix = np.zeros((n_classes, n_classes))
        
        # Pre-calculate centroids or handle distance-to-all for classes
        for i in range(n_classes):
            for j in range(n_classes):
                mask_i = (labels == i)
                mask_j = (labels == j)
                
                if not any(mask_i) or not any(mask_j):
                    continue
                
                # Representative distance: mean distance between all pairs or centroids
                # For efficiency in high-D, we use the distance between class centroids
                c_i = embs[mask_i].mean(axis=0)
                c_j = embs[mask_j].mean(axis=0)
                
                if self.space == Space.HYPERBOLIC:
                    dist_matrix[i, j] = self._poincare_distance(c_i, c_j)
                else:
                    dist_matrix[i, j] = np.linalg.norm(c_i - c_j)

        df_dist = pd.DataFrame(dist_matrix, index=class_names, columns=class_names)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(df_dist, annot=True, fmt=".2f", cmap="YlOrRd", cbar=True)
        plt.title(f"Average Inter-Class Distances\n({self.space.name})", fontsize=14, fontweight='bold')
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches='tight', dpi=300)
        plt.close()

    def _poincare_distance(self, u: np.ndarray, v: np.ndarray) -> float:
        """Helper to calculate hyperbolic distance between two points."""
        sq_dist = np.sum((u - v)**2)
        u_norm = np.sum(u**2)
        v_norm = np.sum(v**2)
        
        # Hyperbolic distance formula for Poincare Disk (c=1.0)
        arg = 1 + 2 * sq_dist / ((1 - u_norm) * (1 - v_norm) + 1e-7)
        return np.arccosh(np.clip(arg, 1.0, 1e7))