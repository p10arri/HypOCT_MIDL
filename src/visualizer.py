import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np

from src.utils.enums import Space
class EmbeddingVisualizer:
    def __init__(self, space: Space, hyp_c: float = 1.0):
        self.space = space
        self.hyp_c = hyp_c

    def plot_embeddings(self, embs: np.ndarray, labels: np.ndarray, path: str, title: str = "Embedding Projection"):
        """Main plotting entry point."""
        # Dimension reduction to 2D
        if embs.shape[1] > 2:
            reducer = PCA(n_components=2)
            embs_2d = reducer.fit_transform(embs)
        else:
            embs_2d = embs

        fig, ax = plt.subplots(figsize=(10, 10))
        
        if self.space == Space.HYPERBOLIC:
            self._setup_poincare_disk(ax)
            # Map to disk: x = x / sqrt(c)
            scale = 1.0 / np.sqrt(self.hyp_c)
            # Ensure points are strictly inside the disk for visualization
            norms = np.linalg.norm(embs_2d, axis=1, keepdims=True)
            embs_2d = embs_2d * (np.tanh(norms) / (norms + 1e-7)) * scale

        scatter = ax.scatter(embs_2d[:, 0], embs_2d[:, 1], c=labels, 
                            cmap='tab10', s=15, alpha=0.7, edgecolors='none')
        
        ax.set_title(f"{title} ({self.space.name})")
        plt.colorbar(scatter, ax=ax, label='Class Label')
        
        if self.space != Space.HYPERBOLIC:
            ax.grid(True, linestyle='--', alpha=0.6)

        plt.savefig(path, bbox_inches='tight', dpi=300)
        plt.close()

    def _setup_poincare_disk(self, ax):
        """Draws the boundary of the Poincaré disk."""
        boundary = plt.Circle((0, 0), 1.0 / np.sqrt(self.hyp_c), 
                              color='black', fill=False, linewidth=2, linestyle='-')
        ax.add_patch(boundary)
        limit = 1.1 / np.sqrt(self.hyp_c)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect('equal')