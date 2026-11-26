"""Sanity checks for the cached tangent features and the class centroids.

    python check_centroids.py

For every cached tangent_features.npz:
  - share of tangent vectors clipped at clip_r (norm 2.3)
  - does the ball embedding equal expmap0(tangent) with the stored curvature? (max error)
  - curvature implied by the data (solves tanh(sqrt(c)*|u|)/sqrt(c) = |x|)
  - Frechet mean of the largest class: gradient norm at the solution (should be ~0)
"""
import glob

import numpy as np
import torch

from evaluate import ball_centroid
from src.utils.geoopt_plusplus_math import _logmap


def implied_curvature(u, r, lo=1e-4, hi=5.0, iters=60):
    """Curvature c with tanh(sqrt(c) u) / sqrt(c) = r (bisection, r decreases with c)."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if np.tanh(np.sqrt(mid) * u) / np.sqrt(mid) > r:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


for f in sorted(glob.glob("results/evaluation/plots/*/*/tangent_features.npz")):
    d = np.load(f)
    t, x, y, c = d["tangent"], d["embeddings"], d["labels"], float(d["curvature"])
    u, r = np.linalg.norm(t, axis=1), np.linalg.norm(x, axis=1)
    expected = np.tanh(np.sqrt(c) * u) / np.sqrt(c)
    i = int(np.argmax(u))
    c_data = implied_curvature(u[i], r[i])

    k_big = np.bincount(y).argmax()
    m = ball_centroid(x[y == k_big], c)
    xs = torch.as_tensor(x[y == k_big], dtype=torch.float64)
    mt = torch.as_tensor(m, dtype=torch.float64)
    grad = float(_logmap(mt.expand_as(xs), xs, torch.tensor(-c, dtype=torch.float64)).mean(0).norm())

    print(f"{f}\n  stored c={c:.4f}  implied c={c_data:.4f}  clipped={np.mean(np.isclose(u, u.max(), atol=1e-3)):.2%}"
          f"  max |x - expmap0(t)|={np.abs(r - expected).max():.2e}  Frechet grad={grad:.1e}")