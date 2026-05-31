"""Plot helpers for horizon sweep heatmaps (boundary overlay and colormap)."""

from __future__ import annotations

import numpy as np
from matplotlib import colors
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter


def truncated_cmap(name: str, minval: float = 0.0, maxval: float = 1.0):
    """Return a matplotlib colormap truncated to [minval, maxval] of the original."""
    base = plt.get_cmap(name)
    return colors.LinearSegmentedColormap.from_list(
        f"{name}_trunc",
        base(np.linspace(minval, maxval, 256)),
    )


def extract_boundary_polygon(
    mat,
    smoothing_sigma: float = 1.0,
    threshold_ratio: float = 0.25,
    use_binary_mask: bool = False,
):
    """
    Rough boundary of high-loss region for optional contour overlay.
    Returns dict with 'polygon' (N,2) row= y_idx, col= x_idx) or None if unavailable.
    """
    arr = np.array(mat, dtype=float)
    if arr.size == 0 or not np.any(np.isfinite(arr)):
        return None
    filled = np.nan_to_num(arr, nan=np.nanmin(arr))
    smooth = gaussian_filter(filled, sigma=smoothing_sigma) if smoothing_sigma > 0 else filled
    thresh = np.nanmin(smooth) + threshold_ratio * (np.nanmax(smooth) - np.nanmin(smooth))
    mask = smooth >= thresh
    if not np.any(mask):
        return None
    # Simple hull: perimeter of largest connected component via contour find approximation
    try:
        import matplotlib.pyplot as _plt

        fig, ax = _plt.subplots()
        cs = ax.contour(mask.astype(float), levels=[0.5])
        _plt.close(fig)
        if not cs.allsegs or not cs.allsegs[0]:
            return None
        seg = max(cs.allsegs[0], key=len)
        poly = np.array(seg)  # x, y in axis coords
        if poly.shape[0] < 3:
            return None
        # convert to matrix indices (row=y, col=x)
        polygon = np.column_stack([poly[:, 1], poly[:, 0]])
        start_point = tuple(polygon[0])
        return {"polygon": polygon, "start_point": start_point}
    except Exception:
        return None
