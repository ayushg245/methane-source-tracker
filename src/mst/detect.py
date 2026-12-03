"""v1 plume detection on an MBMP map: robust threshold plus connected components.

A plume is a connected group of pixels whose MBMP signal is well below the local
background (methane dims band 12) and which touches the candidate source point.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def robust_stats(x: np.ndarray) -> tuple[float, float]:
    v = x[np.isfinite(x)]
    med = float(np.median(v))
    return med, float(1.4826 * np.median(np.abs(v - med)))


def plume_component(dr: np.ndarray, row: int, col: int, k: float = 2.5,
                    touch_px: int = 5) -> tuple[int, np.ndarray]:
    """Size (pixels) of the largest below-threshold component within `touch_px` of (row, col), and its mask."""
    med, sig = robust_stats(dr)
    below = np.nan_to_num(dr, nan=0.0) < med - k * sig
    below = ndimage.binary_opening(below, structure=np.ones((2, 2)))
    lab, n = ndimage.label(below, structure=np.ones((3, 3)))
    if n == 0:
        return 0, np.zeros_like(below)
    r0, r1 = max(0, row - touch_px), min(dr.shape[0], row + touch_px + 1)
    c0, c1 = max(0, col - touch_px), min(dr.shape[1], col + touch_px + 1)
    ids = np.unique(lab[r0:r1, c0:c1])
    ids = ids[ids > 0]
    if ids.size == 0:
        return 0, np.zeros_like(below)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=ids)
    best = ids[int(np.argmax(sizes))]
    return int(sizes.max()), lab == best
