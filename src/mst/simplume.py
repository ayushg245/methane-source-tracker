"""Simulated methane plumes and wind-aligned patches for training a detector.

Everything here works in a "canonical" frame: the patch is rotated so the wind blows straight
down the image (downwind = increasing row) and the candidate source sits near the top centre.
A detector trained in this frame answers one question: does a plume start at this point and
run downwind of it?

Plumes are drawn as a widening, decaying, meandering Gaussian puff train with patchy
(log-normal) structure, then scaled to a peak fractional dimming of Sentinel-2 band 12.
They are planted into real MBSP residual maps, which carry the real surface noise.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

PATCH = 64
SRC_ROW, SRC_COL = 16, 32  # source position in the canonical patch
CROP = 101  # side of the square cut out before rotation (odd, so the point is the exact centre)


def plume_field(rng: np.random.Generator, h: int = PATCH, w: int = PATCH, r0: float = SRC_ROW,
                c0: float = SRC_COL, length_px: float = 30.0, spread: float = 0.12,
                sigma0: float = 1.0, meander: float = 0.6, patchiness: float = 0.5,
                angle_deg: float = 0.0) -> np.ndarray:
    """Plume shape with peak about 1 near the source, extending to increasing rows.

    `angle_deg` turns the plume axis away from straight down (positive towards decreasing
    columns), to mimic error in the wind direction used to build the patch.
    """
    rr, cc = np.mgrid[0:h, 0:w].astype(float)
    a = math.radians(angle_deg)
    dr, dc = rr - r0, cc - c0
    x = dr * math.cos(a) - dc * math.sin(a)       # distance downwind
    yp = dr * math.sin(a) + dc * math.cos(a)      # distance across the wind
    n = 2 * (h + w)
    walk = ndimage.gaussian_filter1d(np.cumsum(rng.normal(0, meander, n)), 3)
    xs = np.arange(n) - n // 2
    walk -= walk[n // 2]
    y = yp - np.interp(np.clip(x, 0, None), xs, walk)
    sig = sigma0 + spread * np.clip(x, 0, None)
    s = np.exp(-0.5 * (y / sig) ** 2) * (sigma0 / sig) * np.exp(-np.clip(x, 0, None) / length_px)
    s *= 1.0 / (1.0 + np.exp(-(x + 0.5) * 3.0))  # nothing upwind of the source
    if patchiness:
        noise = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 1.5)
        noise /= noise.std() + 1e-9
        s *= np.exp(patchiness * noise - 0.5 * patchiness ** 2)
    s = ndimage.gaussian_filter(s, 0.6)
    return s / (s.max() + 1e-12)


def robust_sigma(x: np.ndarray) -> float:
    v = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def canonical_patch(resid: np.ndarray, row: float, col: float, wind_from_deg: float) -> np.ndarray | None:
    """Cut a patch around (row, col), rotate so the wind blows down the image, and crop so the
    point lands at (SRC_ROW, SRC_COL). Returns None if the point is too close to the edge."""
    half = CROP // 2
    r, c = int(round(row)), int(round(col))
    if r - half < 0 or c - half < 0 or r + half + 1 > resid.shape[0] or c + half + 1 > resid.shape[1]:
        return None
    sub = resid[r - half:r + half + 1, c - half:c + half + 1]
    sub = np.where(np.isfinite(sub), sub, np.nanmedian(sub))
    # wind blowing FROM wind_from goes TOWARDS wind_from+180; rotate that direction to "down" (south).
    # ndimage.rotate turns the picture counter-clockwise by `angle` degrees.
    to_dir = (wind_from_deg + 180.0) % 360.0
    rot = ndimage.rotate(sub, angle=-(180.0 - to_dir), reshape=False, order=1, mode="reflect")
    r0, c0 = half - SRC_ROW, half - SRC_COL
    return rot[r0:r0 + PATCH, c0:c0 + PATCH]


def normalise(p: np.ndarray) -> np.ndarray:
    s = robust_sigma(p)
    return ((p - np.median(p)) / (s if s > 0 else 1.0)).astype(np.float32)
