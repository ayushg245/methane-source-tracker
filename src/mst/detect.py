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


def find_plume(dr: np.ndarray, wind_from_deg: float, k: float = 2.0, smooth_px: float = 1.0,
               min_px: int = 15, min_elong: float = 2.5, max_angle_deg: float = 45.0):
    """Blind plume search: the strongest elongated dimming aligned with the wind.

    Smooths the map lightly, thresholds at `k` robust sigmas below the median, and keeps
    connected components of at least `min_px` pixels whose long axis is within
    `max_angle_deg` of the downwind direction and at least `min_elong` times longer than wide.
    Returns None or a dict with the mask, the upwind end (row, col), length in pixels,
    elongation, angle off the wind and mass (summed dimming).
    """
    from scipy.ndimage import gaussian_filter

    x = np.nan_to_num(dr, nan=np.nanmedian(dr))
    if smooth_px:
        x = gaussian_filter(x, smooth_px)
    med, sig = robust_stats(x)
    below = x < med - k * sig
    lab, n = ndimage.label(below, structure=np.ones((3, 3)))
    if n == 0:
        return None
    t = np.radians(wind_from_deg + 180.0)
    # downwind unit vector in (row, col): north is -row, east is +col
    ur, uc = -np.cos(t), np.sin(t)
    best = None
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        m = lab[sl] == i
        npx = int(m.sum())
        if npx < min_px:
            continue
        rr, cc = np.nonzero(m)
        rr = rr + sl[0].start
        cc = cc + sl[1].start
        cov = np.cov(np.vstack([rr, cc]))
        evals, evecs = np.linalg.eigh(cov)
        elong = float(np.sqrt(evals[1] / max(evals[0], 1e-6)))
        ar, ac = evecs[:, 1]
        ang = float(np.degrees(np.arccos(min(1.0, abs(ar * ur + ac * uc)))))
        if elong < min_elong or ang > max_angle_deg:
            continue
        mass = float(-(x[rr, cc] - med).sum())
        if best is None or mass > best["mass"]:
            proj = (rr - rr.mean()) * ur + (cc - cc.mean()) * uc
            j = int(np.argmin(proj))
            best = dict(mask=lab == i, tip=(int(rr[j]), int(cc[j])), length_px=float(proj.max() - proj.min()),
                        elong=elong, angle=ang, mass=mass, n_px=npx)
    return best


def site_plume(dr: np.ndarray, row: int, col: int, wind_from_deg: float, k: float = 2.0,
               smooth_px: float = 1.0, touch_px: int = 4, min_px: int = 15, min_elong: float = 2.0,
               max_angle_deg: float = 60.0, max_upwind_frac: float = 0.3):
    """Site-anchored check: is there a wind-aligned plume that starts at this site?

    Same thresholding as `find_plume`, but only components touching (row, col) count, and the
    site must sit in the upwind part of the component (its position along the wind falls in
    the first `max_upwind_frac` of the plume's length). Returns None or a dict as find_plume.
    """
    from scipy.ndimage import gaussian_filter

    x = np.nan_to_num(dr, nan=np.nanmedian(dr))
    if smooth_px:
        x = gaussian_filter(x, smooth_px)
    med, sig = robust_stats(x)
    lab, n = ndimage.label(x < med - k * sig, structure=np.ones((3, 3)))
    r0, r1 = max(0, row - touch_px), min(x.shape[0], row + touch_px + 1)
    c0, c1 = max(0, col - touch_px), min(x.shape[1], col + touch_px + 1)
    ids = [i for i in np.unique(lab[r0:r1, c0:c1]) if i > 0]
    t = np.radians(wind_from_deg + 180.0)
    ur, uc = -np.cos(t), np.sin(t)
    best = None
    for i in ids:
        rr, cc = np.nonzero(lab == i)
        if rr.size < min_px:
            continue
        evals, evecs = np.linalg.eigh(np.cov(np.vstack([rr, cc])))
        elong = float(np.sqrt(evals[1] / max(evals[0], 1e-6)))
        ar, ac = evecs[:, 1]
        ang = float(np.degrees(np.arccos(min(1.0, abs(ar * ur + ac * uc)))))
        proj = rr * ur + cc * uc
        length = float(proj.max() - proj.min())
        site_pos = (row * ur + col * uc - proj.min()) / max(length, 1e-6)
        if elong < min_elong or ang > max_angle_deg or site_pos > max_upwind_frac:
            continue
        mass = float(-(x[rr, cc] - med).sum())
        if best is None or mass > best["mass"]:
            best = dict(mask=lab == i, length_px=length, elong=elong, angle=ang, mass=mass,
                        n_px=int(rr.size), site_pos=float(site_pos))
    return best
