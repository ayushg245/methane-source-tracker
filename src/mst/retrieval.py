"""Methane retrieval from Sentinel-2 SWIR bands.

Implements the band-ratio methods of Varon et al. (2021), "High-frequency
monitoring of anomalous methane point sources with multispectral Sentinel-2
satellite observations", Atmos. Meas. Tech. 14, 2771-2785:

* MBSP (multi-band single-pass): methane absorbs strongly in B12 (~2.2 um) and
  weakly in B11 (~1.6 um). Scale B12 to match B11 over the scene, then the
  fractional difference dR = (c*B12 - B11) / B11 is negative where methane
  dims B12.
* MBMP (multi-band multi-pass): subtract the MBSP of a plume-free reference
  (here a median over clear reference dates), which removes surface features
  that also make B12 and B11 differ.

Values are fractional reflectance changes, not yet methane column enhancements;
converting dR to mol/m2 needs a radiative transfer lookup (see docs/PLAN.md).
"""
from __future__ import annotations

import numpy as np


def mbsp(b11: np.ndarray, b12: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Multi-band single-pass fractional signal (c*B12 - B11)/B11.

    `c` is the least-squares slope (through the origin) of B11 against B12,
    fitted on valid pixels (`mask` True = usable).
    """
    b11 = b11.astype(np.float64)
    b12 = b12.astype(np.float64)
    valid = (b11 > 0) & (b12 > 0)
    if mask is not None:
        valid &= mask
    if valid.sum() < 100:
        raise ValueError("too few valid pixels to fit the B11/B12 scaling")
    x, y = b12[valid], b11[valid]
    c = float((x * y).sum() / (x * x).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (c * b12 - b11) / b11
    out[~((b11 > 0) & (b12 > 0))] = np.nan
    return out


def mbmp(target_mbsp: np.ndarray, reference_mbsps: list[np.ndarray]) -> np.ndarray:
    """Multi-band multi-pass signal: target MBSP minus the median of reference MBSPs."""
    ref = np.nanmedian(np.stack(reference_mbsps), axis=0)
    return target_mbsp - ref


def plume_score(dr: np.ndarray, radius_px: int = 15) -> float:
    """A simple plume indicator: how far the mean signal within `radius_px` of the
    window centre falls below the window's background, in units of background
    standard deviation. More negative means a stronger dimming near the site.
    """
    h, w = dr.shape
    yy, xx = np.mgrid[:h, :w]
    near = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 <= radius_px ** 2
    bg = dr[~near]
    bg = bg[np.isfinite(bg)]
    inner = dr[near]
    inner = inner[np.isfinite(inner)]
    if bg.size < 100 or inner.size < 10:
        return float("nan")
    return float((inner.mean() - np.median(bg)) / (1.4826 * np.median(np.abs(bg - np.median(bg)))))


def regression_background(target: np.ndarray, refs: list[np.ndarray], n_select: int = 6,
                          ridge: float = 1e-3) -> np.ndarray:
    """Predict a plume-free target map from reference maps by linear regression.

    After Ehret et al. (2022): the target MBSP is modelled as an offset plus a weighted sum of the
    `n_select` reference MBSPs most correlated with it, fitted over the whole window. A plume
    covers a small share of the window, so the fit follows the surface (including seasonal change,
    when references from several seasons are offered) and leaves the plume in the residual.
    Returns target minus prediction.
    """
    ok = np.isfinite(target)
    for r in refs:
        ok &= np.isfinite(r)
    y = target[ok]
    R = np.stack([r[ok] for r in refs], axis=1)
    corr = [abs(np.corrcoef(y, R[:, i])[0, 1]) for i in range(R.shape[1])]
    sel = np.argsort(corr)[::-1][:n_select]
    X = np.column_stack([np.ones(y.size), R[:, sel]])
    A = X.T @ X + ridge * y.size * np.diag([0.0] + [1.0] * len(sel))
    beta = np.linalg.solve(A, X.T @ y)
    pred = np.full(target.shape, np.nan)
    full = np.column_stack([np.ones(ok.sum()), R[:, sel]])
    pred[ok] = full @ beta
    return target - pred
