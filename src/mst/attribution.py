"""Score candidate source sites for a plume.

Given the plume's footprint and the wind direction at overpass, the source should sit at the
plume's upwind end, on the line the wind blew along. Each candidate site within `search_m` of the
upwind tip gets a score from its distance to the tip and its angle off the wind line; scores are
normalised to sum to 1 so they read as relative confidence.
"""
from __future__ import annotations

import math

import numpy as np


def upwind_tip(cx: float, cy: float, half_extent_m: float, wind_from_deg: float) -> tuple[float, float]:
    """Point upwind of the plume centre by `half_extent_m`. Wind direction is where it blows FROM
    (meteorological convention, degrees clockwise from north)."""
    t = math.radians(wind_from_deg)
    return cx + half_extent_m * math.sin(t), cy + half_extent_m * math.cos(t)


def score_sites(site_xy: np.ndarray, plume_cx: float, plume_cy: float, half_extent_m: float,
                wind_from_deg: float, search_m: float = 1000.0, dist_scale_m: float = 250.0,
                angle_scale_deg: float = 35.0) -> list[tuple[int, float]]:
    """Return (site index, normalised score) for candidates, best first."""
    tx, ty = upwind_tip(plume_cx, plume_cy, half_extent_m, wind_from_deg)
    d = np.hypot(site_xy[:, 0] - tx, site_xy[:, 1] - ty)
    idx = np.where(d <= search_m)[0]
    if idx.size == 0:
        return []
    # downwind unit vector (wind blows towards wind_from + 180)
    t = math.radians(wind_from_deg + 180)
    ux, uy = math.sin(t), math.cos(t)
    vx, vy = plume_cx - site_xy[idx, 0], plume_cy - site_xy[idx, 1]
    norm = np.hypot(vx, vy)
    cosang = np.where(norm > 1, (vx * ux + vy * uy) / np.maximum(norm, 1e-9), 1.0)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    s = np.exp(-d[idx] / dist_scale_m) * np.exp(-(ang / angle_scale_deg) ** 2)
    if s.sum() == 0:
        return []
    s = s / s.sum()
    order = np.argsort(-s)
    return [(int(idx[i]), float(s[i])) for i in order]
