"""Find oil and gas infrastructure (well pads, tank batteries, compressor sites) in Sentinel-2 imagery.

Permian well pads are cleared, caliche-surfaced rectangles of roughly 0.3 to 3 ha that are much
brighter than the surrounding scrub or cropland. v1 finds them as compact bright objects:

1. median composite of several clear scenes at 10 m (B02, B03, B04, B08) to suppress noise;
2. brightness = mean visible reflectance; keep low-NDVI pixels (bare surface);
3. white top-hat filter (brightness minus its morphological opening with a ~250 m disk), which keeps
   bright objects smaller than the disk and drops large bright fields;
4. threshold, connected components, and keep objects of pad size and compact shape.

These candidates are where plumes are traced back to. Operator names need public well records,
which can be joined later by location.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class Site:
    x: float      # map coordinates of the centroid (CRS of the input grid)
    y: float
    area_m2: float
    brightness: float


def disk(radius_px: int) -> np.ndarray:
    yy, xx = np.mgrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    return (xx ** 2 + yy ** 2) <= radius_px ** 2


def find_sites(b02, b03, b04, b08, transform, pixel_m: float = 10.0,
               tophat_radius_m: float = 250.0, k: float = 4.0,
               min_area_m2: float = 2500.0, max_area_m2: float = 60000.0,
               max_ndvi: float = 0.25, min_fill: float = 0.45) -> tuple[list[Site], np.ndarray]:
    """Return candidate sites and the boolean site mask. Inputs are reflectance arrays on one grid."""
    vis = (b02 + b03 + b04) / 3.0
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (b08 - b04) / (b08 + b04)
    r = max(1, int(round(tophat_radius_m / pixel_m)))
    # a grey opening with a large disk is slow; open on a 2x downsampled image and upsample
    small = vis[::2, ::2]
    opened = ndimage.grey_opening(small, footprint=disk(max(1, r // 2)))
    opened = np.kron(opened, np.ones((2, 2)))[: vis.shape[0], : vis.shape[1]]
    tophat = vis - opened
    v = tophat[np.isfinite(tophat)]
    med = np.median(v)
    sig = 1.4826 * np.median(np.abs(v - med))
    cand = (tophat > med + k * sig) & (np.nan_to_num(ndvi, nan=1.0) < max_ndvi)
    cand = ndimage.binary_opening(cand, structure=np.ones((2, 2)))
    cand = ndimage.binary_fill_holes(cand)
    lab, n = ndimage.label(cand)
    if n == 0:
        return [], cand
    idx = np.arange(1, n + 1)
    areas = ndimage.sum(np.ones_like(lab), lab, idx) * pixel_m ** 2
    objs = ndimage.find_objects(lab)
    cms = ndimage.center_of_mass(np.ones_like(lab), lab, idx)
    bright = ndimage.mean(vis, lab, idx)
    sites, keep = [], np.zeros(n + 1, bool)
    for i, (a, sl, cm, br) in enumerate(zip(areas, objs, cms, bright), start=1):
        if not (min_area_m2 <= a <= max_area_m2):
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        fill = (a / pixel_m ** 2) / (h * w)  # how much of its bounding box it fills (rectangles score high)
        if fill < min_fill or max(h, w) > 4 * min(h, w):  # drop roads and long strips
            continue
        x, y = transform * (cm[1] + 0.5, cm[0] + 0.5)
        sites.append(Site(float(x), float(y), float(a), float(br)))
        keep[i] = True
    return sites, keep[lab]
