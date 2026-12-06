"""Real plume shapes from airborne imagery, as templates for training the Sentinel-2 detector.

Carbon Mapper publishes, for each airborne plume, a GeoTIFF of the methane enhancement
(column concentration) around the source at a few metres resolution. Here such an image is
turned into a template in the detector's canonical frame: averaged down to Sentinel-2's 20 m
pixels, rotated so the plume's own wind blows down the patch, shifted so the source lands at
(SRC_ROW, SRC_COL), and scaled to a peak of 1. The detector then sees real plume shapes (thin,
broken, curved) instead of only the analytic ones from `mst.simplume`.

The raw Carbon Mapper files are not stored in this repository; see their terms of use.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from mst.simplume import PATCH, SRC_COL, SRC_ROW


def read_enhancement(path: str):
    """Return (array, transform, crs) with no-data and negative values set to 0."""
    import rasterio
    with rasterio.open(path) as ds:
        a = ds.read(1).astype(np.float64)
        nd = ds.nodata
        if nd is not None:
            a[a == nd] = 0.0
        a[~np.isfinite(a)] = 0.0
        a[a < 0] = 0.0
        return a, ds.transform, ds.crs


def template(arr: np.ndarray, transform, crs, src_lat: float, src_lon: float, wind_from_deg: float,
             pixel_m: float = 20.0) -> np.ndarray | None:
    """Canonical-frame template (PATCH x PATCH, peak 1) from an enhancement image."""
    from pyproj import Transformer
    if not np.any(arr > 0):
        return None
    # pixel size in metres (geographic CRS: convert degrees at this latitude)
    if crs is not None and crs.is_geographic:
        px_x = abs(transform.a) * 111_320 * np.cos(np.radians(src_lat))
        px_y = abs(transform.e) * 110_540
        sx, sy = src_lon, src_lat
    else:
        px_x, px_y = abs(transform.a), abs(transform.e)
        sx, sy = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(src_lon, src_lat)
    col = (sx - transform.c) / transform.a
    row = (sy - transform.f) / transform.e
    # average down to pixel_m (area-weighted via zoom on a lightly smoothed image)
    zy, zx = px_y / pixel_m, px_x / pixel_m
    sm = ndimage.gaussian_filter(arr, (0.5 / zy if zy < 1 else 0, 0.5 / zx if zx < 1 else 0))
    small = ndimage.zoom(sm, (zy, zx), order=1)
    row, col = row * zy, col * zx
    # embed in a big canvas with the source at the centre, rotate wind to "down", crop
    big = 3 * PATCH
    canvas = np.zeros((big, big))
    r0, c0 = int(round(big / 2 - row)), int(round(big / 2 - col))
    rs, cs = max(0, -r0), max(0, -c0)
    re_, ce = min(small.shape[0], big - r0), min(small.shape[1], big - c0)
    if re_ <= rs or ce <= cs:
        return None
    canvas[r0 + rs:r0 + re_, c0 + cs:c0 + ce] = small[rs:re_, cs:ce]
    to_dir = (wind_from_deg + 180.0) % 360.0
    rot = ndimage.rotate(canvas, angle=-(180.0 - to_dir), reshape=False, order=1)
    top, left = big // 2 - SRC_ROW, big // 2 - SRC_COL
    out = np.clip(rot[top:top + PATCH, left:left + PATCH], 0, None)
    m = out.max()
    return out / m if m > 0 else None
