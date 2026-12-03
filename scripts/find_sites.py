"""Map candidate oil and gas sites over a lat/lon box from a median of clear Sentinel-2 scenes.

Writes sites.csv (lat, lon, area) and a preview PNG. Optionally scores how close reference
plume origins (e.g. Carbon Mapper) fall to a detected site, against random points.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from datetime import date

import numpy as np

from mst.infrastructure import find_sites
from mst.sentinel2 import list_scenes


def read_bounds(scene, band, bounds_utm, res=10.0):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    with rasterio.open(scene.band_url(band)) as ds:
        win = from_bounds(*bounds_utm, transform=ds.transform)
        h = int(round((bounds_utm[3] - bounds_utm[1]) / res))
        w = int(round((bounds_utm[2] - bounds_utm[0]) / res))
        arr = ds.read(1, window=win, out_shape=(h, w),
                      resampling=Resampling.nearest if band == "SCL" else Resampling.bilinear)
        return arr, ds.crs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tile", required=True)
    p.add_argument("--bbox", required=True, help="lon_min,lat_min,lon_max,lat_max")
    p.add_argument("--dates", required=True, help="comma-separated clear dates YYYY-MM-DD")
    p.add_argument("--plumes", help="optional reference plume CSV with plume_latitude, plume_longitude")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from pyproj import Transformer
    import rasterio

    lon0, lat0, lon1, lat1 = map(float, a.bbox.split(","))
    days = [date.fromisoformat(d) for d in a.dates.split(",")]
    scenes = [s for s in list_scenes(a.tile, min(days), max(days), with_cloud=False) if s.day in days]
    # tile CRS from the first band
    with rasterio.open(scenes[0].band_url("B04")) as ds:
        crs = ds.crs
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    xs, ys = zip(*[to_utm.transform(x, y) for x in (lon0, lon1) for y in (lat0, lat1)])
    b = (math.floor(min(xs) / 10) * 10, math.floor(min(ys) / 10) * 10,
         math.ceil(max(xs) / 10) * 10, math.ceil(max(ys) / 10) * 10)

    stacks = {k: [] for k in ("B02", "B03", "B04", "B08")}
    for s in scenes:
        scl, _ = read_bounds(s, "SCL", b)
        clear = np.isin(scl, [4, 5, 6, 7])
        for k in stacks:
            arr, _ = read_bounds(s, k, b)
            arr = arr.astype(np.float32) / 10000.0
            arr[~clear] = np.nan
            stacks[k].append(arr)
        print("read", s.item_id)
    comp = {k: np.nanmedian(np.stack(v), axis=0) for k, v in stacks.items()}
    transform = rasterio.transform.from_origin(b[0], b[3], 10, 10)
    sites, mask = find_sites(comp["B02"], comp["B03"], comp["B04"], comp["B08"], transform)
    print(len(sites), "candidate sites")
    with open(os.path.join(a.out, "sites.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lat", "lon", "area_m2"])
        for s in sites:
            lon, lat = to_ll.transform(s.x, s.y)
            w.writerow([round(lat, 6), round(lon, 6), round(s.area_m2)])

    if a.plumes:
        from scipy.spatial import cKDTree
        tree = cKDTree(np.array([[s.x, s.y] for s in sites]))
        pts = []
        for r in csv.DictReader(open(a.plumes, newline="", encoding="utf-8")):
            la, lo = float(r["plume_latitude"]), float(r["plume_longitude"])
            if lon0 <= lo <= lon1 and lat0 <= la <= lat1:
                pts.append(to_utm.transform(lo, la))
        pts = np.array(pts)
        d, _ = tree.query(pts)
        rng = np.random.default_rng(0)
        rnd = np.column_stack([rng.uniform(b[0] + 500, b[2] - 500, 5000), rng.uniform(b[1] + 500, b[3] - 500, 5000)])
        dr_, _ = tree.query(rnd)
        lines = [f"reference plume origins in box: {len(pts)}; candidate sites: {len(sites)}",
                 "distance to nearest detected site | share of plume origins | share of random points"]
        for t in (50, 100, 200, 400):
            lines.append(f"<= {t} m | {np.mean(d <= t):.0%} | {np.mean(dr_ <= t):.0%}")
        lines.append(f"median distance: plumes {np.median(d):.0f} m, random {np.median(dr_):.0f} m")
        open(os.path.join(a.out, "site_check.txt"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rgb = np.dstack([comp["B04"], comp["B03"], comp["B02"]])
    rgb = np.clip(rgb / np.nanpercentile(rgb, 99), 0, 1)
    # preview a 6 km crop at the centre so pads are visible
    cy, cx = rgb.shape[0] // 2, rgb.shape[1] // 2
    sl = (slice(cy - 300, cy + 300), slice(cx - 300, cx + 300))
    fig, ax = plt.subplots(1, 2, figsize=(14, 7))
    ax[0].imshow(rgb[sl]); ax[0].set_title("Sentinel-2 true colour (6 x 6 km)")
    ax[1].imshow(rgb[sl]); ax[1].contour(mask[sl], levels=[0.5], colors="yellow", linewidths=0.8)
    ax[1].set_title("Candidate sites (yellow)")
    for x in ax:
        x.axis("off")
    fig.suptitle("Contains modified Copernicus Sentinel data 2020")
    fig.savefig(os.path.join(a.out, "sites_preview.png"), dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
