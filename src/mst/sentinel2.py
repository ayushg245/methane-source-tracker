"""Read small windows of Sentinel-2 bands from the public AWS COG archive.

Data: Copernicus Sentinel-2 L2A, as Cloud-Optimized GeoTIFFs in the
AWS Open Data bucket `sentinel-cogs` (no account needed). Copernicus data is
free and open; credit "Contains modified Copernicus Sentinel data [year]".
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from datetime import date

import numpy as np

BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
PREFIX = "sentinel-s2-l2a-cogs"

# Make GDAL's curl trust the same CA bundle as everything else, if one is configured.
for _var in ("CURL_CA_BUNDLE", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
    if os.environ.get(_var):
        os.environ.setdefault("CURL_CA_BUNDLE", os.environ[_var])
        break
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")


@dataclass
class Scene:
    item_id: str          # e.g. S2A_14SKA_20200805_1_L2A
    tile: str             # e.g. 14SKA
    day: date
    cloud_cover: float | None = None

    @property
    def base_url(self) -> str:
        utm, band, sq = self.tile[:2], self.tile[2], self.tile[3:]
        return f"{BUCKET}/{PREFIX}/{int(utm)}/{band}/{sq}/{self.day.year}/{self.day.month}/{self.item_id}"

    def band_url(self, band: str) -> str:
        return f"/vsicurl/{self.base_url}/{band}.tif"


def _list(prefix: str) -> list[str]:
    url = f"{BUCKET}/?list-type=2&delimiter=/&prefix={prefix}"
    with urllib.request.urlopen(url, timeout=60) as r:
        xml = r.read().decode()
    return re.findall(r"<Prefix>([^<]+)</Prefix>", xml)[1:]


def list_scenes(tile: str, start: date, end: date, with_cloud: bool = True) -> list[Scene]:
    """List L2A scenes for an MGRS tile between two dates (inclusive).

    When the archive holds several processings of one day (_0_, _1_), keep the latest.
    """
    utm, band, sq = tile[:2], tile[2], tile[3:]
    out: dict[date, Scene] = {}
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        for p in _list(f"{PREFIX}/{int(utm)}/{band}/{sq}/{y}/{m}/"):
            item = p.rstrip("/").split("/")[-1]
            d = date(int(item[10:14]), int(item[14:16]), int(item[16:18]))
            if not (start <= d <= end):
                continue
            prev = out.get(d)
            if prev is None or item > prev.item_id:
                out[d] = Scene(item, tile, d)
        m += 1
        if m == 13:
            y, m = y + 1, 1
    scenes = sorted(out.values(), key=lambda s: s.day)
    if with_cloud:
        for s in scenes:
            try:
                with urllib.request.urlopen(f"{s.base_url}/{s.item_id}.json", timeout=60) as r:
                    s.cloud_cover = json.load(r)["properties"].get("eo:cloud_cover")
            except Exception:  # an item can be listed without its metadata
                s.cloud_cover = None
    return scenes


def read_window(scene: Scene, bands: list[str], lat: float, lon: float, half_size_m: float = 2500):
    """Read a square window (in metres) centred on lat/lon. Returns dict band->array, and the transform.

    All bands are resampled to 20 m (B11/B12 native resolution).
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    from pyproj import Transformer

    arrays = {}
    transform = crs = None
    for b in bands:
        with rasterio.open(scene.band_url(b)) as ds:
            x, y = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True).transform(lon, lat)
            bounds = (x - half_size_m, y - half_size_m, x + half_size_m, y + half_size_m)
            n = int(round(2 * half_size_m / 20))
            win = from_bounds(*bounds, transform=ds.transform)
            arr = ds.read(1, window=win, out_shape=(n, n), resampling=Resampling.bilinear if b != "SCL" else Resampling.nearest)
            if transform is None:
                transform = rasterio.windows.transform(win, ds.transform) * rasterio.Affine.scale(
                    win.width / n, win.height / n)
                crs = ds.crs
            arrays[b] = arr.astype(np.float32) if b != "SCL" else arr
    return arrays, transform, crs
