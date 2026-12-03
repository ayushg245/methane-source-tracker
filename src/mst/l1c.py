"""Sentinel-2 Level-1C (top of atmosphere) from Google's public archive.

L1C goes back to mid-2015, before the L2A COG archive starts, and needs no atmospheric
correction for the band-ratio retrieval. Only the reprocessed collection (processing
baseline N0500) is used, so all dates share one calibration.
"""
from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

API = "https://storage.googleapis.com/storage/v1/b/gcp-public-data-sentinel-2/o"
HTTP = "https://storage.googleapis.com/gcp-public-data-sentinel-2/"
OFFSET = 1000  # radiometric offset for processing baseline >= 04.00
SCALE = 10000.0


@dataclass
class L1CScene:
    tile: str
    day: date
    safe: str
    orbit: str

    @property
    def prefix(self) -> str:
        t = self.tile
        return f"tiles/{t[:2]}/{t[2]}/{t[3:]}/{self.safe}/"

    def band_url(self, band: str) -> str:
        return "/vsicurl/" + HTTP + _band_path(self.prefix, band)


def _get(params: dict) -> dict:
    with urllib.request.urlopen(API + "?" + urllib.parse.urlencode(params), timeout=60) as r:
        return json.load(r)


def list_l1c(tile: str, start: date, end: date) -> list[L1CScene]:
    pre = f"tiles/{tile[:2]}/{tile[2]}/{tile[3:]}/"
    out: dict[tuple, L1CScene] = {}
    for y in range(start.year, end.year + 1):
        for sat in ("S2A", "S2B", "S2C"):
            tok = None
            while True:
                p = {"prefix": f"{pre}{sat}_MSIL1C_{y}", "delimiter": "/", "maxResults": 1000}
                if tok:
                    p["pageToken"] = tok
                d = _get(p)
                for pr in d.get("prefixes", []):
                    safe = pr.rstrip("/").split("/")[-1]
                    m = re.match(r"S2._MSIL1C_(\d{8})T\d+_N0500_(R\d{3})_", safe)
                    if not m:
                        continue
                    day = date(int(m[1][:4]), int(m[1][4:6]), int(m[1][6:]))
                    if start <= day <= end:
                        key = (day, m[2])
                        if key not in out or safe > out[key].safe:
                            out[key] = L1CScene(tile, day, safe, m[2])
                tok = d.get("nextPageToken")
                if not tok:
                    break
    return sorted(out.values(), key=lambda s: s.day)


@lru_cache(maxsize=4096)
def _granule_files(prefix: str) -> tuple[str, ...]:
    d = _get({"prefix": prefix + "GRANULE/", "maxResults": 1000})
    return tuple(i["name"] for i in d.get("items", []))


def _band_path(prefix: str, band: str) -> str:
    for n in _granule_files(prefix):
        if "/IMG_DATA/" in n and n.endswith(f"_{band}.jp2"):
            return n
    raise FileNotFoundError(f"{band} not in {prefix}")


def read_window(scene: L1CScene, bands, lat, lon, half_size_m=2500, pixel_m=20):
    """Top-of-atmosphere reflectance on a common grid around a point."""
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    out, transform, crs = {}, None, None
    for b in bands:
        with rasterio.open(scene.band_url(b)) as src:
            if crs is None:
                crs = src.crs
                x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
                x, y = round(x / pixel_m) * pixel_m, round(y / pixel_m) * pixel_m
                bounds = (x - half_size_m, y - half_size_m, x + half_size_m, y + half_size_m)
                n = int(2 * half_size_m / pixel_m)
                transform = rasterio.transform.from_bounds(*bounds, n, n)
            w = from_bounds(*bounds, transform=src.transform)
            a = src.read(1, window=w, out_shape=(n, n), resampling=Resampling.average).astype("float32")
        a[a == 0] = np.nan
        out[b] = (a - OFFSET) / SCALE
    return out, transform, crs
