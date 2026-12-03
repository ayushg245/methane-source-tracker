"""Find which Sentinel-2 tiles cover a point, using the bounding boxes of items in the AWS archive."""
from __future__ import annotations

import json
import urllib.request

import mgrs

from .sentinel2 import BUCKET, PREFIX, _list

_bbox_cache: dict[str, tuple[float, float, float, float] | None] = {}


def tile_bbox(tile: str, year: int = 2020, month: int = 7):
    """Lon/lat bbox of a tile, read from one archive item's metadata (None if the tile has no data)."""
    if tile in _bbox_cache:
        return _bbox_cache[tile]
    utm, band, sq = tile[:2], tile[2], tile[3:]
    items = _list(f"{PREFIX}/{int(utm)}/{band}/{sq}/{year}/{month}/")
    bbox = None
    for p in items:
        item = p.rstrip("/").split("/")[-1]
        try:
            with urllib.request.urlopen(f"{BUCKET}/{p}{item}.json", timeout=60) as r:
                d = json.load(r)
            # the item's bbox is its valid-data footprint; take the union over a few items
            b = d["bbox"]
            bbox = b if bbox is None else [min(bbox[0], b[0]), min(bbox[1], b[1]), max(bbox[2], b[2]), max(bbox[3], b[3])]
        except Exception:
            continue
    _bbox_cache[tile] = tuple(bbox) if bbox else None
    return _bbox_cache[tile]


def candidate_tiles(lat: float, lon: float) -> list[str]:
    """MGRS 100 km squares near the point, in both neighbouring UTM zones and latitude-band letters.

    Sentinel-2 tile names do not always use the MGRS latitude band of the point itself,
    so every plausible name is listed and checked against the archive.
    """
    m = mgrs.MGRS()
    names = set()
    for dlat in (-0.3, 0, 0.3):
        for dlon in (-0.6, -0.3, 0, 0.3, 0.6):
            s = m.toMGRS(lat + dlat, lon + dlon, MGRSPrecision=0)
            zone, band, sq = s[:2], s[2], s[3:5]
            for b in {band, chr(ord(band) + 1), chr(ord(band) - 1)}:
                names.add(f"{zone}{b}{sq}")
    return sorted(names)


def best_tile(lat: float, lon: float, margin_deg: float = 0.03) -> str | None:
    """A tile whose footprint contains the point with a margin, preferring the most central one."""
    best, best_d = None, -1.0
    for t in candidate_tiles(lat, lon):
        b = tile_bbox(t)
        if not b:
            continue
        d = min(lon - b[0], b[2] - lon, lat - b[1], b[3] - lat)
        if d > margin_deg and d > best_d:
            best, best_d = t, d
    return best
