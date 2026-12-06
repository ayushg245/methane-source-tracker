"""10 m wind from NOAA HRRR analyses (3 km, hourly), public on AWS Open Data.

Only the two GRIB messages needed (UGRD and VGRD at 10 m) are fetched, by byte range using the
`.idx` index that sits next to each file.
"""
from __future__ import annotations

import math
import os
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np

HRRR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"


def _ranges(idx_text: str, names: list[str]) -> list[tuple[int, int | None]]:
    lines = idx_text.strip().splitlines()
    out = []
    for i, ln in enumerate(lines):
        if any(f":{n}:" in ln for n in names):
            start = int(ln.split(":")[1])
            end = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else None
            out.append((start, end))
    return out


def _get(req, timeout, tries=4):
    """urlopen().read() with a few retries on dropped connections (not on HTTP errors)."""
    import time
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


@lru_cache(maxsize=64)
def hrrr_wind_grid(when: datetime):
    """Return (lat, lon, u10, v10) arrays for the HRRR analysis nearest `when` (UTC)."""
    import eccodes
    t0 = (when + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
    idx = None
    for dh in (0, -1, 1, -2, 2):  # a few analyses are missing from the archive
        t = t0 + timedelta(hours=dh)
        url = f"{HRRR}/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf00.grib2"
        try:
            idx = _get(url + ".idx", 60).decode()
            break
        except urllib.error.HTTPError as ex:
            if ex.code != 404:
                raise
    if idx is None:
        raise FileNotFoundError(f"no HRRR analysis within 2 h of {when}")
    parts = []
    for start, end in _ranges(idx, ["UGRD:10 m above ground", "VGRD:10 m above ground"]):
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{'' if end is None else end}"})
        parts.append(_get(req, 120))
    fields = {}
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as f:
        f.write(b"".join(parts))
        path = f.name
    try:
        with open(path, "rb") as fh:
            while True:
                h = eccodes.codes_grib_new_from_file(fh)
                if h is None:
                    break
                name = eccodes.codes_get(h, "shortName")
                ni, nj = eccodes.codes_get(h, "Nx"), eccodes.codes_get(h, "Ny")
                vals = eccodes.codes_get_values(h).reshape(nj, ni)
                if "lat" not in fields:
                    fields["lat"] = eccodes.codes_get_array(h, "latitudes").reshape(nj, ni)
                    lon = eccodes.codes_get_array(h, "longitudes").reshape(nj, ni)
                    fields["lon"] = np.where(lon > 180, lon - 360, lon)
                fields[name] = vals
                eccodes.codes_release(h)
    finally:
        os.unlink(path)
    return fields["lat"], fields["lon"], fields["10u"], fields["10v"]


def wind_at(lat: float, lon: float, when: datetime) -> tuple[float, float]:
    """(speed m/s, direction the wind blows FROM in degrees) at the nearest HRRR grid point.

    HRRR winds are relative to its Lambert conformal grid (central meridian 97.5 W, standard
    parallel 38.5 N). They are rotated to true north here: the angle is about 3 degrees over the
    Permian but about 13 degrees over Los Angeles.
    """
    la, lo, u, v = hrrr_wind_grid(when)
    j, i = np.unravel_index(np.argmin((la - lat) ** 2 + ((lo - lon) * math.cos(math.radians(lat))) ** 2), la.shape)
    ug, vg = float(u[j, i]), float(v[j, i])
    alpha = math.sin(math.radians(38.5)) * math.radians(float(lo[j, i]) + 97.5)
    uu = math.cos(alpha) * ug + math.sin(alpha) * vg
    vv = -math.sin(alpha) * ug + math.cos(alpha) * vg
    return math.hypot(uu, vv), (math.degrees(math.atan2(-uu, -vv)) + 360) % 360
