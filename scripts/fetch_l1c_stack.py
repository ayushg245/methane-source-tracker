"""Download a stack of L1C windows (B02, B11, B12) around a point and cache them as .npz."""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np

from mst.l1c import list_l1c, read_window


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tile", required=True)
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--half-size-m", type=float, default=2500)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    scenes = list_l1c(a.tile, date.fromisoformat(a.start), date.fromisoformat(a.end))
    print(len(scenes), "scenes", flush=True)

    def one(s):
        f = f"{a.out}/{s.day.isoformat()}_{s.orbit}.npz"
        if os.path.exists(f):
            return f
        try:
            arr, t, crs = read_window(s, ["B02", "B11", "B12"], a.lat, a.lon, a.half_size_m)
            np.savez_compressed(f, **arr, transform=np.array(t)[:6], crs=str(crs))
            print("ok", f, flush=True)
        except Exception as ex:
            print("fail", s.day, ex.__class__.__name__, ex, flush=True)
        return f

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, scenes))


if __name__ == "__main__":
    main()
