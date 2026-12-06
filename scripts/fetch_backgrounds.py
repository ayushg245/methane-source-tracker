"""Download plume-free-looking Sentinel-2 L2A windows (B11, B12, SCL) at many locations and dates.

These real surfaces are the backgrounds into which simulated plumes are planted to train the
detector. Locations are drawn at random inside a few boxes; nothing here is known to be leaking,
but unknown real plumes may be present, which only makes the training a little noisier.
"""
from __future__ import annotations

import argparse
import os
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np

from mst.sentinel2 import list_scenes, read_window
from mst.tiles import best_tile

BOXES = {  # name: (lon0, lat0, lon1, lat1)
    "midland": (-102.6, 31.3, -101.4, 32.5),
    "delaware": (-104.2, 31.6, -103.4, 32.4),
    "kern": (-119.4, 35.1, -118.9, 35.6),
    "ventura": (-119.3, 34.2, -118.8, 34.45),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-box", type=int, default=10)
    p.add_argument("--dates", type=int, default=12)
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default="2022-12-31")
    p.add_argument("--half-size-m", type=float, default=1600)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    pts = []
    for name, (x0, y0, x1, y1) in BOXES.items():
        for i in range(a.per_box):
            pts.append((f"{name}{i:02d}", rng.uniform(y0, y1), rng.uniform(x0, x1)))

    with ThreadPoolExecutor(8) as ex:
        tiles = list(ex.map(lambda p_: best_tile(p_[1], p_[2]), pts))
    uniq = sorted({t for t in tiles if t})
    print("tiles", uniq, flush=True)
    d0, d1 = date.fromisoformat(a.start), date.fromisoformat(a.end)
    with ThreadPoolExecutor(8) as ex:
        listed = dict(zip(uniq, ex.map(lambda t: [s for s in list_scenes(t, d0, d1, with_cloud=True)
                                                 if s.cloud_cover is not None and s.cloud_cover < 10], uniq)))
    jobs = []
    for (name, lat, lon), tile in zip(pts, tiles):
        if tile is None:
            print("no tile", name, flush=True)
            continue
        sc = list(listed[tile])
        rng.shuffle(sc)
        for s in sc[:a.dates]:
            jobs.append((name, lat, lon, s))
        print(name, tile, len(sc), flush=True)

    def one(job):
        name, lat, lon, s = job
        f = f"{a.out}/{name}_{s.day.isoformat()}.npz"
        if os.path.exists(f):
            return
        try:
            arr, _, _ = read_window(s, ["B11", "B12", "SCL"], lat, lon, a.half_size_m)
            np.savez_compressed(f, B11=arr["B11"].astype("float32"), B12=arr["B12"].astype("float32"),
                                SCL=arr["SCL"].astype("uint8"), lat=lat, lon=lon)
        except Exception as ex:
            print("fail", name, s.day, ex.__class__.__name__, flush=True)

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(one, jobs))
    print("done", len(jobs), flush=True)


if __name__ == "__main__":
    main()
