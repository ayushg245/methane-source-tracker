"""Run the retrieval and v1 detector at matched reference plumes, and at control points.

For each same-day match: MBMP with the median of the previous N clear passes as reference,
then the v1 detector at the plume location (hit or miss) and at a control point 1.2 km away
in the same scene (false-alarm check).
"""
from __future__ import annotations

import argparse
import csv
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np

from mst.detect import plume_component
from mst.retrieval import mbsp, mbmp
from mst.sentinel2 import list_scenes, read_window

CLEAR = [4, 5, 6, 7]
HALF = 1500  # m, window half size -> 150 x 150 px at 20 m


def clear_mbsp(scene, lat, lon):
    a, _, _ = read_window(scene, ["B11", "B12", "SCL"], lat, lon, HALF)
    clear = np.isin(a["SCL"], CLEAR)
    if clear.mean() < 0.9:
        return None
    return mbsp(a["B11"], a["B12"], clear)


def run_one(m, ref_n=3, min_px=12):
    lat, lon = float(m["lat"]), float(m["lon"])
    d = date.fromisoformat(m["datetime"][:10])
    try:
        scenes = list_scenes(m["tile"], d - timedelta(days=60), d, with_cloud=True)
        target = [s for s in scenes if s.day == d]
        if not target:
            return None
        t = clear_mbsp(target[0], lat, lon)
        if t is None:
            return {**m, "status": "cloudy"}
        refs = []
        for s in reversed([s for s in scenes if s.day < d and (s.cloud_cover or 0) < 40]):
            r = clear_mbsp(s, lat, lon)
            if r is not None:
                refs.append(r)
            if len(refs) == ref_n:
                break
        if len(refs) < 2:
            return {**m, "status": "no_reference"}
        dr = mbmp(t, refs)
        c = dr.shape[0] // 2
        size, _ = plume_component(dr, c, c)
        # control: 1.2 km (60 px) away, direction perpendicular to the wind if known
        ang = math.radians(float(m["wind_dir"]) + 90) if m.get("wind_dir") else 0.0
        cr, cc = int(c - 60 * math.cos(ang)), int(c + 60 * math.sin(ang))
        csize, _ = plume_component(dr, cr, cc)
        np.save(f"{OUTDIR}/mbmp_{m['plume_id']}.npy", dr.astype(np.float32))
        return {**m, "status": "ok", "plume_px": size, "control_px": csize,
                "hit": int(size >= min_px), "false_alarm": int(csize >= min_px)}
    except Exception as ex:
        return {**m, "status": f"error: {ex.__class__.__name__}"}


def main():
    global OUTDIR
    p = argparse.ArgumentParser()
    p.add_argument("matches")
    p.add_argument("--max-cloud", type=float, default=20)
    p.add_argument("--outdir", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    OUTDIR = a.outdir
    import os
    os.makedirs(OUTDIR, exist_ok=True)
    ms = [m for m in csv.DictReader(open(a.matches)) if m["cloud"] and float(m["cloud"]) <= a.max_cloud]
    for m in ms:
        m["rate_kgh"] = int(m["rate_kgh"])
    with ThreadPoolExecutor(a.workers) as ex:
        res = [r for r in ex.map(run_one, ms) if r]
    keys = sorted({k for r in res for k in r}, key=lambda k: list(res[0]).index(k) if k in res[0] else 99)
    with open(f"{OUTDIR}/validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(res)
    ok = [r for r in res if r["status"] == "ok"]
    print(len(ms), "matches,", len(ok), "usable")
    for lo, hi in ((1000, 2000), (2000, 4000), (4000, 1e9)):
        b = [r for r in ok if lo <= r["rate_kgh"] < hi]
        if b:
            print(f"{lo}-{hi} kg/h: hits {sum(r['hit'] for r in b)}/{len(b)}, "
                  f"control false alarms {sum(r['false_alarm'] for r in b)}/{len(b)}")


if __name__ == "__main__":
    main()
