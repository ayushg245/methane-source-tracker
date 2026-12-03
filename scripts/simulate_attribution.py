"""Simulated source-tracing test at real plume sources with real detected sites.

Carbon Mapper's public plume table gives each plume's source point but only a fixed-size box around
it, not the plume's shape, so it cannot test tracing directly (the box centre already sits on the
source). Instead, at each reference source that matches a detected site, we simulate what a
Sentinel-2 retrieval would see: a plume of length L (300 to 900 m) drifting downwind on the HRRR
wind, with the wind direction known only to +/- `--wind-err` degrees and the plume centroid
displaced by `--pos-err` metres. We then trace it back among all detected sites and check whether
the top pick is the true site (within `--tol` m). Baseline: the site nearest the plume centroid.
"""
from __future__ import annotations

import argparse
import csv
import math
from datetime import datetime

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

from mst.attribution import score_sites
from mst.wind import wind_at


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sites", required=True)
    p.add_argument("--plumes", required=True)
    p.add_argument("--bbox", required=True)
    p.add_argument("--epsg", type=int, default=32614)
    p.add_argument("--tol", type=float, default=100)
    p.add_argument("--wind-err", type=float, default=20)
    p.add_argument("--pos-err", type=float, default=60)
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    lon0, lat0, lon1, lat1 = map(float, a.bbox.split(","))
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{a.epsg}", always_xy=True)
    sxy = np.array([tr.transform(float(r["lon"]), float(r["lat"])) for r in csv.DictReader(open(a.sites))])
    tree = cKDTree(sxy)
    cases = []
    for r in csv.DictReader(open(a.plumes, newline="", encoding="utf-8")):
        la, lo = float(r["plume_latitude"]), float(r["plume_longitude"])
        if not (lon0 + 0.01 <= lo <= lon1 - 0.01 and lat0 + 0.01 <= la <= lat1 - 0.01):
            continue
        src = np.array(tr.transform(lo, la))
        d, i = tree.query(src)
        if d > a.tol:
            continue
        try:
            _, wdir = wind_at(la, lo, datetime.fromisoformat(r["datetime"][:19]))
        except Exception:
            continue
        cases.append((src, i, wdir))
    rng = np.random.default_rng(42)
    top1 = top3 = base = amb = total = 0
    for _ in range(a.draws):
        for src, isite, wdir in cases:
            L = rng.uniform(300, 900)
            t = math.radians(wdir + 180)  # downwind
            cx = sxy[isite, 0] + 0.5 * L * math.sin(t) + rng.normal(0, a.pos_err)
            cy = sxy[isite, 1] + 0.5 * L * math.cos(t) + rng.normal(0, a.pos_err)
            seen_wind = wdir + rng.normal(0, a.wind_err)
            ranked = score_sites(sxy, cx, cy, 0.5 * L, seen_wind)
            total += 1
            picks = [i for i, _ in ranked[:3]]
            ok = lambda j: np.hypot(*(sxy[j] - sxy[isite])) <= a.tol
            if picks and ok(picks[0]):
                top1 += 1
            if any(ok(j) for j in picks):
                top3 += 1
            if len(ranked) > 1 and ranked[1][1] > 0.5 * ranked[0][1]:
                amb += 1
            _, ib = tree.query([cx, cy])
            base += int(ok(ib))
    lines = [f"reference sources with a matching detected site: {len(cases)}; draws: {a.draws}",
             f"simulated errors: wind direction +/-{a.wind_err:.0f} deg, plume position +/-{a.pos_err:.0f} m",
             f"top-1 correct: {top1 / total:.0%}; true site in top 3: {top3 / total:.0%}",
             f"baseline (site nearest plume centre): {base / total:.0%}",
             f"flagged ambiguous (runner-up score > half the top): {amb / total:.0%}"]
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
