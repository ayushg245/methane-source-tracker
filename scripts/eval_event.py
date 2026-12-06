"""Score real event maps with the trained detector, at the source and at control points.

Reads the outputs of event_series.py (mbmp_maps.npz with src_rc, series.csv with wind_from)
and reports, per date, the detector's probability at the known source and the share of
control points (a grid at least 800 m from the source) that cross the same threshold.
"""
from __future__ import annotations

import argparse
import csv
import json
import math

import numpy as np

from mst.cnn import load, score
from mst.simplume import CROP, canonical_patch, normalise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--maps", required=True)
    p.add_argument("--series", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--report", required=True, help="report.json from training (gives the threshold)")
    p.add_argument("--pixel-m", type=float, default=20.0)
    p.add_argument("--search-px", type=int, default=0,
                   help="also score points within this many pixels of each site and control point and keep "
                        "the highest (a site's listed coordinates can be ~100 m off)")
    p.add_argument("--wind-jitter", type=float, default=0.0,
                   help="also try the wind direction +/- this many degrees and keep the highest")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    thr = json.load(open(a.report))["threshold_1pct"]
    model = load(a.model)
    z = np.load(a.maps)
    row, col = (int(v) for v in z["src_rc"])
    rows = {r["day"]: r for r in csv.DictReader(open(a.series))}
    out = []
    for day, rec in rows.items():
        if day not in z or not rec.get("wind_from"):
            continue
        dr = z[day]
        h, w = dr.shape
        half = CROP // 2 + 1
        grid = range(half, h - half, 10)
        controls = [(r_, c_) for r_ in grid for c_ in grid
                    if math.hypot(r_ - row, c_ - col) * a.pixel_m >= 800]
        wdir = float(rec["wind_from"])
        offs = [(dr_, dc_) for dr_ in range(-a.search_px, a.search_px + 1, 2)
                for dc_ in range(-a.search_px, a.search_px + 1, 2)
                if dr_ * dr_ + dc_ * dc_ <= a.search_px ** 2] or [(0, 0)]
        winds = [wdir] if not a.wind_jitter else [wdir - a.wind_jitter, wdir, wdir + a.wind_jitter]
        pts = [(row, col)] + controls
        best = []
        for r_, c_ in pts:
            patches = [q for dr_, dc_ in offs for w_ in winds
                       if (q := canonical_patch(dr, r_ + dr_, c_ + dc_, w_)) is not None]
            best.append(float(score(model, np.stack([normalise(q) for q in patches])).max()) if patches else np.nan)
        pr = np.array(best)
        if not np.isfinite(pr[0]):
            continue
        pr = np.concatenate([pr[:1], pr[1:][np.isfinite(pr[1:])]])
        out.append(dict(day=day, in_event=int(rec["in_event"]), wind_from=wdir,
                        p_source=round(float(pr[0]), 3), flag=int(pr[0] > thr),
                        control_flag_rate=round(float(np.mean(pr[1:] > thr)), 3),
                        n_controls=len(pr) - 1, rule_flag=rec.get("site_flag", "")))
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    ev = [r for r in out if r["in_event"]]
    cl = [r for r in out if not r["in_event"]]
    print(f"threshold {thr:.3f}")
    for r in out:
        print(r)
    print(f"leak days flagged {sum(r['flag'] for r in ev)}/{len(ev)}; clean days flagged {sum(r['flag'] for r in cl)}/{len(cl)}; "
          f"control flag rate {np.mean([r['control_flag_rate'] for r in out]):.3f}")


if __name__ == "__main__":
    main()
