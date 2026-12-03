"""Scan one site through time with the MBMP retrieval and save a panel of maps.

Example (the Permian 2020 event reported by Ehret et al. 2022, source estimated at 31.7335, -102.0421):
    python scripts/scan_site.py --lat 31.7335 --lon -102.0421 --tile 14SKA \
        --start 2020-06-01 --end 2020-10-31 --out results/permian2020
"""
from __future__ import annotations

import argparse
import csv
import os
from datetime import date

import numpy as np

from mst.retrieval import mbmp, mbsp, plume_score
from mst.sentinel2 import list_scenes, read_window

CLEAR_SCL = {4, 5, 6, 7}  # vegetation, bare soil, water, unclassified (cloud/shadow classes excluded)


def load(scene, lat, lon, half):
    a, transform, crs = read_window(scene, ["B11", "B12", "SCL"], lat, lon, half)
    clear = np.isin(a["SCL"], list(CLEAR_SCL))
    return a, clear


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--tile", required=True)
    p.add_argument("--ref-mode", choices=["rolling", "fixed"], default="rolling",
                   help="rolling: reference = median of the N previous clear scenes; fixed: median over --ref-start..--ref-end")
    p.add_argument("--ref-n", type=int, default=3)
    p.add_argument("--ref-start", type=date.fromisoformat)
    p.add_argument("--ref-end", type=date.fromisoformat)
    p.add_argument("--start", type=date.fromisoformat, required=True)
    p.add_argument("--end", type=date.fromisoformat, required=True)
    p.add_argument("--half-size-m", type=float, default=2500)
    p.add_argument("--max-cloud", type=float, default=30)
    p.add_argument("--min-clear", type=float, default=0.95, help="clear fraction needed in the window")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    def clear_scenes(s, e):
        out = []
        for sc in list_scenes(args.tile, s, e):
            if sc.cloud_cover is not None and sc.cloud_cover > args.max_cloud:
                continue
            try:
                a, clear = load(sc, args.lat, args.lon, args.half_size_m)
            except Exception as ex:  # missing asset in the archive
                print("skip", sc.item_id, ex)
                continue
            if clear.mean() < args.min_clear:
                print("cloudy window", sc.day)
                continue
            out.append((sc, mbsp(a["B11"], a["B12"], clear), a))
            print("ok", sc.day, f"cloud={sc.cloud_cover}")
        return out

    from datetime import timedelta
    if args.ref_mode == "fixed":
        refs = clear_scenes(args.ref_start, args.ref_end)
        if len(refs) < 2:
            raise SystemExit("need at least 2 clear reference scenes")
        targets = clear_scenes(args.start, args.end)
        pairs = [(t, [r[1] for r in refs]) for t in targets]
    else:
        # look back far enough to find N clear scenes before the first target date
        series = clear_scenes(args.start - timedelta(days=60), args.end)
        pairs = []
        for i, t in enumerate(series):
            if t[0].day < args.start or i < args.ref_n:
                continue
            pairs.append((t, [x[1] for x in series[i - args.ref_n:i]]))

    rows, panels = [], []
    for (sc, m, a), ref_mbsps in pairs:
        dr = mbmp(m, ref_mbsps)
        score = plume_score(dr)
        rows.append({"date": sc.day.isoformat(), "item": sc.item_id, "cloud": sc.cloud_cover,
                     "plume_score": round(score, 2), "min_dr_near_site": round(float(np.nanmin(
                         dr[dr.shape[0]//2-15:dr.shape[0]//2+15, dr.shape[1]//2-15:dr.shape[1]//2+15])), 4)})
        panels.append((sc.day, dr, score))
        np.save(os.path.join(args.out, f"mbmp_{sc.day}.npy"), dr.astype(np.float32))

    with open(os.path.join(args.out, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(panels)
    cols = min(6, n)
    rws = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(3 * cols, 3.2 * rws), squeeze=False)
    km = args.half_size_m / 1000
    for ax in axes.flat:
        ax.axis("off")
    for ax, (d, dr, s) in zip(axes.flat, panels):
        im = ax.imshow(dr, cmap="RdBu", vmin=-0.04, vmax=0.04, extent=(-km, km, -km, km))
        ax.plot(0, 0, "k+", ms=10)
        ax.set_title(f"{d}  score {s:.1f}", fontsize=9)
        ax.axis("on")
        ax.tick_params(labelsize=6)
    fig.colorbar(im, ax=axes, shrink=0.6, label="MBMP fractional change (negative = B12 dimming, possible CH4)")
    fig.suptitle(f"Sentinel-2 MBMP around {args.lat}, {args.lon} (tile {args.tile}); + = site; axes in km\n"
                 "Contains modified Copernicus Sentinel data 2020", fontsize=10)
    fig.savefig(os.path.join(args.out, "panels.png"), dpi=110, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
