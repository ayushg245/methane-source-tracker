"""Run detection and blind source location over a stack of L1C windows for a known event.

For each clear date, MBMP uses as reference the median MBSP of clear dates outside the event
window, from the same orbit and within ~5 weeks of the same day of year (same sun angle and
season, which matters in hilly terrain). Clean dates are scored the same way against the other
clean dates, as a control.

Blind source location does not use the known source: it takes the strongest plume-like
component in the whole window, measures its extent along the HRRR wind, and moves upwind from
its centre to the plume tip. That tip is compared with the true source.
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from datetime import date, datetime

import numpy as np
from pyproj import Transformer
from scipy import ndimage

from mst.detect import find_plume, robust_stats, site_plume
from mst.retrieval import mbsp, mbmp, plume_score, regression_background


def doy_dist(a: date, b: date) -> int:
    d = abs(a.timetuple().tm_yday - b.timetuple().tm_yday)
    return min(d, 365 - d)


def load(stack, blue_max=0.2):
    out = []
    for f in sorted(glob.glob(f"{stack}/*.npz")):
        z = np.load(f)
        name = os.path.basename(f)[:-4]
        d, orbit = name.split("_")
        b02, b11, b12 = z["B02"], z["B11"], z["B12"]
        ok = np.isfinite(b11) & np.isfinite(b12) & (b02 < blue_max)
        if ok.mean() < 0.85:
            continue
        out.append(dict(day=date.fromisoformat(d), orbit=orbit, mbsp=mbsp(b11, b12, ok),
                        transform=z["transform"], crs=str(z["crs"])))
    return out


def strongest_component(dr, k=2.5, min_px=12):
    med, sig = robust_stats(dr)
    below = np.nan_to_num(dr, nan=0.0) < med - k * sig
    below = ndimage.binary_opening(below, structure=np.ones((2, 2)))
    lab, n = ndimage.label(below, structure=np.ones((3, 3)))
    if n == 0:
        return None
    ids = np.arange(1, n + 1)
    sizes = ndimage.sum(np.ones_like(lab), lab, ids)
    mass = -ndimage.sum(np.nan_to_num(dr - med), lab, ids)
    mass[sizes < min_px] = 0
    if mass.max() <= 0:
        return None
    return lab == ids[int(np.argmax(mass))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stack", required=True)
    p.add_argument("--src-lat", type=float, required=True)
    p.add_argument("--src-lon", type=float, required=True)
    p.add_argument("--event-start", required=True)
    p.add_argument("--event-end", required=True)
    p.add_argument("--overpass-hour", type=int, default=19, help="UTC hour of the HRRR analysis")
    p.add_argument("--wind", action="store_true", help="fetch HRRR wind for blind location")
    p.add_argument("--ref-policy", choices=["season", "pre", "regress"], default="pre",
                   help="season: clean dates near the same day of year; pre: the clean dates just before the event; "
                        "regress: regression on all clean dates (Ehret et al. 2022)")
    p.add_argument("--n-refs", type=int, default=4)
    p.add_argument("--blue-max", type=float, default=0.2,
                   help="cloud test: top-of-atmosphere blue (B02) above this counts as cloud; bright desert "
                        "soil in summer needs about 0.3")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    e0, e1 = date.fromisoformat(a.event_start), date.fromisoformat(a.event_end)
    scenes = load(a.stack, a.blue_max)
    clean = [s for s in scenes if s["day"] < e0 or (s["day"] - e1).days > 14]

    def refs_for(s):
        if a.ref_policy == "regress":
            return [c for c in clean if c is not s and c["orbit"] == s["orbit"]]
        if a.ref_policy == "pre":
            pool = [c for c in clean if c is not s and c["orbit"] == s["orbit"] and c["day"] < e0]
            pool.sort(key=lambda c: abs((c["day"] - min(s["day"], e0)).days))
            return pool[:a.n_refs]
        pool = [c for c in clean if c is not s and c["orbit"] == s["orbit"] and doy_dist(c["day"], s["day"]) <= 35]
        if len(pool) < 2:
            pool = [c for c in clean if c is not s and doy_dist(c["day"], s["day"]) <= 45]
        pool.sort(key=lambda c: doy_dist(c["day"], s["day"]))
        return pool[:a.n_refs]

    t = scenes[0]["transform"]
    crs = scenes[0]["crs"]
    to_xy = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    sx, sy = to_xy.transform(a.src_lon, a.src_lat)
    px = t[0]
    col = int((sx - t[2]) / px)
    row = int((t[5] - sy) / px)
    rows, maps, masks = [], {}, {}
    # control points: a grid of locations at least 800 m from the source, away from the edges
    h = scenes[0]["mbsp"].shape[0]
    grid = range(20, h - 20, 15)
    controls = [(r_, c_) for r_ in grid for c_ in grid if math.hypot(r_ - row, c_ - col) * px >= 800]
    for s in scenes:
        refs = refs_for(s)
        if len(refs) < 2:
            continue
        if a.ref_policy == "regress":
            dr = regression_background(s["mbsp"], [r["mbsp"] for r in refs])
        else:
            dr = mbmp(s["mbsp"], [r["mbsp"] for r in refs])
        in_event = e0 <= s["day"] <= e1
        score = plume_score(dr, radius_px=15)
        rec = dict(day=s["day"].isoformat(), orbit=s["orbit"], in_event=int(in_event),
                   n_refs=len(refs), score=round(score, 2))
        if a.wind:
            from mst.wind import wind_at
            when = datetime(s["day"].year, s["day"].month, s["day"].day, a.overpass_hour)
            try:
                spd, wdir = wind_at(a.src_lat, a.src_lon, when)
            except FileNotFoundError:
                rec.update(wind_ms="")
                rows.append(rec)
                maps[s["day"].isoformat()] = dr
                print(rec, flush=True)
                continue
            rec.update(wind_ms=round(spd, 1), wind_from=round(wdir))
            pl = find_plume(dr, wdir)
            if pl is None:
                rec.update(plume=0)
            else:
                tr, tc = pl["tip"]
                rec.update(plume=1, plume_px=pl["n_px"], length_m=round(pl["length_px"] * px),
                           elong=round(pl["elong"], 1), angle_off_wind=round(pl["angle"]),
                           tip_to_src_m=round(math.hypot(tr - row, tc - col) * px))
                masks[s["day"].isoformat()] = pl["mask"]
            sp = site_plume(dr, row, col, wdir)
            rec.update(site_flag=int(sp is not None))
            if sp is not None:
                rec.update(site_plume_len_m=round(sp["length_px"] * px), site_angle=round(sp["angle"]))
                masks[s["day"].isoformat() + "_site"] = sp["mask"]
            flags = [site_plume(dr, r_, c_, wdir) is not None for r_, c_ in controls]
            rec.update(control_flag_rate=round(float(np.mean(flags)), 3))
        rows.append(rec)
        maps[s["day"].isoformat()] = dr
        print(rec, flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(f"{a.out}/series.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(f"{a.out}/mbmp_maps.npz", **maps, src_rc=np.array([row, col]))
    np.savez_compressed(f"{a.out}/plume_masks.npz", **masks)


if __name__ == "__main__":
    main()
