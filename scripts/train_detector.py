"""Train PlumeNet on simulated plumes planted in real Sentinel-2 residual maps.

1. For every background location, compute the MBSP of each clear date and its regression
   residual against the location's other dates (the same background method as the real runs).
2. Split locations into training and validation (whole locations held out).
3. Make samples: a random point and wind direction give a canonical patch. Half get a plume
   that starts within 2 px of the point (with up to +/-20 deg wind error); the rest are clean, or
   carry a plume that starts elsewhere (upwind of the point or off to the side), labelled 0.
4. Train, then report results on the held-out locations, alongside the rule-based detector
   (`site_plume`) run on the very same patches.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import torch
from scipy import ndimage
from torch import nn

from mst.cnn import PlumeNet
from mst.detect import site_plume
from mst.retrieval import mbsp, regression_background
from mst.simplume import PATCH, SRC_COL, SRC_ROW, canonical_patch, normalise, plume_field

CLEAR = [4, 5, 6, 7]


def residuals_for_site(files):
    maps = []
    for f in files:
        z = np.load(f)
        ok = np.isin(z["SCL"], CLEAR) & (z["B11"] > 0) & (z["B12"] > 0)
        if ok.mean() < 0.9:
            continue
        b11 = np.where(ok, z["B11"], np.nan)
        b12 = np.where(ok, z["B12"], np.nan)
        try:
            maps.append(mbsp(np.nan_to_num(b11), np.nan_to_num(b12), ok))
        except ValueError:
            continue
    out = []
    for i, m in enumerate(maps):
        refs = [r for j, r in enumerate(maps) if j != i]
        if len(refs) >= 4:
            out.append(regression_background(m, refs).astype(np.float32))
    return out


def place_template(tpl, r0, c0, rng, wind_sd):
    """Move a canonical template's source to (r0, c0), with a random turn for wind error and a
    random mirror (both leave the 'plume starts here and runs downwind' meaning intact)."""
    t = tpl[:, ::-1] if rng.uniform() < 0.5 else tpl
    ang = float(np.clip(rng.normal(0, wind_sd), -2.3 * wind_sd, 2.3 * wind_sd))
    big = np.zeros((PATCH * 3, PATCH * 3))
    br, bc = PATCH + SRC_ROW, PATCH + SRC_COL
    big[PATCH:2 * PATCH, PATCH:2 * PATCH] = t
    big = ndimage.rotate(big, ang, reshape=False, order=1)  # rotates about the canvas centre
    big = ndimage.shift(big, (1.5 * PATCH - br, 1.5 * PATCH - bc), order=1)  # source to centre
    top, left = int(round(1.5 * PATCH - r0)), int(round(1.5 * PATCH - c0))
    out = np.clip(big[top:top + PATCH, left:left + PATCH], 0, None)
    return out / (out.max() + 1e-12)


def make_sample(args):
    resid, seed, amp_range, cfg = args
    rng = np.random.default_rng(seed)
    h, w = resid.shape
    half = 50
    for _ in range(20):
        r = rng.integers(half, h - half - 1)
        c = rng.integers(half, w - half - 1)
        ang = rng.uniform(0, 360)
        p = canonical_patch(resid, r, c, ang)
        if p is not None and np.isfinite(p).all():
            break
    else:
        return None
    kind = rng.choice(["pos", "clean", "upwind", "side"], p=[0.5, 0.25, 0.125, 0.125])
    amp = float(np.exp(rng.uniform(np.log(amp_range[0]), np.log(amp_range[1]))))
    label = 0
    if kind != "clean":
        if kind == "pos":
            # source anywhere within `tol` px of the candidate point (listed coordinates are inexact)
            rad, th = cfg["tol"] * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            r0, c0 = SRC_ROW + rad * np.cos(th), SRC_COL + rad * np.sin(th)
            label = 1
        elif kind == "upwind":  # a plume from further upwind that drifts over the candidate point
            r0 = SRC_ROW - rng.uniform(cfg["gap"], cfg["gap"] + 14)
            c0 = SRC_COL + rng.uniform(-2, 2)
        else:
            r0 = SRC_ROW + rng.uniform(-4, 10)
            c0 = SRC_COL + rng.choice([-1, 1]) * rng.uniform(cfg["gap"], cfg["gap"] + 12)
        tpls = cfg.get("templates")
        if tpls is not None and rng.uniform() < cfg["template_frac"]:
            field = place_template(tpls[rng.integers(len(tpls))], r0, c0, rng, cfg["wind_sd"])
            p = p - amp * field
            return normalise(p), label, amp, kind
        field = plume_field(rng, r0=r0, c0=c0, length_px=rng.uniform(10, 50),
                            spread=rng.uniform(cfg["spread_min"], 0.25),
                            sigma0=rng.uniform(cfg["sigma0_min"], 1.0 if cfg["sigma0_min"] >= 1 else 1.5),
                            meander=rng.uniform(0.2, 1.0), patchiness=rng.uniform(0.2, 0.8),
                            angle_deg=float(np.clip(rng.normal(0, cfg["wind_sd"]), -2.3 * cfg["wind_sd"],
                                                    2.3 * cfg["wind_sd"])))
        p = p - amp * field
    return normalise(p), label, amp if kind != "clean" else 0.0, kind


def build(maps, n, seed, amp_range, cfg, workers=4):
    rng = np.random.default_rng(seed)
    args = [(maps[rng.integers(len(maps))], int(rng.integers(1 << 31)), amp_range, cfg) for _ in range(n)]
    with Pool(workers) as pool:
        res = [r for r in pool.map(make_sample, args, chunksize=256) if r is not None]
    X = np.stack([r[0] for r in res])
    y = np.array([r[1] for r in res], dtype=np.float32)
    amp = np.array([r[2] for r in res], dtype=np.float32)
    kind = np.array([r[3] for r in res])
    return X, y, amp, kind


def rule_flags(X):
    return np.array([site_plume(x, SRC_ROW, SRC_COL, 0.0) is not None for x in X])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bg", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=80000)
    p.add_argument("--n-val", type=int, default=12000)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--amp-min", type=float, default=0.01)
    p.add_argument("--amp-max", type=float, default=0.12)
    p.add_argument("--val-frac", type=float, default=0.25)
    p.add_argument("--tol", type=float, default=2, help="positives: source within this many px of the point")
    p.add_argument("--gap", type=float, default=6, help="negatives: other sources at least this many px away")
    p.add_argument("--sigma0-min", type=float, default=1.0, help="narrowest plume width at the source (px)")
    p.add_argument("--spread-min", type=float, default=0.05)
    p.add_argument("--templates", help="npz from build_templates.py: real plume shapes")
    p.add_argument("--template-frac", type=float, default=0.5, help="share of planted plumes drawn from templates")
    p.add_argument("--holdout-lon", type=float, default=-103.0,
                   help="templates west of this longitude train, east of it are kept for testing")
    p.add_argument("--wind-sd", type=float, default=15, help="simulated wind-direction error (deg, sd)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)

    by_site = defaultdict(list)
    for f in sorted(glob.glob(f"{a.bg}/*.npz")):
        by_site[os.path.basename(f).rsplit("_", 1)[0]].append(f)
    sites = sorted(by_site)
    rng = np.random.default_rng(1)
    rng.shuffle(sites)
    nval = max(2, int(len(sites) * a.val_frac))
    val_sites, train_sites = sites[:nval], sites[nval:]
    with Pool(4) as pool:
        res = pool.map(residuals_for_site, [by_site[s] for s in sites])
    maps = dict(zip(sites, res))
    tr = [m for s in train_sites for m in maps[s]]
    va = [m for s in val_sites for m in maps[s]]
    print(f"sites {len(sites)} (train {len(train_sites)}, val {len(val_sites)}); maps train {len(tr)}, val {len(va)}", flush=True)

    amp = (a.amp_min, a.amp_max)
    cfg = dict(tol=a.tol, gap=a.gap, sigma0_min=a.sigma0_min, spread_min=a.spread_min, wind_sd=a.wind_sd)
    cfg_va = dict(cfg)
    if a.templates:
        z = np.load(a.templates)
        west = z["lon"] < a.holdout_lon
        cfg.update(templates=z["templates"][west], template_frac=a.template_frac)
        cfg_va.update(templates=z["templates"][~west], template_frac=a.template_frac)
        print(f"templates: {west.sum()} train (west of {a.holdout_lon}), {(~west).sum()} held out", flush=True)
    Xtr, ytr, _, _ = build(tr, a.n_train, 2, amp, cfg)
    Xva, yva, ava, kva = build(va, a.n_val, 3, amp, cfg_va)
    print("samples", Xtr.shape, Xva.shape, flush=True)

    model = PlumeNet()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.epochs * (len(Xtr) // 128 + 1))
    lossf = nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(np.clip(Xtr, -8, 8))[:, None]
    yt = torch.from_numpy(ytr)
    Xv = torch.from_numpy(np.clip(Xva, -8, 8))[:, None]
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(Xt), 128):
            idx = perm[i:i + 128]
            xb = Xt[idx]
            if torch.rand(1) < 0.5:  # mirror across the wind axis: a valid symmetry
                xb = torch.flip(xb, dims=[3])
            loss = lossf(model(xb), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(torch.cat([model(Xv[i:i + 512]) for i in range(0, len(Xv), 512)])).numpy()
        neg = pv[yva == 0]
        thr = float(np.quantile(neg, 0.99))
        print(f"epoch {ep + 1}: train loss {tot / len(Xt):.4f}; val detection at 1% false alarms {np.mean(pv[yva == 1] > thr):.3f}", flush=True)

    torch.save(model.state_dict(), f"{a.out}/plumenet.pt")
    neg = pv[yva == 0]
    thr = float(np.quantile(neg, 0.99))
    rule = rule_flags(Xva)
    bins = [0.01, 0.02, 0.04, 0.08, 0.12]
    rep = {"threshold_1pct": thr, "config": {k: v for k, v in cfg.items() if k != "templates"}, "n_val": int(len(yva)), "val_sites": val_sites, "bins": []}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (yva == 1) & (ava >= lo) & (ava < hi)
        rep["bins"].append({"amp": [lo, hi], "n": int(m.sum()), "cnn": float(np.mean(pv[m] > thr)),
                            "rule": float(np.mean(rule[m]))})
    for k in ["clean", "upwind", "side"]:
        m = kva == k
        rep[f"false_alarm_{k}"] = {"cnn": float(np.mean(pv[m] > thr)), "rule": float(np.mean(rule[m]))}
    json.dump(rep, open(f"{a.out}/report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
