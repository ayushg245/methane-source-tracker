"""Turn Carbon Mapper plume GeoTIFFs into canonical-frame templates for training.

Usage: python scripts/build_templates.py --csv plumes.csv --tifs DIR_OR_ZIP --out data/cm_templates.npz

Each plume's source point and wind direction come from the Carbon Mapper plume list
(plume_latitude, plume_longitude, wind_direction_avg_auto); files are matched to it by plume_id.
Output holds the templates plus plume_id, longitude and emission, so training can hold out areas.
Keep the output out of the repo: it is derived from Carbon Mapper data (non-commercial terms).
"""
from __future__ import annotations

import argparse
import glob
import os
import tempfile
import zipfile

import numpy as np
import pandas as pd

from mst.cmplumes import read_enhancement, template


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--tifs", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = pd.read_csv(a.csv).set_index("plume_id")
    src = a.tifs
    if zipfile.is_zipfile(src):
        tmp = tempfile.mkdtemp()
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():
                if n.lower().endswith((".tif", ".tiff")) and ".." not in n and not n.startswith("/"):
                    z.extract(n, tmp)
        src = tmp
    files = glob.glob(os.path.join(src, "**", "*.tif*"), recursive=True)
    out, ids, lons, rates = [], [], [], []
    for f in files:
        name = os.path.basename(f)
        pid = next((i for i in d.index if name.startswith(i)), None)
        if pid is None or "plume" not in name.lower():
            continue
        r = d.loc[pid]
        if not np.isfinite(r.get("wind_direction_avg_auto", np.nan)):
            continue
        arr, t, crs = read_enhancement(f)
        tpl = template(arr, t, crs, r["plume_latitude"], r["plume_longitude"], float(r["wind_direction_avg_auto"]))
        if tpl is None or (tpl > 0.2).sum() < 4:
            continue
        out.append(tpl.astype(np.float32)); ids.append(pid)
        lons.append(r["plume_longitude"]); rates.append(r.get("emission_auto", np.nan))
    np.savez_compressed(a.out, templates=np.stack(out), plume_id=np.array(ids), lon=np.array(lons),
                        emission=np.array(rates))
    print(f"{len(out)} templates from {len(files)} files")


if __name__ == "__main__":
    main()
