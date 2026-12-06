"""Plot the wind-aligned patch at the source for chosen dates, with the detector's score."""
import argparse, csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mst.simplume import SRC_COL, SRC_ROW, canonical_patch, normalise

p = argparse.ArgumentParser()
p.add_argument("--maps"); p.add_argument("--eval"); p.add_argument("--title"); p.add_argument("--out")
p.add_argument("--days", nargs="*")
a = p.parse_args()
z = np.load(a.maps); row, col = (int(v) for v in z["src_rc"])
ev = {r["day"]: r for r in csv.DictReader(open(a.eval))}
days = a.days or [d for d, r in ev.items() if r["in_event"] == "1"]
fig, ax = plt.subplots(1, len(days), figsize=(2.4 * len(days), 2.9))
for x, d in zip(np.atleast_1d(ax), days):
    q = normalise(canonical_patch(z[d], row, col, float(ev[d]["wind_from"])))
    x.imshow(q, cmap="RdBu", vmin=-4, vmax=4)
    x.plot(SRC_COL, SRC_ROW, "k^", ms=6)
    x.set_title(f"{d}\np={float(ev[d]['p_source']):.2f}{' flagged' if ev[d]['flag'] == '1' else ''}", fontsize=8)
    x.set_xticks([]); x.set_yticks([])
fig.suptitle(a.title + " (wind blows down; triangle = source; red = dimming in band 12)", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(a.out, dpi=130)
