"""Pair reference plumes (e.g. Carbon Mapper) with same-day Sentinel-2 scenes.

Input: a CSV with plume_id, plume_latitude, plume_longitude, datetime, emission_auto (kg/h).
Output: CSV of plume, tile, scene item, and scene cloud cover.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date

from mst.sentinel2 import list_scenes
from mst.tiles import best_tile


def main():
    p = argparse.ArgumentParser()
    p.add_argument("plumes")
    p.add_argument("--min-rate", type=float, default=1000, help="kg/h")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = [r for r in csv.DictReader(open(a.plumes, newline="", encoding="utf-8"))
            if r["emission_auto"] and float(r["emission_auto"]) >= a.min_rate]
    print(len(rows), "plumes above", a.min_rate, "kg/h")
    scene_cache: dict[tuple[str, int, int], list] = {}
    out = []
    for r in rows:
        lat, lon = float(r["plume_latitude"]), float(r["plume_longitude"])
        d = date.fromisoformat(r["datetime"][:10])
        t = best_tile(lat, lon)
        if t is None:
            continue
        key = (t, d.year, d.month)
        if key not in scene_cache:
            first = date(d.year, d.month, 1)
            last = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
            from datetime import timedelta
            scene_cache[key] = list_scenes(t, first, last - timedelta(days=1))
        for s in scene_cache[key]:
            if s.day == d:
                out.append({"plume_id": r["plume_id"], "lat": lat, "lon": lon, "datetime": r["datetime"],
                            "rate_kgh": round(float(r["emission_auto"])), "wind_dir": r["wind_direction_avg_auto"],
                            "wind_speed": r["wind_speed_avg_auto"], "tile": t, "item": s.item_id,
                            "cloud": s.cloud_cover})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["plume_id"])
        w.writeheader()
        w.writerows(out)
    print(len(out), "same-day matches written to", a.out)


if __name__ == "__main__":
    main()
