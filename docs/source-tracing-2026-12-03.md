# Source candidates and source tracing, first results (Dec 3, 2026)

Area: 50 x 40 km north of Midland, Texas (lon -102.15 to -101.8, lat 31.55 to 32.0), tile 14SKA.

## 1. Finding sites in the imagery (`scripts/find_sites.py`, `src/mst/infrastructure.py`)

State well records were not available here, so candidate sources come from Sentinel-2 itself:
a median of three clear October 2020 scenes at 10 m, a white top-hat filter for compact bright
objects, a low-NDVI mask, and size and shape rules for pads (0.25 to 6 ha, compact, not road-like).

- 5,270 candidate sites in the box.
- Check against 390 Carbon Mapper plume source points in the box (data by Carbon Mapper):

| Distance to nearest detected site | Carbon Mapper sources | Random points |
|---|---|---|
| <= 50 m | 27% | 2% |
| <= 100 m | 48% | 9% |
| <= 200 m | 62% | 31% |

Median distance: 103 m for sources, 286 m for random points. Sources sit on detected sites far more
often than chance, but half are missed, mostly small pads and sites merged with neighbours. Joining
public well records later would close most of that gap and add operator names.

## 2. Wind (`src/mst/wind.py`)

NOAA HRRR 10 m analyses, byte-range reads of only the U and V fields. Spot check against the HRRR
wind Carbon Mapper reports for eight flight hours: speeds within 0.3 m/s except one, directions within
about 10 degrees.

## 3. Tracing a plume to a site (`src/mst/attribution.py`, `scripts/simulate_attribution.py`)

Each site within 1 km of the plume's upwind tip is scored by distance to the tip and angle off the
wind line; scores are normalised into relative confidence.

Carbon Mapper's public table gives only a fixed box (about 540 m) around each source, not the plume
shape, so a direct test is not possible: the box centre already sits on the source. Instead, at the
179 Carbon Mapper sources that match a detected site, plumes were simulated drifting 300 to 900 m
downwind on the real HRRR wind, with errors added, and traced back among all 5,270 detected sites
(5 draws each):

| Wind direction error | Top-1 correct | True site in top 3 | Nearest-site baseline | Flagged ambiguous |
|---|---|---|---|---|
| +/- 10 deg | 90% | 99% | 38% | 27% |
| +/- 20 deg | 78% | 95% | 38% | 33% |
| +/- 30 deg | 67% | 88% | 38% | 39% |

Plume position error was +/- 60 m. These are simulations at real site layouts, and they are optimistic
because the plume length is known. The real test needs retrieved plume shapes from Sentinel-2 at
sources large enough to be seen.
