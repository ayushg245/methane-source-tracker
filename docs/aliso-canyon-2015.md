# Full-chain test on a published U.S. leak: Aliso Canyon, 2015 (Dec 3, 2026)

The Aliso Canyon blowout at the SS-25 gas storage well (Los Angeles County) leaked from
October 23, 2015 until the well was sealed on February 18, 2016, at tens of tonnes of methane
per hour (CARB estimated 30 t/h on Dec 22, 2015). It is one of the best documented U.S. methane
events and a fair first test for Sentinel-2.

Well location: 34.315088 N, 118.564081 W, from the California state GIS layer for well
Standard Sesnon 25 (API 037-00776, GPS source).

## Data and method

- Sentinel-2 Level-1C (top of atmosphere) from Google's public archive, reprocessed collection
  (baseline 05.00), tile 11SLU, relative orbit 27 (orbit 70 does not cover the well).
  The L2A archive used for the Permian work only starts in 2017, so this adds an L1C reader
  (`src/mst/l1c.py`, `scripts/fetch_l1c_stack.py`).
- 5 x 5 km window around the well, 20 m pixels; scenes kept when at least 85% of pixels are clear.
- MBMP reference: median of the four clear passes just before the leak (Aug 3 to Oct 22, 2015).
- Wind: NOAA HRRR 10 m analysis at 19 UTC, rotated from the HRRR grid to true north
  (about 13 degrees at this longitude; this fix also applies to the Permian work, where the
  rotation is about 3 degrees).
- Automatic check (`site_plume` in `src/mst/detect.py`): a below-background, wind-aligned
  (within 60 degrees), elongated component touching the well, with the well at its upwind end.
  The same check is run at 159 control points at least 800 m from the well, on every date.
  Settings were fixed before this test (k = 2, 80 m touch radius). Looser settings did not find
  more leak dates and raised false alarms (see the sweep below).

## Results (`results/aliso2015/`)

| | Dates | Flagged at the well |
|---|---|---|
| During the leak, clear | 6 | 1 (Nov 11, 2015) |
| Before the leak or after it was sealed, clear (wind available) | 20 | 0 |
| Control points, all dates | 26 x 159 | 2% |

- By eye, a plume about 1 to 1.5 km long starts at the well and runs south-southwest on Nov 11
  and Nov 21, 2015, in line with the HRRR northeasterly wind (from 36 and 29 degrees). No such
  streak appears on any pre-leak date.
- The automatic check flags Nov 11 and misses Nov 21, where the plume begins one or two pixels
  downwind of the well.
- From late December on, the maps are dominated by surface change (winter rain and greening on
  the hills) relative to the dry-season references, and the plume cannot be separated.

Settings sweep (k, touch radius in px): (2.0, 4) 1/6 leak dates, 0/20 clean, 2.0% controls;
(2.0, 6) 2/6, 0/20, 3.5%; (2.0, 8) 2/6, 1/20, 5.0%; looser thresholds 1/6 with more false flags.

## What it means

- The retrieval sees a real U.S. leak at the right place on clear days, with the plume pointing
  downwind, using only open data.
- The weak point is the background: a fixed dry-season reference fails once the surface
  changes. Next step: a per-pixel regression background over many dates (Ehret et al. 2022),
  which should recover the December to February dates, then re-run this test unchanged.
- Blind search over the whole 5 km window (no known site) still picks terrain features, so the
  tool should check candidate sites (pads found in the imagery, later public well records)
  rather than search blindly.

Data: Contains modified Copernicus Sentinel data 2015-2017. Wind: NOAA HRRR via AWS Open Data.

## Update (Dec 4, 2026): regression background

`regression_background` in `src/mst/retrieval.py` (after Ehret et al. 2022) models each date's
MBSP map as an offset plus a weighted sum of the six most-correlated clean dates from either
season (2015 dry season and the 2016-17 winter), and keeps the residual. Run with
`--ref-policy regress`, same detector settings as above (`results/aliso2015/series_regression.csv`):

| | Pre-leak median reference | Regression background |
|---|---|---|
| Leak dates flagged | 1 of 6 | 1 of 6 (Nov 11) |
| Clean dates flagged | 0 of 20 | 0 of 20 |
| Control points flagged | 2.0% | 1.7% |
| Background noise on leak dates | baseline | 10 to 25% lower |
| Nov 11 plume mask length | 350 m | 906 m |

The November plumes stand out more clearly, but the December to February dates are still not
recovered: Jan 20 is hazy, and on Dec 21 and 31 the strongest feature is a change at the well site
itself, which is probably surface work on the site during the leak (not checked). The two clear
November detections remain the result to cite. `results/aliso2015/background_comparison.png`
shows both backgrounds side by side.

## Update, December 6: trained detector

A small neural network trained on simulated plumes planted in real Sentinel-2 maps from other
places (never Aliso Canyon) now does the site check. At a threshold set for 1% false alarms on
held-out synthetic data, it flags the well on 3 of the 6 clear leak dates (November 11 and 21,
clearly; December 21, faintly), on none of the 20 clean dates, and at about 1% of control points.
The result is the same with the pre-leak and the regression background. Scores per date:
`results/aliso2015/cnn_eval_regression.csv` and `cnn_eval_preleak.csv`.

![Detector view](../results/aliso2015/cnn_patches.png)
