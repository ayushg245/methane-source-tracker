# First validation against Carbon Mapper (Dec 3, 2026)

Reference: Carbon Mapper airborne methane plumes in Texas and New Mexico (GAO and AVIRIS-NG,
Sept 2019 to Oct 2021, 4,793 plumes; data by Carbon Mapper, non-commercial use). The raw plume
list is not stored in this repo.

Method: plumes with emission >= 1,000 kg/h (466) paired with a Sentinel-2 L2A scene on the same day
(`scripts/match_overpasses.py`: 194 pairs, 177 with scene cloud <= 20%). For each, MBMP with the median
of the 3 previous clear passes as reference, then the v1 detector (robust 2.5-sigma threshold,
connected component of >= 12 pixels touching the plume point) at the plume, and at a control point
1.2 km away in the same scene (`scripts/validate_matches.py`).

| Carbon Mapper rate | Usable pairs | Detected at plume | Detected at control |
|---|---|---|---|
| 1-2 t/h | 66 | 6 | 4 |
| 2-4 t/h | 37 | 0 | 1 |
| >= 4 t/h | 5 | 1 | 0 |

69 pairs were dropped: 66 for clouds over the 3 km window, 3 for read errors.

Reading: at these rates the v1 Sentinel-2 detector does no better than chance. Reasons, in likely
order of weight: (1) 1-4 t/h is at or below Sentinel-2's practical detection limit over the
heterogeneous Permian surface (cropland, pads, roads); (2) aircraft and satellite times differ by up to
several hours and many sources are intermittent; (3) the v1 detector and L2A input are basic.

Implications for the plan:
- Validate the Sentinel-2 path on plumes known to be Sentinel-2-visible (UNEP MARS, Ehret 2022) rather
  than on airborne-only plumes.
- Upgrade the retrieval: L1C input, per-pixel regression background (Ehret 2022), a learned detector.
- Use Carbon Mapper plumes for the source-attribution test (their origin points are precise) and add a
  more sensitive public instrument (for example NASA EMIT) if smaller leaks are in scope.
