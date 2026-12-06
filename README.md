# methane-source-tracker

Finds large methane plumes from U.S. oil and gas sites in free Sentinel-2 satellite imagery,
estimates how much methane each is releasing, and names the facility it most likely came from,
with a confidence score. Every attribution is checked against independent plume catalogs
(Carbon Mapper, UNEP MARS) so the tool reports a measured accuracy, not just a map.

Status: early prototype. Retrieval, site finding, a trained plume detector and simulated source
tracing work and are measured below; quantification and EMIT support are next. See [docs/PLAN.md](docs/PLAN.md) for the full build plan.

## How it works

1. **Images:** Sentinel-2 bands 11 (1.6 um) and 12 (2.2 um) over each oil and gas field, read as
   small windows from the public AWS Open Data archive. No account needed.
2. **Retrieval:** methane absorbs in band 12 but barely in band 11. The multi-band single-pass ratio
   `(c*B12 - B11)/B11` drops where methane dims band 12. Subtracting the same ratio from earlier
   clear passes removes surface features (multi-band multi-pass, Varon et al. 2021).
3. **Detection:** each candidate site's map is rotated so the HRRR wind blows down the image, and a
   small CNN (`mst.cnn`) judges whether a plume starts at the site. It is trained on simulated plumes
   planted in real Sentinel-2 maps (`mst.simplume`, `scripts/train_detector.py`); weights and the
   validation report are in `models/`.
4. **Quantification:** integrated mass enhancement times effective wind speed from NOAA HRRR (planned).
5. **Source tracing:** find the plume's upwind origin and score nearby wells and facilities from
   public state and EPA records by distance, alignment with the wind, activity and history (planned).
6. **Validation:** compare detections and attributions with Carbon Mapper and MARS (planned).

## First result

The 2020 Permian Basin event that Ehret et al. (2022) report at 31.7335, -102.0421, with no
emissions before July 9, 2020. The rolling multi-pass retrieval shows narrow band-12 dimming streaks
starting at the site on several clear days from July 11, 2020 onward, and none of that shape on
most June scenes. A faint streak on June 26 and surface-moisture artifacts on July 29 show why a
detection model and wind checks are still needed. This is a visual check, not yet a validated detection.

![MBMP panels](results/permian2020/panels.png)

Reproduce:

```
pip install -e .
python scripts/scan_site.py --lat 31.7335 --lon -102.0421 --tile 14SKA \
    --start 2020-06-10 --end 2020-09-10 --half-size-m 1500 --out results/permian2020
```

## Results so far

A one-page summary of all results, with a map, is in https://ayushg245.github.io/methane-source-tracker/ (source in `docs/`).


- **Trained detector (synthetic test, 10 held-out locations, 1% false alarms):** finds 21% / 55% /
  80% / 90% of plumes with peak band-12 dimming of 1-2% / 2-4% / 4-8% / 8-12%, against 5% / 17% /
  40% / 56% for the earlier rule-based check, which also had 2-4% false alarms.
- **Aliso Canyon, 2015 (California):** a plume starts at the leaking SS-25 well and runs
  downwind on clear November 2015 days, and on no pre-leak date. The trained detector flags the
  well on 3 of 6 clear leak dates (rule-based check: 1), on none of 20 clean dates, and at about 1%
  of control points. Later winter dates are lost to surface change; see
  [docs/aliso-canyon-2015.md](docs/aliso-canyon-2015.md).
- **Permian 2020 event:** the detector flags 1 of 12 clear leak dates and 1 of 74 other dates.
  The streaks are thin and appear to start about 100 m from the site coordinates used; snapping
  sites to detected well pads is the next fix. See `results/permian2020/`.
- **Source candidates and tracing (Permian):** see [docs/source-tracing-2026-12-03.md](docs/source-tracing-2026-12-03.md).
- **Detection limit:** small Permian leaks (1 to 4 t/h) are not detected; see
  [docs/validation-2026-12-03.md](docs/validation-2026-12-03.md).

![Aliso Canyon panels](results/aliso2015/panels.png)

![Detector view of Aliso Canyon leak days](results/aliso2015/cnn_patches.png)

Reproduce the detector (needs `pip install -e .[ml]`):

```
python scripts/fetch_backgrounds.py --out data/bg
python scripts/train_detector.py --bg data/bg --out models/run --n-train 60000 --n-val 12000 --epochs 8
python scripts/eval_event.py --maps <event_series out>/mbmp_maps.npz --series <...>/series.csv \
    --model models/plumenet-v1.pt --report models/plumenet-v1-report.json --out eval.csv
```

## Data and credits

- Contains modified Copernicus Sentinel data (free, full and open data policy).
- Carbon Mapper data, when used: "Data by Carbon Mapper", non-commercial use under its Terms of Use.
- UNEP IMEO MARS-S2L, when used: CC BY-NC-SA 4.0.

Code is MIT licensed. Outputs derived from Carbon Mapper or MARS data are shared only for
non-commercial use, on the same terms as those datasets.

## References

- Varon, D. J. et al. (2021). High-frequency monitoring of anomalous methane point sources with
  multispectral Sentinel-2 satellite observations. Atmos. Meas. Tech., 14, 2771-2785.
- Ehret, T. et al. (2022). Global tracking and quantification of oil and gas methane emissions from
  recurrent Sentinel-2 imagery. Environ. Sci. Technol. (arXiv:2110.11832).
