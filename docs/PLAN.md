# Build plan

Goal: a public, maintained tool that detects U.S. oil and gas methane plumes in Sentinel-2,
quantifies them, attributes each to a likely source facility, and reports its own accuracy
against independent catalogs. First region: the Permian Basin (Texas and New Mexico).

## Architecture

```
Sentinel-2 L2A COGs (AWS)  ->  retrieval (MBSP/MBMP)  ->  plume mask  ->  rate (IME x wind)
                                                              |
             state well + facility records  ->  upwind source scoring  ->  likely source + confidence
                                                              |
                         Carbon Mapper / MARS  ->  validation metrics
                                                              |
             GitHub Actions (scheduled) -> GeoJSON/CSV in repo -> static map on GitHub Pages
```

| Stage | Method | Status |
|---|---|---|
| Ingest | Windowed reads of B11, B12, SCL from `sentinel-cogs` (AWS Open Data). Later: L1C from Google's public Sentinel-2 bucket, which matches the literature. | Working |
| Retrieval | MBSP and MBMP (Varon 2021). Reference = median of the N previous clear passes. Next: per-pixel regression background (Ehret 2022), and a radiative-transfer lookup (HITRAN absorption) to turn fractional change into methane column (mol/m2). | Working (fractional change) |
| Detection | v1: robust z-score threshold plus connected components plus shape rules (elongated, starts at an asset). v2: small U-Net trained on MARS-S2L confirmed plumes and Carbon Mapper plumes, with negatives from the same sites on clean days. | Next |
| Quantification | Integrated mass enhancement over the plume, times effective wind U_eff calibrated from 10 m wind (Varon 2018/2021). Wind: NOAA HRRR 3 km hourly, public on AWS. Uncertainty from wind error and background noise. | Planned |
| Source tracing | Plume origin = upwind end of the mask along the HRRR wind direction. Candidates within 2 km from Texas RRC wells and facilities, New Mexico OCD wells, and EPA GHGRP facilities. Score: distance to origin, angle off the wind line, well status and production, past detections at that site. Output top 3 with normalized scores; report "ambiguous" when the top two are close. | Planned |
| Validation | Match detections to Carbon Mapper and MARS plumes by place (within 500 m) and time (same day where possible). Metrics: detection precision and recall at matched overpasses, rate bias, and top-1 source accuracy (our site = their attributed site within 200 m). | Planned |
| Publishing | Weekly GitHub Actions job writes GeoJSON and CSV to the repo; MapLibre static map on GitHub Pages; tagged releases archived with a DOI. | Planned |

## Data sources and terms (read Dec 2-3, 2026)

| Data | Access | Terms that matter |
|---|---|---|
| Sentinel-2 L1C/L2A (Copernicus) | AWS `sentinel-cogs` and Google public bucket, no account | Free, full and open. Credit "Contains modified Copernicus Sentinel data". |
| Carbon Mapper plumes | Data portal account (Ayush registers) | Terms of Use (Jan 13, 2026): no commercial use; attribution required ("Data by Carbon Mapper"); redistributed derivatives under the same non-commercial terms; license is revocable. |
| UNEP IMEO MARS / MARS-S2L | methanedata.unep.org (public 30 days after detection); MARS-S2L dataset about 100 GB | MARS-S2L and its models: CC BY-NC-SA 4.0, cite Mateo-Garcia et al. (arXiv:2511.21777). |
| NOAA HRRR wind | AWS Open Data, no account | U.S. government data, no restrictions. |
| Texas RRC, New Mexico OCD, EPA GHGRP | Public downloads | Public records. Check each download page's notes before bulk use. |
| Google Earth Engine (optional) | Noncommercial Cloud project | Free noncommercial tier (150 EECU-hours a month); annual reverification. Not needed for v1. |

Consequence: code stays MIT. Any model trained on MARS-S2L or Carbon Mapper data, and any outputs
that include their data, are released only for non-commercial use with share-alike terms. A free
public tool fits this.

## Compute and cost

- Retrieval reads small windows (3 to 5 km) per site per date: seconds each, no bulk downloads.
- Weekly runs over a few hundred Permian sites fit in GitHub Actions' free minutes for public repos.
- Model training: a small U-Net on CPU, or a free notebook GPU. Expected cost: $0.

## Milestones

| By | Deliverable |
|---|---|
| Dec 12, 2026 | v1 detection (threshold + shape rules) on the 2020 Permian event and 5 more known cases |
| Dec 23, 2026 | HRRR wind, plume rate estimates with uncertainty |
| Jan 9, 2027 | Source scoring against Texas RRC and NM OCD records |
| Jan 23, 2027 | Validation report against Carbon Mapper and MARS; first accuracy figures |
| Feb 6, 2027 | Public map on GitHub Pages, weekly automated runs, v0.1 release with DOI |
| Feb-Mar 2027 | Short paper or preprint; workshop submission |

## Notes for the petition

- The repo is under Ayush's GitHub account. Ayush reviews each change and makes the design
  decisions, so the commit history and issues show his own work.
- AI-assisted code is marked in commit trailers. Describe the tool's development accurately.
- Useful evidence later: the release DOI, a preprint, people or groups who use the outputs, and letters from them.
