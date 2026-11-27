# Valencia 2024 flood mapping: Sentinel-1 flood extent and building exposure

[![CI](https://github.com/JackPhilpott/valencia-2024-flood-mapping/actions/workflows/ci.yml/badge.svg)](https://github.com/JackPhilpott/valencia-2024-flood-mapping/actions/workflows/ci.yml)

On 29 October 2024 an isolated high-altitude low (a cut-off low, locally called a DANA) brought torrential rain
to Valencia province ([Rombeek, Hrachowitz & Uijlenhoet 2025](https://doi.org/10.5194/hess-29-6715-2025)). Flash floods on the
Rambla del Poyo and the river Magro swept through L'Horta Sud and the Ribera, south and west of Valencia city.
At least 232 people died, according to the official count of the judge leading the court investigation
([Ara, September 2026](https://en.ara.cat/society/the-judge-of-the-dana-raises-to-232-the-number-of-deaths-in-the-catastrophe_1_5839154.html)),
and homes, roads and businesses were destroyed.

This repository is a small, open-data sample of rapid flood mapping for that area. It:

1. maps the **flood extent visible in the first Sentinel-1 radar pass after the event** (31 October 2024,
   18:02 UTC), using rules fixed in advance, and scores it against the Copernicus Emergency Management Service
   (CEMS) delineations, by stratum (built-up, rice paddies, other land);
2. runs an **openly licensed, pretrained building-extraction model** on the national PNOA orthophoto for
   1.44 km² and checks it against Catastro building footprints;
3. builds a **static web map** (Leaflet, before/after swipe) for embedding in a website.

Results describe flood extent and building exposure **at image time**. They are not a damage assessment.

![Web map: Sentinel-1 radar before (left) and after (right) the flood, with the detected flood extent and the Copernicus EMS outline](outputs/web_screenshot.png)

*The web map ([`docs/index.html`](docs/index.html)). Left of the handle: median radar of three passes before the
event. Right: the pass of 31 October 2024, 19:02 local time, with the detected flood extent. Black lines: the CEMS
"Flooded area" outline from optical imagery of the same morning.*

## How it works

### Part 1: flood extent from Sentinel-1

**Study area.** The 29 municipalities of L'Horta Sud (the lower Rambla del Poyo), the Albufera Natural Park
(the lake and its rice fields) and the lower Magro, 793.8 km², from the IGN's municipal boundaries
([`data/study_area.geojson`](data/study_area.geojson); the list is in [`config.yml`](config.yml)). The upper Poyo
and the upper Magro (Chiva, Utiel, Requena) are outside it: radar water mapping does not work in their narrow,
steep valleys.

**Passes.** Only Sentinel-1A was flying in 2024 (Sentinel-1B failed in December 2021; 1C launched in December
2024), so the first look came two days after the flood. Every pass over the area is listed in
[`outputs/s1_passes.csv`](outputs/s1_passes.csv). Times are measured from the event time CEMS gives
(29 October 2024, 14:30 UTC).

| Relative orbit | First pass after the event (UTC) | Local time | Hours after | Covers study area | Used |
| :- | :- | :- | -: | -: | :- |
| 103 ascending | 2024-10-31 18:02 | 19:02 CET | 51.5 | 100% | primary map |
| 110 descending | 2024-11-01 06:02 | 07:02 CET | 63.5 | 59.5% | secondary map |
| 8 descending | 2024-11-06 06:10 | 07:10 CET | 183.7 | 53.9% | no (more than 72 h) |
| 30 ascending | 2024-11-07 17:54 | 18:54 CET | 219.4 | 64.9% | no (more than 72 h) |

**Detection** ([`src/vfm/detect.py`](src/vfm/detect.py)). Earth Engine only selects the passes and resamples
them to a 10 m grid (EPSG:25830); every rule runs locally in numpy and counts whole pixels.

- Baseline: the per-pixel median of the three previous passes of the same orbit (25 September, 7 and
  19 October 2024 for orbit 103). Every pass gets a 5 × 5 mean on linear backscatter (VV).
- A pixel is flooded if VV fell by **at least 3 dB** against the baseline **and** is **−15 dB or darker**
  after the event. Patches smaller than 10 pixels (0.1 ha) are dropped.
- Masked: permanent water (JRC Global Surface Water, water 10 or more months a year) and slopes of 5° or more
  (HydroSHEDS 3″ DEM). The [UN-SPIDER recommended practice](https://www.un-spider.org/advisory-support/recommended-practices/recommended-practice-google-earth-engine-flood-mapping) uses the same two datasets, with a stricter
  5% slope limit.
- **Rice fields.** The Albufera paddies are flooded on purpose in late autumn, so a paddy pixel
  (CORINE 2018 class 213) counts as event flood only if the same method, on the same orbit, does **not** also flag
  it in the two 2023 passes that bracket the same calendar date (25 October and 6 November 2023 for orbit 103).
  Paddy water seen in both years is reported as seasonal and left out. I chose this over masking all paddies
  because the paddies were also where the floodwater spread, and masking them would throw that away.
- Strata: built-up (ESA WorldCover 2021), rice paddies (CORINE), other non-urban land.

**Validation** ([`src/vfm/reference.py`](src/vfm/reference.py)). CEMS activation EMSR773, only from imagery
independent of Sentinel-1:

- *AOI01 (Valencia province)*: the "Flooded area" polygons CEMS drew from **Sentinel-2 (31 Oct, 10:51 UTC)**.
  Its polygons from Sentinel-1 are left out, because they come from the same pass as this map. The Sentinel-2
  scene was 36-47% cloudy over the study area, so only pixels that were clear in it (Cloud Score+ ≥ 0.6) are scored.
- *AOI03 (Horta Sud)* and *AOI04 (Algemesí)*: VHR optical delineations (GeoEye-1 and WorldView-2,
  31 Oct, 10:22 UTC), minus their "Not Analysed" areas.

Positives are CEMS "Flooded area" (standing water). "Flood trace" (mud left after the water drained) is not water
to a radar, so it counts as a negative, and detections inside it are reported on their own.

**Rules set in advance.** All the rules above, and how the scores are computed, were fixed in
[`config.yml`](config.yml), and their SHA-256 was recorded at 2026-11-27 19:18:20 UTC
([`outputs/preregistration.json`](outputs/preregistration.json)) before the validation first ran. `phase1.py
validate` refuses to run if they change. Git history cannot show this, because the first commit came later.
The rules changed three times before validation, and never after:

- the coverage rule for secondary orbits was added once the pass list showed only orbit 103 covers the whole area;
- the cloud mask for AOI01 was added once Sentinel-2's cloud cover was known;
- the slope DEM changed from SRTM 30 m to HydroSHEDS after the first detection run. SRTM is a surface model,
  and it marked 20% of built-up pixels and 3% of paddy pixels as steep (buildings, and noisy elevations over the
  flat paddies); HydroSHEDS marks 3% and 0.1%.

### What Part 1 found

![Radar before and after, detected flood extent with the CEMS outline, and a 10 m detail of Paiporta to the Albufera](outputs/phase1_map.png)

Flood extent in the primary pass (orbit 103, 31 Oct 18:02 UTC): **6,418 ha in rice paddies** (not seen in 2023),
**239 ha elsewhere** (18 ha of it in built-up areas), and 2,904 ha of paddy water also seen in 2023 and left out
([`outputs/phase1_extent_by_class.csv`](outputs/phase1_extent_by_class.csv)).

**Agreement with CEMS** (whole 10 m pixels; full table in
[`outputs/phase1_agreement.csv`](outputs/phase1_agreement.csv)):

| Reference (image time, UTC) | Stratum | CEMS flooded (ha) | Detected (ha) | Recall | Precision |
| :- | :- | -: | -: | -: | -: |
| AOI01 Sentinel-2, clear pixels (31 Oct 10:51) | **outside built-up** | 10,208 | 4,942 | **0.481** | **0.993** |
| | rice paddies | 9,313 | 4,790 | 0.513 | 0.998 |
| | other non-urban | 895 | 152 | 0.144 | 0.845 |
| | built-up | 67 | 15 | 0.186 | 0.837 |
| AOI03 Horta Sud, VHR (31 Oct 10:22) | **outside built-up** | 52 | 45 | **0.121** | **0.139** |
| | built-up | 6 | 3 | 0.000 | 0.000 |
| AOI04 Algemesí, VHR (31 Oct 10:22) | **outside built-up** | 434 | 37 | **0.079** | **0.924** |
| | built-up | 5 | 0 | 0.000 | none flagged |

Without the 2023 rice rule, recall outside built-up against AOI01 would be 0.707 (precision 0.995): the rule
removes 2,307 ha that CEMS mapped as flooded. Twelve hours later, the secondary pass (orbit 110, 1 Nov 06:02 UTC,
59.5% of the area) gives recall 0.415 against AOI01, as the water drained further.

**Main disagreements** ([`outputs/phase1_disagreements.csv`](outputs/phase1_disagreements.csv)):

- **Rice paddies (AOI01).** Of 5,299 ha missed, 2,307 ha were removed by the 2023 rule: the same paddies were
  under water at the same date in 2023. Another 889 ha of paddy got *brighter* after the event (median +1.7 dB),
  which is consistent with stubble standing in shallow water and reflecting radar back.
- **Citrus orchards (AOI04, Algemesí).** Of 400 ha missed, 237 ha got brighter after the event (175 ha of it
  citrus, median +1.45 dB) and 124 ha changed little. Water under tree canopy brightens radar (double bounce
  between trunks and water), and so does wet mud once the water has gone; one pass cannot tell them apart.
- **Horta Sud (AOI03).** By 31 October CEMS saw only 52 ha of standing water here outside built-up areas, against
  1,234 ha of flood traces. 31 of the 39 ha of false alarms lie on land CORINE maps as water courses, mostly the
  bed of the new Turia channel, which carried water after the flood but which CEMS did not map as flooded area.
- **Towns.** Radar barely sees water among buildings, and by the time of the pass most urban flooding had
  drained, so built-up recall is 0 to 0.19.

### Part 2: buildings in a 1.44 km² box

**Area.** The 1.2 × 1.2 km window, on a 100 m lattice inside the study area, that maximises the smaller of its
detected-flood share and its built-up share. The rule was set before any building data was downloaded. It picked
the southern edge of Sollana (39.270° N, 0.379° W): rice paddies (32% detected flood), the AP-7 motorway, an
industrial estate and the edge of the town (28% built-up).

**Model.** `building_footprints_usa.pth` from the [geoai](https://github.com/opengeos/geoai) package
(Mask R-CNN ResNet-50-FPN, MIT licence), run with plain torchvision on CPU: 25 chips of 512 px, 63 s. It ran with
the package's default thresholds, unchanged. The input was the PNOA orthophoto (flown June 2024, 25 cm),
averaged to 60 cm, because the authors' training example uses NAIP RGB. Downloads for this part: the CPU
PyTorch wheels (128 MB), the weights (176 MB) and the orthophoto for the box (44 MB as stored).

**Validation against Catastro** (building footprints clipped to the box, one-to-one matching at IoU ≥ 0.5;
[`outputs/phase2_agreement.json`](outputs/phase2_agreement.json)):

| | Catastro | Model | Matched | Precision | Recall | F1 | Pixel IoU |
| :- | -: | -: | -: | -: | -: | -: | -: |
| Buildings | 190 | 33 | 11 | 0.333 | 0.058 | 0.099 | 0.052 |

Typical errors: the model misses the attached, terraced houses of the town centre and the large warehouses of the
industrial estate (157 of the 179 missed buildings have no model polygon on them at all; residential recall is
0.052, industrial 0.062). Its false alarms include a sports court, a bare plot and tree clumps (6 polygons touch
no Catastro building). Matched buildings are larger (median 337 m²) than missed ones (148 m²). An off-the-shelf
model trained on US imagery does not transfer to Spanish towns without local fine-tuning and expert checking.

**Buildings in the Sentinel-1 flood extent** ([`outputs/phase2_exposure.csv`](outputs/phase2_exposure.csv)).
The rule set in advance (within 10 m, one radar pixel, of the detected extent) gives **0 buildings from
Catastro and 0 from the model**: the detected water lies in the paddies south of the motorway, and the nearest
Catastro building is 10.9 m away. Counting by distance, which was added after that result and only describes it:

| Distance from the detected flood extent | Catastro | Model |
| :- | -: | -: |
| 25 m | 5 | 0 |
| 50 m | 10 | 4 |
| 100 m | 13 | 6 |
| 250 m | 45 | 14 |

Within 250 m the model counts 14 buildings and Catastro 45, so exposure counted from this model would be far too
low. The radar rule is also unlikely to flag water within a pixel or two of a building (bright walls and the 5 × 5
filter), so exposure from radar alone undercounts too.

![PNOA orthophoto of the Sollana box with the Sentinel-1 flood extent, Catastro footprints and the model's buildings](outputs/phase2_buildings.jpg)

### Part 3: the web map

[`scripts/phase3.py`](scripts/phase3.py) writes [`docs/`](docs/), ready for GitHub Pages: `index.html` (Leaflet and the vector layers
inlined, 1.78 MB) and two Web Mercator PNG overlays of the radar (about 19 m pixels). The folder is 5.74 MB in all.
It needs no server and no API key, and it works from a local file or in an iframe. The basemap is
OpenStreetMap, with attribution. An optional URL hash sets the start view and the handle: `index.html#12/39.40/-0.40/50`
(zoom/lat/lon/handle %). Catastro footprints are not on the page (see licences); the model's buildings are, marked
by whether they match one.

## Quick start

```bash
git clone https://github.com/JackPhilpott/valencia-2024-flood-mapping
cd valencia-2024-flood-mapping
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                              # unit tests, no network
```

To rerun the analysis you need an Earth Engine account and a Google Cloud project registered for it. Put the
project ID in a `.env` file at the repo root (it is git-ignored) and sign in once:

```bash
echo "EE_PROJECT=your-cloud-project" > .env
earthengine authenticate
python scripts/phase1.py area          # study area from the IGN
python scripts/phase1.py scenes        # list passes, apply the selection rule
python scripts/phase1.py cost-test     # one tile; prints the projected EECU cost
python scripts/phase1.py fetch         # passes and masks (Earth Engine)
python scripts/phase1.py fetch-clear   # Cloud Score+ mask of the CEMS Sentinel-2 image
python scripts/phase1.py detect
python scripts/phase1.py validate      # checks the recorded rules hash first
python scripts/phase1.py summary
python scripts/phase1.py diagnose
python scripts/phase1.py figure
pip install -r requirements-model.txt  # CPU PyTorch, Part 2 only
for s in box pnoa catastro model validate figure; do python scripts/phase2.py $s; done
python scripts/phase3.py build
python scripts/phase3.py screenshot    # needs Edge or Chrome
```

Downloads and intermediate rasters go to `cache/` (git-ignored; 542 MB after a full run, including the model weights). With Docker, the image runs the tests:

```bash
docker build -t valencia-2024-flood-mapping .
docker run --rm valencia-2024-flood-mapping
```

CI runs ruff, pytest and the Docker build on every push and pull request, with no live API calls.

## Data, licences and limitations

| Data | Used for | Licence and credit |
| :- | :- | :- |
| Sentinel-1 GRD (Copernicus/ESA), via Earth Engine | radar | Copernicus open data. Contains modified Copernicus Sentinel data (2023-2024) |
| Sentinel-2 L2A and Cloud Score+ (Google) | cloud mask of the CEMS Sentinel-2 reference | Copernicus open data; Cloud Score+ CC BY 4.0 |
| [Copernicus EMS rapid mapping, EMSR773](https://rapidmapping.emergency.copernicus.eu/EMSR773) | reference | © European Union, 2024, Copernicus Emergency Management Service. The web page shows a simplified outline |
| JRC Global Surface Water v1.4 (Pekel et al. 2016) | permanent-water mask | EC JRC / Google, Copernicus programme, free of charge |
| ESA WorldCover 2021 v200 | built-up stratum | CC BY 4.0, © ESA WorldCover project 2021 |
| CORINE Land Cover 2018 | rice stratum, land cover of errors | © European Union, Copernicus Land Monitoring Service 2018, EEA |
| HydroSHEDS 3″ void-filled DEM (Lehner, Verdin & Jarvis 2008) | slope mask | HydroSHEDS v1 licence: free for non-commercial and commercial use, with citation |
| IGN municipal boundaries (BDDAE, INSPIRE WFS) | study area | CC BY 4.0. Obra derivada de BDDAE CC-BY 4.0 ign.es (`data/` holds simplified copies) |
| PNOA máxima actualidad, flown June 2024, 25 cm | model input | CC BY 4.0. Obra derivada de PNOA 2024 CC-BY 4.0 scne.es |
| Catastro INSPIRE buildings | model validation | Dirección General del Catastro, INSPIRE licence (2016): own use and transformed value-added products only. The original footprints are downloaded by script and **not** committed or shown on the web page; only counts, scores and comparison figures are published |
| geoai `building_footprints_usa.pth` | building model | MIT. Its training data is not documented by the authors (their training example uses NAIP RGB) |
| OpenStreetMap tiles | web basemap | © OpenStreetMap contributors; OSM tile usage policy |
| Leaflet 1.9.4 | web map | BSD-2-Clause (vendored in `third_party/`, inlined in the page) |

**Limitations.**

- **Timing.** The first full pass came 51.5 hours after the event time, and the references are optical images
  from 7-8 hours earlier. Water drained in between, so lower recall is expected, and the secondary pass 12 hours
  later finds less again. The map shows water at 18:02 UTC on 31 October, not the flood peak.
- **Towns.** Radar under-detects water among buildings (double bounce, shadow), so the built-up results are
  reported separately and are poor. Most of the damage was urban, and this map does not capture it.
- **Rice fields.** The 2023 comparison removes paddy water that is usual for the season, but it also removes
  paddies that the flood covered and the farmers would have flooded anyway. CEMS counts those as flooded.
- **Flooded vegetation and mud** brighten radar instead of darkening it, so flooded orchards are missed.
- **The references are not ground truth.** They come from other sensors at other times, CEMS mapped
  deliberately flooded paddies as flood, and its first Horta Sud delineation shows little standing water.
- **Land cover** is from 2018 (CORINE, 100 m) and 2021 (WorldCover). The thresholds are rules of thumb for VV,
  set in advance, not tuned to this event.
- **The building model** was run off the shelf on one 1.44 km² box; its scores are for that box only. Catastro
  records some buildings that are not visible on the June 2024 image.

**Earth Engine cost.** 0.277 EECU-hours measured with `ee.profilePrinting` for every request
([`outputs/ee_cost_log.csv`](outputs/ee_cost_log.csv)), against a cap of 3. A few small metadata queries made
while setting up were not profiled.

## Related repositories

- [methane-s5p-explorer](https://github.com/JackPhilpott/methane-s5p-explorer): Sentinel-5P methane with the
  Earth Engine Python API.
- [JackPhilpott.github.io](https://jackphilpott.github.io): portfolio website.

## Licence

Code: MIT, Jack Philpott, 2026 ([LICENSE](LICENSE)). Data and figures keep the licences listed above.

Built with AI-assisted development, reviewed and tested by me.
