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
2. follows the **recession** through every later pass to 13 November with the same rules (6,657 ha down to 1,921 ha),
   validated only for the first pass;
3. checks two **openly licensed, pretrained building-extraction models** against Catastro footprints on the national
   PNOA orthophoto, with a calibration box and a test box: off the shelf they undercount buildings in these towns by
   about three quarters, and the README says why and what would fix it; a time-boxed **fine-tuning test** on Catastro
   labels made the test box worse, and is reported as such;
4. builds a **static web map** (Leaflet, before/after swipe) for embedding in a website;
5. produces two **decision-ready products** in a neutral style, an A4 map sheet and a one-page analyst brief, each
   marked as a portfolio demonstration.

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

| Relative orbit | First pass after the event (UTC) | Local time | Hours after | Largest slice covers | Used |
| :- | :- | :- | -: | -: | :- |
| 103 ascending | 2024-10-31 18:02 | 19:02 CET | 51.5 | 100% | primary map |
| 110 descending | 2024-11-01 06:02 | 07:02 CET | 63.5 | 59.5% | secondary map |
| 8 descending | 2024-11-06 06:10 | 07:10 CET | 183.7 | 53.9% | no (more than 72 h) |
| 30 ascending | 2024-11-07 17:54 | 18:54 CET | 219.4 | 64.9% | no (more than 72 h) |

"Largest slice covers" is the share of the study area inside the largest single scene of the pass, which is what
the selection rule used. Each pass has two scenes, and together they cover the whole area: the downloaded data show
100.0% of the area observed on 31 October and 99.9% on 1 November (the rest is scene-edge noise), and
the recession series below confirms it for the other orbits. The rule therefore excluded nothing, and the "secondary"
label marks timing, not coverage.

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

- the coverage rule for secondary orbits was added once the pass list showed only orbit 103 with a single scene covering
  the whole area (in fact every orbit covers it with two scenes; see above);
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
removes 2,307 ha that CEMS mapped as flooded. Twelve hours later, the secondary pass (orbit 110, 1 Nov 06:02 UTC)
gives recall 0.415 against AOI01, as the water drained further.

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

**Scoring variants added after validation.** Two checks were asked for in review, after the results above were
fixed. They are reported here next to the pre-fixed scores and change none of them
([`outputs/phase1_agreement_posthoc.csv`](outputs/phase1_agreement_posthoc.csv); primary pass, outside built-up):

| Reference | Variant | CEMS flooded (ha) | Detected (ha) | Recall | Precision |
| :- | :- | -: | -: | -: | -: |
| AOI01 Sentinel-2 | pre-fixed: traces count as dry | 10,208 | 4,942 | 0.481 | 0.993 |
| | A: traces left out of scoring | 10,208 | 4,934 | 0.481 | 0.995 |
| | B: traces count as flooded | 18,718 | 4,942 | 0.263 | 0.995 |
| | C: new Turia channel masked | 10,105 | 4,893 | 0.481 | 0.994 |
| AOI03 Horta Sud | pre-fixed | 52 | 45 | 0.121 | 0.139 |
| | A | 52 | 43 | 0.121 | 0.145 |
| | B | 1,286 | 45 | 0.006 | 0.184 |
| | C | 52 | 9 | 0.121 | **0.665** |
| AOI04 Algemesí | pre-fixed | 434 | 37 | 0.079 | 0.924 |
| | A | 434 | 37 | 0.079 | 0.933 |
| | B | 702 | 37 | 0.050 | 0.933 |
| | C | 434 | 37 | 0.079 | 0.924 |

- *CEMS classes.* The `notation` attribute of every EMSR773 delineation separates **Flooded area** (standing water
  at image time) from **Flood trace** (where water had been: mud, debris, drained ground). The pre-fixed scores
  already use standing water alone as positives and count traces as dry. Leaving traces out instead (A) changes
  precision by 0.01 at most, and counting them as flooded (B) halves recall against AOI01, because 8,510 ha of
  traces outside built-up areas had drained before the radar pass. Standing water is the right reference for a
  radar map; traces are not.
- *Turia channel.* The new Turia channel (the Plan Sur diversion, 1969) is an engineered watercourse with a dry
  concrete and gravel bed that carried water after the storm. Masking it (OpenStreetMap river-water polygons
  connected to the one named "Nuevo Cauce del Turia", 179 ha, plus a 10 m buffer; variant C) raises precision in
  Horta Sud from 0.139 to 0.665: 36 of the 45 ha detected there lay in the channel. It changes nothing elsewhere.
  A pre-event mask of engineered channels would be a reasonable addition to the fixed rules in future work; it is
  not applied to the headline results here.

### How the water receded (added after validation)

Every Sentinel-1 pass over the area from the event to mid-November, run with the same fixed rules: the same pre-event
baseline for each orbit, the same thresholds and masks, and the rice rule applied **to each pass with its own dates**.
**Only the 31 October pass is validated**; the others are the same method applied later, with no reference. Each pass
covers the whole study area (99.9% or more observed), as the downloaded data show.

*How the rice rule follows the calendar.* The Albufera paddies are deliberately flooded through November, so water that
"stays" in a later pass may simply be the paddies' normal state for that week. For every pass the method takes the two
passes of the same orbit in 2023 that bracket the same calendar date and flags the paddy pixels that were water then
too: 25 Oct and 6 Nov 2023 for the 31 Oct pass; 26 Oct and 7 Nov for 1 Nov; 31 Oct and 12 Nov for 6 Nov; 1 and 13 Nov
for 7 Nov; 6 and 18 Nov for 12 Nov; 7 and 19 Nov for 13 Nov ([`outputs/recession_plan.json`](outputs/recession_plan.json)).
The area removed as seasonal grows accordingly, from 2,904 ha on 31 Oct to 3,996 ha on 12 Nov and 3,950 ha on 13 Nov
(last column of the table), while the paddy area kept as event flood falls from 6,418 ha to 1,790 ha. The remaining
paddy flood is water present in 2024 but not at the same point of the 2023 season; where the 2024 flood reached paddies
that the farmers would have flooded anyway by that date, it is removed, so the later paddy figures are floors.

| Pass (UTC) | Orbit | Days after | Flooded, all strata (ha) | Rice paddies (ha) | Other non-urban (ha) | Built-up (ha) | Paddy water also seen in 2023, left out (ha) |
| :- | -: | -: | -: | -: | -: | -: | -: |
| 31 Oct 18:02 | 103 | 2.1 | 6,657 | 6,418 | 220 | 18 | 2,904 |
| 1 Nov 06:02 | 110 | 2.6 | 5,691 | 5,461 | 213 | 18 | 3,324 |
| 6 Nov 06:10 | 8 | 7.7 | 3,498 | 3,384 | 105 | 9 | 2,813 |
| 7 Nov 17:54 | 30 | 9.1 | 2,366 | 2,266 | 92 | 8 | 3,661 |
| 12 Nov 18:02 | 103 | 14.1 | 2,291 | 2,161 | 119 | 11 | 3,996 |
| 13 Nov 06:02 | 110 | 14.6 | 1,921 | 1,790 | 121 | 10 | 3,950 |

![Flooded area per pass, by stratum](outputs/recession_series.png)

![One panel per pass: the flood classes on each date](outputs/recession_maps.png)

The detected extent falls from 6,657 ha two days after the event to 1,921 ha after fifteen, almost all of it in the
Albufera paddies; outside the paddies it falls from 238 ha to 131 ha, and that part does not depend on the rice rule.
One more caution: ascending evening passes (orbits 103, 30) and descending morning passes (110, 8) look at the ground
from opposite sides, so small differences between consecutive passes are partly geometry.
[`outputs/recession_series.csv`](outputs/recession_series.csv) has every number.

### Part 2: buildings, a calibration box and a test box

**Test box.** The 1.2 × 1.2 km window, on a 100 m lattice inside the study area, that maximises the smaller of its
detected-flood share and its built-up share. The rule was set before any building data was downloaded. It picked
the southern edge of Sollana (39.270° N, 0.379° W): rice paddies (32% detected flood), the AP-7 motorway, an
industrial estate and the edge of the town (28% built-up). Catastro has 190 buildings in it.

**First round (kept as run).** The geoai `building_footprints_usa.pth` model (Mask R-CNN ResNet-50-FPN, MIT
licence), run once with the package defaults on the PNOA orthophoto averaged to 60 cm: 33 buildings found,
11 matching Catastro at IoU ≥ 0.5 (object precision 0.333, recall 0.058, F1 0.099, pixel IoU 0.052;
[`outputs/phase2_agreement.json`](outputs/phase2_agreement.json)). One run on one box, with one setting, so it
says little about what such models can do here. The second round was designed to answer that.

**Second round: calibrate, then test once.** The rules in `phase2_calibration` of [`config.yml`](config.yml) were
written, and their SHA-256 recorded at 2026-11-27 22:22:27 UTC
([`outputs/preregistration_part2.json`](outputs/preregistration_part2.json)), before the calibration box was chosen,
before any model ran on it and before any score. `phase2_calibrate.py score` and `test` refuse to run if they change.

- *Calibration box:* the same window rule, with the extra condition that its centre lies at least 5 km from
  Sollana's. It picked Pinedo, a beach village in València municipality just south of the new Turia channel's
  mouth (39.420° N, 0.342° W, 16.9 km from Sollana): terraced houses and a few large buildings (24% built-up), with
  rice fields to the west and south (53% paddy, 28% of the box detected as flood). 450 Catastro buildings touch
  it (445 after clipping to the box); the PNOA orthophoto there was flown in May 2024.
- *Candidates:* the geoai Mask R-CNN at 0.3, 0.6 and 1.0 m (its training resolution is not documented; its authors'
  example uses NAIP RGB, which is 0.6 m since 2018 and 1 m before) with detection confidence 0.3, 0.5 and 0.7; and a
  UNet++ with an EfficientNet-B4 encoder trained on the WHU aerial building dataset at 0.3 m
  ([giswqs/whu-building-unetplusplus-efficientnet-b4](https://huggingface.co/giswqs/whu-building-unetplusplus-efficientnet-b4),
  Apache-2.0) at 0.3 and 0.6 m, with building-probability thresholds 0.3, 0.5 and 0.7. Both run on CPU with plain
  PyTorch (the WHU model through segmentation-models-pytorch), inputs scaled by 1/255 as in their authors' inference
  code, 512-pixel windows with 25% (Mask R-CNN) or 50% (UNet++) overlap, and polygons under 20 m² dropped.
  Downloads for this part: the CPU PyTorch wheels (128 MB), the two weight files (176 MB and 84 MB) and the two
  orthophotos (91 MB as stored), well under the 2 GB set as a limit.
- *Choice:* highest object-level F1 against Catastro on the calibration box (one-to-one matches at IoU ≥ 0.5); ties
  go to the higher pixel IoU, then the coarser resolution. The chosen setting is then run **once** on Sollana.
- *Exposure:* buildings touching, and within 10 m of, three extents: the Sentinel-1 flood extent, the CEMS
  "Flooded area" polygons, and CEMS "Flooded area" or "Flood trace" (AOI01, 30-31 October imagery), from Catastro
  and from the model separately.

### What Part 2 found

**Checked against cadastral footprints, off-the-shelf building models undercounted buildings in these towns by
about three quarters.** The setting chosen on the calibration box found 115 of 445 Catastro buildings at Pinedo and
47 of 190 at Sollana, and matched far fewer one-to-one. The numbers follow, then the reasons (attached housing,
small structures, training imagery from other continents), then what would fix it: fine-tuning on Catastro's own
footprints, which are free for the whole country, with expert checking of the result.

**Calibration** ([`outputs/phase2_calibration.csv`](outputs/phase2_calibration.csv); Pinedo, 445 Catastro
buildings after clipping, CPU times in [`outputs/phase2_calibration_runtime.json`](outputs/phase2_calibration_runtime.json)):

| Model | Resolution | Threshold | Buildings found | Matched | Object precision | Object recall | Object F1 | Pixel IoU | Pixel recall |
| :- | -: | -: | -: | -: | -: | -: | -: | -: | -: |
| Mask R-CNN (geoai) | 0.3 m | 0.3 | 310 | 27 | 0.087 | 0.061 | 0.072 | 0.103 | 0.112 |
| | 0.3 m | 0.5 | 253 | 22 | 0.087 | 0.049 | 0.063 | 0.087 | 0.093 |
| | 0.3 m | 0.7 | 207 | 19 | 0.092 | 0.043 | 0.058 | 0.071 | 0.075 |
| | **0.6 m** | **0.3** | 115 | 21 | 0.183 | 0.047 | **0.075** | 0.105 | 0.116 |
| | 0.6 m | 0.5 | 91 | 20 | 0.220 | 0.045 | 0.075 | 0.081 | 0.088 |
| | 0.6 m | 0.7 | 73 | 18 | 0.247 | 0.040 | 0.069 | 0.067 | 0.073 |
| | 1.0 m | 0.3 | 37 | 7 | 0.189 | 0.016 | 0.029 | 0.080 | 0.093 |
| | 1.0 m | 0.5 | 26 | 5 | 0.192 | 0.011 | 0.021 | 0.053 | 0.059 |
| | 1.0 m | 0.7 | 21 | 4 | 0.190 | 0.009 | 0.017 | 0.051 | 0.057 |
| UNet++ (WHU) | 0.3 m | 0.3 | 252 | 22 | 0.087 | 0.049 | 0.063 | **0.389** | **0.445** |
| | 0.3 m | 0.5 | 246 | 21 | 0.085 | 0.047 | 0.061 | 0.360 | 0.402 |
| | 0.3 m | 0.7 | 222 | 22 | 0.099 | 0.049 | 0.066 | 0.328 | 0.359 |
| | 0.6 m | 0.3 | 190 | 15 | 0.079 | 0.034 | 0.047 | 0.325 | 0.372 |
| | 0.6 m | 0.5 | 152 | 16 | 0.105 | 0.036 | 0.054 | 0.296 | 0.328 |
| | 0.6 m | 0.7 | 146 | 14 | 0.096 | 0.031 | 0.047 | 0.266 | 0.288 |

The rule chose **Mask R-CNN at 0.6 m, threshold 0.3** (F1 0.075; the 0.5 threshold ties on F1 and loses on
pixel IoU). No setting of either model reaches an object F1 of 0.08. The two models fail in different ways: the
Mask R-CNN finds few buildings at all (pixel recall 0.12), while the UNet++ delineates the built mass far better
(pixel IoU 0.39, pixel recall 0.45) but merges whole terraces into one polygon, so almost none of its polygons
matches one Catastro building. A pixel-IoU criterion would have chosen the UNet++; the object criterion was fixed
in advance because the task is to count buildings, and it was kept.

**Test, Sollana, scored once** ([`outputs/phase2_test.json`](outputs/phase2_test.json)):

| | Catastro | Model | Matched | Object precision | Object recall | Object F1 | Pixel IoU |
| :- | -: | -: | -: | -: | -: | -: | -: |
| First round (0.6 m, threshold 0.5, package defaults) | 190 | 33 | 11 | 0.333 | 0.058 | 0.099 | 0.052 |
| Second round (chosen on Pinedo: 0.6 m, threshold 0.3) | 190 | 47 | 15 | 0.319 | 0.079 | 0.127 | 0.082 |

**Why the counts are low.** On the test box the chosen model finds 47 of 190 Catastro buildings, 15 of them well
enough to match; 146 of the 175 missed buildings have no model polygon on them at all, and recall is 0.078 for both
residential and industrial buildings. Calibration raised F1 from 0.099 to 0.127, no more. The reasons, as far as
the data show them:

- *Attached housing.* Catastro records one building per parcel, so a terrace of ten houses is ten footprints with a
  shared roofline. The Mask R-CNN, whose authors' example is NAIP imagery of US housing, rarely fires on a terrace
  or a large flat-roofed warehouse; the UNet++ sees them but returns the block, not the houses. Neither was shown
  Mediterranean towns in training (the WHU aerial set is imagery of Christchurch, New Zealand, per Ji et al. 2019).
- *Small structures.* 43 of the missed buildings are under 100 m² (sheds, garages, pump houses). Matched buildings
  are larger (median 214 m²) than missed ones (148 m²).
- *Resolution.* The Mask R-CNN collapses at 1 m and gains little at 0.3 m over 0.6 m; the UNet++ is best at its
  training resolution, 0.3 m.
- *False alarms* are few at this threshold: 10 of the 32 unmatched model polygons touch no Catastro building
  (a sports court, bare plots, tree clumps); the rest overlap buildings without reaching IoU 0.5.

**What would fix it.** Fine-tuning either model on local labels: Catastro's INSPIRE buildings service provides
footprints free for the whole country, so a training set for Valencian towns costs nothing but compute, and the
result would need expert checking against the orthophoto, as in operational practice. Until then an off-the-shelf
model is not a usable building count here. A time-boxed fine-tuning test is reported below; a full attempt is out of
this repository's scope.

**Buildings in the flood extents** ([`outputs/phase2_test_exposure.csv`](outputs/phase2_test_exposure.csv)). In the
Sollana box the Sentinel-1 extent is 45.6 ha; the CEMS "Flooded area" there, all of it drawn from the Sentinel-2
scene of 31 October 10:51 UTC, is 66.6 ha; with the "Flood trace" polygons (from Landsat-8, 30 October) it is
100.9 ha.

| Extent | Rule | Catastro | Model |
| :- | :- | -: | -: |
| Sentinel-1, 31 Oct 18:02 UTC | touches | 0 | 0 |
| | within 10 m | 0 | 1 |
| CEMS "Flooded area", Sentinel-2 31 Oct 10:51 UTC | touches | 9 | 3 |
| | within 10 m | 10 | 4 |
| CEMS "Flooded area" or "Flood trace" (Landsat-8, 30 Oct) | touches | 23 | 11 |
| | within 10 m | 29 | 14 |
| Sentinel-1, distance bands (descriptive, added after the first-round result) | within 25 m | 5 | 1 |
| | within 50 m | 10 | 5 |
| | within 100 m | 13 | 8 |
| | within 250 m | 45 | 21 |

By the radar pass the water had left the buildings: no Catastro building touches the Sentinel-1 extent, against
nine in standing water on the CEMS image seven hours earlier and 23 in water or traces. Counted from the model
instead of Catastro, each of those figures is a third to a half as large. Both effects point the same way: radar
alone, two days after a flash flood, undercounts exposed buildings, and an unvalidated model undercounts them again.

*Built-up area inside the CEMS standing water (post-hoc, added after the test at the reviewer's request;
[`outputs/phase2_posthoc_area.csv`](outputs/phase2_posthoc_area.csv)).* Counting footprint area instead of
buildings, and adding the UNet++ at its best pixel-IoU setting (0.3 m, probability 0.3), which was never run on
Sollana before this:

| Source | Footprint in the box (m²) | Inside CEMS "Flooded area" (m²) | Inside "Flooded area" or "Flood trace" (m²) |
| :- | -: | -: | -: |
| Catastro | 101,032 | 728 | 7,455 |
| Mask R-CNN, chosen setting | 14,291 | 324 | 2,335 |
| UNet++, 0.3 m, 0.3 (post-hoc) | 59,849 | 21 | 1,653 |

Over the whole box the UNet++ recovers 59% of Catastro's footprint area (the Mask R-CNN 14%), but inside the
standing water it finds almost none of it: the structures there are small, isolated farm buildings in the paddies,
which it misses, while it does well on the dense town. Area exposure from either model would be a fraction of
Catastro's: 44% and 3% inside the standing water, 31% and 22% inside water or traces, on footprints that total
less than a hectare.

![Calibration box at Pinedo and test box at Sollana: PNOA orthophotos with Catastro footprints, model buildings, the Sentinel-1 flood extent and the CEMS outline](outputs/phase2_buildings.jpg)

### Fine-tuning the WHU model on Catastro footprints (added overnight, time-boxed)

The reviewer asked whether local labels would rescue the better pixel model. The protocol was written and hashed
before training ([`outputs/finetune_protocol.json`](outputs/finetune_protocol.json), recorded 2026-11-27T23:59:18Z):
the WHU UNet++ fine-tuned on CPU on Catastro footprints rasterised at 0.3 m over three boxes at least 5 km from
Sollana (Pinedo and two more by the same window rule, both on the coast near Sueca and Cullera at 39.286° N and
39.250° N), 144 training and 48
validation tiles of 512 px (the bottom quarter of each box held out), flips and rotations, AdamW with cross-entropy,
checkpoints every epoch, the checkpoint with the best validation IoU selected, and **Sollana scored once at the end**.
Catastro is used as labels under its INSPIRE licence (own use and transformed products); the weights and every
Catastro-derived raster stay out of the repository.

Training ran 7 epochs in 110 minutes; early stopping ended it after epoch 6, five epochs after the best validation IoU
at epoch 1. On the held-out tiles of the three boxes, the IoU of the building class went from 0.210 for the
off-the-shelf model to 0.326 at epoch 1, then fell back to 0.12-0.27 while the training loss kept falling
([`outputs/finetune_log.csv`](outputs/finetune_log.csv)). On Sollana, scored once at probability 0.5
([`outputs/finetune_test.json`](outputs/finetune_test.json)):

| Sollana test box, 190 Catastro buildings | Off-the-shelf WHU UNet++ (0.3 m, 0.5) | Fine-tuned (0.3 m, 0.5) |
| :- | -: | -: |
| Buildings found | 94 | 182 |
| Matched (IoU ≥ 0.5) | 19 | 11 |
| Object precision | 0.202 | 0.060 |
| Object recall | 0.100 | 0.058 |
| Object F1 | 0.134 | 0.059 |
| Pixel IoU | 0.435 | 0.326 |
| Pixel recall | 0.467 | 0.337 |

Buildings touching each flood extent (Catastro / off-the-shelf / fine-tuned): Sentinel-1 extent 0 / 0 / 0;
CEMS standing water 9 / 1 / 5; CEMS water or trace 23 / 10 / 27
([`outputs/finetune_test_exposure.csv`](outputs/finetune_test_exposure.csv)).

**Verdict: it did not help, and on the test box it hurt.** The fine-tuned model learnt the three coastal boxes: on
their held-out tiles its IoU rose from 0.210 to 0.326 after a single epoch, and every later epoch was worse, the sign of
overfitting to 144 tiles. On Sollana, an inland town it had not seen, it lost ground on every measure: pixel IoU 0.435
to 0.326, object F1 0.134 to 0.059, and 182 polygons instead of 94 because it broke roofs into fragments (the fragments
also inflate the exposure counts: 27 "buildings" in CEMS water or traces against Catastro's 23). The early peak at
epoch 1 says the labels do carry signal, and the fall afterwards says three boxes are not enough to hold it. What a real
attempt would need: a training area tens of times larger and spread over settlement types (inland towns, industrial
estates, scattered farm buildings, not three coastal windows picked by a flood rule), which Catastro can supply for the
whole province at no cost; validation on a held-out town rather than on tile rows inside the training boxes, which
overstated the gain here; a gentler schedule (encoder frozen at first, lower learning rate, early stopping on that
held-out town); an instance-aware step for terraces, where one roof is many cadastral buildings; and expert checking of
the result before any count is used. The weights and the Catastro rasters stay in `cache/`; only these metrics are
published ([`outputs/finetune_val_baseline.json`](outputs/finetune_val_baseline.json) holds the baseline IoU, computed
after training on the same validation tiles).

### Part 3: the web map

[`scripts/phase3.py`](scripts/phase3.py) writes [`docs/`](docs/), ready for GitHub Pages: `index.html` (Leaflet and the vector layers
inlined, 1.78 MB) and two Web Mercator PNG overlays of the radar (about 19 m pixels). The folder is 5.74 MB in all.
It needs no server and no API key, and it works from a local file or in an iframe. The basemap is
OpenStreetMap, with attribution. An optional URL hash sets the start view and the handle: `index.html#12/39.40/-0.40/50`
(zoom/lat/lon/handle %). Catastro footprints are not on the page (see licences); the model's buildings from the Sollana test run are,
marked by whether they match one.

### Part 4: decision-ready products

Two products in a neutral house style, each marked **"Portfolio demonstration, not an official product"**, with no
organisation's logo or layout ([`scripts/products.py`](scripts/products.py), [`src/vfm/products.py`](src/vfm/products.py)):

- **A4 landscape map sheet** ([PDF](outputs/products/flood_map_sheet.pdf), [PNG preview](outputs/products/flood_map_sheet.png)):
  the 31 October flood extent with the CEMS outline and built-up land, a locator inset, scale bar, north arrow, legend,
  acquisition times, sources and licences, and a limitations box. Every number on it is read from the run outputs.
- **One-page analyst brief** ([Markdown](outputs/products/analyst_brief.md), [PDF](outputs/products/analyst_brief.pdf)):
  what the radar showed, what it missed and why, the key numbers with their uncertainty, how the water receded, and what
  imagery would fill the gaps. The PDF is printed from the Markdown with a headless browser; no template from any agency.

![A4 map sheet: flood extent from Sentinel-1 radar, 31 October 2024](outputs/products/flood_map_sheet.png)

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
for s in recession-plan recession-fetch recession-detect recession-figure; do python scripts/phase1.py $s; done
pip install -r requirements-model.txt  # CPU PyTorch and segmentation-models-pytorch, Part 2 only
for s in box pnoa catastro model validate; do python scripts/phase2.py $s; done          # first round
for s in box fetch prereg run score test figure posthoc; do python scripts/phase2_calibrate.py $s; done   # second round
for s in boxes fetch protocol train test readme; do python scripts/finetune.py $s; done   # fine-tuning experiment (CPU, hours)
python scripts/products.py map          # A4 map sheet, PDF and PNG
python scripts/products.py brief        # analyst brief, Markdown and PDF (the PDF needs Edge or Chrome)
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
| PNOA máxima actualidad, 25 cm, flown May 2024 over Pinedo and June 2024 over Sollana and the two other training boxes | model input | CC BY 4.0. Obra derivada de PNOA 2024 CC-BY 4.0 scne.es |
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
- **The building models** were run off the shelf, chosen on one 1.44 km² box and tested on another; the scores
  hold for those boxes. Catastro records some buildings that are not visible on the 2024 orthophotos.
- **The fine-tuning experiment** used 144 training tiles from three coastal boxes and was stopped by its own early-stopping
  rule after 7 epochs; its result is specific to that small, unrepresentative training set, as the README says.

**Earth Engine cost.** 0.547 EECU-hours in all (0.277 for Part 1, 0.271 for the recession series), measured with
`ee.profilePrinting` for every request
([`outputs/ee_cost_log.csv`](outputs/ee_cost_log.csv)), against a cap of 3. A few small metadata queries made
while setting up were not profiled.

## Related repositories

- [methane-s5p-explorer](https://github.com/JackPhilpott/methane-s5p-explorer): Sentinel-5P methane with the
  Earth Engine Python API.
- [JackPhilpott.github.io](https://jackphilpott.github.io): portfolio website.

## Licence

Code: MIT, Jack Philpott, 2026 ([LICENSE](LICENSE)). Data and figures keep the licences listed above.

Built with AI-assisted development, reviewed and tested by me.
