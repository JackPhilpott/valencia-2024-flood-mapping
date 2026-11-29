<span class="banner">PORTFOLIO DEMONSTRATION, NOT AN OFFICIAL PRODUCT</span>

# Valencia floods of 29 October 2024: what Sentinel-1 radar showed on 31 October

<p class="meta">Analyst brief, prepared 29 November 2026 by Jack Philpott as independent portfolio work. Area: L'Horta Sud,
the Albufera and the lower Magro (29 municipalities, 793.8 km²). At least 232 people died in the floods, according to the
official count of the judge leading the court investigation (Ara, September 2026). This brief describes flood extent at
image time; it makes no statement about damage.</p>

## What the radar showed

- **Image:** Sentinel-1A, relative orbit 103, 31 Oct 2024 18:02 UTC (19:02 local),
  **51.5 h after the event began** (14:30 UTC, 29 Oct). It was the first radar pass to cover the whole area:
  Sentinel-1B was out of service, so each orbit repeated every 12 days rather than 6.
- **Detected flood extent at image time: 6,657 ha**, of which
  6,418 ha in rice paddies of the Albufera, 239 ha elsewhere and only
  18 ha in built-up land. A further 2,904 ha of paddy water also present on the
  same date in 2023 was counted as seasonal flooding of the paddies, not as event flood.
- **Where:** the Albufera paddies from Catarroja to Sueca, the lower Magro near Algemesí and the Júcar mouth. The towns
  of L'Horta Sud (Paiporta, Catarroja, Torrent) show almost no standing water by this time.

## What it missed, and why

- **Timing.** Two days after a flash flood, most water in towns and on sloping ground had drained. Against the Copernicus EMS
  delineation from Sentinel-2 at 10:51 UTC the same day (7 hours earlier, clear pixels, outside built-up land), the radar
  map found **48% of the standing water with 99% precision**; of what it missed, 2,307 ha
  were paddies removed by the 2023 rule and 889 ha paddies that turned brighter, not darker.
- **Built-up land.** Radar sees bright returns from walls and roofs, not water between them: recall in built-up areas was
  19% against Sentinel-2 and 0% against the very-high-resolution delineation of Horta Sud. Urban
  flooding, where most of the harm occurred, is not represented.
- **Orchards and mud.** Water under citrus canopy and wet mud brighten radar; at Algemesí the map found 8% of
  the delineated water, with most misses in orchards that got brighter.
- **Rice paddies.** The Albufera paddies are flooded on purpose in autumn. Comparing with 2023 keeps the map honest but also
  removes paddies the flood really covered; CEMS counted them as flooded.
- **Engineered channels.** The new Turia channel carried water after the storm; counting it as flood lowered precision in
  Horta Sud to 14%; masked, precision is 66%.

## Key numbers and their uncertainty

| Quantity | Value | How sure |
| :- | -: | :- |
| Flood extent at 18:02 UTC, 31 Oct, whole area | 6,657 ha | Lower bound: precision 0.99, recall about 0.5 outside towns; the morning's optical extent (10,208 ha in clear pixels of the reference) is an upper bound for the radar time |
| Of which rice paddies | 6,418 ha | Depends on the 2023 rule; without it, 9,322 ha |
| Of which built-up land | 18 ha | Not credible as an urban flood figure: radar recall in towns 0 to 0.19 |
| Buildings touching the radar extent, Sollana test box | 0 of 190 | Against 9 touching the morning's optical water and 23 touching water or flood traces |

## How the water receded

Every Sentinel-1 pass to mid-November, with the same rules. Only the first pass is validated. The paddies' own autumn flooding starts in November, so the paddy figures are floors from the second week.

| Pass (UTC) | Orbit | Covers | Flooded, all strata (ha) | Rice paddies (ha) | Other non-urban (ha) | Built-up (ha) |
| :- | -: | -: | -: | -: | -: | -: |
| 2024-10-31 18:02 | 103 | 100% | 6,657 | 6,418 | 220 | 18 |
| 2024-11-01 06:02 | 110 | 100% | 5,691 | 5,461 | 213 | 18 |
| 2024-11-06 06:10 | 8 | 100% | 3,498 | 3,384 | 105 | 9 |
| 2024-11-07 17:54 | 30 | 100% | 2,366 | 2,266 | 92 | 8 |
| 2024-11-12 18:02 | 103 | 100% | 2,291 | 2,161 | 119 | 11 |
| 2024-11-13 06:02 | 110 | 100% | 1,921 | 1,790 | 121 | 10 |

## What would fill the gaps

- **A radar pass within the first 24 hours.** None existed; the Copernicus EMS later tasked ICEYE (3 Nov, 01:51 UTC) and
  COSMO-SkyMed (8 Nov). Spain's own PAZ or a commercial SAR constellation tasked on 30 October would have imaged
  it much closer to the peak.
- **Very-high-resolution optical imagery of the towns** (0.3 to 0.5 m), as CEMS obtained for 31 October, for standing water
  and traces between buildings, where radar is blind; then **aerial imagery** (CEMS used flights on 11 and 17 November) for
  grading.
- **A cloud-free Sentinel-2 scene**: 10 November was fully clear and shows flood traces and mud, useful for the maximum extent.
- **Building footprints from the cadastre**, not from an off-the-shelf model: on the Sollana test box the best open model found
  47 of 190 cadastral buildings.

<p class="foot">Sources: Contains modified Copernicus Sentinel data 2023-2024, processed in Google Earth Engine and Python.
Reference: Copernicus Emergency Management Service, © European Union 2024, EMSR773. Masks: JRC Global Surface Water, ESA
WorldCover 2021, CORINE Land Cover 2018, HydroSHEDS. Boundaries: Obra derivada de BDDAE CC-BY 4.0 ign.es. Method, code and
validation tables: github.com/JackPhilpott/valencia-2024-flood-mapping. Portfolio demonstration, not an official product.</p>
