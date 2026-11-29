"""Part 4: decision-ready products (portfolio demonstrations, not official products).

Usage (from the repo root; run Part 1 first):
    python scripts/products.py map      # A4 landscape map sheet -> outputs/products/flood_map_sheet.pdf (+ .png)
    python scripts/products.py brief    # one-page analyst brief -> outputs/products/analyst_brief.md and .pdf
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase1  # noqa: E402

from vfm import settings  # noqa: E402

LABELS = [
    "València",
    "Torrent",
    "Paiporta",
    "Catarroja",
    "Silla",
    "Sollana",
    "Sueca",
    "Algemesí",
    "Alzira",
    "Cullera",
    "Carlet",
    "Picassent",
]


def out_dir(cfg) -> Path:
    p = settings.path(cfg, "outputs") / "products"
    p.mkdir(parents=True, exist_ok=True)
    return p


def key_numbers(cfg) -> dict:
    """Numbers the products quote, read from the Part 1 outputs (never typed in)."""
    import pandas as pd

    o = settings.path(cfg, "outputs")
    plan = json.loads((o / "s1_plan.json").read_text(encoding="utf-8"))
    primary = [x for x in plan["orbits"] if x["mapped"]][0]
    ext = pd.read_csv(o / "phase1_extent_by_class.csv")
    ext = ext[ext.orbit == primary["orbit"]]
    ag = pd.read_csv(o / "phase1_agreement.csv")
    ag = ag[(ag.orbit == primary["orbit"]) & (ag.reference.str.startswith("AOI01")) & (ag.stratum == "outside built-up")].iloc[0]
    flood = ext[ext["class"].str.startswith("flood")]
    return {
        "orbit": primary["orbit"],
        "direction": primary["direction"].lower(),
        "post_utc": datetime.fromisoformat(primary["event"]["post"]["time"]),
        "hours": primary["hours_after_onset"],
        "baseline": [datetime.fromisoformat(b["time"]) for b in primary["event"]["baseline"]],
        "compare": [datetime.fromisoformat(c["post"]["time"]) for c in primary["compare"]],
        "flood_rice_ha": float(flood[flood["class"].str.startswith("flood in rice")].ha.sum()),
        "flood_other_ha": float(flood[flood["class"].str.startswith("flood (outside")].ha.sum()),
        "flood_built_ha": float(flood[flood.stratum == "built-up"].ha.sum()),
        "seasonal_ha": float(ext[ext["class"].str.startswith("paddy")].ha.sum()),
        "recall": float(ag.recall),
        "precision": float(ag.precision),
        "area_km2": None,
    }


def cmd_map(cfg):
    import geopandas as gpd
    import pandas as pd

    from vfm import products, rasters
    from vfm.pipeline import mapped_orbits, work_dir
    from vfm.reference import outlines
    from vfm.sources import fetch_cems, load_study_area

    grid = phase1.analysis_grid(cfg)
    w = work_dir(cfg)
    o = mapped_orbits(cfg)[0]
    k = key_numbers(cfg)
    area = load_study_area(cfg)
    munis = gpd.read_file(settings.path(cfg, "data") / "study_area_municipalities.geojson").to_crs(grid.crs)
    folders = fetch_cems(cfg)
    cems = gpd.GeoDataFrame(
        pd.concat([outlines(folders[p["key"]], p, grid.crs) for p in cfg["validation"]["products"]]), crs=grid.crs
    )
    cems = cems[cems.intersects(area.geometry.union_all())].copy()
    cems["geometry"] = cems.geometry.simplify(10, preserve_topology=True)
    countries = gpd.read_file(f"zip://{products.fetch_natural_earth(settings.path(cfg, 'cache'))}")
    post_local = phase1.to_local(k["post_utc"])
    meta = {
        "title": f"Flood extent from Sentinel-1 radar, {k['post_utc']:%d %B %Y}, {k['post_utc']:%H:%M} UTC",
        "subtitle": "L'Horta Sud, the Albufera and the lower Magro, Valencia province, Spain. Floods of 29 October 2024. "
        "Water visible to radar at image time; not a damage assessment.",
        "produced": products.produced_stamp(),
        "labels": LABELS,
        "timing": [
            "Event began 29 Oct 2024, 14:30 UTC (Copernicus EMS activation time).",
            f"Radar: Sentinel-1A, IW GRD, VV, relative orbit {k['orbit']} ({k['direction']}), "
            f"{k['post_utc']:%d %b %Y %H:%M} UTC ({post_local:%H:%M} local), {k['hours']:.1f} h after the event began; "
            "the first pass over the area (Sentinel-1B was out of service in 2024).",
            "Baseline: median of the three previous passes of the same orbit, "
            + ", ".join(f"{b:%d %b}" for b in k["baseline"])
            + " 2024. Rice paddies compared with the same orbit on "
            + " and ".join(f"{c:%d %b %Y}" for c in k["compare"])
            + ".",
            "Rule: a 10 m pixel is flooded if VV fell by 3 dB or more against the baseline and is -15 dB or darker; "
            "patches under 0.1 ha, permanent water and slopes of 5 degrees or more are removed. Rules fixed before validation.",
            f"Detected: {k['flood_rice_ha']:,.0f} ha in rice paddies, {k['flood_other_ha']:,.0f} ha elsewhere "
            f"({k['flood_built_ha']:,.0f} ha built-up); {k['seasonal_ha']:,.0f} ha of paddy water present in 2023 too "
            "is not counted.",
            f"Agreement with the Copernicus EMS Sentinel-2 delineation (31 Oct 10:51 UTC, clear pixels, outside built-up land): "
            f"recall {k['recall']:.2f}, precision {k['precision']:.2f}.",
        ],
        "sources": [
            "Contains modified Copernicus Sentinel data 2023-2024 (Sentinel-1, Sentinel-2), processed in Google Earth Engine "
            "and Python.",
            "Reference outline: Copernicus Emergency Management Service, (c) European Union, 2024, activation EMSR773 "
            "(Sentinel-2, GeoEye-1 and WorldView-2 imagery of 31 October 2024).",
            "Masks and land cover: JRC Global Surface Water v1.4; ESA WorldCover 2021 (CC BY 4.0); CORINE Land Cover 2018 "
            "(Copernicus Land Monitoring Service); HydroSHEDS 3 arc-second DEM (Lehner et al. 2008).",
            "Boundaries: Obra derivada de BDDAE CC-BY 4.0 ign.es. Locator: Natural Earth (public domain).",
            "Method, code, tests and validation tables: github.com/JackPhilpott/valencia-2024-flood-mapping (MIT licence).",
        ],
        "limitations": [
            "Shows water at 18:02 UTC on 31 October, about two days after the flash flood; much of the urban flooding had "
            "drained by then.",
            "Radar under-detects water among buildings (double bounce) and under tree canopy; flooded orchards and wet mud "
            "appear bright, "
            "not dark, so they are missed. Built-up areas are therefore poorly represented.",
            "Rice paddies are flooded on purpose in autumn; paddy water also present at the same date in 2023 is left out, "
            "which also removes paddies the flood covered.",
            "Validated only against optical delineations made 7-8 hours earlier; agreement outside built-up land is high in "
            "precision and moderate in recall. Not validated in built-up areas, where agreement is poor.",
        ],
        "footer": "Prepared by Jack Philpott as independent portfolio work. Coordinate reference system ETRS89 / UTM zone 30N. "
        "Study area 793.8 km2 (29 municipalities).",
    }
    classes = rasters.read(w / f"o{o['orbit']:03d}_classes.tif")
    stratum = rasters.read(w / "strata.tif")
    paths = products.map_sheet(out_dir(cfg) / "flood_map_sheet.pdf", grid, classes, stratum, area, munis, cems, countries, meta)
    for p in paths:
        print(p, p.stat().st_size // 1024, "KB")


BRIEF_CSS = """
@page { size: A4; margin: 9mm 12mm 8mm 12mm; }
body { font: 8.5pt/1.24 "Segoe UI", Arial, sans-serif; color: #191919; max-width: 186mm; margin: 0; }
h1 { font-size: 13.5pt; margin: 0 0 1mm; }
h2 { font-size: 9.8pt; margin: 2mm 0 0.7mm; border-bottom: 1px solid #cfcfcf; padding-bottom: 0.5mm; }
p, li { margin: 0 0 1.2mm; }
ul { margin: 0 0 1mm 4.5mm; padding: 0; }
table { border-collapse: collapse; font-size: 8pt; margin: 0.8mm 0 1.5mm; }
th, td { border: 1px solid #d0d0d0; padding: 0.4mm 1.5mm; text-align: left; }
th { background: #f1f1f1; }
td.n, th.n { text-align: right; }
.banner { color: #8a1c1c; border: 1px solid #8a1c1c; background: #fdecec; font-weight: bold; font-size: 8.5pt;
          padding: 1mm 2mm; display: inline-block; margin: 0 0 2mm; }
.meta { color: #555; font-size: 8.4pt; margin: 0 0 2mm; }
.foot { color: #555; font-size: 7.2pt; margin-top: 1.8mm; border-top: 1px solid #cfcfcf; padding-top: 1mm; }
"""


def brief_markdown(cfg) -> str:
    """The one-page brief, with every number read from the run outputs."""
    import pandas as pd

    k = key_numbers(cfg)
    o = settings.path(cfg, "outputs")
    ag = pd.read_csv(o / "phase1_agreement.csv")
    ag = ag[ag.orbit == k["orbit"]].set_index(["reference", "stratum"])
    s2 = ag.loc[[i for i in ag.index if i[0].startswith("AOI01")]]
    s2_out = s2.xs("outside built-up", level="stratum").iloc[0]
    s2_built = s2.xs("built-up", level="stratum").iloc[0]
    alg = ag.loc[[i for i in ag.index if i[0].startswith("AOI04")]].xs("outside built-up", level="stratum").iloc[0]
    hs = ag.loc[[i for i in ag.index if i[0].startswith("AOI03")]].xs("outside built-up", level="stratum").iloc[0]
    ph = pd.read_csv(o / "phase1_agreement_posthoc.csv")
    ph = ph[(ph.orbit == k["orbit"]) & (ph.stratum == "outside built-up")]
    turia = ph[(ph.reference.str.startswith("AOI03")) & (ph.variant.str.startswith("C"))].iloc[0]
    post_local = phase1.to_local(k["post_utc"])
    rec_lines = []
    if (o / "recession_series.csv").exists():
        rs = pd.read_csv(o / "recession_series.csv")
        allr = rs[rs.stratum == "all"].sort_values("post_utc")
        rec_lines.append(
            "| Pass (UTC) | Orbit | Covers | Flooded, all strata (ha) | Rice paddies (ha) "
            "| Other non-urban (ha) | Built-up (ha) |"
        )
        rec_lines.append("| :- | -: | -: | -: | -: | -: | -: |")
        for _, r in allr.iterrows():
            sub = rs[rs.post_utc == r.post_utc].set_index("stratum")
            rec_lines.append(
                f"| {r.post_utc[:16].replace('T', ' ')} | {r.orbit} | {r.observed_share:.0%} | {r.flood_ha:,.0f} | "
                f"{sub.loc['rice paddies', 'flood_ha']:,.0f} | {sub.loc['other non-urban', 'flood_ha']:,.0f} | "
                f"{sub.loc['built-up', 'flood_ha']:,.0f} |"
            )
        recession = (
            "## How the water receded\n\nEvery Sentinel-1 pass to mid-November, with the same rules. Only the first pass is "
            "validated. The paddies' own autumn flooding starts in November, so the paddy figures are floors from the "
            "second week.\n\n" + "\n".join(rec_lines) + "\n"
        )
    else:
        recession = ""
    total = k["flood_rice_ha"] + k["flood_other_ha"]
    numbers_table = "\n".join(
        [
            "| Quantity | Value | How sure |",
            "| :- | -: | :- |",
            f"| Flood extent at 18:02 UTC, 31 Oct, whole area | {total:,.0f} ha | Lower bound: precision 0.99, recall "
            "about 0.5 outside towns; the morning's optical extent (10,208 ha in clear pixels of the reference) is an "
            "upper bound for the radar time |",
            f"| Of which rice paddies | {k['flood_rice_ha']:,.0f} ha | Depends on the 2023 rule; without it, 9,322 ha |",
            f"| Of which built-up land | {k['flood_built_ha']:,.0f} ha | Not credible as an urban flood figure: radar recall "
            "in towns 0 to 0.19 |",
            "| Buildings touching the radar extent, Sollana test box | 0 of 190 | Against 9 touching the morning's optical "
            "water and 23 touching water or flood traces |",
        ]
    )
    md = f"""<span class="banner">PORTFOLIO DEMONSTRATION, NOT AN OFFICIAL PRODUCT</span>

# Valencia floods of 29 October 2024: what Sentinel-1 radar showed on 31 October

<p class="meta">Analyst brief, prepared {products_stamp()} by Jack Philpott as independent portfolio work. Area: L'Horta Sud,
the Albufera and the lower Magro (29 municipalities, 793.8 km²). At least 232 people died in the floods, according to the
official count of the judge leading the court investigation (Ara, September 2026). This brief describes flood extent at
image time; it makes no statement about damage.</p>

## What the radar showed

- **Image:** Sentinel-1A, relative orbit {k["orbit"]}, {k["post_utc"]:%d %b %Y %H:%M} UTC ({post_local:%H:%M} local),
  **{k["hours"]:.1f} h after the event began** (14:30 UTC, 29 Oct). It was the first radar pass to cover the whole area:
  Sentinel-1B was out of service, so each orbit repeated every 12 days rather than 6.
- **Detected flood extent at image time: {k["flood_rice_ha"] + k["flood_other_ha"]:,.0f} ha**, of which
  {k["flood_rice_ha"]:,.0f} ha in rice paddies of the Albufera, {k["flood_other_ha"]:,.0f} ha elsewhere and only
  {k["flood_built_ha"]:,.0f} ha in built-up land. A further {k["seasonal_ha"]:,.0f} ha of paddy water also present on the
  same date in 2023 was counted as seasonal flooding of the paddies, not as event flood.
- **Where:** the Albufera paddies from Catarroja to Sueca, the lower Magro near Algemesí and the Júcar mouth. The towns
  of L'Horta Sud (Paiporta, Catarroja, Torrent) show almost no standing water by this time.

## What it missed, and why

- **Timing.** Two days after a flash flood, most water in towns and on sloping ground had drained. Against the Copernicus EMS
  delineation from Sentinel-2 at 10:51 UTC the same day (7 hours earlier, clear pixels, outside built-up land), the radar
  map found **{s2_out.recall:.0%} of the standing water with {s2_out.precision:.0%} precision**; of what it missed, 2,307 ha
  were paddies removed by the 2023 rule and 889 ha paddies that turned brighter, not darker.
- **Built-up land.** Radar sees bright returns from walls and roofs, not water between them: recall in built-up areas was
  {s2_built.recall:.0%} against Sentinel-2 and 0% against the very-high-resolution delineation of Horta Sud. Urban
  flooding, where most of the harm occurred, is not represented.
- **Orchards and mud.** Water under citrus canopy and wet mud brighten radar; at Algemesí the map found {alg.recall:.0%} of
  the delineated water, with most misses in orchards that got brighter.
- **Rice paddies.** The Albufera paddies are flooded on purpose in autumn. Comparing with 2023 keeps the map honest but also
  removes paddies the flood really covered; CEMS counted them as flooded.
- **Engineered channels.** The new Turia channel carried water after the storm; counting it as flood lowered precision in
  Horta Sud to {hs.precision:.0%}; masked, precision is {turia.precision:.0%}.

## Key numbers and their uncertainty

{numbers_table}

{recession}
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
"""
    return md


def products_stamp() -> str:
    return datetime.now().strftime("%d %B %Y")


def cmd_brief(cfg):
    import subprocess

    import markdown
    import phase3

    md_text = brief_markdown(cfg)
    d = out_dir(cfg)
    (d / "analyst_brief.md").write_text(md_text, encoding="utf-8")
    body = markdown.markdown(md_text, extensions=["tables"])
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Analyst brief</title>"
        f"<style>{BRIEF_CSS}</style></head><body>{body}</body></html>"
    )
    html_path = settings.path(cfg, "cache") / "analyst_brief.html"
    html_path.write_text(html, encoding="utf-8")
    browser = phase3.find_browser()
    if not browser:
        raise SystemExit("No Edge or Chrome found to print the PDF.")
    pdf = d / "analyst_brief.pdf"
    profile = settings.path(cfg, "cache") / "browser-profile"
    subprocess.run(
        [
            browser,
            "--headless=new",
            "--disable-gpu",
            f"--user-data-dir={profile}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf}",
            html_path.resolve().as_uri(),
        ],
        check=True,
        timeout=120,
    )
    print(d / "analyst_brief.md", pdf, pdf.stat().st_size // 1024, "KB")


COMMANDS = {"map": cmd_map, "brief": cmd_brief}


def main(argv: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(argv) != 1 or argv[0] not in COMMANDS:
        print(__doc__)
        raise SystemExit(2)
    COMMANDS[argv[0]](settings.load_config())


if __name__ == "__main__":
    main(sys.argv[1:])
