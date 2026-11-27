"""Part 3: web-ready layers and a static Leaflet page for the portfolio site (no server, no API keys).

Usage (from the repo root; run Parts 1 and 2 first):
    python scripts/phase3.py build        # docs/layers/* and docs/index.html
    python scripts/phase3.py screenshot   # outputs/web_screenshot.png with headless Edge or Chrome

The page is docs/index.html plus the two PNG overlays in docs/layers/. GitHub Pages can serve docs/ as it is
(docs/.nojekyll is kept); or copy the folder to a site and embed index.html in an iframe. The GeoJSON layers are
inlined in the page and also saved in docs/layers/.
"""

from __future__ import annotations

import html
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vfm import settings  # noqa: E402

ROOT = settings.ROOT
WEB = ROOT / "docs"
LEAFLET = ROOT / "third_party" / "leaflet-1.9.4"
VMIN, VMAX = -25.0, 0.0


def credits_html(pnoa_month: str) -> str:
    items = [
        "Radar: contains modified Copernicus Sentinel data (2023-2024), processed in Google Earth Engine.",
        "Reference flood outline: Copernicus Emergency Management Service, &copy; European Union, 2024, activation EMSR773 "
        "(delineations from Sentinel-2, GeoEye-1 and WorldView-2 imagery of 31 October 2024).",
        "Masks and land cover: JRC Global Surface Water; ESA WorldCover 2021; CORINE Land Cover 2018 (Copernicus Land "
        "Monitoring Service); HydroSHEDS (Lehner et al. 2008).",
        "Municipal boundaries: Obra derivada de BDDAE CC-BY 4.0 ign.es.",
        f"Buildings: model output on the PNOA orthophoto (Obra derivada de PNOA {pnoa_month[:4]} CC-BY 4.0 scne.es, flown "
        f"{pnoa_month}), compared with Direcci&oacute;n General del Catastro building footprints (not shown). Model: geoai "
        "building_footprints_usa (Mask R-CNN, MIT licence).",
        "Basemap &copy; OpenStreetMap contributors. Map library: Leaflet (BSD-2-Clause).",
        "Flood extent at image time only: this is not a damage assessment.",
    ]
    return "<ul style='padding-left:16px;margin:4px 0'>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def cmd_build(cfg):
    import geopandas as gpd
    import pandas as pd
    import phase1
    import phase2
    import shapely

    from vfm import detect as D
    from vfm import rasters, web
    from vfm.pipeline import mapped_orbits, study_mask, work_dir
    from vfm.reference import outlines
    from vfm.sources import fetch_cems, load_study_area

    grid = phase1.analysis_grid(cfg)
    w = work_dir(cfg)
    o = mapped_orbits(cfg)[0]
    tag = f"o{o['orbit']:03d}"
    s1 = cfg["sentinel1"]
    layers = WEB / "layers"
    layers.mkdir(parents=True, exist_ok=True)
    inside = study_mask(cfg, grid)
    res = cfg["web"]["radar_res_m"]
    bounds_b = web.radar_png(
        w / f"{tag}_baseline_db.tif", inside, layers / "s1_before.png", res, VMIN, VMAX, s1["scale"], s1["nodata"]
    )
    bounds_a = web.radar_png(
        w / f"{tag}_post_db.tif", inside, layers / "s1_after.png", res, VMIN, VMAX, s1["scale"], s1["nodata"]
    )
    assert bounds_a == bounds_b

    cls = rasters.read(w / f"{tag}_classes.tif")
    keep = {D.FLOOD: "flood", D.FLOOD_RICE: "flood_paddy", D.RICE_SEASONAL: "seasonal"}
    flood = web.classes_to_geojson(cls, grid.transform, grid.crs, keep, cfg["web"]["flood_simplify_m"])

    area = load_study_area(cfg)
    folders = fetch_cems(cfg)
    cems = gpd.GeoDataFrame(
        pd.concat([outlines(folders[p["key"]], p, grid.crs) for p in cfg["validation"]["products"]]), crs=grid.crs
    )
    cems = gpd.GeoDataFrame(
        geometry=[shapely.union_all(cems.geometry.values).intersection(area.geometry.union_all())], crs=grid.crs
    )
    cems["geometry"] = cems.geometry.simplify(cfg["web"]["cems_simplify_m"], preserve_topology=True)
    cems_gj = web.to_geojson(cems.explode(index_parts=False).reset_index(drop=True))

    # The second-round test run (the setting chosen on the calibration box) if it exists, else the first round.
    second = settings.path(cfg, "cache") / "phase2" / "test" / "model_buildings_scored.gpkg"
    first = settings.path(cfg, "cache") / "phase2" / "model_buildings_scored.gpkg"
    model = gpd.read_file(second if second.exists() else first)[["matched", "geometry"]]
    model["geometry"] = model.geometry.simplify(0.5)
    buildings = web.to_geojson(model, precision=6)
    box = phase2.load_box(cfg)["bounds_epsg25830"]
    box_gj = web.to_geojson(gpd.GeoDataFrame(geometry=[shapely.box(*box)], crs=grid.crs), precision=6)
    area_s = area.copy()
    area_s["geometry"] = area_s.geometry.simplify(20)
    area_gj = web.to_geojson(area_s[["geometry"]])

    sizes = {}
    for name, obj in (
        ("flood_extent", flood),
        ("cems_flooded_area", cems_gj),
        ("model_buildings", buildings),
        ("phase2_box", box_gj),
        ("study_area", area_gj),
    ):
        sizes[f"{name}.geojson"] = web.write_json(obj, layers / f"{name}.geojson")

    wb, sb, eb, nb = area.to_crs(4326).total_bounds
    post_local = phase1.to_local(datetime.fromisoformat(o["event"]["post"]["time"]))
    base = [datetime.fromisoformat(x["time"]) for x in o["event"]["baseline"]]
    pnoa_month = json.loads((settings.path(cfg, "outputs") / "phase2_pnoa.json").read_text(encoding="utf-8"))["flight_year_month"]
    data = {
        "studyBounds": [[round(sb, 5), round(wb, 5)], [round(nb, 5), round(eb, 5)]],
        "radar": {"before": "layers/s1_before.png", "after": "layers/s1_after.png", "bounds": bounds_a},
        "flood": flood,
        "cems": cems_gj,
        "buildings": buildings,
        "box": box_gj,
        "area": area_gj,
        "attribution": {
            "radar": "Contains modified Copernicus Sentinel data 2023-2024",
            "cems": "Flood outline: Copernicus EMS &copy; European Union, 2024 (EMSR773)",
            "masks": "Masks: JRC GSW, ESA WorldCover, CORINE LC 2018, HydroSHEDS",
            "area": "Boundaries: Obra derivada de BDDAE CC-BY 4.0 ign.es",
            "buildings": f"Buildings: Obra derivada de PNOA {pnoa_month[:4]} CC-BY 4.0 scne.es",
        },
    }
    template = (ROOT / "src" / "vfm" / "web_template.html").read_text(encoding="utf-8")
    page = web.build_page(
        template,
        {
            "LEAFLET_CSS": (LEAFLET / "leaflet.css").read_text(encoding="utf-8"),
            "LEAFLET_JS": (LEAFLET / "leaflet.js").read_text(encoding="utf-8"),
            "DATA_JSON": json.dumps(data, separators=(",", ":"), ensure_ascii=False),
            "BEFORE_DATES": f"{base[0]:%d %b} to {base[-1]:%d %b %Y}",
            "AFTER_TIME": f"{post_local:%d %b %Y, %H:%M} local time",
            "AFTER_HOURS": f"{o['hours_after_onset']:.1f}",
            "REPO_URL": html.escape(cfg["web"]["repo_url"]),
            "CREDITS_HTML": credits_html(pnoa_month),
            "VMIN": f"{VMIN:g}",
            "VMAX": f"{VMAX:g}",
        },
    )
    (WEB / "index.html").write_text(page, encoding="utf-8")
    shutil.copy(LEAFLET / "LICENSE", layers.parent / "LEAFLET_LICENSE.txt")
    total = 0
    for f in sorted(WEB.rglob("*")):
        if f.is_file():
            total += f.stat().st_size
            print(f"{f.relative_to(WEB)}: {f.stat().st_size / 1e6:.2f} MB")
    (WEB / ".nojekyll").touch()
    print(f"docs/ total: {total / 1e6:.2f} MB")


def find_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        shutil.which("chromium") or "",
        shutil.which("google-chrome") or "",
    ]
    return next((c for c in candidates if c and Path(c).exists()), None)


def cmd_screenshot(cfg):
    browser = find_browser()
    if not browser:
        raise SystemExit("No Edge or Chrome found for the headless screenshot.")
    out = settings.path(cfg, "outputs") / "web_screenshot.png"
    profile = settings.path(cfg, "cache") / "browser-profile"
    url = (WEB / "index.html").resolve().as_uri() + cfg["web"]["screenshot_view"]
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--user-data-dir={profile}",
        "--window-size=1400,860",
        "--virtual-time-budget=15000",
        f"--screenshot={out}",
        url,
    ]
    subprocess.run(cmd, check=True, timeout=120)
    print(out, out.stat().st_size // 1024, "KB")


COMMANDS = {"build": cmd_build, "screenshot": cmd_screenshot}


def main(argv: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(argv) != 1 or argv[0] not in COMMANDS:
        print(__doc__)
        raise SystemExit(2)
    COMMANDS[argv[0]](settings.load_config())


if __name__ == "__main__":
    main(sys.argv[1:])
