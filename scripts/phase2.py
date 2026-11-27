"""Part 2: building exposure in a small area, from a pretrained building model on PNOA, checked against Catastro.

Usage (from the repo root; run Part 1 first):
    python scripts/phase2.py box        # choose the area by the fixed rule -> outputs/phase2_box.json
    python scripts/phase2.py pnoa       # download the PNOA orthophoto for the box (IGN WMS)
    python scripts/phase2.py catastro   # download Catastro building footprints for the box (INSPIRE WFS)
    python scripts/phase2.py model      # run the building model on CPU (downloads the weights once)
    python scripts/phase2.py validate   # model against Catastro; buildings in the flood extent
    python scripts/phase2.py figure     # figure
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vfm import settings  # noqa: E402


def box_path(cfg) -> Path:
    return settings.path(cfg, "outputs") / "phase2_box.json"


def load_box(cfg) -> dict:
    return json.loads(box_path(cfg).read_text(encoding="utf-8"))


def cmd_box(cfg):
    import geopandas as gpd
    import numpy as np
    import phase1
    import shapely

    from vfm import detect as D
    from vfm import rasters
    from vfm.boxes import best_mixed_window
    from vfm.pipeline import mapped_orbits, study_mask, work_dir

    grid = phase1.analysis_grid(cfg)
    w = work_dir(cfg)
    tag = f"o{mapped_orbits(cfg)[0]['orbit']:03d}"
    cls = rasters.read(w / f"{tag}_classes.tif")
    stratum = rasters.read(w / "strata.tif")
    p2 = cfg["phase2"]
    size, step = int(p2["box_m"] / grid.cell), int(p2["box_step_m"] / grid.cell)
    r, c, f, b = best_mixed_window(np.isin(cls, D.DETECTED), stratum == D.BUILT_UP, study_mask(cfg, grid), size, step)
    west, north = grid.west + c * grid.cell, grid.north - r * grid.cell
    bounds = [west, north - p2["box_m"], west + p2["box_m"], north]
    ll = gpd.GeoSeries([shapely.box(*bounds)], crs=grid.crs).to_crs(4326)
    lon, lat = ll.iloc[0].centroid.x, ll.iloc[0].centroid.y
    rec = {
        "bounds_epsg25830": bounds,
        "centre_lonlat": [round(lon, 5), round(lat, 5)],
        "flood_share": round(f, 4),
        "built_up_share": round(b, 4),
        "area_km2": p2["box_m"] ** 2 / 1e6,
    }
    box_path(cfg).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))


def work(cfg) -> Path:
    p = settings.path(cfg, "cache") / "phase2"
    p.mkdir(parents=True, exist_ok=True)
    return p


def cmd_pnoa(cfg):
    import requests

    from vfm.buildings import USER_AGENT, fetch_pnoa, resample

    box = load_box(cfg)
    hi = fetch_pnoa(cfg, box["bounds_epsg25830"], work(cfg) / "pnoa_025.tif")
    lo = resample(hi, work(cfg) / "pnoa_060.tif", cfg["phase2"]["model_res_m"])
    # Flight date and resolution of the orthophoto at the box centre (WMS GetFeatureInfo on the mosaic layer).
    w, s, e, n = box["bounds_epsg25830"]
    cx, cy = (w + e) / 2, (s + n) / 2
    params = {
        "SERVICE": "WMS",
        "VERSION": "1.3.0",
        "REQUEST": "GetFeatureInfo",
        "LAYERS": "OI.MosaicElement",
        "QUERY_LAYERS": "OI.MosaicElement",
        "CRS": cfg["grid"]["crs"],
        "BBOX": f"{cx - 50},{cy - 50},{cx + 50},{cy + 50}",
        "WIDTH": 101,
        "HEIGHT": 101,
        "I": 50,
        "J": 50,
        "INFO_FORMAT": "text/html",
        "STYLES": "",
    }
    r = requests.get(cfg["phase2"]["pnoa_wms"], params=params, timeout=120, headers={"User-Agent": USER_AGENT})
    import re

    text = re.sub(r"<[^>]+>", " ", r.text)
    date = re.search(r"(\d{4}-\d{2})", text)
    meta = {
        "flight_year_month": date.group(1) if date else None,
        "wms": cfg["phase2"]["pnoa_wms"],
        "layer": cfg["phase2"]["pnoa_layer"],
    }
    (settings.path(cfg, "outputs") / "phase2_pnoa.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(hi, hi.stat().st_size // 1024, "KB;", lo, lo.stat().st_size // 1024, "KB;", meta)


def cmd_catastro(cfg):
    from vfm.buildings import fetch_catastro

    box = load_box(cfg)
    g = fetch_catastro(cfg, box["bounds_epsg25830"], work(cfg))
    g.to_file(work(cfg) / "catastro_buildings.gpkg", driver="GPKG")
    print(f"{len(g)} Catastro buildings; condition: {g['conditionOfConstruction'].value_counts().to_dict()}")


def cmd_model(cfg):
    from vfm.buildings import download_weights, run_model

    weights, sha = download_weights(cfg, work(cfg) / cfg["phase2"]["model"]["file"])
    print(f"weights {weights.name}: {weights.stat().st_size / 1e6:.1f} MB, sha256 {sha}")
    import time

    t0 = time.time()
    g = run_model(cfg, work(cfg) / "pnoa_060.tif", weights)
    g.to_file(work(cfg) / "model_buildings.gpkg", driver="GPKG")
    meta = {"weights": cfg["phase2"]["model"], "sha256": sha, "buildings": len(g), "cpu_seconds": round(time.time() - t0, 1)}
    (settings.path(cfg, "outputs") / "phase2_model_run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


def clipped(g, bounds, min_m2: float):
    import shapely

    box = shapely.box(*bounds)
    out = g.copy()
    out["geometry"] = out.geometry.intersection(box)
    out = out[~out.geometry.is_empty & (out.area >= min_m2)].reset_index(drop=True)
    return out


def cmd_validate(cfg):
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import phase1
    import rasterio
    import shapely

    from vfm import buildings as B
    from vfm import detect as D
    from vfm.pipeline import mapped_orbits, work_dir

    p2 = cfg["phase2"]
    box = load_box(cfg)["bounds_epsg25830"]
    min_m2 = p2["min_piece_m2"]
    cat = clipped(gpd.read_file(work(cfg) / "catastro_buildings.gpkg"), box, min_m2)
    mod = clipped(gpd.read_file(work(cfg) / "model_buildings.gpkg"), box, min_m2)
    pred, ref = list(mod.geometry.values), list(cat.geometry.values)
    matches = B.match_polygons(pred, ref, p2["match_iou"])
    obj = B.object_scores(len(pred), len(ref), len(matches))
    pix = B.pixel_iou(pred, ref, box, p2["pnoa_res_m"])
    matched_p = {i for i, _, _ in matches}
    matched_r = {j for _, j, _ in matches}
    mod["matched"] = [i in matched_p for i in range(len(mod))]
    cat["matched"] = [j in matched_r for j in range(len(cat))]

    # How each unmatched polygon relates to the other set (for the error notes).
    def overlap_share(a, others):
        u = others.union_all() if len(others) else None
        return [0.0 if u is None else a_i.intersection(u).area / a_i.area for a_i in a.geometry.values]

    mod["share_on_catastro"] = overlap_share(mod, cat)
    cat["share_on_model"] = overlap_share(cat, mod)
    mod["n_catastro_touched"] = [int(cat.intersects(g).sum()) for g in mod.geometry.values]

    # Buildings in the Sentinel-1 flood extent (primary pass), counted separately for each source.
    grid = phase1.analysis_grid(cfg)
    o = mapped_orbits(cfg)[0]
    with rasterio.open(work_dir(cfg) / f"o{o['orbit']:03d}_classes.tif") as src:
        win = rasterio.windows.from_bounds(*box, transform=src.transform)
        cls = src.read(1, window=win)
        t = src.window_transform(win)
    flood = B.flood_polygons(cls, t, D.DETECTED)
    rows = []
    for name, g in (("Catastro", cat), ("model", mod)):
        for buf in (0, p2["exposure_buffer_m"]):
            e = B.exposed(g.geometry, flood, buf)
            rows.append(
                {
                    "source": name,
                    "rule": "touches the flood extent" if buf == 0 else f"within {buf:g} m",
                    "buildings": int(len(g)),
                    "in_flood_extent": int(e.sum()),
                    "footprint_m2_in_extent_buildings": round(float(g.area[e].sum()), 1),
                }
            )
            if buf == p2["exposure_buffer_m"]:
                g["exposed"] = e
    # Added after the pre-set 10 m count came back zero for both sources: a descriptive count of buildings by
    # distance to the detected extent. It does not change the exposure rule above.
    zone = shapely.union_all(flood) if flood else None
    for name, g in (("Catastro", cat), ("model", mod)):
        d = np.array([zone.distance(geom) if zone is not None else np.inf for geom in g.geometry.values])
        g["distance_to_flood_m"] = d
        for band in (25, 50, 100, 250):
            rows.append(
                {
                    "source": name,
                    "rule": f"within {band} m (descriptive, added after the result)",
                    "buildings": int(len(g)),
                    "in_flood_extent": int((d <= band).sum()),
                    "footprint_m2_in_extent_buildings": round(float(g.area[d <= band].sum()), 1),
                }
            )
    exposure = pd.DataFrame(rows)
    flood_ha = float(np.isin(cls, D.DETECTED).sum() * grid.cell * grid.cell / 1e4)

    summary = {
        "box_bounds_epsg25830": box,
        "catastro_buildings": len(cat),
        "model_buildings": len(mod),
        "matches_iou_ge": p2["match_iou"],
        "matched": len(matches),
        "object_precision": obj["precision"],
        "object_recall": obj["recall"],
        "object_f1": obj["f1"],
        "pixel_iou": pix["iou"],
        "pixel_precision": pix["precision"],
        "pixel_recall": pix["recall"],
        "catastro_footprint_m2": pix["ref_m2"],
        "model_footprint_m2": pix["pred_m2"],
        "median_iou_of_matches": float(np.median([v for *_, v in matches])) if matches else None,
        "detected_flood_ha_in_box": flood_ha,
        "flood_pass_utc": o["event"]["post"]["time"],
    }
    # Error notes: sizes of missed Catastro buildings, and what unmatched model polygons cover.
    missed = cat[~cat["matched"]]
    notes = {
        "catastro_missed": int(len(missed)),
        "catastro_missed_under_100m2": int((missed.area < 100).sum()),
        "catastro_missed_with_no_model_overlap": int((missed["share_on_model"] == 0).sum()),
        "catastro_matched_median_m2": float(cat[cat["matched"]].area.median()) if cat["matched"].any() else None,
        "catastro_missed_median_m2": float(missed.area.median()) if len(missed) else None,
        "model_unmatched": int((~mod["matched"]).sum()),
        "model_unmatched_touching_2plus_catastro": int(((~mod["matched"]) & (mod["n_catastro_touched"] >= 2)).sum()),
        "model_unmatched_with_no_catastro_overlap": int(((~mod["matched"]) & (mod["share_on_catastro"] == 0)).sum()),
        "catastro_by_use": cat["currentUse"].value_counts().to_dict(),
        "catastro_recall_by_use": cat.groupby("currentUse")["matched"].mean().round(3).to_dict(),
    }
    out = settings.path(cfg, "outputs")
    (out / "phase2_agreement.json").write_text(json.dumps({"summary": summary, "errors": notes}, indent=2), encoding="utf-8")
    exposure.to_csv(out / "phase2_exposure.csv", index=False)
    mod.to_file(work(cfg) / "model_buildings_scored.gpkg", driver="GPKG")
    cat.to_file(work(cfg) / "catastro_buildings_scored.gpkg", driver="GPKG")
    print(json.dumps({"summary": summary, "errors": notes}, indent=2))
    print(exposure.to_string(index=False))


def credits(cfg) -> str:
    pnoa = json.loads((settings.path(cfg, "outputs") / "phase2_pnoa.json").read_text(encoding="utf-8"))
    return (
        f"Obra derivada de PNOA {pnoa['flight_year_month'][:4]} CC-BY 4.0 scne.es "
        f"(orthophoto, flown {pnoa['flight_year_month']}). "
        "Building footprints: Direccion General del Catastro (INSPIRE buildings), shown transformed for comparison; not "
        "cadastral cartography. Model: geoai building_footprints_usa (Mask R-CNN, MIT). Flood extent: contains modified "
        "Copernicus Sentinel data (2024)."
    )


def cmd_figure(cfg):
    import geopandas as gpd
    import rasterio

    from vfm import buildings as B
    from vfm import detect as D
    from vfm import figures
    from vfm.pipeline import mapped_orbits, work_dir

    box = load_box(cfg)["bounds_epsg25830"]
    with rasterio.open(work(cfg) / "pnoa_060.tif") as src:
        rgb = src.read([1, 2, 3]).transpose(1, 2, 0)
    o = mapped_orbits(cfg)[0]
    with rasterio.open(work_dir(cfg) / f"o{o['orbit']:03d}_classes.tif") as src:
        win = rasterio.windows.from_bounds(*box, transform=src.transform)
        flood = B.flood_polygons(src.read(1, window=win), src.window_transform(win), D.DETECTED)
    cat = gpd.read_file(work(cfg) / "catastro_buildings_scored.gpkg")
    mod = gpd.read_file(work(cfg) / "model_buildings_scored.gpkg")
    ag = json.loads((settings.path(cfg, "outputs") / "phase2_agreement.json").read_text(encoding="utf-8"))["summary"]
    west, south, east, north = box
    zoom = (west, north - 500, west + 500, north)
    titles = {
        "full": (
            f"a) Sollana, 1.44 km2: {ag['catastro_buildings']} Catastro buildings, {ag['model_buildings']} found by the model "
            f"({ag['matched']} match)"
        ),
        "zoom": "b) Detail, 500 m: terraced houses and warehouses are mostly missed",
    }
    png = figures.phase2_map(
        settings.path(cfg, "outputs") / "phase2_buildings.jpg", rgb, box, flood, cat, mod, zoom, titles, credits(cfg)
    )
    print(png)


COMMANDS = {
    "box": cmd_box,
    "pnoa": cmd_pnoa,
    "catastro": cmd_catastro,
    "model": cmd_model,
    "validate": cmd_validate,
    "figure": cmd_figure,
}


def main(argv: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(argv) != 1 or argv[0] not in COMMANDS:
        print(__doc__)
        raise SystemExit(2)
    COMMANDS[argv[0]](settings.load_config())


if __name__ == "__main__":
    main(sys.argv[1:])
