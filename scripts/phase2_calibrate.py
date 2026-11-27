"""Part 2, second round: choose a building model and its settings on a calibration box, then score Sollana once.

Usage (from the repo root; run Part 1 and the first round of Part 2 first):
    python scripts/phase2_calibrate.py box      # calibration box: same window rule, at least 5 km from Sollana
    python scripts/phase2_calibrate.py fetch    # PNOA and Catastro for the calibration box
    python scripts/phase2_calibrate.py prereg   # record the hash of the calibration rules (once, before scoring)
    python scripts/phase2_calibrate.py run      # every candidate model and resolution on the calibration box (CPU)
    python scripts/phase2_calibrate.py score    # score every setting against Catastro; pick one by the fixed rule
    python scripts/phase2_calibrate.py test     # run the chosen setting once on Sollana; scores and exposure
    python scripts/phase2_calibrate.py figure   # figure
    python scripts/phase2_calibrate.py posthoc  # post-hoc: footprint area inside the CEMS standing water, Sollana
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase2  # noqa: E402

from vfm import settings  # noqa: E402


def calib_dir(cfg) -> Path:
    p = phase2.work(cfg) / "calib"
    p.mkdir(parents=True, exist_ok=True)
    return p


def out(cfg, name: str) -> Path:
    return settings.path(cfg, "outputs") / name


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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
    cls = rasters.read(w / f"o{mapped_orbits(cfg)[0]['orbit']:03d}_classes.tif")
    stratum = rasters.read(w / "strata.tif")
    p2 = cfg["phase2"]
    size, step = int(p2["box_m"] / grid.cell), int(p2["box_step_m"] / grid.cell)
    sw, ss, se, sn = phase2.load_box(cfg)["bounds_epsg25830"]
    centre_rc = ((grid.north - (ss + sn) / 2) / grid.cell, ((sw + se) / 2 - grid.west) / grid.cell)
    min_px = cfg["phase2_calibration"]["min_distance_km"] * 1000 / grid.cell
    r, c, f, b = best_mixed_window(
        np.isin(cls, D.DETECTED), stratum == D.BUILT_UP, study_mask(cfg, grid), size, step, centre_rc, min_px
    )
    west, north = grid.west + c * grid.cell, grid.north - r * grid.cell
    bounds = [west, north - p2["box_m"], west + p2["box_m"], north]
    ll = gpd.GeoSeries([shapely.box(*bounds)], crs=grid.crs).to_crs(4326).iloc[0].centroid
    dist = float(np.hypot((west + p2["box_m"] / 2) - (sw + se) / 2, (north - p2["box_m"] / 2) - (ss + sn) / 2))
    rec = {
        "bounds_epsg25830": bounds,
        "centre_lonlat": [round(ll.x, 5), round(ll.y, 5)],
        "flood_share": round(f, 4),
        "built_up_share": round(b, 4),
        "distance_from_sollana_km": round(dist / 1000, 2),
    }
    out(cfg, "phase2_calibration_box.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))


def cmd_fetch(cfg):
    from vfm.buildings import fetch_catastro, fetch_pnoa, pnoa_flight_month

    box = read_json(out(cfg, "phase2_calibration_box.json"))["bounds_epsg25830"]
    d = calib_dir(cfg)
    if not (d / "pnoa_025.tif").exists():
        fetch_pnoa(cfg, box, d / "pnoa_025.tif")
    month = pnoa_flight_month(cfg, box)
    g = fetch_catastro(cfg, box, d)
    g.to_file(d / "catastro_buildings.gpkg", driver="GPKG")
    rec = read_json(out(cfg, "phase2_calibration_box.json")) | {
        "pnoa_flight_year_month": month,
        "catastro_buildings_fetched": len(g),
    }
    out(cfg, "phase2_calibration_box.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(rec)


def cmd_prereg(cfg):
    p = out(cfg, "preregistration_part2.json")
    if p.exists():
        raise SystemExit(f"{p} already exists; it is written once, before the calibration is scored.")
    rec = {
        "rules_hash": settings.rules_hash(cfg, settings.PART2_SECTIONS),
        "sections": list(settings.PART2_SECTIONS),
        "recorded_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "SHA-256 of the Part 2 calibration rules, recorded before any calibration score was computed.",
    }
    p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))


def check_prereg(cfg) -> str:
    p = out(cfg, "preregistration_part2.json")
    if not p.exists():
        raise SystemExit("Run `phase2_calibrate.py prereg` first: the rules must be recorded before scoring.")
    h = read_json(p)["rules_hash"]
    if h != settings.rules_hash(cfg, settings.PART2_SECTIONS):
        raise SystemExit("The Part 2 rules changed after they were recorded. Scoring refused.")
    return h


def image_at(src_025: Path, res: float) -> Path:
    from vfm.buildings import resample

    target = src_025.with_name(f"pnoa_{int(round(res * 100)):03d}.tif")
    if not target.exists():
        resample(src_025, target, res)
    return target


def weights(cfg, name: str) -> Path:
    from vfm.buildings import download_weights

    if name == "maskrcnn_geoai":
        return download_weights(cfg, phase2.work(cfg) / cfg["phase2"]["model"]["file"])[0]
    c = cfg["phase2_calibration"]["candidates"]["unetpp_whu"]
    target = phase2.work(cfg) / "whu_unetpp_model.pth"
    sub = {"phase2": {"model": {"repo": c["repo"], "file": c["file"]}}}
    return download_weights(sub, target)[0]


def run_candidates(cfg, box_dir: Path, settings_list: list[tuple[str, float]] | None = None, log=print) -> dict:
    """Run models on a box's PNOA; cache raw outputs (instances before NMS, or probabilities). Returns CPU seconds."""
    import numpy as np
    import rasterio

    from vfm import buildings as B

    cal = cfg["phase2_calibration"]
    m = cfg["phase2"]["model"]
    todo = settings_list or [("maskrcnn_geoai", r) for r in cal["candidates"]["maskrcnn_geoai"]["res_m"]] + [
        ("unetpp_whu", r) for r in cal["candidates"]["unetpp_whu"]["res_m"]
    ]
    seconds = {}
    for name, res in todo:
        img = image_at(box_dir / "pnoa_025.tif", res)
        tag = f"{name}_{int(round(res * 100)):03d}"
        t0 = time.time()
        if name == "maskrcnn_geoai":
            target = box_dir / f"raw_{tag}.gpkg"
            if not target.exists():
                lowest = min(cal["candidates"][name]["thresholds"])
                raw = B.maskrcnn_detections(
                    img, weights(cfg, name), m["chip_px"], m["overlap"], m["mask_threshold"], lowest, 0, log
                )
                raw.to_file(target, driver="GPKG")
        else:
            target = box_dir / f"prob_{tag}.tif"
            if not target.exists():
                c = cal["candidates"][name]
                prob, transform, crs = B.unetpp_probability(img, weights(cfg, name), c["window_px"], c["overlap_px"], log)
                profile = {
                    "driver": "GTiff",
                    "width": prob.shape[1],
                    "height": prob.shape[0],
                    "count": 1,
                    "dtype": "float32",
                    "crs": crs,
                    "transform": transform,
                    "compress": "deflate",
                    "predictor": 3,
                }
                with rasterio.open(target, "w", **profile) as dst:
                    dst.write(prob.astype(np.float32), 1)
        seconds[tag] = round(time.time() - t0, 1)
        log(f"{tag}: {seconds[tag]} s")
    return seconds


def cmd_run(cfg):
    d = calib_dir(cfg)
    secs = run_candidates(cfg, d)
    p = out(cfg, "phase2_calibration_runtime.json")
    old = read_json(p) if p.exists() else {}
    p.write_text(json.dumps(old | secs, indent=2), encoding="utf-8")


def polygons_for(cfg, box_dir: Path, name: str, res: float, threshold: float):
    import geopandas as gpd
    import rasterio

    from vfm import buildings as B

    cal = cfg["phase2_calibration"]
    tag = f"{name}_{int(round(res * 100)):03d}"
    if name == "maskrcnn_geoai":
        raw = gpd.read_file(box_dir / f"raw_{tag}.gpkg")
        return B.instances_at(raw, threshold, cfg["phase2"]["model"]["nms_iou"], cal["min_area_m2"])
    with rasterio.open(box_dir / f"prob_{tag}.tif") as src:
        prob, transform, crs = src.read(1), src.transform, src.crs
    return B.mask_polygons(prob >= threshold, transform, crs, cal["min_area_m2"])


def cmd_score(cfg):
    import geopandas as gpd
    import pandas as pd

    from vfm import buildings as B

    h = check_prereg(cfg)
    cal, p2 = cfg["phase2_calibration"], cfg["phase2"]
    box = read_json(out(cfg, "phase2_calibration_box.json"))["bounds_epsg25830"]
    d = calib_dir(cfg)
    cat = phase2.clipped(gpd.read_file(d / "catastro_buildings.gpkg"), box, p2["min_piece_m2"])
    rows = []
    for name, c in cal["candidates"].items():
        for res in c["res_m"]:
            for thr in c["thresholds"]:
                pred = phase2.clipped(polygons_for(cfg, d, name, res, thr), box, p2["min_piece_m2"])
                s = B.score_against(pred, cat, box, p2["match_iou"], p2["pnoa_res_m"])
                rows.append({"model": name, "res_m": res, "threshold": thr, **s})
                print(f"{name} {res} m thr {thr}: F1 {s['object_f1']}, pixel IoU {s['pixel_iou']}")
    table = pd.DataFrame(rows)
    table["rules_hash"] = h
    table.to_csv(out(cfg, "phase2_calibration.csv"), index=False)
    best = B.choose_setting(rows)
    choice = {k: best[k] for k in ("model", "res_m", "threshold", "object_f1", "pixel_iou")} | {"rules_hash": h}
    out(cfg, "phase2_choice.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
    print("chosen:", choice)


def cmd_test(cfg):
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import rasterio
    import shapely

    from vfm import buildings as B
    from vfm import detect as D
    from vfm.pipeline import mapped_orbits, work_dir
    from vfm.sources import fetch_cems, read_cems_layer

    check_prereg(cfg)
    choice = read_json(out(cfg, "phase2_choice.json"))
    cal, p2 = cfg["phase2_calibration"], cfg["phase2"]
    box = phase2.load_box(cfg)["bounds_epsg25830"]
    d = phase2.work(cfg) / "test"
    d.mkdir(parents=True, exist_ok=True)
    src = phase2.work(cfg) / "pnoa_025.tif"
    if not (d / "pnoa_025.tif").exists():
        (d / "pnoa_025.tif").write_bytes(src.read_bytes())
    secs = run_candidates(cfg, d, [(choice["model"], choice["res_m"])])
    mod = phase2.clipped(polygons_for(cfg, d, choice["model"], choice["res_m"], choice["threshold"]), box, p2["min_piece_m2"])
    cat = phase2.clipped(gpd.read_file(phase2.work(cfg) / "catastro_buildings.gpkg"), box, p2["min_piece_m2"])
    scores = B.score_against(mod, cat, box, p2["match_iou"], p2["pnoa_res_m"])
    matches = B.match_polygons(list(mod.geometry.values), list(cat.geometry.values), p2["match_iou"])
    mod["matched"] = [i in {a for a, _, _ in matches} for i in range(len(mod))]
    cat["matched"] = [j in {b for _, b, _ in matches} for j in range(len(cat))]
    notes = B.error_notes(cat, mod)

    # Flood extents in the box: Sentinel-1 (primary pass) and CEMS (AOI01 first delineation, every source).
    o = mapped_orbits(cfg)[0]
    with rasterio.open(work_dir(cfg) / f"o{o['orbit']:03d}_classes.tif") as r:
        win = rasterio.windows.from_bounds(*box, transform=r.transform)
        s1 = B.flood_polygons(r.read(1, window=win), r.window_transform(win), D.DETECTED)
    ev = read_cems_layer(fetch_cems(cfg)[cal["exposure"]["cems_product"]], "observedEventA", cfg["grid"]["crs"])
    boxg = shapely.box(*box)
    standing = [g.intersection(boxg) for g in ev[ev["notation"] == "Flooded area"].geometry if g.intersects(boxg)]
    any_flood = [g.intersection(boxg) for g in ev.geometry if g.intersects(boxg)]
    extents = {
        "Sentinel-1 flood extent (31 Oct 18:02 UTC)": s1,
        "CEMS 'Flooded area' (31 Oct)": standing,
        "CEMS 'Flooded area' or 'Flood trace'": any_flood,
    }
    rows = []
    for ename, polys in extents.items():
        for sname, g in (("Catastro", cat), ("model", mod)):
            for buf in cal["exposure"]["buffer_m"]:
                e = B.exposed(g.geometry, polys, buf)
                rows.append(
                    {
                        "extent": ename,
                        "source": sname,
                        "rule": "touches" if buf == 0 else f"within {buf:g} m",
                        "buildings": len(g),
                        "in_extent": int(e.sum()),
                        "footprint_m2": round(float(g.area[e].sum()), 1),
                    }
                )
    # Distance bands to the Sentinel-1 extent (descriptive, as in the first round).
    zone = shapely.union_all(s1) if s1 else None
    for sname, g in (("Catastro", cat), ("model", mod)):
        dist = np.array([zone.distance(x) if zone is not None else np.inf for x in g.geometry.values])
        for band in (25, 50, 100, 250):
            rows.append(
                {
                    "extent": "Sentinel-1 flood extent (31 Oct 18:02 UTC)",
                    "source": sname,
                    "rule": f"within {band} m (descriptive, added after the first-round result)",
                    "buildings": len(g),
                    "in_extent": int((dist <= band).sum()),
                    "footprint_m2": round(float(g.area[dist <= band].sum()), 1),
                }
            )
    exposure = pd.DataFrame(rows)
    exposure.to_csv(out(cfg, "phase2_test_exposure.csv"), index=False)
    ext_ha = {k: round(sum(p.area for p in v) / 1e4, 2) for k, v in extents.items()}
    rec = {"choice": choice, "scores": scores, "errors": notes, "extent_ha_in_box": ext_ha, "cpu_seconds": secs}
    out(cfg, "phase2_test.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    mod.to_file(d / "model_buildings_scored.gpkg", driver="GPKG")
    cat.to_file(d / "catastro_buildings_scored.gpkg", driver="GPKG")
    gpd.GeoDataFrame(geometry=standing or [], crs=cfg["grid"]["crs"]).to_file(d / "cems_standing.gpkg", driver="GPKG")
    gpd.GeoDataFrame(geometry=any_flood or [], crs=cfg["grid"]["crs"]).to_file(d / "cems_any.gpkg", driver="GPKG")
    print(json.dumps(rec, indent=2))
    print(exposure.to_string(index=False))


def cmd_figure(cfg):
    import geopandas as gpd
    import pandas as pd
    import rasterio

    from vfm import buildings as B
    from vfm import detect as D
    from vfm import figures
    from vfm.pipeline import mapped_orbits, work_dir

    p2 = cfg["phase2"]
    choice = read_json(out(cfg, "phase2_choice.json"))
    test = read_json(out(cfg, "phase2_test.json"))
    cbox_rec = read_json(out(cfg, "phase2_calibration_box.json"))
    cbox = cbox_rec["bounds_epsg25830"]
    tbox = phase2.load_box(cfg)["bounds_epsg25830"]
    cdir, tdir = calib_dir(cfg), phase2.work(cfg) / "test"

    def rgb(path):
        with rasterio.open(path) as src:
            return src.read([1, 2, 3]).transpose(1, 2, 0)

    # Calibration box: the chosen setting, matched against Catastro.
    cat_c = phase2.clipped(gpd.read_file(cdir / "catastro_buildings.gpkg"), cbox, p2["min_piece_m2"])
    mod_c = phase2.clipped(
        polygons_for(cfg, cdir, choice["model"], choice["res_m"], choice["threshold"]), cbox, p2["min_piece_m2"]
    )
    m = B.match_polygons(list(mod_c.geometry.values), list(cat_c.geometry.values), p2["match_iou"])
    mod_c["matched"] = [i in {a for a, _, _ in m} for i in range(len(mod_c))]

    o = mapped_orbits(cfg)[0]
    with rasterio.open(work_dir(cfg) / f"o{o['orbit']:03d}_classes.tif") as src:
        win = rasterio.windows.from_bounds(*tbox, transform=src.transform)
        s1 = B.flood_polygons(src.read(1, window=win), src.window_transform(win), D.DETECTED)
    cems = list(gpd.read_file(tdir / "cems_any.gpkg").geometry.values)
    cat_t = gpd.read_file(tdir / "catastro_buildings_scored.gpkg")
    mod_t = gpd.read_file(tdir / "model_buildings_scored.gpkg")
    w, s, e, n = tbox
    zoom = (w, n - 500, w + 500, n)
    name = {"maskrcnn_geoai": "Mask R-CNN (geoai)", "unetpp_whu": "UNet++ (WHU)"}[choice["model"]]
    setting = f"{name}, {choice['res_m']:g} m, threshold {choice['threshold']:g}"
    ts = test["scores"]
    table = pd.read_csv(out(cfg, "phase2_calibration.csv"))
    pick = (table.model == choice["model"]) & (table.res_m == choice["res_m"]) & (table.threshold == choice["threshold"])
    crow = table[pick].iloc[0]
    panels = [
        {
            "rgb": rgb(cdir / "pnoa_025.tif"),
            "bounds": cbox,
            "view": tuple(cbox),
            "catastro": cat_c,
            "model": mod_c,
            "title": f"a) Calibration box, Pinedo: {setting}\n"
            f"{crow['matched']} of {crow['catastro_buildings']} Catastro buildings matched, F1 {float(crow['object_f1']):.2f}",
            "bar_m": 200,
        },
        {
            "rgb": rgb(tdir / "pnoa_025.tif"),
            "bounds": tbox,
            "view": tuple(tbox),
            "catastro": cat_t,
            "model": mod_t,
            "s1": s1,
            "cems": cems,
            "zoom_box": zoom,
            "title": f"b) Test box, Sollana, scored once: {ts['matched']} of {ts['catastro_buildings']} matched, "
            f"F1 {ts['object_f1']:.2f}\nwith the Sentinel-1 flood extent and the CEMS outline",
            "bar_m": 200,
        },
        {
            "rgb": rgb(tdir / "pnoa_025.tif"),
            "bounds": tbox,
            "view": zoom,
            "catastro": cat_t,
            "model": mod_t,
            "s1": s1,
            "cems": cems,
            "title": "c) Sollana detail, 500 m",
            "bar_m": 50,
        },
    ]
    pnoa_t = read_json(out(cfg, "phase2_pnoa.json"))["flight_year_month"]
    credits = (
        f"Obra derivada de PNOA 2024 CC-BY 4.0 scne.es (orthophotos flown {cbox_rec['pnoa_flight_year_month']} and {pnoa_t}). "
        "Building footprints: Direccion General del Catastro (INSPIRE buildings), shown transformed for comparison; not "
        "cadastral cartography. Models: geoai building_footprints_usa (Mask R-CNN, MIT); giswqs WHU UNet++ (Apache-2.0). "
        "Flood extents: contains modified Copernicus Sentinel data (2024); Copernicus EMS (c) European Union, 2024, EMSR773."
    )
    png = figures.buildings_panels(out(cfg, "phase2_buildings.jpg"), panels, credits)
    print(png)


def cmd_posthoc(cfg):
    """Post-hoc, added after the test at the reviewer's request: built-up footprint AREA inside the CEMS standing
    water in the Sollana box, from Catastro, the chosen Mask R-CNN setting, and the UNet++ at its best pixel-IoU
    setting (0.3 m, probability 0.3). It changes none of the pre-fixed results."""
    import geopandas as gpd
    import pandas as pd
    import shapely

    p2 = cfg["phase2"]
    box = phase2.load_box(cfg)["bounds_epsg25830"]
    tdir = phase2.work(cfg) / "test"
    unet_setting = ("unetpp_whu", 0.3, 0.3)
    secs = run_candidates(cfg, tdir, [unet_setting[:2]])
    sources = {
        "Catastro": gpd.read_file(tdir / "catastro_buildings_scored.gpkg"),
        "Mask R-CNN (chosen setting)": gpd.read_file(tdir / "model_buildings_scored.gpkg"),
        "UNet++ (0.3 m, probability 0.3; post-hoc)": phase2.clipped(
            polygons_for(cfg, tdir, *unet_setting), box, p2["min_piece_m2"]
        ),
    }
    extents = {
        "CEMS 'Flooded area' (Sentinel-2, 31 Oct 10:51 UTC)": gpd.read_file(tdir / "cems_standing.gpkg"),
        "CEMS 'Flooded area' or 'Flood trace'": gpd.read_file(tdir / "cems_any.gpkg"),
    }
    rows = []
    for ename, eg in extents.items():
        zone = shapely.union_all(eg.geometry.values) if len(eg) else shapely.Polygon()
        for sname, g in sources.items():
            inside = g.geometry.intersection(zone).area
            touching = g.geometry.intersects(zone)
            rows.append(
                {
                    "extent": ename,
                    "source": sname,
                    "buildings_in_box": len(g),
                    "footprint_m2_in_box": round(float(g.area.sum()), 1),
                    "footprint_m2_inside_extent": round(float(inside.sum()), 1),
                    "buildings_touching_extent": int(touching.sum()),
                    "footprint_m2_of_buildings_touching": round(float(g.area[touching].sum()), 1),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out(cfg, "phase2_posthoc_area.csv"), index=False)
    rec = {"note": "post-hoc, added after the test", "unet_setting": unet_setting, "cpu_seconds": secs}
    out(cfg, "phase2_posthoc_area.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(table.to_string(index=False))


COMMANDS = {
    "posthoc": cmd_posthoc,
    "box": cmd_box,
    "fetch": cmd_fetch,
    "prereg": cmd_prereg,
    "run": cmd_run,
    "score": cmd_score,
    "test": cmd_test,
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
