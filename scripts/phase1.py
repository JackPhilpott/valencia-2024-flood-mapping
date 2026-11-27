"""Part 1: Sentinel-1 flood extent for the 29 October 2024 floods, scored against Copernicus EMS.

Usage (from the repo root, with EE_PROJECT in .env or the environment for the Earth Engine steps):
    python scripts/phase1.py area        # study area from IGN municipalities -> data/
    python scripts/phase1.py scenes      # list Sentinel-1A passes, apply the selection rule -> outputs/
    python scripts/phase1.py cost-test   # download one tile of one pass and the masks; project the full cost
    python scripts/phase1.py fetch       # download every pass the plan needs, and the masks (Earth Engine)
    python scripts/phase1.py fetch-clear # Cloud Score+ clear mask of the Sentinel-2 reference image (Earth Engine)
    python scripts/phase1.py detect      # flood classes on the 10 m grid (local, numpy)
    python scripts/phase1.py prereg      # record the hash of the decision rules before validation
    python scripts/phase1.py validate    # score against the CEMS EMSR773 delineations (local)
    python scripts/phase1.py summary     # compact agreement table
    python scripts/phase1.py diagnose    # why the map and the references disagree
    python scripts/phase1.py posthoc     # variants added after validation (CEMS classes, Turia channel)
    python scripts/phase1.py figure      # map figure
    python scripts/phase1.py recession-plan    # every pass to mid-November, same rules (Earth Engine listing)
    python scripts/phase1.py recession-fetch   # download the passes the series needs (Earth Engine)
    python scripts/phase1.py recession-detect  # flood classes and area by stratum per pass (local)
    python scripts/phase1.py recession-figure  # small multiples and the line chart
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vfm import settings  # noqa: E402
from vfm.acquisitions import Pass, merge_slices, plan_orbits, search_windows  # noqa: E402
from vfm.grid import grid_for_bounds, tiles  # noqa: E402


def to_local(t: datetime) -> datetime:
    """A naive UTC time as Valencia local time (CET/CEST)."""
    from datetime import UTC
    from zoneinfo import ZoneInfo

    return t.replace(tzinfo=UTC).astimezone(ZoneInfo("Europe/Madrid"))


def onset(cfg) -> datetime:
    return datetime.fromisoformat(cfg["event"]["onset_utc"])


def analysis_grid(cfg):
    from vfm.sources import load_study_area

    area = load_study_area(cfg)
    g = cfg["grid"]
    return grid_for_bounds(tuple(area.total_bounds), g["cell_m"], g["crs"], g["margin_m"])


def cmd_area(cfg):
    from vfm.sources import fetch_study_area

    munis, union = fetch_study_area(cfg)
    grid = analysis_grid(cfg)
    print(munis[["ine", "name", "groups", "area_km2"]].to_string(index=False))
    print(f"\n{len(munis)} municipalities, {union.area_km2.iloc[0]} km2")
    print(f"grid {grid.width} x {grid.height} px at {grid.cell} m, {len(tiles(grid, cfg['grid']['tile_px']))} tiles")


def load_plan(cfg):
    data = json.loads((settings.path(cfg, "outputs") / "s1_plan.json").read_text(encoding="utf-8"))
    return data


def pass_from(d) -> Pass:
    return Pass(time=datetime.fromisoformat(d["time"]), orbit=d["orbit"], direction=d["direction"], coverage=d["coverage"])


def cmd_scenes(cfg):
    import pandas as pd

    from vfm import earthengine as eem
    from vfm.sources import load_study_area

    settings.init_earth_engine()
    s1 = cfg["sentinel1"]
    area = eem.ee_geometry(load_study_area(cfg), simplify_m=50)
    windows = search_windows(onset(cfg), s1["search_days_before"], s1["search_days_after"], cfg["rice_rule"]["compare_year"])
    scenes, eecu = eem.list_scenes(cfg, area, windows)
    out = settings.path(cfg, "outputs")
    eem.log_cost(out / "ee_cost_log.csv", "scenes", "list", eecu)
    passes = merge_slices(scenes)
    plans = plan_orbits(
        passes, onset(cfg), s1["baseline_count"], s1["map_within_hours"], cfg["rice_rule"]["compare_year"], s1["min_coverage"]
    )

    rows = []
    used = {}
    for plan in plans:
        roles = {plan.event.post: "post-event"}
        for b in plan.event.baseline:
            roles[b] = "baseline"
        for pair in plan.compare:
            roles[pair.post] = f"{cfg['rice_rule']['compare_year']} comparison"
            for b in pair.baseline:
                roles.setdefault(b, f"{cfg['rice_rule']['compare_year']} baseline")
        for p, role in roles.items():
            used[p] = role if plan.mapped else role + " (orbit not mapped)"
    t0 = onset(cfg)
    for p in passes:
        rows.append(
            {
                "time_utc": p.time.strftime("%Y-%m-%d %H:%M"),
                "time_local": to_local(p.time).strftime("%Y-%m-%d %H:%M %Z"),
                "orbit": p.orbit,
                "direction": p.direction,
                "coverage_pct": round(100 * p.coverage, 1),
                "hours_from_onset": round((p.time - t0).total_seconds() / 3600, 1),
                "role": used.get(p, ""),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(out / "s1_passes.csv", index=False)
    plan_json = {
        "rules_hash": settings.rules_hash(cfg),
        "orbits": [
            {
                "orbit": pl.orbit,
                "direction": pl.direction,
                "mapped": pl.mapped,
                "hours_after_onset": pl.hours_after_onset,
                "event": {"post": _p(pl.event.post), "baseline": [_p(b) for b in pl.event.baseline]},
                "compare": [{"post": _p(c.post), "baseline": [_p(b) for b in c.baseline]} for c in pl.compare],
            }
            for pl in plans
        ],
    }
    (out / "s1_plan.json").write_text(json.dumps(plan_json, indent=2), encoding="utf-8")
    near = table[(table.hours_from_onset > -400) & (table.hours_from_onset < 300)]
    print(near.to_string(index=False))
    print(f"\nscene listing: {eecu} EECU-s")
    for pl in plans:
        print(f"orbit {pl.orbit} {pl.direction}: post {pl.event.post.time} (+{pl.hours_after_onset} h) mapped={pl.mapped}")


def _p(p: Pass) -> dict:
    return {"time": p.time.isoformat(), "orbit": p.orbit, "direction": p.direction, "coverage": p.coverage}


def needed_passes(cfg) -> list[Pass]:
    plan = load_plan(cfg)
    seen = {}
    for o in plan["orbits"]:
        if not o["mapped"]:
            continue
        pairs = [o["event"], *o["compare"]]
        for pair in pairs:
            for d in [pair["post"], *pair["baseline"]]:
                p = pass_from(d)
                seen[p.tag] = p
    return sorted(seen.values())


def cmd_cost_test(cfg):
    from vfm import earthengine as eem
    from vfm.sources import load_study_area

    settings.init_earth_engine()
    grid = analysis_grid(cfg)
    area = load_study_area(cfg)
    clip = eem.ee_geometry(area, simplify_m=20, buffer_m=cfg["grid"]["margin_m"])
    out = settings.path(cfg, "outputs")
    log = out / "ee_cost_log.csv"
    passes = needed_passes(cfg)
    all_tiles = tiles(grid, cfg["grid"]["tile_px"])
    # The tile with the most study area in it is the fairest test (edge tiles are mostly empty).
    import shapely

    shapes = [shapely.box(*t.bounds) for _, _, t in all_tiles]
    union = area.geometry.union_all()
    fill = [s.intersection(union).area / s.area for s in shapes]
    test = max(range(len(all_tiles)), key=lambda i: fill[i])
    cache = settings.path(cfg, "cache")
    p = passes[-1]
    e_pass = eem.fetch_tiles(
        eem.pass_image(cfg, p, clip), grid, cfg["grid"]["tile_px"], cache / "s1" / p.tag, log, "cost-test", only=[test]
    )
    e_anc = eem.fetch_tiles(
        eem.ancillary_image(cfg, clip), grid, cfg["grid"]["tile_px"], cache / "ancillary", log, "cost-test", only=[test]
    )
    tiles_total = sum(1 for f in fill if f > 0)
    eff = sum(fill)
    print(f"test tile {test} ({fill[test]:.0%} study area): pass {e_pass:.1f} EECU-s, masks {e_anc:.1f} EECU-s")
    print(f"{len(passes)} passes x {tiles_total} non-empty tiles (equivalent full tiles {eff:.2f})")
    proj = (len(passes) * e_pass + e_anc) * tiles_total
    print(
        "projected full download (upper bound, every tile costs as much as the fullest): "
        f"{proj:.0f} EECU-s = {proj / 3600:.3f} EECU-h"
    )


def cmd_fetch(cfg):
    from vfm import earthengine as eem
    from vfm.sources import load_study_area

    settings.init_earth_engine()
    grid = analysis_grid(cfg)
    clip = eem.ee_geometry(load_study_area(cfg), simplify_m=20, buffer_m=cfg["grid"]["margin_m"])
    out = settings.path(cfg, "outputs")
    log = out / "ee_cost_log.csv"
    cache = settings.path(cfg, "cache")
    total = eem.fetch_tiles(eem.ancillary_image(cfg, clip), grid, cfg["grid"]["tile_px"], cache / "ancillary", log, "fetch")
    print(f"masks: {total:.1f} EECU-s")
    for p in needed_passes(cfg):
        used = eem.fetch_tiles(eem.pass_image(cfg, p, clip), grid, cfg["grid"]["tile_px"], cache / "s1" / p.tag, log, "fetch")
        total += used
        print(f"{p.tag}: {used:.1f} EECU-s (running total {total:.1f})")
    print(f"fetch: {total:.1f} EECU-s = {total / 3600:.3f} EECU-h")


def cmd_fetch_clear(cfg):
    """Cloud Score+ clear masks for references made from Sentinel-2, plus a true-colour view of that day."""
    from vfm import earthengine as eem
    from vfm.sources import load_study_area

    settings.init_earth_engine()
    grid = analysis_grid(cfg)
    clip = eem.ee_geometry(load_study_area(cfg), simplify_m=20, buffer_m=cfg["grid"]["margin_m"])
    log = settings.path(cfg, "outputs") / "ee_cost_log.csv"
    cache = settings.path(cfg, "cache")
    for product in cfg["validation"]["products"]:
        cm = product.get("clear_mask")
        if not cm:
            continue
        img = eem.s2_clear_image(cm["date"], cm["cs_cdf_min"], clip)
        used = eem.fetch_tiles(img, grid, cfg["grid"]["tile_px"], cache / f"s2clear_{product['key']}", log, "fetch-clear")
        print(f"{product['key']} clear mask: {used:.1f} EECU-s")


def cmd_detect(cfg):
    from vfm.pipeline import run_detection

    table = run_detection(cfg, analysis_grid(cfg))
    det = table[table["class"].str.startswith(("flood", "paddy"))]
    print(det.pivot_table(index=["orbit", "class"], columns="stratum", values="ha", aggfunc="sum").round(1))


def cmd_prereg(cfg):
    from vfm.pipeline import record_preregistration

    print(json.dumps(record_preregistration(cfg), indent=2))


def cmd_validate(cfg):
    import pandas as pd

    from vfm.pipeline import run_validation

    table = run_validation(cfg, analysis_grid(cfg))
    pd.set_option("display.width", 250)
    cols = [
        "orbit",
        "reference",
        "stratum",
        "variant",
        "ref_flooded_ha",
        "detected_ha",
        "tp_ha",
        "recall",
        "precision",
        "trace_detected",
        "ref_flooded_in_masks_ha",
    ]
    print(table[cols].round(3).to_string(index=False))


CREDITS = (
    "Contains modified Copernicus Sentinel data (2023-2024), processed in Google Earth Engine. Reference: Copernicus Emergency "
    "Management Service (c) European Union, 2024, EMSR773. Masks: JRC Global Surface Water; ESA WorldCover 2021; "
    "CORINE Land Cover 2018 (Copernicus); HydroSHEDS (Lehner et al. 2008). "
    "Obra derivada de BDDAE CC-BY 4.0 ign.es (municipal boundaries)."
)


def cmd_figure(cfg):
    import geopandas as gpd
    import pandas as pd
    import shapely

    from vfm import figures, rasters
    from vfm.pipeline import mapped_orbits, work_dir
    from vfm.reference import outlines
    from vfm.sources import fetch_cems, load_study_area

    grid = analysis_grid(cfg)
    w = work_dir(cfg)
    o = mapped_orbits(cfg)[0]
    tag = f"o{o['orbit']:03d}"
    area = load_study_area(cfg)
    folders = fetch_cems(cfg)
    cems = gpd.GeoDataFrame(
        pd.concat([outlines(folders[p["key"]], p, grid.crs) for p in cfg["validation"]["products"]]), crs=grid.crs
    )
    cems = cems[cems.intersects(area.geometry.union_all())]
    z = cfg["figure"]["zoom_lonlat"]
    box = gpd.GeoSeries([shapely.box(z[0], z[1], z[2], z[3])], crs=4326).to_crs(grid.crs).total_bounds
    zoom = tuple(float(round(v / grid.cell) * grid.cell) for v in box)
    post_t = to_local(datetime.fromisoformat(o["event"]["post"]["time"]))
    b = [datetime.fromisoformat(x["time"]) for x in o["event"]["baseline"]]
    titles = {
        "baseline": f"a) Before: median of 3 Sentinel-1A passes\n{b[0]:%d %b} to {b[-1]:%d %b %Y} (VV, dB)",
        "post": f"b) After: Sentinel-1A, {post_t:%d %b %Y %H:%M} local\n({o['hours_after_onset']:.1f} h after the event began)",
        "detected": "c) Flood extent at image time\nwith the CEMS outline (31 Oct optical)",
        "zoom": f"d) Detail: {cfg['figure']['zoom_label']}\n(10 m pixels; by 31 Oct CEMS mapped mostly flood traces here)",
    }
    s1 = cfg["sentinel1"]
    png = figures.phase1_map(
        settings.path(cfg, "outputs") / "phase1_map.png",
        grid,
        rasters.read(w / f"{tag}_baseline_db.tif"),
        rasters.read(w / f"{tag}_post_db.tif"),
        rasters.read(w / f"{tag}_classes.tif"),
        area,
        cems,
        titles,
        zoom,
        s1["scale"],
        s1["nodata"],
        CREDITS,
    )
    print(png)


def cmd_summary(cfg):
    """Compact agreement table (primary orbit and secondary orbit) from the full validation table."""
    import pandas as pd

    out = settings.path(cfg, "outputs")
    full = pd.read_csv(out / "phase1_agreement_full.csv")
    keep = full[full["variant"] == "event extent"].copy()
    keep["s1_post_utc"] = keep["s1_post_utc"].str.slice(0, 16).str.replace("T", " ")
    cols = [
        "orbit",
        "s1_post_utc",
        "reference",
        "stratum",
        "ref_flooded_ha",
        "detected_ha",
        "tp_ha",
        "recall",
        "precision",
        "trace_px",
        "trace_detected",
    ]
    compact = keep[cols].copy()
    compact["trace_ha"] = compact.pop("trace_px") / 100
    compact["detected_in_trace_ha"] = compact.pop("trace_detected") / 100
    for c in ("recall", "precision"):
        compact[c] = compact[c].round(3)
    compact.to_csv(out / "phase1_agreement.csv", index=False)
    pd.set_option("display.width", 250)
    print(compact.to_string(index=False))


def cmd_diagnose(cfg):
    import pandas as pd

    from vfm.pipeline import run_diagnostics

    t = run_diagnostics(cfg, analysis_grid(cfg))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(t.round(2).to_string(index=False))


def cmd_posthoc(cfg):
    import pandas as pd

    from vfm.pipeline import run_posthoc

    t = run_posthoc(cfg, analysis_grid(cfg))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    t = t[(t.orbit == t.orbit.min()) & t.stratum.isin(["outside built-up", "built-up"])]
    cols = ["reference", "variant", "stratum", "ref_flooded_ha", "detected_ha", "recall", "precision"]
    print(t[cols].round(3).to_string(index=False))


def recession_passes(cfg) -> list[Pass]:
    from vfm.pipeline import recession_plans

    seen = {}
    for o in recession_plans(cfg):
        for pair in [o["event"], *o["compare"]]:
            for d in [pair["post"], *pair["baseline"]]:
                p = pass_from(d)
                seen[p.tag] = p
    return sorted(seen.values())


def cmd_recession_plan(cfg):
    """List every pass from the event to recession.end_utc and plan each with the fixed rules (Earth Engine listing)."""
    from vfm import earthengine as eem
    from vfm.acquisitions import plan_recession
    from vfm.sources import load_study_area

    settings.init_earth_engine()
    s1, rc = cfg["sentinel1"], cfg["recession"]
    area = eem.ee_geometry(load_study_area(cfg), simplify_m=50)
    windows = search_windows(onset(cfg), rc["search_days_before"], rc["search_days_after"], cfg["rice_rule"]["compare_year"])
    scenes, eecu = eem.list_scenes(cfg, area, windows)
    out = settings.path(cfg, "outputs")
    eem.log_cost(out / "ee_cost_log.csv", "recession", "scene listing", eecu)
    passes = merge_slices(scenes)
    plans = plan_recession(
        passes,
        onset(cfg),
        datetime.fromisoformat(rc["end_utc"]),
        s1["baseline_count"],
        cfg["rice_rule"]["compare_year"],
        s1["min_coverage"],
    )
    rec = {
        "rules_hash": settings.rules_hash(cfg),
        "passes": [
            {
                "orbit": pl.orbit,
                "direction": pl.direction,
                "hours_after_onset": pl.hours_after_onset,
                "coverage": pl.event.post.coverage,
                "event": {"post": _p(pl.event.post), "baseline": [_p(b) for b in pl.event.baseline]},
                "compare": [{"post": _p(c.post), "baseline": [_p(b) for b in c.baseline]} for c in pl.compare],
            }
            for pl in plans
        ],
    }
    (out / "recession_plan.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    cached = {p.name for p in (settings.path(cfg, "cache") / "s1").iterdir()}
    new = [p for p in recession_passes(cfg) if p.tag not in cached]
    for pl in plans:
        print(
            f"orbit {pl.orbit} {pl.direction}: {pl.event.post.time} (+{pl.hours_after_onset} h, {pl.event.post.coverage:.0%})"
            f" compare {[c.post.time.date().isoformat() for c in pl.compare]}"
        )
    print(f"{len(plans)} passes to map; {len(new)} passes to download: {[p.tag for p in new]}; listing {eecu} EECU-s")


def cmd_recession_fetch(cfg):
    from vfm import earthengine as eem
    from vfm.sources import load_study_area

    settings.init_earth_engine()
    grid = analysis_grid(cfg)
    clip = eem.ee_geometry(load_study_area(cfg), simplify_m=20, buffer_m=cfg["grid"]["margin_m"])
    log = settings.path(cfg, "outputs") / "ee_cost_log.csv"
    cache = settings.path(cfg, "cache")
    total = 0.0
    for p in recession_passes(cfg):
        used = eem.fetch_tiles(eem.pass_image(cfg, p, clip), grid, cfg["grid"]["tile_px"], cache / "s1" / p.tag, log, "recession")
        total += used
        if used:
            print(f"{p.tag}: {used:.1f} EECU-s (running total {total:.1f})")
    print(f"recession fetch: {total:.1f} EECU-s = {total / 3600:.3f} EECU-h")


def cmd_recession_detect(cfg):
    import pandas as pd

    from vfm.pipeline import run_recession

    t = run_recession(cfg, analysis_grid(cfg))
    pd.set_option("display.width", 250)
    print(t.pivot_table(index=["post_utc", "orbit"], columns="stratum", values="flood_ha", aggfunc="sum").round(0))


def cmd_recession_figure(cfg):
    import pandas as pd

    from vfm import figures, rasters
    from vfm.pipeline import recession_plans, work_dir
    from vfm.sources import load_study_area

    grid = analysis_grid(cfg)
    area = load_study_area(cfg)
    table = pd.read_csv(settings.path(cfg, "outputs") / "recession_series.csv")
    panels = []
    for o in recession_plans(cfg):
        t = datetime.fromisoformat(o["event"]["post"]["time"])
        tag = f"o{o['orbit']:03d}_{t:%Y%m%d}"
        row = table[(table.post_utc == o["event"]["post"]["time"]) & (table.stratum == "all")].iloc[0]
        panels.append(
            {
                "classes": rasters.read(work_dir(cfg) / "recession" / f"{tag}_classes.tif"),
                "title": f"{to_local(t):%d %b %Y %H:%M} local, orbit {o['orbit']} ({row.observed_share:.0%} of the area)\n"
                f"+{o['hours_after_onset'] / 24:.1f} days: {row.flood_ha:,.0f} ha flooded",
            }
        )
    out = settings.path(cfg, "outputs")
    credits = CREDITS + " Only the 31 October pass is validated against CEMS."
    print(figures.recession_small_multiples(out / "recession_maps.png", grid, panels, area, credits))
    facets = [
        ("all", "All strata"),
        ("rice paddies", "Rice paddies"),
        ("other non-urban", "Other non-urban"),
        ("built-up", "Built-up"),
    ]
    print(figures.recession_lines(out / "recession_series.png", table, onset(cfg), facets, credits))


COMMANDS = {
    "recession-figure": cmd_recession_figure,
    "recession-plan": cmd_recession_plan,
    "recession-fetch": cmd_recession_fetch,
    "recession-detect": cmd_recession_detect,
    "posthoc": cmd_posthoc,
    "diagnose": cmd_diagnose,
    "figure": cmd_figure,
    "summary": cmd_summary,
    "area": cmd_area,
    "scenes": cmd_scenes,
    "cost-test": cmd_cost_test,
    "fetch": cmd_fetch,
    "fetch-clear": cmd_fetch_clear,
    "detect": cmd_detect,
    "prereg": cmd_prereg,
    "validate": cmd_validate,
}


def main(argv: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(argv) != 1 or argv[0] not in COMMANDS:
        print(__doc__)
        raise SystemExit(2)
    COMMANDS[argv[0]](settings.load_config())


if __name__ == "__main__":
    main(sys.argv[1:])
