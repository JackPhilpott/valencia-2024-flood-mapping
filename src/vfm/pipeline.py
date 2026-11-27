"""Part 1 steps that run locally on the downloaded tiles: detection, then validation."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from vfm import detect as D
from vfm import metrics, rasters, reference, settings
from vfm.acquisitions import Pass
from vfm.grid import Grid
from vfm.sources import fetch_cems, load_study_area

ANCILLARY = {"gsw_seasonality": 1, "slope_deg_x10": 2, "worldcover": 3, "clc2018": 4}


def _pass(d: dict) -> Pass:
    return Pass(time=datetime.fromisoformat(d["time"]), orbit=d["orbit"], direction=d["direction"], coverage=d["coverage"])


def work_dir(cfg: dict) -> Path:
    return settings.path(cfg, "cache") / "phase1"


def load_plan(cfg: dict) -> dict:
    return json.loads((settings.path(cfg, "outputs") / "s1_plan.json").read_text(encoding="utf-8"))


def mapped_orbits(cfg: dict) -> list[dict]:
    return [o for o in load_plan(cfg)["orbits"] if o["mapped"]]


def study_mask(cfg: dict, grid: Grid) -> np.ndarray:
    return rasters.rasterise(load_study_area(cfg).geometry, grid).astype(bool)


def ancillary(cfg: dict, grid: Grid, name: str) -> np.ndarray:
    return rasters.read_tiles(settings.path(cfg, "cache") / "ancillary", grid, cfg["grid"]["tile_px"], ANCILLARY[name])


def filtered_db(cfg: dict, grid: Grid, p: Pass) -> np.ndarray:
    s1 = cfg["sentinel1"]
    raw = rasters.read_tiles(settings.path(cfg, "cache") / "s1" / p.tag, grid, cfg["grid"]["tile_px"])
    db = D.to_db(raw, s1["scale"], s1["nodata"])
    del raw
    return D.boxcar_db(db, s1["speckle_window_px"])


def _pair(cfg, grid, pair: dict, allowed: np.ndarray):
    det = cfg["detection"]
    post = filtered_db(cfg, grid, _pass(pair["post"]))
    base = D.baseline_median([filtered_db(cfg, grid, _pass(b)) for b in pair["baseline"]])
    has = np.isfinite(post) & np.isfinite(base)
    flags = D.detect_pair(post, base, allowed & has, det["log_ratio_db_max"], det["post_db_max"], det["min_patch_px"])
    return flags, has, post, base


def _db_int16(db: np.ndarray, scale: float, nodata: int) -> np.ndarray:
    out = np.where(np.isfinite(db), np.round(db * scale), nodata)
    return out.astype(np.int16)


def run_detection(cfg: dict, grid: Grid, log=print) -> pd.DataFrame:
    s1, det, st = cfg["sentinel1"], cfg["detection"], cfg["strata"]
    out = work_dir(cfg)
    in_area = study_mask(cfg, grid)
    stratum = D.strata(
        ancillary(cfg, grid, "worldcover"), ancillary(cfg, grid, "clc2018"), st["built_up_worldcover"], st["rice_clc"]
    )
    rasters.write(out / "strata.tif", stratum, grid)
    permanent = ancillary(cfg, grid, "gsw_seasonality") >= det["permanent_water_months_min"]
    steep = ancillary(cfg, grid, "slope_deg_x10") >= det["slope_deg_max"] * 10
    allowed = in_area & ~permanent & ~steep
    rows = []
    for o in mapped_orbits(cfg):
        tag = f"o{o['orbit']:03d}"
        flood, has, post, base = _pair(cfg, grid, o["event"], allowed)
        rasters.write(out / f"{tag}_post_db.tif", _db_int16(post, s1["scale"], s1["nodata"]), grid, nodata=s1["nodata"])
        rasters.write(out / f"{tag}_baseline_db.tif", _db_int16(base, s1["scale"], s1["nodata"]), grid, nodata=s1["nodata"])
        del post, base
        seasonal = np.zeros_like(flood)
        for c in o["compare"]:
            f, *_ = _pair(cfg, grid, c, allowed)
            log(f"{tag}: {c['post']['time'][:10]} comparison flags {int(f.sum())} px")
            seasonal |= f
        cls = D.classify(in_area, has, permanent, steep, flood, seasonal, stratum)
        rasters.write(out / f"{tag}_classes.tif", cls, grid, nodata=D.OUTSIDE)
        for k, name in D.CLASS_NAMES.items():
            if k == D.OUTSIDE:
                continue
            for s, sname in D.STRATUM_NAMES.items():
                n = int(((cls == k) & (stratum == s)).sum())
                rows.append(
                    {
                        "orbit": o["orbit"],
                        "post_utc": o["event"]["post"]["time"],
                        "class": name,
                        "stratum": sname,
                        "pixels": n,
                        "ha": metrics.px_to_ha(n, grid.cell),
                    }
                )
        log(f"{tag}: flood {int(np.isin(cls, D.DETECTED).sum())} px, seasonal paddy {int((cls == D.RICE_SEASONAL).sum())} px")
    table = pd.DataFrame(rows)
    table.to_csv(settings.path(cfg, "outputs") / "phase1_extent_by_class.csv", index=False)
    return table


# --- Pre-registration -------------------------------------------------------------------------------


def prereg_path(cfg: dict) -> Path:
    return settings.path(cfg, "outputs") / "preregistration.json"


def record_preregistration(cfg: dict) -> dict:
    p = prereg_path(cfg)
    if p.exists():
        raise SystemExit(f"{p} already exists; it is written once, before the first validation run.")
    rec = {
        "rules_hash": settings.rules_hash(cfg),
        "sections": list(settings.PREREGISTERED_SECTIONS),
        "recorded_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "SHA-256 of the config sections that hold the Part 1 decision rules, recorded before validation ran.",
    }
    p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def check_preregistration(cfg: dict) -> dict:
    p = prereg_path(cfg)
    if not p.exists():
        raise SystemExit("Run `phase1.py prereg` before validating: the rules must be recorded first.")
    rec = json.loads(p.read_text(encoding="utf-8"))
    if rec["rules_hash"] != settings.rules_hash(cfg):
        raise SystemExit("The decision rules in config.yml changed after they were recorded. Validation refused.")
    return rec


# --- Validation ---------------------------------------------------------------------------------------


def build_references(cfg: dict, grid: Grid, clear_masks: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, dict]]:
    folders = fetch_cems(cfg)
    refs = {}
    for product in cfg["validation"]["products"]:
        ref, info = reference.build_reference(folders[product["key"]], product, grid, clear_masks.get(product["key"]))
        rasters.write(work_dir(cfg) / f"ref_{product['key']}.tif", ref, grid, nodata=metrics.REF_OUT)
        refs[product["key"]] = (ref, info)
    return refs


def clear_mask(cfg: dict, grid: Grid, key: str) -> np.ndarray | None:
    folder = settings.path(cfg, "cache") / f"s2clear_{key}"
    if not folder.exists():
        return None
    return rasters.read_tiles(folder, grid, cfg["grid"]["tile_px"], fill=-1) == 1


def run_validation(cfg: dict, grid: Grid, log=print) -> pd.DataFrame:
    rec = check_preregistration(cfg)
    out = work_dir(cfg)
    stratum = rasters.read(out / "strata.tif")
    masks = {}
    for product in cfg["validation"]["products"]:
        if "clear_mask" in product:
            m = clear_mask(cfg, grid, product["key"])
            if m is None:
                raise SystemExit(f"clear mask for {product['key']} not downloaded (phase1.py fetch-clear)")
            masks[product["key"]] = m
    refs = build_references(cfg, grid, masks)
    groups = {
        "outside built-up": [D.RICE, D.OTHER],
        "rice paddies": [D.RICE],
        "other non-urban": [D.OTHER],
        "built-up": [D.BUILT_UP],
    }
    rows = []
    for o in mapped_orbits(cfg):
        cls = rasters.read(out / f"o{o['orbit']:03d}_classes.tif")
        domain = np.isin(cls, [D.NOT_FLOODED, D.FLOOD, D.FLOOD_RICE, D.RICE_SEASONAL])
        masked = np.isin(cls, [D.PERMANENT_WATER, D.STEEP, D.NO_DATA])
        variants = {
            "event extent": np.isin(cls, D.DETECTED),
            "before the 2023 rice rule": np.isin(cls, [*D.DETECTED, D.RICE_SEASONAL]),
        }
        for product in cfg["validation"]["products"]:
            ref, info = refs[product["key"]]
            for gname, codes in groups.items():
                in_group = np.isin(stratum, codes)
                for vname, detected in variants.items():
                    if vname != "event extent" and D.RICE not in codes:
                        continue
                    c = metrics.confusion(detected, ref, domain & in_group)
                    s = metrics.scores(c)
                    masked_ref = int(((ref == metrics.REF_FLOODED) & masked & in_group).sum())
                    row = {
                        "orbit": o["orbit"],
                        "s1_post_utc": o["event"]["post"]["time"],
                        "reference": product["name"],
                        "reference_image_utc": product["image_time_utc"],
                        "stratum": gname,
                        "variant": vname,
                        **{k: v for k, v in c.items()},
                        "ref_flooded_ha": metrics.px_to_ha(c["ref_px"], grid.cell),
                        "detected_ha": metrics.px_to_ha(c["detected_px"], grid.cell),
                        "tp_ha": metrics.px_to_ha(c["tp"], grid.cell),
                        "ref_flooded_in_masks_ha": metrics.px_to_ha(masked_ref, grid.cell),
                        **s,
                    }
                    rows.append(row)
            log(f"o{o['orbit']:03d} vs {product['key']}: {info}")
    table = pd.DataFrame(rows)
    table["rules_hash"] = rec["rules_hash"]
    table.to_csv(settings.path(cfg, "outputs") / "phase1_agreement_full.csv", index=False)
    return table


# --- Diagnostics: why the map and the reference disagree ----------------------------------------------

CLC_GROUPS = {
    "rice fields (213)": (213,),
    "fruit trees and citrus (222)": (222,),
    "other agriculture (2xx)": tuple(c for c in range(200, 300) if c not in (213, 222)),
    "urban, industrial, transport (1xx)": tuple(range(100, 200)),
    "water courses (511)": (511,),
    "other natural, wetland, water (3xx-5xx)": tuple(c for c in range(300, 600) if c != 511),
}


def _clc_group(clc: np.ndarray) -> np.ndarray:
    out = np.full(clc.shape, "other", dtype=object)
    for name, codes in CLC_GROUPS.items():
        out[np.isin(clc, codes)] = name
    return out


def run_diagnostics(cfg: dict, grid: Grid, log=print) -> pd.DataFrame:
    """Break down misses and false alarms of the primary map against each reference.

    Misses (reference 'Flooded area' not in the event extent) are split by the reason in the radar data;
    false alarms (detected, reference dry or trace) by land cover. Outside built-up only.
    """
    s1, det = cfg["sentinel1"], cfg["detection"]
    w = work_dir(cfg)
    o = mapped_orbits(cfg)[0]
    tag = f"o{o['orbit']:03d}"
    cls = rasters.read(w / f"{tag}_classes.tif")
    stratum = rasters.read(w / "strata.tif")
    post_raw = rasters.read(w / f"{tag}_post_db.tif")
    base_raw = rasters.read(w / f"{tag}_baseline_db.tif")
    clc = ancillary(cfg, grid, "clc2018")
    domain = np.isin(cls, [D.NOT_FLOODED, D.FLOOD, D.FLOOD_RICE, D.RICE_SEASONAL]) & np.isin(stratum, [D.RICE, D.OTHER])
    detected = np.isin(cls, D.DETECTED)
    rows = []
    for product in cfg["validation"]["products"]:
        ref = rasters.read(w / f"ref_{product['key']}.tif")
        miss = domain & (ref == metrics.REF_FLOODED) & ~detected
        fa = domain & np.isin(ref, [metrics.REF_DRY, metrics.REF_TRACE]) & detected
        post = post_raw[miss].astype(np.float32) / s1["scale"]
        base = base_raw[miss].astype(np.float32) / s1["scale"]
        delta = post - base
        dark = post <= det["post_db_max"]
        drop = delta <= det["log_ratio_db_max"]
        seasonal = cls[miss] == D.RICE_SEASONAL
        reasons = {
            "removed by the 2023 rice rule": seasonal,
            "dark after, but already dark before (no drop)": ~seasonal & dark & ~drop,
            "dropped, but not dark enough": ~seasonal & ~dark & drop,
            "brighter after the event (delta > 0 dB)": ~seasonal & ~dark & ~drop & (delta > 0),
            "slightly darker, neither rule met": ~seasonal & ~dark & ~drop & (delta <= 0),
            "both rules met, dropped as a small patch": ~seasonal & dark & drop,
        }
        groups = _clc_group(clc[miss])
        for reason, m in reasons.items():
            for g in np.unique(groups[m]):
                n = int((m & (groups == g)).sum())
                rows.append(
                    {
                        "reference": product["name"],
                        "kind": "miss",
                        "reason": reason,
                        "land_cover": g,
                        "pixels": n,
                        "ha": metrics.px_to_ha(n, grid.cell),
                        "median_post_db": float(np.median(post[m & (groups == g)])),
                        "median_delta_db": float(np.median(delta[m & (groups == g)])),
                    }
                )
        fa_ref = ref[fa]
        fa_groups = _clc_group(clc[fa])
        for g in np.unique(fa_groups):
            for where, code in (("reference dry", metrics.REF_DRY), ("reference flood trace", metrics.REF_TRACE)):
                n = int(((fa_groups == g) & (fa_ref == code)).sum())
                if n:
                    rows.append(
                        {
                            "reference": product["name"],
                            "kind": "false alarm",
                            "reason": where,
                            "land_cover": g,
                            "pixels": n,
                            "ha": metrics.px_to_ha(n, grid.cell),
                        }
                    )
        log(f"{product['key']}: misses {int(miss.sum())} px, false alarms {int(fa.sum())} px")
    table = pd.DataFrame(rows)
    table.to_csv(settings.path(cfg, "outputs") / "phase1_disagreements.csv", index=False)
    return table


# --- Post-hoc variants (added after validation; reported next to the pre-fixed results) ---------------


def posthoc_reference(ref: np.ndarray, variant: str) -> np.ndarray:
    """The reference raster under a post-hoc variant (pure). 'A': flood traces not scored; 'B': traces flooded."""
    out = ref.copy()
    if variant == "A":
        out[ref == metrics.REF_TRACE] = metrics.REF_OUT
    elif variant == "B":
        out[ref == metrics.REF_TRACE] = metrics.REF_FLOODED
    elif variant not in ("pre-fixed", "C"):
        raise ValueError(variant)
    return out


POSTHOC_VARIANTS = {
    "pre-fixed": "pre-fixed: flood traces count as dry",
    "A": "A (post-hoc): flood traces left out of scoring",
    "B": "B (post-hoc): flood traces count as flooded",
    "C": "C (post-hoc): new Turia channel masked",
}


def run_posthoc(cfg: dict, grid: Grid, log=print) -> pd.DataFrame:
    from vfm.sources import fetch_turia_channel

    w = work_dir(cfg)
    stratum = rasters.read(w / "strata.tif")
    channel = fetch_turia_channel(cfg)
    buf = cfg["posthoc"]["turia_channel"]["buffer_m"]
    channel_mask = rasters.rasterise(channel.geometry.buffer(buf), grid).astype(bool)
    log(f"Turia channel mask: {metrics.px_to_ha(int(channel_mask.sum()), grid.cell):.1f} ha")
    groups = {
        "outside built-up": [D.RICE, D.OTHER],
        "other non-urban": [D.OTHER],
        "rice paddies": [D.RICE],
        "built-up": [D.BUILT_UP],
    }
    rows = []
    for o in mapped_orbits(cfg):
        cls = rasters.read(w / f"o{o['orbit']:03d}_classes.tif")
        base_domain = np.isin(cls, [D.NOT_FLOODED, D.FLOOD, D.FLOOD_RICE, D.RICE_SEASONAL])
        detected = np.isin(cls, D.DETECTED)
        for product in cfg["validation"]["products"]:
            ref0 = rasters.read(w / f"ref_{product['key']}.tif")
            for v, label in POSTHOC_VARIANTS.items():
                ref = posthoc_reference(ref0, v)
                domain = base_domain & ~channel_mask if v == "C" else base_domain
                for gname, codes in groups.items():
                    c = metrics.confusion(detected, ref, domain & np.isin(stratum, codes))
                    rows.append(
                        {
                            "orbit": o["orbit"],
                            "reference": product["name"],
                            "variant": label,
                            "stratum": gname,
                            "ref_flooded_ha": metrics.px_to_ha(c["ref_px"], grid.cell),
                            "detected_ha": metrics.px_to_ha(c["detected_px"], grid.cell),
                            "tp_ha": metrics.px_to_ha(c["tp"], grid.cell),
                            **metrics.scores(c),
                        }
                    )
    table = pd.DataFrame(rows)
    table.to_csv(settings.path(cfg, "outputs") / "phase1_agreement_posthoc.csv", index=False)
    return table


# --- Recession series (added after validation; same rules, only the first pass is validated) ----------------


def recession_plans(cfg: dict) -> list[dict]:
    return json.loads((settings.path(cfg, "outputs") / "recession_plan.json").read_text(encoding="utf-8"))["passes"]


def run_recession(cfg: dict, grid: Grid, log=print) -> pd.DataFrame:
    """Flood classes for every pass in the recession plan; area by stratum per pass -> outputs/recession_series.csv."""
    det = cfg["detection"]
    out = work_dir(cfg) / "recession"
    out.mkdir(parents=True, exist_ok=True)
    in_area = study_mask(cfg, grid)
    stratum = rasters.read(work_dir(cfg) / "strata.tif")
    permanent = ancillary(cfg, grid, "gsw_seasonality") >= det["permanent_water_months_min"]
    steep = ancillary(cfg, grid, "slope_deg_x10") >= det["slope_deg_max"] * 10
    allowed = in_area & ~permanent & ~steep
    scorable = in_area & ~permanent & ~steep
    rows = []
    for o in recession_plans(cfg):
        post_t = o["event"]["post"]["time"]
        tag = f"o{o['orbit']:03d}_{post_t[:10].replace('-', '')}"
        target = out / f"{tag}_classes.tif"
        if target.exists():
            cls = rasters.read(target)
        else:
            flood, has, post, base = _pair(cfg, grid, o["event"], allowed)
            del post, base
            seasonal = np.zeros_like(flood)
            for c in o["compare"]:
                f, *_ = _pair(cfg, grid, c, allowed)
                seasonal |= f
            cls = D.classify(in_area, has, permanent, steep, flood, seasonal, stratum)
            rasters.write(target, cls, grid, nodata=D.OUTSIDE)
        observed = scorable & (cls != D.NO_DATA)
        for s, sname in {**D.STRATUM_NAMES, 0: "all"}.items():
            m = np.ones_like(in_area) if s == 0 else stratum == s
            n_obs = int((observed & m).sum())
            n_flood = int((np.isin(cls, D.DETECTED) & m).sum())
            n_seas = int(((cls == D.RICE_SEASONAL) & m).sum())
            n_total = int((scorable & m).sum())
            rows.append(
                {
                    "orbit": o["orbit"],
                    "direction": o["direction"],
                    "post_utc": post_t,
                    "hours_after_onset": o["hours_after_onset"],
                    "stratum": sname,
                    "observed_share": n_obs / n_total if n_total else None,
                    "observed_ha": metrics.px_to_ha(n_obs, grid.cell),
                    "flood_ha": metrics.px_to_ha(n_flood, grid.cell),
                    "flood_share_of_observed": n_flood / n_obs if n_obs else None,
                    "seasonal_paddy_ha": metrics.px_to_ha(n_seas, grid.cell),
                }
            )
        log(f"{tag}: flood {rows[-1]['flood_ha']:.0f} ha over {rows[-1]['observed_share']:.0%} of the area")
    table = pd.DataFrame(rows)
    table.to_csv(settings.path(cfg, "outputs") / "recession_series.csv", index=False)
    return table
