"""Part 2: PNOA orthophoto, Catastro buildings, a pretrained building model, and their comparison.

Pure functions (chip layout, polygon matching, scores, exposure) are unit-tested; the downloads and the
model are not run in CI.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import requests
import shapely
from rasterio import features
from rasterio.enums import Resampling
from rasterio.transform import from_origin

USER_AGENT = "Mozilla/5.0 (compatible; valencia-2024-flood-mapping open-data script)"
TIMEOUT = 300


# --- Downloads -------------------------------------------------------------------------------------


def fetch_pnoa(cfg: dict, bounds: list[float], out: Path, tile_px: int = 2400) -> Path:
    """PNOA orthophoto for the box from the IGN WMS, as an RGB GeoTIFF at pnoa_res_m."""
    p2 = cfg["phase2"]
    res = p2["pnoa_res_m"]
    west, south, east, north = bounds
    width, height = round((east - west) / res), round((north - south) / res)
    img = np.zeros((3, height, width), dtype=np.uint8)
    for r0 in range(0, height, tile_px):
        for c0 in range(0, width, tile_px):
            h, w = min(tile_px, height - r0), min(tile_px, width - c0)
            bb = (west + c0 * res, north - (r0 + h) * res, west + (c0 + w) * res, north - r0 * res)
            params = {
                "SERVICE": "WMS",
                "VERSION": "1.3.0",
                "REQUEST": "GetMap",
                "LAYERS": p2["pnoa_layer"],
                "STYLES": "",
                "CRS": cfg["grid"]["crs"],
                "BBOX": ",".join(f"{v:.3f}" for v in bb),
                "WIDTH": w,
                "HEIGHT": h,
                "FORMAT": "image/jpeg",
            }
            r = requests.get(p2["pnoa_wms"], params=params, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            if not r.headers.get("Content-Type", "").startswith("image/"):
                raise RuntimeError(f"PNOA WMS returned {r.headers.get('Content-Type')}: {r.text[:300]}")
            with rasterio.MemoryFile(r.content) as mem, mem.open() as src:
                img[:, r0 : r0 + h, c0 : c0 + w] = src.read([1, 2, 3])
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": 3,
        "dtype": "uint8",
        "crs": cfg["grid"]["crs"],
        "transform": from_origin(west, north, res, res),
        "compress": "deflate",
        "tiled": True,
        "photometric": "RGB",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(img)
    return out


def resample(src_path: Path, out: Path, res: float) -> Path:
    """Area-mean resample of an RGB GeoTIFF to `res` metres."""
    with rasterio.open(src_path) as src:
        f = res / src.res[0]
        w, h = round(src.width / f), round(src.height / f)
        data = src.read(out_shape=(src.count, h, w), resampling=Resampling.average)
        profile = src.profile | {
            "width": w,
            "height": h,
            "transform": src.transform * src.transform.scale(src.width / w, src.height / h),
        }
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(data)
    return out


def split_bounds(bounds: list[float], n: int) -> list[tuple[float, float, float, float]]:
    """Split a box into n x n equal sub-boxes."""
    west, south, east, north = bounds
    dx, dy = (east - west) / n, (north - south) / n
    return [(west + i * dx, south + j * dy, west + (i + 1) * dx, south + (j + 1) * dy) for j in range(n) for i in range(n)]


def _get_with_retries(url: str, params: dict, tries: int = 4) -> requests.Response:
    """GET with a few retries on dropped connections (the Catastro service resets some requests)."""
    import time

    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout):
            if attempt == tries - 1:
                raise
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_catastro(cfg: dict, bounds: list[float], cache_dir: Path) -> gpd.GeoDataFrame:
    """Catastro INSPIRE buildings intersecting the box, in quadrants (the service caps the request area)."""
    crs = cfg["grid"]["crs"]
    parts = []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for i, bb in enumerate(split_bounds(bounds, 2)):
        params = {
            "service": "wfs",
            "version": "2",
            "request": "getfeature",
            "TYPENAMES": "BU:Building",
            "SRSNAME": "EPSG::25830",
            "BBOX": ",".join(f"{v:.2f}" for v in bb) + ",EPSG::25830",
        }
        r = _get_with_retries(cfg["phase2"]["catastro_wfs"], params)
        if b"No records founded" in r.content or b"featureMember" not in r.content:
            continue  # an empty quadrant (all fields) comes back as an empty collection
        if b"ExceptionReport" in r.content[:500]:
            raise RuntimeError(r.text[:500])
        f = cache_dir / f"catastro_bu_{i}.gml"
        f.write_bytes(r.content)
        g = pyogrio.read_dataframe(f)
        parts.append(g.set_crs(crs, allow_override=True))
    gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=crs)
    gdf = gdf.drop_duplicates(subset="gml_id").reset_index(drop=True)
    keep = [c for c in ("gml_id", "conditionOfConstruction", "currentUse", "numberOfDwellings", "value") if c in gdf]
    return gpd.GeoDataFrame(gdf[keep].astype("string"), geometry=gdf.geometry, crs=crs)


def download_weights(cfg: dict, out: Path) -> tuple[Path, str]:
    m = cfg["phase2"]["model"]
    if not out.exists():
        url = f"https://huggingface.co/{m['repo']}/resolve/main/{m['file']}"
        with requests.get(url, stream=True, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT}) as r:
            r.raise_for_status()
            tmp = out.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.replace(out)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    return out, sha


# --- Model -----------------------------------------------------------------------------------------


def chip_origins(size: int, chip: int, overlap: float) -> list[int]:
    """Chip start offsets along one axis: stride chip*(1-overlap), plus a last chip flush with the edge."""
    if size <= chip:
        return [0]
    stride = int(chip * (1 - overlap))
    starts = list(range(0, size - chip + 1, stride))
    if starts[-1] != size - chip:
        starts.append(size - chip)
    return starts


def core_window(start: int, chip: int, size: int, overlap: float) -> tuple[int, int]:
    """The part of a chip (absolute pixel range) whose detections it owns: half the overlap is trimmed
    on each inner side, so each pixel of the image belongs to exactly one chip core along this axis."""
    margin = int(chip * overlap / 2)
    lo = start + (margin if start > 0 else 0)
    hi = start + chip - (margin if start + chip < size else 0)
    return lo, hi


def build_model(weights: Path):
    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn

    model = maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=2,
        progress=False,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    try:
        model.load_state_dict(state)
    except RuntimeError:
        model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    model.eval()
    return model


def maskrcnn_detections(
    image_path: Path,
    weights: Path,
    chip: int,
    overlap: float,
    mask_threshold: float,
    min_score: float,
    min_area_px: int = 0,
    log=print,
) -> gpd.GeoDataFrame:
    """Mask R-CNN over overlapping chips, before non-max suppression: each detection with score >= min_score
    is kept by the chip whose core holds its centre. One run serves every higher confidence threshold."""
    import torch

    model = build_model(weights)
    with rasterio.open(image_path) as src:
        img = src.read([1, 2, 3])
        transform, crs = src.transform, src.crs
    _, H, W = img.shape
    rows, cols = chip_origins(H, chip, overlap), chip_origins(W, chip, overlap)
    out = []
    n = 0
    for r0 in rows:
        for c0 in cols:
            n += 1
            tile = np.zeros((3, chip, chip), dtype=np.float32)
            part = img[:, r0 : r0 + chip, c0 : c0 + chip]
            tile[:, : part.shape[1], : part.shape[2]] = part
            x = torch.from_numpy(tile)
            if x.max() > 1:
                x = x / 255.0
            with torch.no_grad():
                pred = model([x])[0]
            rlo, rhi = core_window(r0, chip, H, overlap)
            clo, chi = core_window(c0, chip, W, overlap)
            for k in range(len(pred["scores"])):
                score = float(pred["scores"][k])
                if score < min_score:
                    continue
                mask = (pred["masks"][k, 0].numpy() > mask_threshold)[: part.shape[1], : part.shape[2]]
                if mask.sum() < max(min_area_px, 1):
                    continue
                rr, cc = np.nonzero(mask)
                cr, ccen = r0 + rr.mean(), c0 + cc.mean()
                if not (rlo <= cr < rhi and clo <= ccen < chi):
                    continue
                t = transform * transform.translation(c0, r0)
                polys = [
                    shapely.geometry.shape(g) for g, v in features.shapes(mask.astype(np.uint8), mask=mask, transform=t) if v
                ]
                out.append({"score": score, "geometry": shapely.union_all(polys)})
            if n % 10 == 0 or n == len(rows) * len(cols):
                log(f"chip {n}/{len(rows) * len(cols)}: {len(out)} detections so far")
    return gpd.GeoDataFrame(out, geometry="geometry", crs=crs)


def run_model(cfg: dict, image_path: Path, weights: Path, log=print) -> gpd.GeoDataFrame:
    """First-round run: the package defaults (confidence, mask threshold, 100-pixel minimum, NMS)."""
    m = cfg["phase2"]["model"]
    raw = maskrcnn_detections(
        image_path, weights, m["chip_px"], m["overlap"], m["mask_threshold"], m["confidence"], m["min_area_px"], log
    )
    return non_max_suppression(raw, m["nms_iou"])


def instances_at(raw: gpd.GeoDataFrame, threshold: float, nms_iou: float, min_area_m2: float) -> gpd.GeoDataFrame:
    """Instance detections at one confidence threshold: score filter, then the area filter, then NMS (pure)."""
    kept = raw[(raw["score"] >= threshold) & (raw.area >= min_area_m2)].reset_index(drop=True)
    return non_max_suppression(kept, nms_iou)


def build_unetpp(weights: Path):
    import segmentation_models_pytorch as smp
    import torch

    model = smp.create_model(arch="unetplusplus", encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=2)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(state, dict) and key in state:
            state = state[key]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    model.eval()
    return model


def window_weights(h: int, w: int, overlap: int) -> np.ndarray:
    """Blending weight of each pixel in a window: rises from 0.1 at the edge to 1 at overlap/2 inside (pure)."""
    if overlap <= 0:
        return np.ones((h, w), dtype=np.float32)
    rr = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None]
    cc = np.minimum(np.arange(w), np.arange(w)[::-1])[None, :]
    d = np.minimum(np.minimum(rr, cc), overlap / 2)
    return np.maximum(d / (overlap / 2), 0.1).astype(np.float32)


def unetpp_probability(image_path: Path, weights: Path, window: int, overlap: int, log=print):
    """Building probability (softmax, class 1) over overlapping windows, blended by window_weights.
    Inputs are scaled by 1/255 as in the geoai inference code; no other normalisation."""
    import torch

    model = build_unetpp(weights)
    with rasterio.open(image_path) as src:
        img = src.read([1, 2, 3]).astype(np.float32)
        transform, crs = src.transform, src.crs
    _, H, W = img.shape
    acc = np.zeros((H, W), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)
    frac = overlap / window
    rows, cols = chip_origins(H, window, frac), chip_origins(W, window, frac)
    n = 0
    for r0 in rows:
        for c0 in cols:
            n += 1
            part = img[:, r0 : r0 + window, c0 : c0 + window]
            h, w = part.shape[1:]
            tile = np.zeros((3, window, window), dtype=np.float32)
            tile[:, :h, :w] = part / 255.0 if part.max() > 1 else part
            with torch.no_grad():
                prob = torch.softmax(model(torch.from_numpy(tile)[None]), dim=1)[0, 1].numpy()[:h, :w]
            wt = window_weights(h, w, overlap)
            acc[r0 : r0 + h, c0 : c0 + w] += prob * wt
            wsum[r0 : r0 + h, c0 : c0 + w] += wt
            if n % 20 == 0 or n == len(rows) * len(cols):
                log(f"window {n}/{len(rows) * len(cols)}")
    return acc / np.maximum(wsum, 1e-6), transform, crs


def mask_polygons(mask: np.ndarray, transform, crs, min_area_m2: float) -> gpd.GeoDataFrame:
    """4-connected regions of a building mask as polygons, dropping those under min_area_m2 (pure)."""
    geoms = [
        shapely.geometry.shape(g)
        for g, v in features.shapes(mask.astype(np.uint8), mask=mask, transform=transform, connectivity=4)
        if v
    ]
    gdf = gpd.GeoDataFrame(geometry=geoms, crs=crs)
    return gdf[gdf.area >= min_area_m2].reset_index(drop=True)


def score_against(pred: gpd.GeoDataFrame, ref: gpd.GeoDataFrame, bounds: list[float], iou_min: float, res: float) -> dict:
    """Object scores (one-to-one at iou_min) and pixel scores at `res`, for polygons already clipped to the box."""
    p, r = list(pred.geometry.values), list(ref.geometry.values)
    matches = match_polygons(p, r, iou_min)
    out = {"model_buildings": len(p), "catastro_buildings": len(r), "matched": len(matches)}
    out |= {f"object_{k}": v for k, v in object_scores(len(p), len(r), len(matches)).items()}
    out |= {f"pixel_{k}": v for k, v in pixel_iou(p, r, bounds, res).items()}
    return out


def non_max_suppression(gdf: gpd.GeoDataFrame, iou_max: float) -> gpd.GeoDataFrame:
    """Greedy, highest score first: drop a polygon whose IoU with a kept one exceeds iou_max."""
    if gdf.empty:
        return gdf
    gdf = gdf.sort_values("score", ascending=False).reset_index(drop=True)
    tree = shapely.STRtree(gdf.geometry.values)
    keep = np.ones(len(gdf), dtype=bool)
    for i, g in enumerate(gdf.geometry.values):
        if not keep[i]:
            continue
        for j in tree.query(g):
            if j > i and keep[j] and iou(g, gdf.geometry.values[j]) > iou_max:
                keep[j] = False
    return gdf[keep].reset_index(drop=True)


# --- Comparison --------------------------------------------------------------------------------------


def iou(a, b) -> float:
    inter = a.intersection(b).area
    union = a.area + b.area - inter
    return inter / union if union else 0.0


def match_polygons(pred: list, ref: list, iou_min: float) -> list[tuple[int, int, float]]:
    """One-to-one matches (pred index, ref index, IoU) with IoU >= iou_min, greedy by IoU."""
    if not pred or not ref:
        return []
    tree = shapely.STRtree(ref)
    pairs = []
    for i, p in enumerate(pred):
        for j in tree.query(p):
            v = iou(p, ref[j])
            if v >= iou_min:
                pairs.append((v, i, int(j)))
    pairs.sort(reverse=True)
    used_p, used_r, out = set(), set(), []
    for v, i, j in pairs:
        if i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            out.append((i, j, v))
    return out


def object_scores(n_pred: int, n_ref: int, n_match: int) -> dict:
    p = n_match / n_pred if n_pred else None
    r = n_match / n_ref if n_ref else None
    f1 = 2 * p * r / (p + r) if p and r else None
    return {"precision": p, "recall": r, "f1": f1}


def pixel_iou(pred: list, ref: list, bounds: list[float], res: float) -> dict:
    """Pixel-level IoU, precision and recall of two polygon sets rasterised at `res` (pixel centres)."""
    west, south, east, north = bounds
    w, h = round((east - west) / res), round((north - south) / res)
    t = from_origin(west, north, res, res)

    def burn(geoms):
        if not geoms:
            return np.zeros((h, w), dtype=bool)
        return features.rasterize([(g, 1) for g in geoms], out_shape=(h, w), transform=t, fill=0, dtype="uint8").astype(bool)

    a, b = burn(pred), burn(ref)
    inter, union = int((a & b).sum()), int((a | b).sum())
    return {
        "iou": inter / union if union else None,
        "precision": inter / int(a.sum()) if a.any() else None,
        "recall": inter / int(b.sum()) if b.any() else None,
        "pred_m2": float(a.sum() * res * res),
        "ref_m2": float(b.sum() * res * res),
    }


def flood_polygons(classes: np.ndarray, transform, detected_codes) -> list:
    """Detected-flood pixels as polygons (pixel squares, merged)."""
    m = np.isin(classes, detected_codes)
    return [shapely.geometry.shape(g) for g, v in features.shapes(m.astype(np.uint8), mask=m, transform=transform) if v]


def exposed(buildings: gpd.GeoSeries, flood: list, buffer_m: float) -> np.ndarray:
    """True for each building that lies within buffer_m of the flood extent (0 = touches it)."""
    if not flood:
        return np.zeros(len(buildings), dtype=bool)
    zone = shapely.union_all(flood)
    if buffer_m:
        zone = zone.buffer(buffer_m)
    shapely.prepare(zone)
    return np.array([zone.intersects(g) for g in buildings.values], dtype=bool)


def choose_setting(rows: list[dict]) -> dict:
    """The pre-registered choice: highest object F1, then higher pixel IoU, then the coarser resolution (pure)."""

    def key(r):
        f1 = r["object_f1"] if r["object_f1"] is not None else -1.0
        iou_ = r["pixel_iou"] if r["pixel_iou"] is not None else -1.0
        return (f1, iou_, r["res_m"])

    return max(rows, key=key)


def pnoa_flight_month(cfg: dict, bounds: list[float]) -> str | None:
    """PNOA flight year-month at the centre of a box (WMS GetFeatureInfo on the mosaic layer)."""
    import re

    w, s, e, n = bounds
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
    r.raise_for_status()
    m = re.search(r"(\d{4}-\d{2})", re.sub(r"<[^>]+>", " ", r.text))
    return m.group(1) if m else None


def error_notes(cat: gpd.GeoDataFrame, mod: gpd.GeoDataFrame) -> dict:
    """What the misses and false alarms look like (both sets have a boolean 'matched' column)."""
    cu = cat.geometry.union_all() if len(cat) else None
    mu = mod.geometry.union_all() if len(mod) else None
    cat_on_model = [0.0 if mu is None else g.intersection(mu).area / g.area for g in cat.geometry.values]
    mod_on_cat = [0.0 if cu is None else g.intersection(cu).area / g.area for g in mod.geometry.values]
    touched = [int(cat.intersects(g).sum()) for g in mod.geometry.values]
    missed = cat[~cat["matched"]]
    miss_share = np.array(cat_on_model)[~cat["matched"].to_numpy()] if len(cat) else np.array([])
    um = ~mod["matched"].to_numpy() if len(mod) else np.array([], dtype=bool)
    return {
        "catastro_missed": int(len(missed)),
        "catastro_missed_under_100m2": int((missed.area < 100).sum()),
        "catastro_missed_with_no_model_overlap": int((miss_share == 0).sum()),
        "catastro_matched_median_m2": float(cat[cat["matched"]].area.median()) if cat["matched"].any() else None,
        "catastro_missed_median_m2": float(missed.area.median()) if len(missed) else None,
        "model_unmatched": int(um.sum()),
        "model_unmatched_touching_2plus_catastro": int((um & (np.array(touched) >= 2)).sum()) if len(mod) else 0,
        "model_unmatched_with_no_catastro_overlap": int((um & (np.array(mod_on_cat) == 0)).sum()) if len(mod) else 0,
        "catastro_recall_by_use": cat.groupby("currentUse")["matched"].mean().round(3).to_dict() if "currentUse" in cat else {},
        "catastro_by_use": cat["currentUse"].value_counts().to_dict() if "currentUse" in cat else {},
    }
