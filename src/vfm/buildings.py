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
        r = requests.get(cfg["phase2"]["catastro_wfs"], params=params, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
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
    return gdf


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


def run_model(cfg: dict, image_path: Path, weights: Path, log=print) -> gpd.GeoDataFrame:
    """Mask R-CNN over overlapping chips; each detection is kept by the chip whose core holds its centre."""
    import torch

    m = cfg["phase2"]["model"]
    model = build_model(weights)
    with rasterio.open(image_path) as src:
        img = src.read([1, 2, 3])
        transform, crs = src.transform, src.crs
    _, H, W = img.shape
    chip, ov = m["chip_px"], m["overlap"]
    rows, cols = chip_origins(H, chip, ov), chip_origins(W, chip, ov)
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
            rlo, rhi = core_window(r0, chip, H, ov)
            clo, chi = core_window(c0, chip, W, ov)
            for k in range(len(pred["scores"])):
                score = float(pred["scores"][k])
                if score < m["confidence"]:
                    continue
                mask = (pred["masks"][k, 0].numpy() > m["mask_threshold"])[: part.shape[1], : part.shape[2]]
                if mask.sum() < m["min_area_px"]:
                    continue
                rr, cc = np.nonzero(mask)
                cr, ccen = r0 + rr.mean(), c0 + cc.mean()
                if not (rlo <= cr < rhi and clo <= ccen < chi):
                    continue
                t = transform * transform.translation(c0, r0)
                polys = [
                    shapely.geometry.shape(g) for g, v in features.shapes(mask.astype(np.uint8), mask=mask, transform=t) if v
                ]
                geom = shapely.union_all(polys)
                out.append({"score": score, "geometry": geom})
            log(f"chip {n}/{len(rows) * len(cols)}: {len(out)} buildings so far")
    gdf = gpd.GeoDataFrame(out, geometry="geometry", crs=crs)
    return non_max_suppression(gdf, m["nms_iou"])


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
