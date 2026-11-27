"""Part 3: web-ready layers (Web Mercator PNG overlays, simplified GeoJSON) and a static Leaflet page."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from PIL import Image
from rasterio import features
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

WEB_CRS = "EPSG:3857"


def db_to_byte(db: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Linear stretch of dB values to 1..255 (0 is kept for transparent/no data)."""
    scaled = (np.clip(db, vmin, vmax) - vmin) / (vmax - vmin)
    out = np.round(1 + np.nan_to_num(scaled, nan=0.0) * 254).astype(np.uint8)
    out[~np.isfinite(db)] = 0
    return out


def quantise(grey: np.ndarray, levels: int) -> np.ndarray:
    """Snap values 1..255 to `levels` evenly spaced steps (0 stays 0)."""
    out = grey.copy()
    valid = grey > 0
    out[valid] = np.round(np.round((grey[valid] - 1) / 254 * (levels - 1)) / (levels - 1) * 254 + 1).astype(np.uint8)
    return out


def radar_png(
    db_path: Path,
    inside: np.ndarray,
    out_png: Path,
    res_m: float,
    vmin: float,
    vmax: float,
    scale: float,
    nodata: int,
    levels: int = 64,
) -> list[list[float]]:
    """A dB raster as a grey PNG in Web Mercator, transparent outside the study area. Returns [[S, W], [N, E]].

    Backscatter is averaged in linear power while it is resampled; grey levels are quantised to `levels`
    steps so the PNG compresses well.
    """
    with rasterio.open(db_path) as src:
        raw = src.read(1)
        lin = np.where((raw != nodata) & inside, np.power(10.0, raw / scale / 10.0), np.nan).astype(np.float32)
        transform, width, height = calculate_default_transform(
            src.crs, WEB_CRS, src.width, src.height, *src.bounds, resolution=res_m
        )
        dst = np.full((height, width), np.nan, dtype=np.float32)
        reproject(
            lin,
            dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=WEB_CRS,
            resampling=Resampling.average,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10 * np.log10(dst)
    grey = quantise(db_to_byte(db, vmin, vmax), levels)
    alpha = np.where(grey > 0, 255, 0).astype(np.uint8)
    Image.fromarray(np.dstack([grey, alpha]), mode="LA").save(out_png, optimize=True)
    west, north = transform * (0, 0)
    east, south = transform * (width, height)
    w, s, e, n = transform_bounds(WEB_CRS, "EPSG:4326", west, south, east, north)
    return [[round(s, 6), round(w, 6)], [round(n, 6), round(e, 6)]]


def classes_to_geojson(classes: np.ndarray, transform, crs, keep: dict[int, str], simplify_m: float) -> dict:
    """Polygons of the listed class codes, simplified, as a GeoJSON dict in EPSG:4326 with a 'class' property."""
    mask = np.isin(classes, list(keep))
    rows = []
    for geom, value in features.shapes(classes, mask=mask, transform=transform, connectivity=8):
        rows.append({"class": keep[int(value)], "geometry": shapely.geometry.shape(geom)})
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs).dissolve(by="class").reset_index()
    gdf["geometry"] = gdf.geometry.simplify(simplify_m, preserve_topology=True)
    return to_geojson(gdf)


def to_geojson(gdf: gpd.GeoDataFrame, precision: int = 5) -> dict:
    """GeoJSON (EPSG:4326) with coordinates rounded to `precision` decimals (5 is about 1 m)."""
    g = gdf.to_crs(4326).copy()
    g["geometry"] = shapely.set_precision(g.geometry.values, 10**-precision)
    g = g[~g.geometry.is_empty]
    return json.loads(g.to_json(drop_id=True))


def write_json(obj: dict, path: Path) -> int:
    text = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def build_page(template: str, replacements: dict[str, str]) -> str:
    """Fill the page template: every key must occur exactly once."""
    out = template
    for key, value in replacements.items():
        token = f"/*{key}*/"
        if out.count(token) != 1:
            raise ValueError(f"template token {token} occurs {out.count(token)} times")
        out = out.replace(token, value)
    return out
