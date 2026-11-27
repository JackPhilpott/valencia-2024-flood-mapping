"""Earth Engine access: list Sentinel-1 scenes, and download passes and masks as int16 GeoTIFF tiles.

Earth Engine only selects, mosaics and resamples data onto the 10 m grid. Every decision rule runs
locally in numpy (vfm.detect), so it is unit-tested and counts whole pixels. Each request is run under
ee.profilePrinting and its EECU-seconds are logged to outputs/ee_cost_log.csv.
"""

from __future__ import annotations

import csv
import io
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import ee
import geopandas as gpd

from vfm.acquisitions import Pass
from vfm.grid import Grid, tiles


def profile_eecu_seconds(profile_text: str) -> float:
    """Total EECU-seconds in the text ee.profilePrinting writes (first column of each row)."""
    total = 0.0
    for line in profile_text.splitlines():
        match = re.match(r"\s*([0-9.]+)\s+\S+\s+\d+\s", line)
        if match:
            total += float(match.group(1))
    return total


def log_cost(log_path: Path, step: str, item: str, eecu_s: float | None) -> None:
    new = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["utc", "step", "item", "eecu_seconds"])
        w.writerow([datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S"), step, item, "" if eecu_s is None else f"{eecu_s:.2f}"])


def profiled(fn, *args, **kwargs):
    """Run an Earth Engine call under the profiler: (result, EECU-seconds or None if not reported)."""
    buffer = io.StringIO()
    result = None
    try:
        with ee.profilePrinting(destination=buffer):
            result = fn(*args, **kwargs)
    except ee.EEException as error:
        if result is not None and "Profile" in str(error):
            return result, None
        raise
    return result, profile_eecu_seconds(buffer.getvalue())


def ee_geometry(gdf: gpd.GeoDataFrame, simplify_m: float = 50, buffer_m: float = 0) -> ee.Geometry:
    geom = gdf.geometry.union_all()
    if buffer_m:
        geom = geom.buffer(buffer_m)
    geom = geom.simplify(simplify_m)
    wgs = gpd.GeoSeries([geom], crs=gdf.crs).to_crs(4326).iloc[0]
    return ee.Geometry(wgs.__geo_interface__)


def s1_collection(cfg: dict) -> ee.ImageCollection:
    s1 = cfg["sentinel1"]
    return (
        ee.ImageCollection(s1["collection"])
        .filter(ee.Filter.eq("platform_number", s1["platform"]))
        .filter(ee.Filter.eq("instrumentMode", s1["mode"]))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", s1["polarisation"]))
    )


def list_scenes(cfg: dict, area: ee.Geometry, windows: list[tuple[datetime, datetime]]) -> tuple[list[dict], float | None]:
    """Every Sentinel-1 scene over the area in the windows, with the share of the area it covers."""
    area_m2 = area.area(1)

    def describe(img):
        cover = img.geometry().intersection(area, 1).area(1).divide(area_m2)
        return ee.Feature(
            None,
            {
                "id": img.get("system:index"),
                "start": img.get("system:time_start"),
                "orbit": img.get("relativeOrbitNumber_start"),
                "direction": img.get("orbitProperties_pass"),
                "coverage": cover,
            },
        )

    cols = [s1_collection(cfg).filterBounds(area).filterDate(a.isoformat(), b.isoformat()) for a, b in windows]
    merged = cols[0]
    for c in cols[1:]:
        merged = merged.merge(c)
    info, eecu = profiled(ee.FeatureCollection(merged.map(describe)).getInfo)
    scenes = []
    for f in info["features"]:
        p = f["properties"]
        scenes.append(
            {
                "id": p["id"],
                "time": datetime.fromtimestamp(p["start"] / 1000, UTC).replace(tzinfo=None),
                "orbit": int(p["orbit"]),
                "direction": p["direction"],
                "coverage": float(p["coverage"]),
            }
        )
    return scenes, eecu


def pass_image(cfg: dict, p: Pass, clip_to: ee.Geometry) -> ee.Image:
    """One pass (all slices that day, same orbit) as VV dB x 100 in int16, nodata outside the data."""
    s1 = cfg["sentinel1"]
    day = datetime(p.time.year, p.time.month, p.time.day)
    col = (
        s1_collection(cfg)
        .filter(ee.Filter.eq("relativeOrbitNumber_start", p.orbit))
        .filterDate(day.isoformat(), (day + timedelta(days=1)).isoformat())
        .filterBounds(clip_to)
        .select(s1["polarisation"])
    )
    return col.mosaic().multiply(s1["scale"]).round().clip(clip_to).unmask(s1["nodata"], False).toInt16()


def ancillary_image(cfg: dict, clip_to: ee.Geometry) -> ee.Image:
    """Masks and strata as int16 bands: GSW seasonality, slope (deg x 10, from the configured DEM), WorldCover, CORINE 2018."""
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("seasonality").unmask(0)
    slope = ee.Terrain.slope(ee.Image(cfg["detection"]["slope_dem"])).multiply(10).round()
    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    corine = ee.Image("COPERNICUS/CORINE/V20/100m/2018").select("landcover")
    stack = ee.Image.cat(
        [gsw.rename("gsw_seasonality"), slope.rename("slope_deg_x10"), worldcover.rename("worldcover"), corine.rename("clc2018")]
    )
    return stack.toInt16().clip(clip_to).unmask(-1, False).toInt16()


def s2_clear_image(date: str, cs_cdf_min: float, clip_to: ee.Geometry) -> ee.Image:
    """1 where the day's Sentinel-2 scene is clear (Cloud Score+ cs_cdf >= cs_cdf_min), 0 where cloudy or no data."""
    day = datetime.fromisoformat(date)
    nxt = (day + timedelta(days=1)).isoformat()
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(clip_to).filterDate(date, nxt)
    clear = cs.select("cs_cdf").max().gte(cs_cdf_min)
    return clear.unmask(0).clip(clip_to).unmask(-1, False).toInt16()


def s2_rgb_image(date: str, clip_to: ee.Geometry) -> ee.Image:
    """True-colour Sentinel-2 L2A for one day (B4, B3, B2 reflectance x 10000) as int16."""
    day = datetime.fromisoformat(date)
    nxt = (day + timedelta(days=1)).isoformat()
    col = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(clip_to).filterDate(date, nxt)
    return col.select(["B4", "B3", "B2"]).mosaic().clip(clip_to).unmask(-1, False).toInt16()


ANCILLARY_BANDS = ["gsw_seasonality", "slope_deg_x10", "worldcover", "clc2018"]


def fetch_tiles(
    image: ee.Image,
    grid: Grid,
    tile_px: int,
    out_dir: Path,
    cost_log: Path,
    step: str,
    only: list[int] | None = None,
    tries: int = 5,
) -> float:
    """Download the image as GeoTIFF tiles into out_dir (skipping tiles already there). Returns EECU-s."""
    out_dir.mkdir(parents=True, exist_ok=True)
    used = 0.0
    for i, (_, _, sub) in enumerate(tiles(grid, tile_px)):
        if only is not None and i not in only:
            continue
        target = out_dir / f"tile_{i:02d}.tif"
        if target.exists():
            continue
        request = {"expression": image, "fileFormat": "GEO_TIFF", "grid": sub.ee_grid()}
        for attempt in range(tries):
            try:
                data, eecu = profiled(ee.data.computePixels, request)
                break
            except ee.EEException as error:
                transient = any(w in str(error) for w in ("Too many", "429", "500", "503", "timed out", "Deadline"))
                if not transient or attempt == tries - 1:
                    raise
                time.sleep(10 * (attempt + 1))
        tmp = target.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        log_cost(cost_log, step, f"{out_dir.name}/{target.name}", eecu)
        used += eecu or 0.0
    return used
