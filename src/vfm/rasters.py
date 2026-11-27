"""Raster I/O on the analysis grid: assemble downloaded tiles, rasterise polygons, write GeoTIFFs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio import features
from rasterio.windows import Window

from vfm.grid import Grid, tiles


def read_tiles(folder: Path, grid: Grid, tile_px: int, band: int = 1, fill: int = -32768) -> np.ndarray:
    """One band of a tiled download as a full-grid int16 array."""
    out = np.full((grid.height, grid.width), fill, dtype=np.int16)
    for i, (row, col, sub) in enumerate(tiles(grid, tile_px)):
        f = folder / f"tile_{i:02d}.tif"
        if not f.exists():
            raise FileNotFoundError(f)
        with rasterio.open(f) as src:
            if (src.width, src.height) != (sub.width, sub.height):
                raise ValueError(f"{f} is {src.width}x{src.height}, expected {sub.width}x{sub.height}")
            out[row : row + sub.height, col : col + sub.width] = src.read(band)
    return out


def rasterise(geoms, grid: Grid, value: int = 1, all_touched: bool = False) -> np.ndarray:
    """Burn geometries into a uint8 array on the grid (pixel centres inside, unless all_touched)."""
    shapes = [(g, value) for g in geoms if g is not None and not g.is_empty]
    if not shapes:
        return np.zeros((grid.height, grid.width), dtype=np.uint8)
    return features.rasterize(
        shapes, out_shape=(grid.height, grid.width), transform=grid.transform, fill=0, dtype="uint8", all_touched=all_touched
    )


def write(path: Path, array: np.ndarray, grid: Grid, nodata=None, colormap: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": grid.height,
        "width": grid.width,
        "count": 1,
        "dtype": array.dtype.name,
        "crs": grid.crs,
        "transform": grid.transform,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)
        if colormap:
            dst.write_colormap(1, colormap)
    return path


def read(path: Path, window: Window | None = None) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1, window=window)
