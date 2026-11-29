"""Fine-tuning helpers (pure where possible): tile layout and split, augmentation, metrics, label rasters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio import features

from vfm.buildings import chip_origins


def tile_grid(height: int, width: int, tile: int) -> list[tuple[int, int]]:
    """Top-left (row, col) of every tile; the last row and column are flush with the edge (chip_origins, no overlap)."""
    return [(r, c) for r in chip_origins(height, tile, 0.0) for c in chip_origins(width, tile, 0.0)]


def split_rows(origins: list[tuple[int, int]], height: int, val_share: float) -> tuple[list, list]:
    """Spatial block split: tiles whose top edge is in the bottom `val_share` of the raster are validation."""
    cut = height * (1 - val_share)
    train = [o for o in origins if o[0] + 1 <= cut]
    val = [o for o in origins if o[0] + 1 > cut]
    return train, val


def dihedral(x: np.ndarray, y: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """One of the 8 flips/rotations (k in 0..7) applied to an image (C, H, W) and its mask (H, W)."""
    rot, flip = k % 4, k // 4
    x = np.rot90(x, rot, axes=(1, 2))
    y = np.rot90(y, rot, axes=(0, 1))
    if flip:
        x = x[:, :, ::-1]
        y = y[:, ::-1]
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def binary_iou(pred: np.ndarray, truth: np.ndarray) -> float | None:
    inter = int((pred & truth).sum())
    union = int((pred | truth).sum())
    return inter / union if union else None


def label_raster(catastro_path: Path, image_path: Path, out_path: Path) -> Path:
    """Rasterise Catastro footprints onto the image grid (1 = building). Stays in cache/; never published."""
    import geopandas as gpd

    with rasterio.open(image_path) as src:
        shape, transform, crs, profile = (src.height, src.width), src.transform, src.crs, src.profile
    g = gpd.read_file(catastro_path).to_crs(crs)
    mask = features.rasterize(
        [(geom, 1) for geom in g.geometry if geom is not None and not geom.is_empty],
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    )
    profile.update(count=1, dtype="uint8", compress="deflate", photometric="MINISBLACK")
    profile.pop("nodata", None)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mask, 1)
    return out_path
