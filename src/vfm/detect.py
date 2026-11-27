"""Flood detection rules (pure numpy). Every count downstream is of whole 10 m pixels.

Classes in the output raster: 0 not flooded; 1 flood outside rice paddies; 2 flood in rice paddies
(not detected there in the comparison year); 3 paddy water also detected in the comparison year
(seasonal, left out of the flood extent); 10 permanent water; 11 steep slope; 12 no radar data;
255 outside the study area.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

NOT_FLOODED = 0
FLOOD = 1  # detected, outside rice paddies
FLOOD_RICE = 2  # detected in a rice paddy, not detected there in the comparison year
RICE_SEASONAL = 3  # detected in a rice paddy, also detected in the comparison year: left out of the extent
PERMANENT_WATER = 10
STEEP = 11
NO_DATA = 12
OUTSIDE = 255

CLASS_NAMES = {
    NOT_FLOODED: "not flooded",
    FLOOD: "flood (outside rice paddies)",
    FLOOD_RICE: "flood in rice paddies (not seen in 2023)",
    RICE_SEASONAL: "paddy water also seen in 2023 (seasonal, excluded)",
    PERMANENT_WATER: "permanent water (masked)",
    STEEP: "steep slope (masked)",
    NO_DATA: "no radar data",
    OUTSIDE: "outside study area",
}
DETECTED = (FLOOD, FLOOD_RICE)

# Strata
BUILT_UP, RICE, OTHER = 1, 2, 3
STRATUM_NAMES = {BUILT_UP: "built-up", RICE: "rice paddies", OTHER: "other non-urban"}


def to_db(raw: np.ndarray, scale: float, nodata: int) -> np.ndarray:
    """int16 dB x scale -> float32 dB, NaN where nodata."""
    out = raw.astype(np.float32) / scale
    out[raw == nodata] = np.nan
    return out


def boxcar_db(db: np.ndarray, window: int) -> np.ndarray:
    """window x window mean of linear backscatter over valid neighbours, back in dB. NaN stays NaN."""
    valid = np.isfinite(db)
    lin = np.where(valid, np.power(10.0, db / 10.0, dtype=np.float32), 0).astype(np.float32)
    total = ndimage.uniform_filter(lin, size=window, mode="constant")
    count = ndimage.uniform_filter(valid.astype(np.float32), size=window, mode="constant")
    del lin
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = total / count
        out = (10.0 * np.log10(mean)).astype(np.float32)
    out[~valid] = np.nan
    return out


def baseline_median(stack: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of the baseline passes; NaN unless every pass has data."""
    arr = np.stack(stack)
    out = np.median(arr, axis=0).astype(np.float32)  # NaN propagates: any missing pass -> NaN
    return out


def change_flags(post_db: np.ndarray, base_db: np.ndarray, log_ratio_max: float, post_max: float) -> np.ndarray:
    """Log-ratio drop AND post-event darkness. False where either input is missing."""
    with np.errstate(invalid="ignore"):
        return (post_db - base_db <= log_ratio_max) & (post_db <= post_max)


def remove_small_patches(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Drop 8-connected patches with fewer than min_px pixels."""
    if min_px <= 1 or not mask.any():
        return mask.copy()
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[labels]


def strata(worldcover: np.ndarray, clc: np.ndarray, built_up_class: int, rice_class: int) -> np.ndarray:
    """1 built-up (WorldCover), else 2 rice paddy (CORINE), else 3 other non-urban."""
    out = np.full(worldcover.shape, OTHER, dtype=np.uint8)
    out[clc == rice_class] = RICE
    out[worldcover == built_up_class] = BUILT_UP
    return out


def classify(
    in_area: np.ndarray,
    has_data: np.ndarray,
    permanent: np.ndarray,
    steep: np.ndarray,
    flood: np.ndarray,
    seasonal: np.ndarray,
    stratum: np.ndarray,
) -> np.ndarray:
    """Combine the masks and flags into one uint8 class raster (see CLASS_NAMES).

    flood and seasonal must already exclude masked pixels and small patches. Precedence: outside the
    study area, no data, permanent water, steep slope, then the detection classes.
    """
    cls = np.full(in_area.shape, NOT_FLOODED, dtype=np.uint8)
    rice = stratum == RICE
    cls[flood & ~rice] = FLOOD
    cls[flood & rice & ~seasonal] = FLOOD_RICE
    cls[flood & rice & seasonal] = RICE_SEASONAL
    cls[steep] = STEEP
    cls[permanent] = PERMANENT_WATER
    cls[~has_data] = NO_DATA
    cls[~in_area] = OUTSIDE
    return cls


def detect_pair(
    post_db: np.ndarray,
    base_db: np.ndarray,
    allowed: np.ndarray,
    log_ratio_max: float,
    post_max: float,
    min_patch_px: int,
) -> np.ndarray:
    """Flags for one post/baseline pair: thresholds, then masks (allowed = in area, unmasked), then patch size."""
    flags = change_flags(post_db, base_db, log_ratio_max, post_max) & allowed
    return remove_small_patches(flags, min_patch_px)
