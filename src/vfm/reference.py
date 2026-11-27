"""The Copernicus EMS EMSR773 delineations as reference rasters on the 10 m grid.

Values: 0 analysed and not flooded, 1 'Flooded area', 2 'Flood trace', 255 not scored (outside the
image footprint or the product's area of interest, 'Not Analysed', cloudy, or mapped from Sentinel-1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vfm.grid import Grid
from vfm.metrics import REF_DRY, REF_FLOODED, REF_OUT, REF_TRACE
from vfm.rasters import rasterise
from vfm.sources import read_cems_layer


def _ids(series) -> np.ndarray:
    return series.astype("Int64").to_numpy()


def build_reference(folder: Path, product: dict, grid: Grid, clear: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    crs = grid.crs
    fp = read_cems_layer(folder, "imageFootprintA", crs)
    aoi = read_cems_layer(folder, "areaOfInterestA", crs)
    ev = read_cems_layer(folder, "observedEventA", crs)
    obj = fp["obj_type"].astype(str)
    use = (obj == "Image Footprint") & np.isin(_ids(fp["or_src_id"]), product["footprint_source_ids"])
    not_analysed = obj.str.startswith("Not Analysed")
    src = _ids(ev["dmg_src_id"])
    flooded = ev[(ev["notation"] == "Flooded area") & np.isin(src, product["flooded_source_ids"])]
    excluded = ev[np.isin(src, product["excluded_source_ids"])]
    trace = ev[(ev["notation"] == "Flood trace") & ~np.isin(src, product["excluded_source_ids"])]

    footprint = fp[use].geometry.union_all().intersection(aoi.geometry.union_all())
    domain = rasterise([footprint], grid).astype(bool)
    domain &= ~rasterise(fp[not_analysed].geometry, grid).astype(bool)
    domain &= ~rasterise(excluded.geometry, grid).astype(bool)
    if clear is not None:
        domain &= clear
    ref = np.full((grid.height, grid.width), REF_OUT, dtype=np.uint8)
    ref[domain] = REF_DRY
    ref[domain & rasterise(trace.geometry, grid).astype(bool)] = REF_TRACE
    ref[domain & rasterise(flooded.geometry, grid).astype(bool)] = REF_FLOODED
    info = {
        "flooded_polygons": int(len(flooded)),
        "trace_polygons": int(len(trace)),
        "excluded_polygons": int(len(excluded)),
        "not_analysed_polygons": int(not_analysed.sum()),
    }
    return ref, info


def outlines(folder: Path, product: dict, crs: str):
    """The 'Flooded area' polygons used as positives (for maps)."""
    ev = read_cems_layer(folder, "observedEventA", crs)
    src = _ids(ev["dmg_src_id"])
    return ev[(ev["notation"] == "Flooded area") & np.isin(src, product["flooded_source_ids"])]
