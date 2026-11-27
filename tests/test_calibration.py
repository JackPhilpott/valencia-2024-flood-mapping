import geopandas as gpd
import numpy as np
import pytest
import shapely
from rasterio.transform import from_origin

from vfm import buildings as B
from vfm import metrics
from vfm.boxes import best_mixed_window
from vfm.pipeline import posthoc_reference


def test_instances_at_filters_score_and_area_before_nms():
    raw = gpd.GeoDataFrame(
        {"score": [0.9, 0.8, 0.4, 0.95]},
        geometry=[shapely.box(0, 0, 10, 10), shapely.box(0, 0, 10, 9.5), shapely.box(50, 0, 60, 10), shapely.box(90, 0, 93, 3)],
    )
    out = B.instances_at(raw, 0.5, 0.5, 20)
    # 0.4 is below the threshold, the 9 m2 box is below 20 m2, and NMS removes the 0.8 duplicate.
    assert out["score"].tolist() == [0.9]


def test_window_weights_rise_from_the_edge():
    w = B.window_weights(8, 8, 4)
    assert w[0, 0] == pytest.approx(0.1) and w[4, 4] == 1.0
    assert w[1, 4] == pytest.approx(0.5)
    assert (B.window_weights(3, 3, 0) == 1).all()


def test_mask_polygons_are_4_connected_and_area_filtered():
    m = np.zeros((6, 6), dtype=bool)
    m[0:2, 0:2] = True  # 4 px
    m[2, 2] = True  # touches the first block only at a corner: a separate region with 4-connectivity
    m[4:6, 4:6] = True
    t = from_origin(0, 6, 3, 3)  # 3 m pixels, 9 m2 each
    out = B.mask_polygons(m, t, "EPSG:25830", 20)
    assert sorted(out.area.round(1).tolist()) == [36.0, 36.0]


def test_choose_setting_uses_f1_then_pixel_iou_then_coarser_resolution():
    rows = [
        {"model": "a", "res_m": 0.3, "threshold": 0.5, "object_f1": 0.4, "pixel_iou": 0.5},
        {"model": "b", "res_m": 0.6, "threshold": 0.5, "object_f1": 0.4, "pixel_iou": 0.5},
        {"model": "c", "res_m": 1.0, "threshold": 0.5, "object_f1": 0.4, "pixel_iou": 0.4},
        {"model": "d", "res_m": 1.0, "threshold": 0.3, "object_f1": None, "pixel_iou": 0.9},
    ]
    assert B.choose_setting(rows)["model"] == "b"
    rows[2]["object_f1"] = 0.41
    assert B.choose_setting(rows)["model"] == "c"


def test_best_window_can_be_kept_away_from_a_point():
    flood = np.ones((20, 20), dtype=bool)
    built = np.ones((20, 20), dtype=bool)
    inside = np.ones((20, 20), dtype=bool)
    r, c, *_ = best_mixed_window(flood, built, inside, 4, 1)
    assert (r, c) == (0, 0)
    r, c, *_ = best_mixed_window(flood, built, inside, 4, 1, away_from=(2, 2), min_dist_px=10)
    assert np.hypot(r + 2 - 2, c + 2 - 2) >= 10


def test_posthoc_reference_variants():
    ref = np.array([metrics.REF_DRY, metrics.REF_FLOODED, metrics.REF_TRACE, metrics.REF_OUT], dtype=np.uint8)
    assert posthoc_reference(ref, "pre-fixed").tolist() == ref.tolist()
    assert posthoc_reference(ref, "A").tolist() == [0, 1, metrics.REF_OUT, metrics.REF_OUT]
    assert posthoc_reference(ref, "B").tolist() == [0, 1, 1, metrics.REF_OUT]
    with pytest.raises(ValueError):
        posthoc_reference(ref, "Z")
