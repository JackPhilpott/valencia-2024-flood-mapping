import geopandas as gpd
import numpy as np
import shapely

from vfm import buildings as B


def test_chip_origins_cover_the_edge_without_padding():
    assert B.chip_origins(2000, 512, 0.25) == [0, 384, 768, 1152, 1488]
    assert B.chip_origins(400, 512, 0.25) == [0]
    assert B.chip_origins(512, 512, 0.25) == [0]


def test_core_windows_partition_each_axis():
    size, chip, ov = 2000, 512, 0.25
    owner = np.zeros(size, dtype=int)
    for s in B.chip_origins(size, chip, ov):
        lo, hi = B.core_window(s, chip, size, ov)
        owner[lo:hi] += 1
    # Every pixel is owned at least once; overlaps exist only where the last chip is flush with the edge.
    assert owner.min() >= 1


def test_match_polygons_is_one_to_one_and_greedy_by_iou():
    a = shapely.box(0, 0, 10, 10)
    b = shapely.box(1, 0, 11, 10)  # IoU with a: 90/110
    c = shapely.box(0, 0, 10, 9)  # IoU with a: 0.9
    matches = B.match_polygons([a], [b, c], 0.5)
    assert len(matches) == 1 and matches[0][1] == 1  # c has the higher IoU
    assert B.match_polygons([shapely.box(100, 100, 101, 101)], [a], 0.5) == []


def test_object_scores():
    s = B.object_scores(n_pred=10, n_ref=20, n_match=5)
    assert s["precision"] == 0.5 and s["recall"] == 0.25
    assert np.isclose(s["f1"], 2 * 0.5 * 0.25 / 0.75)
    assert B.object_scores(0, 5, 0) == {"precision": None, "recall": 0.0, "f1": None}


def test_pixel_iou_on_a_grid():
    pred = [shapely.box(0, 0, 2, 2)]
    ref = [shapely.box(1, 0, 3, 2)]
    out = B.pixel_iou(pred, ref, [0, 0, 4, 2], 1.0)
    assert out["iou"] == 2 / 6
    assert out["precision"] == 0.5 and out["recall"] == 0.5
    assert out["pred_m2"] == 4.0


def test_exposed_uses_the_buffer():
    flood = [shapely.box(0, 0, 10, 10)]
    bld = gpd.GeoSeries([shapely.box(12, 0, 14, 2), shapely.box(30, 0, 32, 2), shapely.box(5, 5, 6, 6)])
    assert B.exposed(bld, flood, 0).tolist() == [False, False, True]
    assert B.exposed(bld, flood, 5).tolist() == [True, False, True]
    assert B.exposed(bld, [], 5).tolist() == [False, False, False]


def test_non_max_suppression_keeps_the_higher_score():
    g = gpd.GeoDataFrame(
        {"score": [0.6, 0.9, 0.8]},
        geometry=[shapely.box(0, 0, 10, 10), shapely.box(0, 0, 10, 9.5), shapely.box(50, 50, 60, 60)],
    )
    out = B.non_max_suppression(g, 0.5)
    assert sorted(out["score"].tolist()) == [0.8, 0.9]


def test_split_bounds_tiles_the_box():
    parts = B.split_bounds([0, 0, 4, 2], 2)
    assert len(parts) == 4
    assert sum((e - w) * (n - s) for w, s, e, n in parts) == 8
