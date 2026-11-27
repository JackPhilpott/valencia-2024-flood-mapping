import numpy as np

from vfm import detect as D


def test_to_db_scales_and_marks_nodata():
    raw = np.array([[-1500, -32768]], dtype=np.int16)
    out = D.to_db(raw, 100, -32768)
    assert out[0, 0] == np.float32(-15.0)
    assert np.isnan(out[0, 1])


def test_boxcar_averages_in_linear_power_not_db():
    db = np.full((5, 5), -20.0, dtype=np.float32)
    db[2, 2] = 0.0  # one bright pixel: linear 1.0 among 0.01
    out = D.boxcar_db(db, 5)
    expected = 10 * np.log10((24 * 0.01 + 1.0) / 25)
    assert np.isclose(out[2, 2], expected, atol=1e-4)


def test_boxcar_ignores_missing_neighbours_and_keeps_missing_pixels_missing():
    db = np.full((3, 3), -10.0, dtype=np.float32)
    db[0, 0] = np.nan
    out = D.boxcar_db(db, 3)
    assert np.isnan(out[0, 0])
    assert np.isclose(out[1, 1], -10.0, atol=1e-5)


def test_baseline_median_needs_every_pass():
    a = np.array([[-10.0, -10.0]], dtype=np.float32)
    b = np.array([[-12.0, np.nan]], dtype=np.float32)
    c = np.array([[-20.0, -11.0]], dtype=np.float32)
    out = D.baseline_median([a, b, c])
    assert out[0, 0] == -12.0
    assert np.isnan(out[0, 1])


def test_change_flags_need_both_drop_and_darkness():
    post = np.array([-18.0, -18.0, -14.0, -18.0, np.nan], dtype=np.float32)
    base = np.array([-10.0, -16.0, -20.0, -15.0, -10.0], dtype=np.float32)
    got = D.change_flags(post, base, -3.0, -15.0)
    # big drop and dark / small drop / brighter after / drop of exactly 3 dB and dark / missing
    assert got.tolist() == [True, False, False, True, False]


def test_remove_small_patches_uses_8_connectivity():
    m = np.zeros((6, 6), dtype=bool)
    m[0, 0] = m[1, 1] = m[2, 2] = True  # a diagonal chain is one 8-connected patch of 3
    m[5, 5] = True
    out = D.remove_small_patches(m, 3)
    assert out[0, 0] and out[1, 1] and out[2, 2]
    assert not out[5, 5]
    assert D.remove_small_patches(m, 1).sum() == 4


def test_strata_built_up_wins_over_rice():
    wc = np.array([50, 40, 40, 50])
    clc = np.array([213, 213, 211, 211])
    assert D.strata(wc, clc, 50, 213).tolist() == [D.BUILT_UP, D.RICE, D.OTHER, D.BUILT_UP]


def test_classify_rice_rule_and_mask_precedence():
    in_area = np.array([True] * 7 + [False])
    has = np.array([True] * 6 + [False, True])
    perm = np.array([False] * 4 + [True, False, False, False])
    steep = np.array([False] * 4 + [True, True, False, False])
    flood = np.array([True, True, True, False, True, True, True, True])
    seasonal = np.array([False, False, True, False, False, False, False, False])
    stratum = np.array([D.OTHER, D.RICE, D.RICE, D.RICE, D.OTHER, D.OTHER, D.OTHER, D.OTHER])
    cls = D.classify(in_area, has, perm, steep, flood, seasonal, stratum)
    expected = [D.FLOOD, D.FLOOD_RICE, D.RICE_SEASONAL, D.NOT_FLOODED, D.PERMANENT_WATER, D.STEEP, D.NO_DATA, D.OUTSIDE]
    assert cls.tolist() == expected


def test_detect_pair_masks_before_patch_filter():
    post = np.full((4, 4), -20.0, dtype=np.float32)
    base = np.full((4, 4), -10.0, dtype=np.float32)
    allowed = np.zeros((4, 4), dtype=bool)
    allowed[:, 0] = True  # only a 4-pixel column is allowed
    assert D.detect_pair(post, base, allowed, -3, -15, 5).sum() == 0
    assert D.detect_pair(post, base, allowed, -3, -15, 4).sum() == 4
