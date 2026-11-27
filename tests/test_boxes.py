import numpy as np
import pytest

from vfm.boxes import best_mixed_window, window_sums


def test_window_sums_match_brute_force():
    rng = np.random.default_rng(0)
    m = rng.random((9, 11)) > 0.5
    got = window_sums(m, 3, 2)
    for i, r in enumerate(range(0, 7, 2)):
        for j, c in enumerate(range(0, 9, 2)):
            assert got[i, j] == m[r : r + 3, c : c + 3].sum()


def test_best_window_balances_flood_and_built_up():
    flood = np.zeros((10, 10), dtype=bool)
    built = np.zeros((10, 10), dtype=bool)
    flood[:, :5] = True  # flood on the left half
    built[:, 4:] = True  # built-up on the right, overlapping column 4
    inside = np.ones((10, 10), dtype=bool)
    r, c, f, b = best_mixed_window(flood, built, inside, 4, 1)
    assert f >= 0.5 and b >= 0.5  # the window straddles the boundary
    assert c in (2, 3)


def test_best_window_must_be_fully_inside():
    flood = np.ones((6, 6), dtype=bool)
    built = np.ones((6, 6), dtype=bool)
    inside = np.zeros((6, 6), dtype=bool)
    inside[2:, 2:] = True
    r, c, *_ = best_mixed_window(flood, built, inside, 3, 1)
    assert r >= 2 and c >= 2
    with pytest.raises(ValueError):
        best_mixed_window(flood, built, np.zeros((6, 6), dtype=bool), 3, 1)
