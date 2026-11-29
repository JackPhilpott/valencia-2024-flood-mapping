"""Choose the Part 2 area by a fixed rule (pure numpy): the window that best mixes flood and built-up land."""

from __future__ import annotations

import numpy as np


def window_sums(mask: np.ndarray, size: int, step: int) -> np.ndarray:
    """Sum of mask in every size x size window whose top-left corner is on a `step` lattice."""
    c = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    c[1:, 1:] = np.cumsum(np.cumsum(mask.astype(np.int64), axis=0), axis=1)
    rows = np.arange(0, mask.shape[0] - size + 1, step)
    cols = np.arange(0, mask.shape[1] - size + 1, step)
    r0, c0 = np.meshgrid(rows, cols, indexing="ij")
    return c[r0 + size, c0 + size] - c[r0, c0 + size] - c[r0 + size, c0] + c[r0, c0]


def best_mixed_window(
    flood: np.ndarray,
    built_up: np.ndarray,
    inside: np.ndarray,
    size: int,
    step: int,
    away_from: tuple[float, float] | None = None,
    min_dist_px: float = 0.0,
    exclusions: list[tuple[tuple[float, float], float]] | None = None,
) -> tuple[int, int, float, float]:
    """Top-left (row, col) of the window, fully inside the area, that maximises min(flood share, built-up share).

    With away_from=(row, col), windows whose centre is closer than min_dist_px to that point are left out; so are
    windows closer than d to each (row, col) in exclusions=[((row, col), d), ...].
    Ties go to the larger flood share, then to the first window in row-major order.
    """
    n = size * size
    f = window_sums(flood, size, step) / n
    b = window_sums(built_up, size, step) / n
    ok = window_sums(inside, size, step) == n
    rows = np.arange(f.shape[0])[:, None] * step + size / 2
    cols = np.arange(f.shape[1])[None, :] * step + size / 2
    rules = list(exclusions or [])
    if away_from is not None:
        rules.append((away_from, min_dist_px))
    for (r0, c0), d in rules:
        ok &= np.hypot(rows - r0, cols - c0) >= d
    score = np.where(ok, np.minimum(f, b), -1.0)
    best = score.max()
    if best < 0:
        raise ValueError("no window lies fully inside the area")
    candidates = np.argwhere(score == best)
    i, j = max(candidates.tolist(), key=lambda ij: (f[ij[0], ij[1]], -ij[0], -ij[1]))
    return i * step, j * step, float(f[i, j]), float(b[i, j])
