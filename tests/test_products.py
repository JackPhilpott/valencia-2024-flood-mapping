import numpy as np

from vfm import detect as D
from vfm.products import DISCLAIMER, built_up_rgba


def test_built_up_rgba_alpha_is_the_block_share():
    stratum = np.full((4, 4), D.OTHER, dtype=np.uint8)
    stratum[0:2, 0:2] = D.BUILT_UP  # one whole 2x2 block built-up
    stratum[0, 2] = D.BUILT_UP  # a quarter of the next block
    rgba = built_up_rgba(stratum, 2)
    assert rgba.shape == (2, 2, 4)
    assert np.isclose(rgba[0, 0, 3], 0.9)
    assert np.isclose(rgba[0, 1, 3], 0.25 * 0.9)
    assert rgba[1, 1, 3] == 0


def test_disclaimer_wording_is_fixed():
    assert DISCLAIMER == "Portfolio demonstration, not an official product"
