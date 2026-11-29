import numpy as np

from vfm.finetune import binary_iou, dihedral, split_rows, tile_grid


def test_tile_grid_covers_the_raster_with_a_flush_last_tile():
    g = tile_grid(1000, 1200, 512)
    rows = sorted({r for r, _ in g})
    cols = sorted({c for _, c in g})
    assert rows == [0, 488] and cols == [0, 512, 688]
    assert len(g) == 6


def test_split_rows_puts_the_bottom_block_in_validation():
    g = tile_grid(2048, 2048, 512)  # rows 0, 512, 1024, 1536
    train, val = split_rows(g, 2048, 0.25)
    assert {r for r, _ in train} == {0, 512, 1024}
    assert {r for r, _ in val} == {1536}
    assert len(train) + len(val) == len(g)


def test_dihedral_keeps_image_and_mask_aligned():
    x = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    y = np.arange(12, dtype=np.uint8).reshape(3, 4)
    for k in range(8):
        xk, yk = dihedral(x, y, k)
        assert (xk[0] == yk).all()  # band 0 equals the mask, before and after
        assert xk.flags["C_CONTIGUOUS"] and yk.flags["C_CONTIGUOUS"]
    x0, y0 = dihedral(x, y, 0)
    assert (x0 == x).all() and (y0 == y).all()


def test_binary_iou():
    a = np.array([True, True, False, False])
    b = np.array([True, False, True, False])
    assert binary_iou(a, b) == 1 / 3
    assert binary_iou(~a & ~b, ~a & ~b) == 1.0
    assert binary_iou(a & ~a, b & ~b) is None
