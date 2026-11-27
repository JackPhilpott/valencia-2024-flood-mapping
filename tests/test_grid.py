from vfm.grid import grid_for_bounds, tiles


def test_grid_snaps_outward_to_cell_multiples():
    g = grid_for_bounds((1003.0, 2004.0, 1096.0, 2097.0), 10, "EPSG:25830", margin=0)
    assert (g.west, g.south, g.east, g.north) == (1000, 2000, 1100, 2100)
    assert (g.width, g.height) == (10, 10)


def test_grid_margin_is_added_before_snapping():
    g = grid_for_bounds((1000.0, 2000.0, 1100.0, 2100.0), 10, "EPSG:25830", margin=25)
    assert (g.west, g.south, g.east, g.north) == (970, 1970, 1130, 2130)


def test_tiles_cover_grid_exactly_once():
    g = grid_for_bounds((0, 0, 250, 130), 10, "EPSG:25830")
    ts = tiles(g, 10)
    assert sum(t.width * t.height for _, _, t in ts) == g.width * g.height
    row, col, last = ts[-1]
    assert (row, col) == (10, 20)
    assert (last.width, last.height) == (5, 3)
    assert last.west == 200 and last.north == 30


def test_ee_grid_matches_transform():
    g = grid_for_bounds((0, 0, 100, 50), 10, "EPSG:25830")
    eg = g.ee_grid()
    assert eg["affineTransform"]["translateY"] == g.north
    assert eg["affineTransform"]["scaleY"] == -10
    assert eg["dimensions"] == {"width": 10, "height": 5}
