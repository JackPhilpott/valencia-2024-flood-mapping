import re

import numpy as np
import pytest

from vfm import web
from vfm.settings import ROOT


def test_db_to_byte_keeps_zero_for_no_data():
    db = np.array([-30.0, -25.0, -12.5, 0.0, 5.0, np.nan])
    assert web.db_to_byte(db, -25, 0).tolist() == [1, 1, 128, 255, 255, 0]


def test_quantise_snaps_to_levels_and_keeps_transparency():
    grey = np.arange(0, 256, dtype=np.uint8)
    q = web.quantise(grey, 3)
    assert q[0] == 0
    assert set(np.unique(q[1:]).tolist()) == {1, 128, 255}


def test_build_page_requires_each_token_once():
    assert web.build_page("a /*X*/ b", {"X": "1"}) == "a 1 b"
    with pytest.raises(ValueError):
        web.build_page("/*X*/ /*X*/", {"X": "1"})


def test_page_template_tokens_are_all_filled_by_the_build():
    template = (ROOT / "src" / "vfm" / "web_template.html").read_text(encoding="utf-8")
    tokens = set(re.findall(r"/\*([A-Z_]+)\*/", template))
    build = (ROOT / "scripts" / "phase3.py").read_text(encoding="utf-8")
    for t in tokens:
        assert f'"{t}"' in build, t
    for t in tokens:
        assert template.count(f"/*{t}*/") == 1, t


def test_page_uses_no_api_keys_and_only_the_osm_tile_server():
    template = (ROOT / "src" / "vfm" / "web_template.html").read_text(encoding="utf-8")
    urls = set(re.findall(r"https://[a-z0-9.-]+", template))
    tile_hosts = {u for u in urls if "tile" in u}
    assert tile_hosts == {"https://tile.openstreetmap.org"}
    assert "apikey" not in template.lower() and "access_token" not in template.lower()
