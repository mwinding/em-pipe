"""export_tiles.py and import_coefficients.py: the tile spec places a tile as em-pipe's transform does (mpicbg's
AffineModel2D data order); render's 8-bit cell maps, carried to u and composed into patch maps, give on u what the
filter gives on the exported 8-bit tile; the filter's cells are read row-major.

  python -m pytest dev/2026-12_render_intensity/scripts/test_render_intensity.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_tiles as ex  # noqa: E402
import import_coefficients as ic  # noqa: E402
from pipeline import patchgrid, transforms  # noqa: E402


def test_tile_spec_places_the_tile():
    row = {"z": 3279, "tile": "1-0", "height": 12751, "width": 13875,
           "a": 0.9983, "b": -0.00028, "tx": 652.97, "c": 2.3e-05, "d": 1.00002, "ty": 12531.1}
    spec = ex.tile_spec(row, "file:/x/z003279_1-0.tif")
    assert spec["tileId"] == "3279_1-0" and ex.parse_tile_id(spec["tileId"]) == (3279, "1-0")
    assert spec["layout"] == {"sectionId": "3279.0", "imageRow": 1, "imageCol": 0}
    m00, m10, m01, m11, m02, m12 = (float(v) for v in spec["transforms"]["specList"][0]["dataString"].split())
    pts = np.array([[0.0, 0.0], [13874.0, 0.0], [0.0, 12750.0], [5000.5, 7000.25]])
    mp = np.c_[m00 * pts[:, 0] + m01 * pts[:, 1] + m02, m10 * pts[:, 0] + m11 * pts[:, 1] + m12]
    np.testing.assert_allclose(mp, transforms.apply(transforms.from_row(row), pts), rtol=0, atol=1e-9)
    assert spec["width"] == 13875.0 and spec["height"] == 12751.0 and spec["maxIntensity"] == 255.0


def test_window_and_8bit():
    stats = pd.DataFrame({"z": [1, 1, 2, 2, 3], "tile": ["0-0", "0-1", "0-0", "0-1", "0-0"],
                          "p0_5": [100.0, 110, 120, 130, 0], "p99_5": [900.0, 910, 920, 930, 5000]})
    plan = pd.DataFrame({"z": [1, 1, 2, 2], "tile": ["0-0", "0-1", "0-0", "0-1"]})   # z 3 not selected
    lo, hi = ex.window_from_stats(stats, plan)
    assert lo == np.percentile([100, 110, 120, 130], 1) and hi == np.percentile([900, 910, 920, 930], 99)
    v = ex.to_8bit(np.array([lo - 50, lo, (lo + hi) / 2, hi, hi + 50]), lo, hi)
    assert v.dtype == np.uint8 and v.tolist() == [0, 0, 128, 255, 255]


def test_render_maps_carried_to_u():
    rng = np.random.default_rng(1)
    lo, hi, R = 32000.0, 40000.0, 36500.0
    k = 255.0 / (hi - lo)
    a = rng.uniform(0.8, 1.25, (3, 8, 8))
    b = rng.uniform(-0.08, 0.08, (3, 8, 8))
    u = rng.uniform(lo, hi, (3, 8, 8))
    v = (u - lo) * k                                  # the exported tile (before rounding)
    c_render = (a * v + 255.0 * b) / k + lo            # render's filter, back on u's scale
    Gt, Ct = ic.on_u(a, b, lo, hi, R)
    np.testing.assert_allclose(Gt * (u - R) + R + Ct, c_render, rtol=1e-12)
    sg, sc, g, o = ic.compose(Gt, Ct, R)
    np.testing.assert_allclose(sg.mean(axis=(1, 2)), 1.0)
    np.testing.assert_allclose(sc.mean(axis=(1, 2)), 0.0, atol=1e-9)
    # as refstats and render apply them: u' = sg (u - R) + R + sc (patchgrid.tile_fields), then g u' + o
    np.testing.assert_allclose(g[:, None, None] * (sg * (u - R) + R + sc) + o[:, None, None], c_render, rtol=1e-12)


def test_fields_between_cell_centres_follow_render():
    """At the cell centres the tile fields em-pipe builds from the maps give render's map of that cell."""
    rng = np.random.default_rng(2)
    lo, hi, R = 32000.0, 40000.0, 36500.0
    a, b = rng.uniform(0.9, 1.1, (1, 8, 8)), rng.uniform(-0.05, 0.05, (1, 8, 8))
    sg, sc, g, o = ic.compose(*ic.on_u(a, b, lo, hi, R), R)
    h, w = 800, 960
    ys, xs = (np.arange(8) + 0.5) * h / 8 - 0.5, (np.arange(8) + 0.5) * w / 8 - 0.5
    u = 37000.0
    got = g[0] * (patchgrid.on_grid(sg[0], ys, xs, h, w) * (u - R) + R + patchgrid.on_grid(sc[0], ys, xs, h, w)) + o[0]
    k = 255.0 / (hi - lo)
    np.testing.assert_allclose(got, (a[0] * (u - lo) * k + 255 * b[0]) / k + lo, rtol=1e-12)


def test_parse_filter_row_major():
    ab = np.arange(2 * 8 * 8, dtype=float).reshape(64, 2) / 1000.0
    spec = {"filterSpec": {"className": ic.FILTER,
                           "parameters": {"dataString": "8,8,2," + ",".join(repr(float(x)) for x in ab.ravel())}}}
    a, b = ic.parse_filter(ic.filter_of(spec))
    assert a.shape == (8, 8)
    assert a[0, 1] == ab[1, 0] and a[1, 0] == ab[8, 0] and b[2, 3] == ab[19, 1]
    chan = {"channels": [{"filterSpec": spec["filterSpec"]}]}
    np.testing.assert_array_equal(ic.parse_filter(ic.filter_of(chan))[0], a)
