"""slab_seams.py: a stored (turned) plane at downsample 4 lines up with the ownership render's grid, corners are
found where three or more tiles meet and placed back in stored voxels, and the slab's planes are paired with the
final's that hold most of the same slices.

  python -m pytest dev/2026-12_patch_solve/scripts/test_slab_seams.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slab_seams as ss  # noqa: E402


def _down(a, f):
    h, w = -(-a.shape[0] // f) * f, -(-a.shape[1] // f) * f
    p = np.pad(a.astype(float), ((0, h - a.shape[0]), (0, w - a.shape[1])), mode="edge")
    return p.reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def test_to_canvas_lines_up_with_the_grid():
    rng = np.random.default_rng(0)
    for H, W in ((64, 80), (65, 83)):                      # multiples of 4 and not (the stored edge is partial)
        canvas = rng.uniform(0, 255, (H, W))
        rows = np.repeat(np.arange(H, dtype=float)[:, None], W, axis=1)
        cols = np.repeat(np.arange(W, dtype=float)[None], H, axis=0)
        stored = {k: _down(v[::-1, ::-1], 4) for k, v in (("img", canvas), ("rows", rows), ("cols", cols))}
        got = {k: ss.to_canvas(v, (H, W), 4, True) for k, v in stored.items()}
        n = min(got["rows"].shape[0], H // 4), min(got["rows"].shape[1], W // 4)
        want_r = 4 * np.arange(n[0]) + 1.5                 # the grid's row centres, in canvas rows
        want_c = 4 * np.arange(n[1]) + 1.5
        assert np.abs(got["rows"][:n[0], 0] - want_r).max() <= 2          # within half a grid px
        assert np.abs(got["cols"][0, :n[1]] - want_c).max() <= 2
        if H % 4 == 0 and W % 4 == 0:
            np.testing.assert_allclose(got["img"], _down(canvas, 4))        # exact when the canvas divides
    assert ss.to_canvas(np.eye(3), (12, 12), 4, False) is not None


def test_corners_where_three_tiles_meet():
    lab = np.zeros((60, 60), np.uint8)
    lab[:30, :30], lab[:30, 30:], lab[30:, :30], lab[30:, 30:] = 1, 2, 3, 4
    c = ss.corners(lab)
    assert len(c) == 1 and abs(c[0][0] - 29.5) < 1 and abs(c[0][1] - 29.5) < 1
    lab[:, :] = 1
    lab[:, 30:] = 2
    assert ss.corners(lab) == []                             # a seam between two tiles: no corner
    y, x = ss.from_canvas(0, 0, (100, 200), 4, True)
    assert (y, x) == (100 - 1 - 1.5, 200 - 1 - 1.5)


def test_planes_pair():
    assert ss.planes_pair(3151, 0) == (788, 3153)          # slab 3151-3154, final plane 788: 3152-3155
    assert ss.planes_pair(12401, 34) == (3134, 12538)      # slab 12537-12540, final plane 3134: 12536-12539
    assert ss.planes_pair(3152, 5) == (793, 3173)          # aligned: the same 4 slices
