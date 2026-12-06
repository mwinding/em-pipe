"""seam_contrast.py: a gain of 1.1 on one tile reads as log 1.1 across the seam and nothing on the control lines inside
the tiles; an offset reads as nothing; a third tile's corner is left out; zones, task planes and boundary planes.

  python -m pytest dev/2026-12_patch_solve/scripts/test_seam_contrast.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seam_contrast as sc  # noqa: E402

pytest.importorskip("cv2")


def two_tiles(h=620, w=420):
    lab = np.ones((h, w), np.uint8)
    lab[:, w // 2:] = 2
    rng = np.random.default_rng(0)
    tex = (130 + 20 * rng.standard_normal((h, w))).astype(np.float32)
    return lab, tex


def rows_by_group(rows, cls="tissue"):
    return {r["group"]: r for r in rows if r["class"] == cls}


def test_gain_on_one_tile_reads_across_the_seam_only():
    lab, tex = two_tiles()
    patch = tex.copy()
    patch[lab == 2] = 130 + 1.1 * (tex[lab == 2] - 130)          # contrast 10 % higher on tile 2
    patch[lab == 1] += 7                                           # an offset on tile 1: no contrast change
    classes = {"tissue": np.ones(lab.shape, bool)}
    rows = sc.seam_rows(lab, ["t0", "t1"], {"final": tex, "patch": patch}, classes, 100, 6, 44, 100, 31)
    g = rows_by_group(rows)
    assert set(g) == set(sc.GROUPS)
    assert g["seam"]["seam"] == "t0|t1" and g["seam"]["axis"] == "y"
    assert g["seam"]["stretches"] >= 19
    assert abs(g["seam"]["patch"] - np.log(1.1)) < 0.03
    assert abs(g["seam"]["diff"] - np.log(1.1)) < 1e-6           # same pixels: the ratio exactly
    assert abs(g["seam"]["final"]) < 0.03
    for c in ("control_first", "control_second"):
        assert abs(g[c]["patch"]) < 0.03 and abs(g[c]["diff"]) < 1e-6


def test_classes_and_third_tile():
    lab, tex = two_tiles(h=900)
    lab[:200, :] = 3                                               # a third tile over the top: corners left out
    tissue = np.ones(lab.shape, bool)
    tissue[:, :100] = False                                        # no tissue where control_first's far strip is
    rows = sc.seam_rows(lab, ["a", "b", "c"], {"final": tex, "patch": tex}, {"tissue": tissue}, 7, 6, 44, 100, 31)
    seams = {(r["seam"], r["group"]) for r in rows}
    assert ("a|b", "seam") in seams and ("a|b", "control_second") in seams
    assert ("a|b", "control_first") not in seams                   # its far strip (cols 61-104) has no tissue
    ab = [r for r in rows if r["seam"] == "a|b" and r["group"] == "seam"][0]
    assert 10 <= ab["stretches"] <= (900 - 200 - 150) // 31 + 1          # only rows more than 150 px from tile c


def test_helpers():
    z = np.array([3151, 3278, 3279, 5300, 12528, 12529, 12700])
    assert list(sc.zone_labels(z, [3151, 3279, 5300, 12529, 12657])) == [
        "3151-3278", "3151-3278", "3279-5299", "5300-12528", "5300-12528", "12529-12656", ""]
    assert sc.task_planes(1, 64, 4, 100) == list(range(64, 100, 4))
    assert sc.straddles([3275, 3276, 3277, 3278, 3276, 3277, 3278, 3279], [3279])
    assert not sc.straddles([3279, 3280, 3281, 3282], [3279])
