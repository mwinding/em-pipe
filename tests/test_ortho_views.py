"""tools/ortho_views.py: the x-y, x-z and y-z views are the volume's own voxels through the point, kept inside
the volume at its edges, and written one PNG per view with the volumes stacked."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ortho_views as ov  # noqa: E402
from pipeline import omezarr  # noqa: E402
from volume_compare import Volume  # noqa: E402


def _volume(path, data):
    omezarr.create(path, data.shape, (8.0, 8.0, 8.0), num_scales=1, chunk=(4, 32, 32), shard=(8, 64, 64))
    omezarr.open_scale(path, 0)[...].write(data).result()


def test_views_are_the_voxels_through_the_point(tmp_path):
    data = np.random.default_rng(0).integers(1, 256, (12, 64, 80), dtype=np.uint8)
    _volume(tmp_path / "a.ome.zarr", data)
    v, (y0, x0, za) = ov.views(Volume(tmp_path / "a.ome.zarr"), 5, 30, 70, 32)
    assert (y0, x0, za) == (14, 48, 0)                       # x window pushed inside the volume
    np.testing.assert_array_equal(v["xy"], data[5, 14:46, 48:80])
    np.testing.assert_array_equal(v["xz"], data[:, 30, 48:80])
    np.testing.assert_array_equal(v["yz"], data[:, 14:46, 70])
    v, _ = ov.views(Volume(tmp_path / "a.ome.zarr"), 5, 30, 70, 32, z_range=[2, 9])
    np.testing.assert_array_equal(v["xz"], data[2:9, 30, 48:80])


def test_scale_reads_the_coarser_array_at_the_same_place(tmp_path):
    omezarr.create(tmp_path / "a.ome.zarr", (16, 64, 80), (8.0, 8.0, 8.0), num_scales=2, chunk=(4, 32, 32),
                   shard=(8, 64, 64))
    s1 = np.random.default_rng(1).integers(1, 256, (8, 32, 40), dtype=np.uint8)
    omezarr.open_scale(tmp_path / "a.ome.zarr", 1)[...].write(s1).result()
    v, (y0, x0, za) = ov.views(Volume(tmp_path / "a.ome.zarr"), 10, 30, 70, 16, z_range=[4, 13], scale=1)
    assert (y0, x0, za) == (7, 24, 2)                        # point (5, 15, 35) at scale 1; x pushed inside
    np.testing.assert_array_equal(v["xy"], s1[5, 7:23, 24:40])
    np.testing.assert_array_equal(v["xz"], s1[2:7, 15, 24:40])
    np.testing.assert_array_equal(v["yz"], s1[2:7, 7:23, 35])


def test_stretch_spreads_a_grey_range_and_keeps_no_data():
    img = np.array([[0, 190, 200, 225, 250, 255]], np.uint8)
    np.testing.assert_array_equal(ov.stretch(img, 200, 250), [[0, 1, 1, 128, 255, 255]])


def test_one_png_per_view_with_volumes_stacked(tmp_path):
    data = np.full((6, 40, 40), 100, np.uint8)
    _volume(tmp_path / "a.ome.zarr", data)
    _volume(tmp_path / "b.ome.zarr", data + 50)
    spec = {"volumes": [{"label": "A", "source": str(tmp_path / "a.ome.zarr")},
                        {"label": "B", "source": str(tmp_path / "b.ome.zarr")},
                        {"label": "B", "source": str(tmp_path / "b.ome.zarr"), "stretch": [140, 160]}],
            "points": [[3, 20, 20]], "size": 16}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    ov.main([str(tmp_path / "spec.json"), str(tmp_path / "out")])
    xz = cv2.imread(str(tmp_path / "out" / "ortho_z3_y20_x20_xz.png"), cv2.IMREAD_GRAYSCALE)
    assert xz.shape == (3 * (ov.BAR + 6) + 2 * ov.GAP, 16)
    h = ov.BAR + 6 + ov.GAP
    assert (xz[ov.BAR:ov.BAR + 6] == 100).all() and (xz[h + ov.BAR:h + ov.BAR + 6] == 150).all()
    assert (xz[-6:] == 128).all()                            # 150 in the middle of the stretch 140-160
    assert (tmp_path / "out" / "ortho_z3_y20_x20_xy.png").exists()
    assert (tmp_path / "out" / "ortho_z3_y20_x20_yz.png").exists()


def test_z_offset_shows_a_slab_at_its_own_slices(tmp_path):
    full = np.random.default_rng(2).integers(1, 256, (20, 40, 40), dtype=np.uint8)
    _volume(tmp_path / "full.ome.zarr", full)
    _volume(tmp_path / "slab.ome.zarr", full[6:14])          # slices 6-13 of the full volume, as its planes 0-7
    spec = {"volumes": [{"label": "full", "source": str(tmp_path / "full.ome.zarr")},
                        {"label": "slab", "source": str(tmp_path / "slab.ome.zarr"), "z_offset": 6}],
            "points": [[9, 20, 20]], "size": 16, "z_range": [7, 12]}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    ov.main([str(tmp_path / "spec.json"), str(tmp_path / "out")])
    h = ov.BAR + 5 + ov.GAP
    for view, want in (("xz", full[7:12, 20, 12:28]), ("yz", full[7:12, 12:28, 20])):
        img = cv2.imread(str(tmp_path / "out" / f"ortho_z9_y20_x20_{view}.png"), cv2.IMREAD_GRAYSCALE)
        np.testing.assert_array_equal(img[ov.BAR:ov.BAR + 5], want)          # the full volume's rows
        np.testing.assert_array_equal(img[h + ov.BAR:h + ov.BAR + 5], want)  # the slab's: the same slices
    xy = cv2.imread(str(tmp_path / "out" / "ortho_z9_y20_x20_xy.png"), cv2.IMREAD_GRAYSCALE)
    np.testing.assert_array_equal(xy[ov.BAR + 16 + ov.GAP + ov.BAR:], full[9, 12:28, 12:28])
    spec["points"] = [[15, 20, 20]]                            # outside the slab's slices
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    with pytest.raises(SystemExit):
        ov.main([str(tmp_path / "spec.json"), str(tmp_path / "out2")])
