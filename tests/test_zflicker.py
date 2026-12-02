"""tools/zflicker.py: a shared brightness step on single planes is found as common flicker; a step in one box
only as that box's own flicker; empty boxes are left out."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import zflicker  # noqa: E402
from pipeline import omezarr  # noqa: E402


def _volume(path, data):
    omezarr.create(path, data.shape, (8.0, 8.0, 8.0), num_scales=1, chunk=(4, 32, 32), shard=(8, 64, 64))
    omezarr.open_scale(path, 0)[...].write(data).result()


def test_common_and_own_flicker(tmp_path):
    rng = np.random.default_rng(0)
    nz, ny, nx = 40, 64, 64
    base = np.full((nz, ny, nx), 120.0) + np.linspace(0, 10, nz)[:, None, None]     # slow change: not flicker
    common = rng.normal(0, 4.0, nz)                                                  # whole-plane jumps
    a = base + common[:, None, None]
    b = base.copy()
    b[::2, :32, :32] += 6.0                                                          # one box, every other plane
    a[:, :, :20] = 0                                                                 # no data: boxes left out
    _volume(tmp_path / "a.ome.zarr", a.astype(np.uint8))
    _volume(tmp_path / "b.ome.zarr", b.astype(np.uint8))
    zflicker.main(["--out", str(tmp_path / "out"), "--scale", "0", "--grid", "2", "--window", "5",
                   f"A={tmp_path / 'a.ome.zarr'}", f"B={tmp_path / 'b.ome.zarr'}"])
    s = json.loads((tmp_path / "out" / "zflicker.json").read_text())["series"]
    assert s["A"]["boxes"] == 2                       # the left column of boxes is under half covered
    assert 2.0 < s["A"]["flicker_common_sd"] < 6.0
    assert s["A"]["flicker_own_sd"] < 0.6
    assert s["B"]["flicker_common_sd"] < 0.6          # one box of four moving leaves the median alone
    rows = pd.read_csv(tmp_path / "out" / "zflicker.csv").query("series == 'B'")
    own = rows.groupby("box")["resid"].std()
    assert own["0-0"] > 2.5 and own.drop("0-0").max() < 0.6
    assert (tmp_path / "out" / "zflicker.png").exists()


def test_box_px_reads_a_centred_square(tmp_path):
    nz, ny, nx = 12, 64, 64
    data = np.full((nz, ny, nx), 100, np.uint8)
    data[:, 8:24, 8:24] = 200                         # the centre of grid cell 0-0 (grid 2: cells of 32 px)
    data[5] += 10                                     # one plane brighter everywhere
    _volume(tmp_path / "v.ome.zarr", data)
    df = zflicker.box_means(tmp_path / "v.ome.zarr", 0, 2, box_px=16)
    assert len(df) == 4 * nz
    v = df.set_index(["z", "box"])["value"]
    assert v[(0, "0-0")] == 200 and v[(0, "1-1")] == 100 and v[(5, "0-1")] == 110


def test_grey_ranges_measure_resin_and_tissue_apart(tmp_path):
    """A step in bright plain resin only (as a gain change about a tissue grey would make) is found in the resin
    series and not in the tissue series of the same boxes; a box with too little resin is left out."""
    nz, ny, nx = 30, 64, 64
    data = np.full((nz, ny, nx), 120, np.uint8)
    data[:, ::2, ::2] = 160                               # tissue texture: mean 130
    data[:, :, 40:] = 220                                 # resin in the right part of each right-hand box
    data[15:, :, 40:] = 223                               # a 3-grey step in the resin from plane 15
    _volume(tmp_path / "v.ome.zarr", data)
    got = zflicker.box_means(tmp_path / "v.ome.zarr", 0, 2, ranges=[("resin", 200, 254), ("tissue", 60, 190)],
                             min_frac=0.2)
    resin = got["resin"].set_index(["z", "box"])["value"]
    tissue = got["tissue"].set_index(["z", "box"])["value"]
    assert set(got["resin"]["box"]) == {"0-1", "1-1"}      # the left boxes hold no resin
    assert resin[(14, "0-1")] == 220 and resin[(15, "0-1")] == 223
    assert tissue[(14, "0-1")] == tissue[(15, "0-1")] == 130
    zflicker.main(["--out", str(tmp_path / "out"), "--scale", "0", "--grid", "2", "--min-frac", "0.2",
                   "--grey-range", "resin:200:254", "--grey-range", "tissue:60:190", f"V={tmp_path / 'v.ome.zarr'}"])
    s = json.loads((tmp_path / "out" / "zflicker.json").read_text())
    assert set(s["series"]) == {"V resin", "V tissue"} and s["grey_ranges"]["resin"] == [200, 254]
    assert s["series"]["V resin"]["largest_common"][0][0] in (14, 15)          # the step, against its running mean
    assert s["series"]["V tissue"]["flicker_total_sd"] == 0


def test_z_range_reads_only_those_planes(tmp_path):
    """--z-range: the same planes of a full volume as a slab holds, numbered as the volume's own; both reading
    paths (whole planes in chunks along z, and the centred squares), a range across chunk edges."""
    rng = np.random.default_rng(3)
    data = rng.integers(60, 200, (20, 32, 32)).astype(np.uint8)    # chunks of 4 along z (shards of 8)
    _volume(tmp_path / "full.ome.zarr", data)
    _volume(tmp_path / "slab.ome.zarr", data[5:15])
    for box_px in (None, 8):
        full = zflicker.box_means(tmp_path / "full.ome.zarr", 0, 2, box_px=box_px, z_range=(5, 14))
        slab = zflicker.box_means(tmp_path / "slab.ome.zarr", 0, 2, box_px=box_px)
        assert sorted(full["z"].unique()) == list(range(5, 15)) and len(full) == len(slab) == 40
        a = full.set_index(["z", "box"])["value"].sort_index()
        b = slab.assign(z=slab["z"] + 5).set_index(["z", "box"])["value"].sort_index()
        pd.testing.assert_series_equal(a, b)
    zflicker.main(["--out", str(tmp_path / "out"), "--scale", "0", "--grid", "2", "--z-range", "F=5:14",
                   f"F={tmp_path / 'full.ome.zarr'}", f"S={tmp_path / 'slab.ome.zarr'}"])
    s = json.loads((tmp_path / "out" / "zflicker.json").read_text())["series"]
    assert s["F"]["planes"] == s["S"]["planes"] == 10 and s["F"]["flicker_total_sd"] == s["S"]["flicker_total_sd"]
    for bad in ("X=1:2", "F=5", "F=9:5"):
        with pytest.raises(SystemExit):
            zflicker.main(["--out", str(tmp_path / "o2"), "--z-range", bad, f"F={tmp_path / 'full.ome.zarr'}"])


def test_parse_range_rejects_bad_ranges():
    assert zflicker.parse_range("resin:200:254") == ("resin", 200, 254)
    for bad in ("resin:0:254", "resin:250:200", ":1:2", "resin:1"):
        try:
            zflicker.parse_range(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
