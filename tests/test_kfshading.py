"""kfshading: the flat-field and the within-tile shapes at keyframes along z, interpolated linearly between them
(after Janelia render's emshading keyframes), on synthetic thumbnails whose shading drifts within a segment."""

import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

import synth
from pipeline import kfshading, patchgrid, shading
from pipeline.config import load_config

TH, TW = 64, 80            # thumbnail px
TILE = (1024, 1280)        # tile px (16 per thumbnail px)
N = 60                     # slices of the one segment
TILES = ("0-0", "0-1")


def drift_a(z):
    """The shading's slope across tile 0-0 at slice z: -5 % to +5 % from the first slice to the last."""
    return -0.05 + 0.10 * z / (N - 1)


def true_field(z, tile):
    """exp(a x + b y) on the thumbnail grid (x, y in [-1, 1] over the pixel centres, as shading's design)."""
    y = np.linspace(-1, 1, TH)[:, None]
    x = np.linspace(-1, 1, TW)[None, :]
    f = np.exp(drift_a(z) * x + 0 * y) if tile == "0-0" else np.exp(0.03 * y + 0 * x)
    return f / f.mean()


def texture(z, tile):
    """Tissue: fine texture, new in every slice (anatomy that averages out over a window; texture that stays in
    place for a window would enter its estimate, as keyframe_check.py examines on real data)."""
    rng = np.random.default_rng(1000 * z + (11 if tile == "0-0" else 12))
    a = ndimage.gaussian_filter(rng.standard_normal((TH, TW)), 1.0)
    return 30000.0 + 2500.0 * a / a.std()


def write_run(out):
    """slices.csv and the preview thumbnails (autoscaled uint8, with their p0_5 / p99_5) of a shaded run."""
    for d in ("check", "preview/thumbs"):
        (out / "work" / d).mkdir(parents=True, exist_ok=True)
    t0 = datetime(2026, 9, 1)
    slices, index, stats, stacks = [], [], [], {}
    for z in range(N):
        for tile in TILES:
            r, c = map(int, tile.split("-"))
            v = texture(z, tile) * true_field(z, tile)
            lo, hi = np.percentile(v, [0.5, 99.5])
            t8 = np.clip(np.floor((v - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)
            name = f"tile{tile}.npy"
            stacks.setdefault(name, []).append(t8)
            index.append({"z": z, "tile": tile, "npy": name, "i": len(stacks[name]) - 1})
            q = np.percentile(v, [1, 50, 99, 5, 95])
            stats.append({"z": z, "tile": tile, "p0_5": lo, "p1": q[0], "p50": q[1], "p99": q[2], "p99_5": hi,
                          "t_p5": q[3], "t_p50": q[1], "t_p95": q[4], "tissue_fraction": 1.0})
            slices.append({"z": z, "timestamp": (t0 + timedelta(seconds=60 * z)).isoformat(), "tile": tile,
                           "tile_row": r, "tile_col": c, "file": f"M09_D01_tile{tile}.tif", "index": z,
                           "height": TILE[0], "width": TILE[1], "segment": 0, "seam": False, "excluded": False,
                           "exclude_reason": "", "label": ""})
    pd.DataFrame(slices).to_csv(out / "work" / "check" / "slices.csv", index=False)
    for name, st in stacks.items():
        np.save(out / "work" / "preview" / "thumbs" / name, np.stack(st))
    pd.DataFrame(index).to_csv(out / "work" / "preview" / "thumbs" / "index.csv", index=False)
    pd.DataFrame(stats).to_csv(out / "work" / "preview" / "stats.csv", index=False)


def config(tmp_path, out, **kf):
    return synth.write_config(
        tmp_path / "config.yaml", tmp_path, out, old_defaults=False,
        shading={"enabled": True, "every": 1, "prior_weight": 0.0}, patchgrid={"enabled": False},
        overlaps={"enabled": False}, refmask={"enabled": False}, refstats={"enabled": False},
        kfshading={"enabled": True, "window": 20, **kf})


@pytest.fixture(scope="module")
def drifting(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("kfshading")
    out = tmp / "out"
    write_run(out)
    cfg = config(tmp, out)
    assert shading.main(["--config", str(cfg)]) == 0
    assert kfshading.main(["--config", str(cfg)]) == 0
    return tmp, out, cfg


# ----- keyframes and interpolation --------------------------------------------------------------------------------

def test_windows_split_each_segment_evenly():
    sl = pd.DataFrame({"z": list(range(0, 1000)) + list(range(1000, 1450)), "segment": [0] * 1000 + [1] * 450})
    kf = kfshading.windows(sl, 300)
    assert kf["segment"].tolist() == [0, 0, 0, 1, 1]          # round(1000 / 300) = 3, round(450 / 300) = 2
    s0 = kf[kf["segment"] == 0]
    assert s0["z0"].tolist() == [0, 334, 667] and s0["z1"].tolist() == [333, 666, 999]
    assert s0["z"].tolist() == [166.5, 500.0, 833.0]
    assert kfshading.windows(sl, 5000)["segment"].tolist() == [0, 1]   # at least one per segment


def test_blend_weights_linear_between_keyframes_held_beyond():
    i, j, t = kfshading.blend_weights([10.0, 20.0, 40.0], [0, 10, 15, 20, 30, 40, 50])
    assert i.tolist() == [0, 0, 0, 1, 1, 1, 1] and j.tolist() == [1, 1, 1, 2, 2, 2, 2]
    assert np.allclose(t, [0, 0, 0.5, 0, 0.5, 1, 1])
    i, j, t = kfshading.blend_weights([7.0], [0, 7, 99])
    assert i.tolist() == j.tolist() == [0, 0, 0] and np.allclose(t, 0)


def _table_arrays(fields_by_z, shapes_by_z=None, grid=2, R=30000.0):
    """A keyframe table and arrays of one tile (segment 0, tile 0-0) with constant fields and shapes."""
    rows, coefs, sg, sc = [], [], [], []
    for k, (z, f) in enumerate(fields_by_z):
        rows.append({"row": k, "segment": 0, "tile": "0-0", "k": k, "z": z, "z0": int(z) - 1, "z1": int(z) + 1,
                     "field_slices": 10, "has_field": f is not None, "shape_slices": 10,
                     "has_shape": shapes_by_z is not None})
        coefs.append([np.log(f) if f is not None else np.nan] + [0.0] * 5)
        g, c = shapes_by_z[k] if shapes_by_z is not None else (1.0, 0.0)
        sg.append(np.full((grid, grid), g))
        sc.append(np.full((grid, grid), c))
    arrays = {"coef": np.array(coefs), "thumb_shape": np.array([(TH, TW)] * len(rows)), "sg": np.array(sg),
              "sc": np.array(sc), "degree": 2, "max_gain": 1.5, "R": R, "grid": grid}
    return pd.DataFrame(rows), arrays


def test_keyframes_interpolate_fields_and_shapes_and_fall_back():
    table, arrays = _table_arrays([(10.0, 1.02), (30.0, 0.98), (50.0, None)],
                                  [(1.01, 50.0), (0.99, -50.0), (1.0, 0.0)])
    base = {(0, "0-0"): np.full((TH, TW), 1.1, np.float32), (0, "0-1"): np.full((TH, TW), 0.9, np.float32)}
    kf = kfshading.from_arrays(table, arrays, base, {(0, "0-1"): (np.full((2, 2), 1.05), np.zeros((2, 2)))})
    assert np.allclose(kf.field(0, 0, "0-0"), 1.02) and np.allclose(kf.field(20, 0, "0-0"), 1.0)
    assert np.allclose(kf.field(45, 0, "0-0"), 0.98)       # the keyframe at 50 has no field: held from 30
    sg, sc = kf.shape(20, 0, "0-0")
    assert np.allclose(sg, 1.0) and np.allclose(sc, 0.0)
    sg, sc = kf.shape(40, 0, "0-0")                         # between the shapes at 30 and 50
    assert np.allclose(sg, 0.995) and np.allclose(sc, -25.0)
    assert np.allclose(kf.field(20, 0, "0-1"), 0.9)        # no keyframes: the segment's own
    assert np.allclose(kf.shape(20, 0, "0-1")[0], 1.05)
    assert kf.field(20, 1, "0-0") is None and kf.shape(20, 1, "0-0") is None
    # vectorised at points equals the arrays
    z = np.array([0.0, 20.0, 45.0])
    x, y = np.full(3, 100.0), np.full(3, 200.0)
    assert np.allclose(kf.field_at(z, 0, "0-0", x, y, TILE), [1.02, 1.0, 0.98])
    g, c = kf.shape_at(np.array([40.0]), 0, "0-0", np.array([5.0]), np.array([5.0]), *TILE)
    assert np.allclose(g, 0.995) and np.allclose(c, -25.0)


def test_carry_gives_the_relation_on_the_keyframed_values():
    """A bin's relation v_a ~ gain v_b + offset on the segment's flat-field, carried to u = sg (v' - R) + R + sc with
    v' = v f_segment / f_keyframed, equals the line through pairs computed on u directly."""
    R = 30000.0
    table, arrays = _table_arrays([(10.0, 1.02), (30.0, 1.02)], [(1.01, 40.0), (1.01, 40.0)], R=R)
    t2, a2 = _table_arrays([(10.0, 0.99), (30.0, 0.99)], [(0.98, -30.0), (0.98, -30.0)], R=R)
    t2["tile"] = "0-1"
    table = pd.concat([table, t2.assign(row=t2["row"] + 2)], ignore_index=True)
    arrays = {**arrays, **{k: np.concatenate([arrays[k], a2[k]]) for k in ("coef", "thumb_shape", "sg", "sc")}}
    base = {(0, "0-0"): np.full((TH, TW), 1.0, np.float32), (0, "0-1"): np.full((TH, TW), 1.05, np.float32)}
    kf = kfshading.from_arrays(table, arrays, base, {})
    vb = np.linspace(28000, 33000, 50)
    va = 1.03 * vb - 500.0                                   # on the segment's flat-field
    bins = pd.DataFrame({"z": [20], "segment": [0], "a": ["0-0"], "b": ["0-1"], "pa": [0], "pb": [0], "gain": [1.03],
                         "offset": [-500.0], "n": [50], "cnr": [20.0], "centre": [np.median(vb)], "xa": [300.0],
                         "ya": [400.0], "xb": [600.0], "yb": [500.0], "ha": [TILE[0]], "wa": [TILE[1]],
                         "hb": [TILE[0]], "wb": [TILE[1]]})
    out = kfshading.carry(bins, kf, base, shapes=True)
    ua = 1.01 * (va * 1.0 / 1.02 - R) + R + 40.0
    ub = 0.98 * (vb * 1.05 / 0.99 - R) + R - 30.0
    g, o = np.polyfit(ub, ua, 1)
    # fields are float32, as render applies them: agreement to their precision
    assert out["gain"].iloc[0] == pytest.approx(g, rel=1e-6) and out["offset"].iloc[0] == pytest.approx(o, abs=0.05)
    assert out["centre"].iloc[0] == pytest.approx(0.98 * (np.median(vb) * 1.05 / 0.99 - R) + R - 30.0, abs=0.05)
    plain = kfshading.carry(bins, kf, base, shapes=False)
    assert plain["gain"].iloc[0] == pytest.approx((1.0 / 1.02) * 1.03 / (1.05 / 0.99), rel=1e-6)   # r_a gain / r_b


# ----- estimation on a drifting shading ---------------------------------------------------------------------------

def test_keyframes_follow_a_shading_that_drifts_within_the_segment(drifting):
    tmp, out, cfg_path = drifting
    cfg = load_config(cfg_path)
    kf, R = kfshading.load(cfg)
    assert R is None                                          # patchgrid off: fields only
    info = json.loads((out / "work" / "kfshading" / "keyframes.json").read_text())
    zs = sorted({k["z"] for k in info["keyframes"]})
    assert zs == [9.5, 29.5, 49.5] and info["settings"]["window"] == 20
    assert all(k["field_slices"] == 20 and k["has_field"] for k in info["keyframes"])
    seg = shading.load(cfg)[(0, "0-0")]
    for z in (0, 9, 30, 50, 59):
        want = true_field(z if z not in (0, 59) else (9.5 if z == 0 else 49.5), "0-0")   # held beyond the ends
        got = kf.field(z, 0, "0-0")
        assert np.abs(got / got.mean() - want).max() < 0.015, z
    # between keyframes: linear, as render's InterpolatedShading
    mid = kf.field(19.5, 0, "0-0")
    assert np.allclose(mid, 0.5 * (kf.field(9.5, 0, "0-0") + kf.field(29.5, 0, "0-0")), atol=1e-6)
    # the one field per segment misses the drift at the segment's ends; the keyframes do not
    for z in (9.5, 49.5):
        want = true_field(z, "0-0")
        assert np.abs(seg / seg.mean() - want).max() > 0.03
    # the tile without drift: every keyframe as the segment's field
    for z in (9.5, 29.5, 49.5):
        f = kf.field(z, 0, "0-1")
        assert np.abs(f / f.mean() - true_field(z, "0-1")).max() < 0.015
    assert (out / "qc" / "kfshading.png").exists()


def test_off_by_default_and_settings_checked(tmp_path):
    cfg = load_config(synth.write_config(tmp_path / "c.yaml", tmp_path, tmp_path / "out", old_defaults=False))
    assert cfg["kfshading"]["enabled"] is False
    assert kfshading.digest(cfg) is None and kfshading.load(cfg) == (None, None)
    on = load_config(synth.write_config(tmp_path / "d.yaml", tmp_path, tmp_path / "out", old_defaults=False,
                                        kfshading={"enabled": True}, shading={"enabled": False}))
    with pytest.raises(ValueError, match="shading.enabled"):
        kfshading.check_settings(on)
    both = load_config(synth.write_config(tmp_path / "e.yaml", tmp_path, tmp_path / "out", old_defaults=False,
                                          kfshading={"enabled": True}, patchsolve={"enabled": True}))
    with pytest.raises(ValueError, match="cannot both"):
        kfshading.check_settings(both)
    with pytest.raises(FileNotFoundError, match="kfshading step"):
        kfshading.load(load_config(synth.write_config(tmp_path / "f.yaml", tmp_path, tmp_path / "out",
                                                      old_defaults=False, kfshading={"enabled": True})))
    assert kfshading.digest(load_config(tmp_path / "f.yaml")) == "missing"


def drifting_maps():
    """test_patchsolve's true maps, with tile 0-0's map in layout 0 also changing along y as the slices go on (up to
    800 raw at its top and bottom edges): a within-tile shape that drifts and that the seam with 0-1 sees."""
    from test_patchsolve import GRID, N0, truth_maps
    maps = truth_maps()
    yy = np.linspace(-1, 1, GRID)[:, None] * np.ones((1, GRID))
    for (z, t), (G, C) in list(maps.items()):
        if z < N0 and t == "0-0":
            maps[(z, t)] = (G, C + 800.0 * (z / N0) * yy)
    return maps


@pytest.fixture(scope="module")
def shaped(tmp_path_factory):
    from test_patchsolve import GRID, write_run as patch_run
    tmp = tmp_path_factory.mktemp("kfshapes")
    out = tmp / "out"
    patch_run(out, drifting_maps())
    cfg_path = synth.write_config(
        tmp / "c.yaml", tmp, out, old_defaults=False,
        overlaps={"enabled": True, "patch_grid": GRID, "patch_min_pairs": 20},
        patchgrid={"enabled": True, "every": 1}, shading={"enabled": True, "every": 1},
        refmask={"enabled": False}, refstats={"enabled": False},
        kfshading={"enabled": True, "window": 7, "shape_every": 1})
    assert shading.main(["--config", str(cfg_path)]) == 0     # tiles too small for a field: none (gain 1)
    assert patchgrid.main(["--config", str(cfg_path)]) == 0
    assert kfshading.main(["--config", str(cfg_path)]) == 0
    return tmp, out, cfg_path


def seam_spread(rel):
    """Per slice, the spread along the seam of the two tiles' difference at the bins' centres (a constant difference
    is the tile levels', which the balance sets): its median over the slices of layout 0."""
    r = rel[rel["z"] < 14].assign(d=lambda d: d["gain"] * d["centre"] + d["offset"] - d["centre"])
    return float(r.groupby("z")["d"].std().median())


def test_shapes_follow_a_within_tile_shape_that_drifts(shaped):
    tmp, out, cfg_path = shaped
    cfg = load_config(cfg_path)
    kf, R = kfshading.load(cfg)
    info = json.loads((out / "work" / "kfshading" / "keyframes.json").read_text())
    assert sorted({(k["segment"], k["z"]) for k in info["keyframes"]}) == [(0, 3.0), (0, 10.0), (1, 17.0), (1, 24.0)]
    assert all(k["has_shape"] and k["shape_slices"] == 7 for k in info["keyframes"])

    def tilt(z):
        """Along the seam: tile 0-0's shape at R (right column) minus 0-1's (left column), top row minus bottom."""
        sa, sb = kf.shape(z, 0, "0-0")[1][:, -1], kf.shape(z, 0, "0-1")[1][:, 0]
        d = sa - sb
        return float(d[0] - d[-1])
    # the true change of 0-0's map between the keyframes: 800 x (10 - 3) / 14 x (top -1 minus bottom +1) = -800
    assert tilt(10.0) - tilt(3.0) < -400.0
    assert abs(tilt(6.5) - (tilt(3.0) + tilt(10.0)) / 2) < 1e-6      # linear between keyframes
    shapes, R0 = patchgrid.load(cfg)
    one = float((shapes[(0, "0-0")][1][:, -1] - shapes[(0, "0-1")][1][:, 0])[[0, -1]] @ [1, -1])
    assert min(tilt(3.0), tilt(10.0)) < one < max(tilt(3.0), tilt(10.0))   # the segment's one shape: in between
    # the in-slice relations on the keyframed shapes match along the seam better than on patchgrid's
    rel_kf = kfshading.inslice_relations(cfg)
    rel_pg = patchgrid.shape_corrected(patchgrid.read_bins(cfg), shapes, R0)
    assert seam_spread(rel_kf) < 0.7 * seam_spread(rel_pg)
    assert list(rel_kf.columns) == ["z", "a", "b", "gain", "offset", "n", "gw", "centre"]
