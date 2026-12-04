"""Tests for pipeline.render against synthetic ground truth.

Earlier steps' outputs (check/slices.csv, stitch/tiles.csv, align/transforms.csv,
intensity/levels.csv) are written from the ground truth, so these tests don't depend on them.
"""

import json
import logging
import math
import re
import shutil
import sys
import types
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

import pipeline
import synth
from pipeline import destreak, omezarr, render, transforms

LO, HI = 26000, 41000
GAIN = {"0-1": 1.2, "1-0": 0.85}
# Tests compare renders with exact expectations written for feathering; seam tests set blend: seam.
SMALL = {"blend": "feather", "slab": 8, "chunk": [8, 32, 32], "shard_xy": 64, "num_scales": 3,
         "clahe": {"enabled": False}, "threads": 2}
N = 20


@pytest.fixture(scope="module")
def truth(tmp_path_factory):
    return synth.make_dataset(tmp_path_factory.mktemp("render") / "raw", n_slices=N, tile_shape=(96, 112),
                              overlap=(16, 20), tile_gain=GAIN, seed=3)


def _setup(path, truth, *, exclude=(), levels=True, shift=None, align=None, voxel=None, **sections):
    """Write ground-truth inputs and a config under ``path``; returns (config path, output_dir).

    truth: a synthetic dataset, or a list of (dataset, (x, y)) written as consecutive segments
      (z continues across them), each placed in the aligned frame at its drift + (x, y).
    exclude: z, or (z, tile), to mark excluded in slices.csv.
    shift: {tile: d} makes that tile's levels render d (fraction of the range) too dark.
    align: f(dx, dy) -> montage -> aligned matrix for slice drift (dx, dy); default translation.
    voxel: (x, y, z) nm to record in check/files.csv (no files.csv if None).
    """
    out = path / "out"
    for d in ("check", "stitch", "align", "intensity"):
        (out / "work" / d).mkdir(parents=True, exist_ok=True)
    align = align or transforms.translation
    parts = truth if isinstance(truth, list) else [(truth, (0, 0))]
    rows, stitch, aligned, z0 = [], [], [], 0
    for seg, (t, off) in enumerate(parts):
        th, tw = t.tile_shape
        for name, zs in t.files.items():
            r, c = map(int, re.search(r"tile(\d+)-(\d+)", name).groups())
            tile = f"{r}-{c}"
            for i, zl in enumerate(zs):
                z = z0 + zl
                ex = z in exclude or (z, tile) in exclude
                rows.append({"z": z, "timestamp": t.timestamps[zl].isoformat(), "tile": tile,
                             "tile_row": r, "tile_col": c, "file": name, "index": i, "height": th, "width": tw,
                             "segment": seg, "seam": zl == 0, "excluded": ex,
                             "exclude_reason": "test" if ex else "",
                             "label": synth.LABEL.format(ts=t.timestamps[zl], r=r, c=c)})
                stitch.append(({"z": z, "tile": tile, "segment": seg},
                               transforms.translation(*t.tile_origin[tile])))
        aligned += [({"z": z0 + zl, "timestamp": ts.isoformat()}, align(*(t.drift[zl] + off)))
                    for zl, ts in enumerate(t.timestamps)]
        z0 += len(t.timestamps)
    sl = pd.DataFrame(rows).sort_values(["z", "tile"])
    sl.to_csv(out / "work" / "check" / "slices.csv", index=False)
    transforms.to_frame(stitch).to_csv(out / "work" / "stitch" / "tiles.csv", index=False)
    transforms.to_frame(aligned).to_csv(out / "work" / "align" / "transforms.csv", index=False)
    if levels:
        span = np.array([GAIN.get(t, 1.0) * (HI - LO) for t in sl["tile"]])
        lo = LO + span * np.array([(shift or {}).get(t, 0.0) for t in sl["tile"]])
        sl[["z", "tile"]].assign(lo=lo, hi=lo + span).to_csv(out / "work" / "intensity" / "levels.csv", index=False)
    if voxel:
        pd.DataFrame({"file": sorted(sl["file"].unique()), "voxel_x_nm": voxel[0], "voxel_y_nm": voxel[1],
                      "voxel_z_nm": voxel[2]}).to_csv(out / "work" / "check" / "files.csv", index=False)
    cfg = synth.write_config(path / "config.yaml", parts[0][0].raw_dir, out,
                             render={**SMALL, **sections.pop("render", {})}, **sections)
    return cfg, out


def _render(cfg, *extra):
    assert render.main(["init", "--config", str(cfg), *extra]) == 0
    assert render.main(["run", "--config", str(cfg), *extra]) == 0


def _read(out):
    return omezarr.open_scale(out / "synthetic.ome.zarr", 0).read().result()


def _meta(out):
    return json.loads((out / "work" / "render" / "synthetic" / "render.json").read_text())


def _aligned(truth, zs):
    """Noise-free slices zs in the aligned frame, cropped to their union: ([0, 1] stack, coverage)."""
    H, W = truth.montage_shape
    d = truth.drift[list(zs)]
    o = d.min(axis=0)
    shape = (len(zs), H + d[:, 1].max() - o[1], W + d[:, 0].max() - o[0])
    img, cov = np.zeros(shape, np.float32), np.zeros(shape, bool)
    for i, z in enumerate(zs):
        dx, dy = truth.drift[z] - o
        img[i, dy:dy + H, dx:dx + W] = truth.montage(z)
        cov[i, dy:dy + H, dx:dx + W] = True
    return img, cov


def _corr(a, b):
    return np.corrcoef(np.ravel(a).astype(float), np.ravel(b).astype(float))[0, 1]


@pytest.fixture(scope="module")
def full(truth, tmp_path_factory):
    """Full-resolution render of all slices from ground-truth inputs, CLAHE off: (output_dir, s0)."""
    cfg, out = _setup(tmp_path_factory.mktemp("full"), truth)
    _render(cfg)
    return out, _read(out)


def test_render_matches_ground_truth(truth, full):
    out, vol = full
    img, cov = _aligned(truth, range(N))
    assert vol.shape == img.shape and vol.dtype == np.uint8
    assert not vol[~cov].any()                      # no data -> 0
    err = vol - 255.0 * img
    assert _corr(vol[cov], img[cov]) > 0.99
    assert np.abs(err[cov]).mean() < 3              # noise is 0.01 of the range = 2.5 levels
    # Per-tile levels undo the tile gains: no step across seams. Average the error over z in
    # montage coordinates, then per column (vertical seam) and per row (horizontal seam).
    H, W = truth.montage_shape
    mont = np.stack([err[z, dy:dy + H, dx:dx + W] for z, (dx, dy) in enumerate(truth.drift)])
    assert np.abs(mont.mean(axis=(0, 1))).max() < 1.5
    assert np.abs(mont.mean(axis=(0, 2))).max() < 1.5

    meta = _meta(out)
    assert meta["origin_xy"] == [0, 0] and meta["shape"] == list(vol.shape)
    assert meta["voxel_nm"] == [8.0, 8.0, 8.0] and meta["downsample"] == 1 and not meta["zcorrected"]
    assert meta["planes"] == [[[z, 1.0]] for z in range(N)]
    assert sorted(p.name for p in (out / "work" / "render" / "synthetic" / "done").iterdir()) == ["slab_000000", "slab_000001",
                                                                          "slab_000002"]
    root = out / "synthetic.ome.zarr"
    ome = json.loads((root / "zarr.json").read_text())["attributes"]["ome"]
    assert ome["version"] == "0.5"
    ds = ome["multiscales"][0]["datasets"]
    assert [d["path"] for d in ds] == ["s0", "s1", "s2"]
    assert ds[0]["coordinateTransformations"][0]["scale"] == [8.0, 8.0, 8.0]
    assert [a["name"] for a in ome["multiscales"][0]["axes"]] == ["z", "y", "x"]
    s0 = json.loads((root / "s0" / "zarr.json").read_text())
    assert s0["shape"] == list(vol.shape) and s0["data_type"] == "uint8"
    assert s0["chunk_grid"]["configuration"]["chunk_shape"] == [8, 64, 64]
    shard = s0["codecs"][0]
    assert shard["name"] == "sharding_indexed" and shard["configuration"]["chunk_shape"] == [8, 32, 32]
    assert "gzip" in [c["name"] for c in shard["configuration"]["codecs"]]
    s2 = json.loads((root / "s2" / "zarr.json").read_text())
    assert s2["shape"] == [math.ceil(v / 4) for v in vol.shape]


def test_segment_change_3x3_to_2x2(tmp_path):
    # An earlier 3x3 segment of smaller tiles, then a 2x2 one: tile IDs repeat across segments with
    # other shapes and origins, so every slice must use only its own tiles. Second frame offset (9, -4).
    raw = tmp_path / "raw"
    segs = [(synth.make_dataset(raw, n_slices=5, grid=(3, 3), tile_shape=(64, 72), overlap=(12, 14),
                                tile_gain=GAIN, start=datetime(2026, 9, 20, 10), seed=5), (0, 0)),
            (synth.make_dataset(raw, n_slices=5, tile_shape=(96, 112), overlap=(16, 20), tile_gain=GAIN,
                                start=datetime(2026, 9, 22, 10), seed=6), (9, -4))]
    cfg, out = _setup(tmp_path, segs)
    _render(cfg)
    vol, origin = _read(out), _meta(out)["origin_xy"]
    planes = [(t, zl, t.drift[zl] + off - origin) for t, off in segs for zl in range(len(t.timestamps))]
    assert len(vol) == len(planes)
    assert vol.shape[1:] == (max(d[1] + t.montage_shape[0] for t, _, d in planes),
                             max(d[0] + t.montage_shape[1] for t, _, d in planes))
    for k, (t, zl, (dx, dy)) in enumerate(planes):
        H, W = t.montage_shape
        exp, cov = np.zeros(vol.shape[1:]), np.zeros(vol.shape[1:], bool)
        exp[dy:dy + H, dx:dx + W], cov[dy:dy + H, dx:dx + W] = 255 * t.montage(zl), True
        assert not vol[k][~cov].any()
        assert _corr(vol[k][cov], exp[cov]) > 0.99 and np.abs(vol[k][cov] - exp[cov]).mean() < 3


def test_excluded_tile_leaves_only_its_own_area_empty(truth, tmp_path):
    # Tile 1-1 excluded at z=2 only: its overlaps still come from the other tiles, the rest is no data.
    zs = list(range(4))
    cfg, out = _setup(tmp_path, truth, exclude=[(2, "1-1")], selection={"z_end": zs[-1]})
    _render(cfg)
    vol = _read(out)
    img, cov = _aligned(truth, zs)
    (dx, dy), (th, tw) = truth.drift[2] - truth.drift[zs].min(axis=0), truth.tile_shape
    H, W = truth.montage_shape
    cov[2, dy + th:dy + H, dx + tw:dx + W] = False      # right of tile 1-0 and below tile 0-1
    assert not vol[~cov].any()
    assert _corr(vol[cov], img[cov]) > 0.99 and np.abs(vol[cov] - 255.0 * img[cov]).mean() < 3


@pytest.mark.parametrize("f", [2, 3])    # f = 3 also checks the direction of the block alignment
def test_downsample_matches_block_means(truth, full, tmp_path, f):
    # z=5 excluded: groups are by position in the selected list, e.g. plane 2 = mean(z4, z6) at f = 2.
    cfg, out = _setup(tmp_path, truth, exclude=(5,), voxel=(8.0, 8.0, 10.0), render={"downsample": f})
    _render(cfg)
    vol, meta = _read(out), _meta(out)
    zs = [z for z in range(N) if z != 5]
    groups = [zs[i:i + f] for i in range(0, len(zs), f)]
    assert meta["planes"] == [[[z, 1 / len(g)] for z in g] for g in groups]
    ox, oy = meta["origin_xy"]
    assert [ox, oy] == truth.drift[zs].min(axis=0).tolist()
    img, cov = _aligned(truth, zs)
    _, h, w = img.shape
    assert vol.shape == (len(groups), math.ceil(h / f), math.ceil(w / f))
    pad = ((0, 0), (0, -h % f), (0, -w % f))
    # The same noisy data at f=1 (full render, origin 0) on this canvas.
    f1 = np.pad(full[1][zs, oy:oy + h, ox:ox + w].astype(float), pad)
    img, cov = np.pad(img, pad), np.pad(cov, pad)
    for k, g in enumerate(groups):
        idx = [zs.index(z) for z in g]
        blocks = (len(g), vol.shape[1], f, vol.shape[2], f)
        c = cov[idx].reshape(blocks)
        full_b, none_b = c.all(axis=(2, 4)), ~c.any(axis=(2, 4))
        assert not vol[k][none_b.all(axis=0)].any()
        # Blocks every slice covers fully or not at all: the mean over the slices that have data.
        ok = (full_b | none_b).all(axis=0) & full_b.any(axis=0)
        exp = (f1[idx] * cov[idx]).reshape(blocks).sum(axis=(0, 2, 4)) / c.sum(axis=(0, 2, 4)).clip(1)
        assert np.abs(vol[k][ok] - exp[ok]).max() <= 1.0
        truth_k = 255 * img[idx].reshape(blocks).mean(axis=(0, 2, 4))
        inner = full_b.all(axis=0)
        assert _corr(vol[k][inner], truth_k[inner]) > 0.995
        assert np.abs(vol[k][inner] - truth_k[inner]).mean() < 1.5
    ds = json.loads((out / "synthetic.ome.zarr" / "zarr.json").read_text())
    scale = ds["attributes"]["ome"]["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"]
    assert scale == [10.0 * f, 8.0 * f, 8.0 * f]    # (z, y, x) = voxel from files.csv x f


@pytest.mark.parametrize("bbox, pad", [([30, 20, 150, 131], 0), ([-10, 20, 150, 131], 10)])
def test_bbox_crop_equals_full_render(truth, full, tmp_path, bbox, pad):
    cfg, out = _setup(tmp_path, truth, render={"bbox": bbox})
    _render(cfg)
    vol = _read(out)
    assert vol.shape == (N, bbox[3] - bbox[1], bbox[2] - bbox[0])
    assert _meta(out)["origin_xy"] == bbox[:2]
    assert not vol[:, :, :pad].any()                # left of the data: no data
    np.testing.assert_array_equal(vol[:, :, pad:], full[1][:, bbox[1]:bbox[3], bbox[0] + pad:bbox[2]])


def test_rotate_180_turns_every_plane(truth, full, tmp_path):
    """rotate_deg 180: each plane rotated about the canvas centre (both axes reversed, not one)."""
    cfg, out = _setup(tmp_path, truth, render={"rotate_deg": 180})
    _render(cfg)
    vol = _read(out)
    np.testing.assert_array_equal(vol, full[1][:, ::-1, ::-1])
    assert _meta(out)["settings"]["rotate_deg"] == 180 and "rotate_deg" not in _meta(full[0])["settings"]
    with pytest.raises(ValueError, match="0 or 180"):
        render._settings({"render": {**render.DEFAULTS["render"], "rotate_deg": 90}, "name": "x"})


def test_feathering_ramps_across_overlap(truth, tmp_path):
    # Tile 0-1 renders 0.1 of the range (25.5 levels) too dark. Across its 20 px overlap with tile
    # 0-0 the error must ramp linearly: weights are distances to each tile's edge (< blend_px).
    zs = list(range(4))
    cfg, out = _setup(tmp_path, truth, selection={"z_end": zs[-1]}, shift={"0-1": 0.1})
    _render(cfg)
    vol = _read(out)
    img, _ = _aligned(truth, zs)
    tw = truth.tile_shape[1]
    x1, y1 = truth.tile_origin["0-1"][0], truth.tile_origin["1-0"][1]   # rows < y1: tiles 0-0, 0-1 only
    errs = []
    for i, (dx, dy) in enumerate(truth.drift[zs] - truth.drift[zs].min(axis=0)):
        win = (i, slice(dy, dy + y1), slice(dx + x1, dx + tw))
        errs.append(np.where(img[win] > 0.15, vol[win] - 255.0 * img[win], np.nan))   # no clipping at 0
    profile = np.nanmean(np.concatenate(errs), axis=0)
    j = np.arange(tw - x1)
    np.testing.assert_allclose(profile, -25.5 * (j + 0.5) / (tw - x1), atol=1.5)


def test_plane_sources():
    assert render.plane_sources([0, 1, 3, 4, 7], 2) == [[(0, .5), (1, .5)], [(3, .5), (4, .5)], [(7, 1.0)]]
    assert render.plane_sources([0, 1, 3], 1) == [[(0, 1.0)], [(1, 1.0)], [(3, 1.0)]]   # a plane is a slice


def test_removed_slice_thickness_step_is_refused_not_ignored(truth, tmp_path, caplog):
    """The zcorrect step is no longer part of the pipeline (dev/2026-11_zstep_correction/zcorrect_step). A
    config that switches it on is refused by init, even with positions from an earlier run on disk; switched
    off it changes nothing; and render.append refuses a volume whose render.json says it was z-corrected."""
    cfg, out = _append(tmp_path, truth, 11, zcorrect={"enabled": True})
    (out / "work" / "zcorrect").mkdir(parents=True)
    pd.DataFrame({"z": range(N), "position_nm": 8.0 * np.arange(N)}).to_csv(
        out / "work" / "zcorrect" / "positions.csv", index=False)
    with pytest.raises(ValueError, match="zcorrect step was removed from the pipeline"):
        render.main(["init", "--config", str(cfg)])
    assert not (out / "synthetic.ome.zarr").exists()
    cfg, out = _append(tmp_path, truth, 11, zcorrect={"enabled": False})     # as existing dataset configs say
    _render(cfg)
    meta, vol = _meta(out), _read(out)
    assert meta["zcorrected"] is False and meta["planes"] == [[[z, 1.0]] for z in range(12)]
    cfg, _ = _append(tmp_path, truth, 11)                                    # the section deleted: the same plan
    assert render.main(["init", "--config", str(cfg)]) == 0 and _meta(out) == meta
    # a volume made while the step existed: its planes interpolate between slices, so nothing is appended
    path = out / "work" / "render" / "synthetic" / "render.json"
    path.write_text(json.dumps({**meta, "zcorrected": True}))
    cfg, _ = _append(tmp_path, truth, N - 1)
    with caplog.at_level(logging.ERROR):
        assert render.main(["init", "--config", str(cfg)]) == 1
    assert "slice-thickness correction" in caplog.text
    assert _meta(out)["shape"] == meta["shape"]
    np.testing.assert_array_equal(_read(out), vol)


def test_plan_digest_is_the_one_from_before_zcorrect_was_removed(full):
    """render.json keeps ``"zcorrected": false`` although render no longer applies a slice-thickness correction
    (the step was removed on 26 Nov 2026): the key is part of the plan's digest, and init compares that digest
    with the one in an existing volume's render.json. The value below is the digest the code gave for this
    synthetic plan before the removal, so a volume made then still counts as unchanged. It changes only when
    the synthetic data or ``_setup`` change: then take the new value, after checking that nothing else did."""
    meta = _meta(full[0])
    assert meta["zcorrected"] is False
    assert meta["digest"] == "64415a8595dccd699a843bbef5aa7473134a2a7e72beee9e1dc06edc12935bd8"


def test_patchsolve_off_leaves_the_plan_digest_and_on_applies_each_tile_slices_map(truth, full, tmp_path):
    """patchsolve off, whatever its other settings: the plan and its digest are those of before the step existed.
    On: render applies each (z, tile)'s own map (patchsolve's maps.npz) before the window, so a map that raises one
    tile slice's values changes that tile in that plane only, by the change over the window's width."""
    from pipeline import patchsolve
    cfg, out = _setup(tmp_path / "off", truth, patchsolve={"enabled": False, "prior": 0.5, "output": "x"})
    meta, _ = render.plan_meta(render_cfg(cfg))
    assert "patchsolve" not in meta and meta["digest"] == _meta(full[0])["digest"]

    cfg, out = _setup(tmp_path / "on", truth, patchsolve={"enabled": True})
    sl = pd.read_csv(out / "work" / "check" / "slices.csv", dtype={"tile": str})
    n = len(sl)
    sg, sc = np.ones((n, 2, 2)), np.zeros((n, 2, 2))
    hit = int(np.flatnonzero((sl["z"] == 3).to_numpy() & (sl["tile"] == "0-1").to_numpy())[0])
    sc[hit] = 1500.0
    (out / "work" / "patchsolve").mkdir(parents=True)
    np.savez(out / "work" / "patchsolve" / "maps.npz", z=sl["z"].to_numpy(), tile=sl["tile"].to_numpy(str), sg=sg,
             sc=sc, g=np.ones(n), o=np.zeros(n), R=np.float64(30000.0), grid=np.int64(2))
    _render(cfg)
    assert _meta(out)["patchsolve"] == patchsolve.digest(render_cfg(cfg))
    diff = _read(out).astype(int) - full[1].astype(int)
    others = np.delete(diff, 3, axis=0)
    assert np.abs(others).max() <= 1
    changed = diff[3][diff[3] > 2]
    expect = 1500.0 * 255 / (GAIN["0-1"] * (HI - LO))
    assert changed.size > 500 and abs(np.median(changed) - expect) < 2


def test_layoutrel_off_leaves_the_plan_digest_and_on_applies_the_composed_shape(truth, full, tmp_path):
    """layoutrel off, whatever its other settings: the plan and its digest are those of before the step existed. On:
    render applies the tile position's shape with the layout relation composed in (scaled to mean change 0 over the
    tile), so a relation raising the left half of a tile and lowering its right half does that in every plane."""
    from pipeline import layoutrel, patchgrid
    cfg, out = _setup(tmp_path / "off", truth, layoutrel={"enabled": False, "pairs": 3, "output": "x"})
    meta, _ = render.plan_meta(render_cfg(cfg))
    assert "layoutrel" not in meta and meta["digest"] == _meta(full[0])["digest"]

    cfg, out = _setup(tmp_path / "on", truth, patchgrid={"enabled": True}, layoutrel={"enabled": True})
    shapes = {(0, t): patchgrid.identity(2) for t in ("0-0", "0-1", "1-0", "1-1")}
    patchgrid.write_shapes(out / "work" / "patchgrid" / "shapes.npz", shapes, 30000.0, 2)
    C = np.array([[1500.0, -1500.0], [1500.0, -1500.0]])
    (out / "work" / "layoutrel").mkdir(parents=True)
    np.savez(out / "work" / "layoutrel" / "relations.npz", segment=np.array([0]), tile=np.array(["0-1"]),
             G=np.ones((1, 2, 2)), C=C[None], R=np.float64(30000.0), grid=np.int64(2))
    _render(cfg)
    meta = _meta(out)
    assert meta["layoutrel"] == layoutrel.digest(render_cfg(cfg)) and meta["patchgrid"] == patchgrid.digest(render_cfg(cfg))
    diff = _read(out).astype(int) - full[1].astype(int)
    expect = 1500.0 * 255 / (GAIN["0-1"] * (HI - LO))
    up, down = diff[diff > 2], diff[diff < -2]
    assert up.size > 500 and down.size > 500
    # bilinear between the patch centres: the full change in the outer quarters, a ramp between them
    assert abs(np.percentile(up, 90) - expect) < 3 and abs(np.percentile(down, 10) + expect) < 3
    # every plane alike (a relation holds for the whole layout)
    per_plane = [(d > 2).sum() for d in diff]
    assert min(per_plane) > 0.5 * max(per_plane)


def render_cfg(path):
    from pipeline.config import load_config
    return load_config(path)


def test_tasks_markers_and_reinit(truth, full, tmp_path):
    ref = full[1]
    cfg, out = _setup(tmp_path, truth)
    args = ["--config", str(cfg)]
    assert render.main(["init", *args]) == 0
    assert render.main(["run", *args, "--task-id", "1", "--num-tasks", "2"]) == 0
    done = out / "work" / "render" / "synthetic" / "done"
    assert [p.name for p in done.iterdir()] == ["slab_000001"]
    assert render.main(["run", *args, "--task-id", "0", "--num-tasks", "2"]) == 0
    np.testing.assert_array_equal(_read(out), ref)

    # Finished slabs are skipped: blank slab 0 behind the marker's back, re-run, still blank.
    arr = omezarr.open_scale(out / "synthetic.ome.zarr", 0)
    arr[0:8].write(np.zeros((8, *ref.shape[1:]), np.uint8)).result()
    assert render.main(["run", *args]) == 0
    assert not _read(out)[0:8].any()
    (done / "slab_000000").unlink()
    assert render.main(["run", *args]) == 0
    np.testing.assert_array_equal(_read(out), ref)
    # A marker from another plan (e.g. a task that outlived init --overwrite) does not count.
    arr[8:16].write(np.zeros((8, *ref.shape[1:]), np.uint8)).result()
    (done / "slab_000001").write_text("digest of an older plan\n")
    assert render.main(["run", *args]) == 0
    np.testing.assert_array_equal(_read(out), ref)

    # init with unchanged inputs keeps the volume; changed settings need --overwrite.
    assert render.main(["init", *args]) == 0
    np.testing.assert_array_equal(_read(out), ref)
    cfg, _ = _setup(tmp_path, truth, render={"blend_px": 64})
    assert render.main(["init", *args]) == 1
    np.testing.assert_array_equal(_read(out), ref)
    assert render.main(["init", *args, "--overwrite"]) == 0
    assert not done.exists() and not _read(out).any()
    # The volume deleted by hand: changed settings start a new one without --overwrite.
    shutil.rmtree(out / "synthetic.ome.zarr")
    cfg, _ = _setup(tmp_path, truth, render={"blend_px": 32})
    assert render.main(["init", *args]) == 0
    assert (out / "synthetic.ome.zarr" / "zarr.json").exists()


def test_clahe_keeps_no_data_zero(truth, tmp_path):
    zs = list(range(8))
    cfg, out = _setup(tmp_path, truth, selection={"z_end": zs[-1]},
                      render={"clahe": {"enabled": True, "tile_px": 64}})
    _render(cfg)
    vol = _read(out)
    img, cov = _aligned(truth, zs)
    assert vol.shape == img.shape
    assert not vol[~cov].any()
    assert (vol[cov] > 0).mean() > 0.99
    assert _corr(vol[cov], img[cov]) > 0.8
    assert np.abs(vol[cov] - 255.0 * img[cov]).mean() > 3   # CLAHE changed the contrast


def test_clahe_ignores_no_data():
    # Next to no data, CLAHE must equalise as if the zeros were not there: the data's edge moves with
    # the drift, so any dependence on it flickers in z.
    rng = np.random.default_rng(0)
    img = ndimage.gaussian_filter(rng.standard_normal((256, 512)), 3)
    img = np.clip(128 + 40 * img / img.std(), 1, 255).astype(np.uint8)
    valid = np.ones(img.shape, bool)
    ref = render._clahe(img.copy(), valid, 2.0, 128)
    np.testing.assert_array_equal(ref, cv2.createCLAHE(2.0, (4, 2)).apply(img))   # grid is (x, y)
    valid[:, :200] = False
    out = render._clahe(np.where(valid, img, 0).astype(np.uint8), valid, 2.0, 128)   # no data is 0
    assert not out[~valid].any()
    edge = np.s_[:, 200:256]                        # rest of the CLAHE tile column holding the edge
    assert np.abs(out[edge].astype(float) - ref[edge]).mean() < 1.5    # zeros left in: ~10 levels


REAL_DESTREAK = dict(__import__("pipeline.destreak", fromlist=["DEFAULTS"]).DEFAULTS["destreak"])


def test_destreak_applied_per_tile(truth, tmp_path, monkeypatch):
    calls = []

    def destreak_from_cfg(img, cfg):
        calls.append(img.shape)
        return img.astype(np.float32) - cfg["destreak"]["offset"]

    fake = types.ModuleType("pipeline.destreak")
    fake.DEFAULTS = {"destreak": {"enabled": False, "offset": 1500.0}}
    fake.destreak_from_cfg = destreak_from_cfg
    monkeypatch.setitem(sys.modules, "pipeline.destreak", fake)
    monkeypatch.setattr(pipeline, "destreak", fake, raising=False)
    zs = list(range(4))
    cfg, out = _setup(tmp_path, truth, selection={"z_end": zs[-1]}, destreak={"enabled": True})
    _render(cfg)
    # the fake module's defaults, the section as the config resolves it (every key of the real step, the test
    # config's stated values over them), without mode
    stated = {**REAL_DESTREAK, **synth.OLD_DEFAULTS["destreak"]}
    stated.pop("mode")
    assert _meta(out)["destreak"] == {**stated, "enabled": True, "offset": 1500.0}
    assert calls == [truth.tile_shape] * (4 * len(zs))
    vol = _read(out)
    img, cov = _aligned(truth, zs)
    ok = cov & (img > 0.2)                          # where the offset doesn't clip at 0
    # 1500 counts = 0.1 of the (gain-scaled) range: about -25 levels.
    assert -31 < np.median(vol[ok] - 255.0 * img[ok]) < -20


def _striped_with_reference(path, n=3):
    """A dataset with curtains and, under raw/Backscatter/, the same scans from a detector without them
    (other contrast and offset, 3x the noise), named as EsB files: (dataset with curtains, destreak section)."""
    shape = dict(n_slices=n, tile_shape=(256, 288), overlap=(48, 56), tile_gain=GAIN, seed=3)
    t = synth.make_dataset(path / "raw", streaks=0.04, **shape)
    ref = synth.make_dataset(path / "ref", lo=12000, hi=20000, noise=0.03, **shape)
    (t.raw_dir / "Backscatter").mkdir()
    for name in ref.files:
        (ref.raw_dir / name).rename(t.raw_dir / "Backscatter" / re.sub(r"^(M\d\d_D\d\d)", r"\1_EsB", name))
    section = {"enabled": True, "reference_from": r"^(.*/)?(M\d\d_D\d\d)(.*)$",
               "reference_to": r"\1Backscatter/\2_EsB\3", "levels": 5, "stripe_px": 64}
    return t, section


def test_destreak_swaps_stripes_from_a_reference_detector(tmp_path):
    t, section = _striped_with_reference(tmp_path)
    zs = list(range(3))
    cfg0, out0 = _setup(tmp_path / "plain", t, selection={"z_end": zs[-1]})
    _render(cfg0)
    cfg1, out1 = _setup(tmp_path / "swap", t, selection={"z_end": zs[-1]}, destreak=section)
    _render(cfg1)
    assert _meta(out1)["destreak"]["reference_to"] == section["reference_to"]
    img, cov = _aligned(t, zs)
    v0, v1 = _read(out0).astype(float), _read(out1).astype(float)
    full = cov.all(axis=0)
    ys, xs = np.where(full)
    box = np.s_[ys.min() + 8:ys.max() - 8, xs.min() + 8:xs.max() - 8]
    for k in range(len(zs)):
        exp = 255.0 * img[k][box]
        before = destreak.stripe_amplitude(v0[k][box] - exp)
        after = destreak.stripe_amplitude(v1[k][box] - exp)
        assert after < 0.4 * before, f"plane {k}: stripe amplitude {after:.2f} vs {before:.2f} without"
        assert _corr(v1[k][box], exp) > _corr(v0[k][box], exp)


def test_render_init_refuses_missing_reference_files(tmp_path):
    t, section = _striped_with_reference(tmp_path, n=2)
    missing = sorted((t.raw_dir / "Backscatter").glob("*tile0-1*"))[0]
    missing.unlink()
    cfg, _ = _setup(tmp_path / "swap", t, selection={"z_end": 1}, destreak=section)
    with pytest.raises(ValueError, match="reference files missing"):
        render.main(["init", "--config", str(cfg)])


def test_missing_levels_fall_back_to_percentiles(truth, tmp_path, caplog):
    zs = list(range(4))
    cfg, out = _setup(tmp_path, truth, levels=False, selection={"z_end": zs[-1]})
    with caplog.at_level(logging.WARNING, logger="pipeline.render"):
        _render(cfg)
    assert "p0.5/p99.5" in caplog.text
    vol = _read(out)
    img, cov = _aligned(truth, zs)
    assert not vol[~cov].any() and _corr(vol[cov], img[cov]) > 0.97


@pytest.mark.parametrize("integer_shifts", [True, False])
def test_half_pixel_shifts(truth, tmp_path, integer_shifts):
    zs = list(range(4))
    cfg, out = _setup(tmp_path, truth, selection={"z_end": zs[-1]}, render={"integer_shifts": integer_shifts},
                      align=lambda dx, dy: transforms.translation(dx + 0.5, dy + 0.5))
    _render(cfg)
    vol, meta = _read(out), _meta(out)
    img, cov = _aligned(truth, zs)
    o = truth.drift[zs].min(axis=0)
    if integer_shifts:
        # Every x.5 rounds up the same way, so slices stay registered and nothing is interpolated.
        assert meta["origin_xy"] == (o + 1).tolist() and vol.shape == img.shape
    else:
        assert meta["origin_xy"] == o.tolist() and vol.shape == (len(zs), img.shape[1] + 1, img.shape[2] + 1)
        pad = ((0, 0), (0, 1), (0, 1))
        img = ndimage.shift(np.pad(img, pad), (0, 0.5, 0.5), order=1)
        cov = ndimage.binary_erosion(np.pad(cov, pad), np.ones((1, 3, 3)), iterations=2)
    assert _corr(vol[cov], img[cov]) > 0.99
    assert np.abs(vol[cov] - 255.0 * img[cov]).mean() < 3


def test_fractional_shift_far_from_canvas_origin(truth, tmp_path, caplog):
    # integer_shifts off, slice 1 moved by +0.1 px or by +15000.1 px: it must be interpolated the same
    # way in both. (A relative tolerance once took 15000.1 as whole there and pasted it rounded.)
    planes = []
    for far in (0, 15000):
        cfg, out = _setup(tmp_path / str(far), truth, selection={"z_end": 1}, render={"integer_shifts": False})
        tf = pd.read_csv(out / "work" / "align" / "transforms.csv")
        tf.loc[tf["z"] == 1, "tx"] += far + 0.1
        tf.to_csv(out / "work" / "align" / "transforms.csv", index=False)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="pipeline.render"):
            _render(cfg)
        assert ("check align/transforms.csv for outliers" in caplog.text) == bool(far)   # stray slice
        x = int(truth.drift[1][0]) + far - _meta(out)["origin_xy"][0]
        planes.append(_read(out)[1, :, x:x + truth.montage_shape[1] + 1])
    near, far = planes
    assert near.any()
    np.testing.assert_array_equal(near, far)


@pytest.mark.parametrize("f, blend", [(1, "feather"), (2, "feather"), (1, "cut")])
def test_rotated_alignment_uses_warp(truth, tmp_path, f, blend):
    theta, centre = 0.02, np.array([100.0, 90.0])
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    def align(dx, dy):
        return np.hstack([R, (centre + (dx, dy) - R @ centre)[:, None]])

    zs = list(range(4))
    cfg, out = _setup(tmp_path, truth, selection={"z_end": zs[-1]}, render={"downsample": f, "blend": blend},
                      align=align)
    _render(cfg)
    vol, meta = _read(out), _meta(out)
    ox, oy = meta["origin_xy"]
    shape = (vol.shape[1] * f, vol.shape[2] * f)
    exp, cov = [], []
    for z in zs:
        # canvas px -> montage px, as scipy's (row, col) matrix and offset
        inv = transforms.compose(transforms.invert(align(*truth.drift[z])), transforms.translation(ox, oy))
        mat, off = inv[::-1, 1::-1], inv[::-1, 2]
        exp.append(ndimage.affine_transform(truth.montage(z), mat, off, output_shape=shape, order=1))
        cov.append(ndimage.affine_transform(np.ones(truth.montage_shape), mat, off, output_shape=shape,
                                            order=0, cval=0) > 0)
    exp, cov = 255 * np.array(exp), ndimage.binary_erosion(np.array(cov), np.ones((1, 3, 3)), iterations=2)
    blocks = (len(vol), f, vol.shape[1], f, vol.shape[2], f)    # plane k = mean of f slices and f x f px
    exp, cov = exp.reshape(blocks).mean(axis=(1, 3, 5)), cov.reshape(blocks).all(axis=(1, 3, 5))
    assert _corr(vol[cov], exp[cov]) > 0.99
    assert np.abs(vol[cov] - exp[cov]).mean() < (3 if f == 1 else 2)


def test_two_volumes_share_output_dir(truth, full, tmp_path):
    """A full-resolution region next to an overview in one output_dir: each volume keeps its own
    plan and done markers (they used to share render/render.json and render/done/, so the second
    volume's init was refused and its run silently skipped every slab)."""
    import yaml
    cfg, out = _setup(tmp_path, truth, render={"downsample": 2})
    _render(cfg)
    roi = yaml.safe_load(cfg.read_text())
    roi["render"] = {**roi["render"], "downsample": 1, "name": "roi.ome.zarr", "bbox": [10, 10, 60, 50]}
    cfg_roi = tmp_path / "roi.yaml"
    cfg_roi.write_text(yaml.safe_dump(roi))
    _render(cfg_roi)

    small = omezarr.open_scale(out / "roi.ome.zarr", 0).read().result()
    full_out, full_vol = full
    ox, oy = _meta(full_out)["origin_xy"]
    x0, y0 = 10 - int(ox), 10 - int(oy)
    assert small.shape == (N, 40, 50)
    assert np.abs(small.astype(int) - full_vol[:, y0:y0 + 40, x0:x0 + 50]).max() <= 1
    assert json.loads((out / "work" / "render" / "roi" / "render.json").read_text())["downsample"] == 1
    assert _meta(out)["downsample"] == 2 and _read(out).shape[1] < full_vol.shape[1]
    assert render.main(["init", "--config", str(cfg)]) == 0   # overview plan untouched: kept


def test_seam_switches_tiles_along_the_middle_of_the_overlap(truth, tmp_path):
    """Default blend: across the 20 px overlap of tiles 0-0 and 0-1, pixels come from 0-0 up to the
    middle and from 0-1 after it, switching over ~seam_px (no 50/50 overlay of the two tiles)."""
    zs = list(range(4))
    cfg, out = _setup(tmp_path, truth, selection={"z_end": zs[-1]}, shift={"0-1": 0.1},
                      render={"blend": "seam", "seam_px": 4})
    _render(cfg)
    vol = _read(out)
    img, _ = _aligned(truth, zs)
    tw = truth.tile_shape[1]
    x1, y1 = truth.tile_origin["0-1"][0], truth.tile_origin["1-0"][1]
    errs = []
    for i, (dx, dy) in enumerate(truth.drift[zs] - truth.drift[zs].min(axis=0)):
        win = (i, slice(dy, dy + y1), slice(dx + x1, dx + tw))
        errs.append(np.where(img[win] > 0.15, vol[win] - 255.0 * img[win], np.nan))
    profile = np.nanmean(np.concatenate(errs), axis=0)      # 0 where 0-0 wins, -25.5 where 0-1 wins
    n = tw - x1
    assert np.abs(profile[: n // 2 - 3]).max() < 1.5
    assert np.abs(profile[n // 2 + 3:] + 25.5).max() < 1.5


def test_seam_weights_switch_at_equal_edge_distance():
    """Normalised over two tiles, the weight crosses 0.5 where both edges are equally far and
    takes ~seam_px to switch, also for overlaps far wider than the switch."""
    for overlap in (40, 600):
        x = np.arange(overlap) + 0.5                      # positions across the overlap
        da, db = overlap - x, x                           # distance to tile A's / B's own edge
        far = np.full(1, 5000.0)                          # far from the other two edges
        wa = render._seam_weight(da, far, 32)[:, 0]
        wb = render._seam_weight(db, far, 32)[:, 0]
        share = wa / (wa + wb)
        mid = overlap / 2
        assert abs(np.interp(0.5, share[::-1], x[::-1]) - mid) < 1
        assert (share[x < mid - 32] > 0.98).all() and (share[x > mid + 32] < 0.02).all()


def test_fixed_window_ignores_intensity_levels(truth, tmp_path):
    """render.intensity false: every tile slice goes through one raw window, so the levels file
    (here making tile 0-1 0.1 of the range darker) has no effect, and the raw tile gains of the
    synthetic data (0-1 x1.2, 1-0 x0.85) stay visible instead of being balanced away."""
    zs = list(range(4))
    fixed = {"intensity": False, "window": [26000, 41000]}
    cfg_a, out_a = _setup(tmp_path / "a", truth, selection={"z_end": zs[-1]}, shift={"0-1": 0.1}, render=fixed)
    cfg_b, out_b = _setup(tmp_path / "b", truth, selection={"z_end": zs[-1]}, render=fixed)
    _render(cfg_a)
    _render(cfg_b)
    np.testing.assert_array_equal(_read(out_a), _read(out_b))
    plan = pd.read_csv(out_a / "work" / "render" / "synthetic" / "tiles.csv")
    assert (plan["lo"] == 26000).all() and (plan["hi"] == 41000).all()
    # Raw = 26000 + 15000 x gain x truth: in tile 1-0's own area the render is ~0.85 x 255 x truth.
    vol = _read(out_a).astype(float)
    img, cov = _aligned(truth, zs)
    th, tw = truth.tile_shape
    x0, y0 = truth.tile_origin["1-0"]
    own = np.zeros(cov.shape[1:], bool)
    own[y0 + 20:y0 + th - 5, x0 + 5:x0 + tw - 25] = True       # away from its overlaps (dy, dx < 5 here)
    ratio = np.median(vol[0][own & cov[0]] / np.maximum(255.0 * img[0][own & cov[0]], 1))
    assert ratio == pytest.approx(GAIN["1-0"], abs=0.05)


def test_fixed_window_defaults_to_preview_stats(truth, tmp_path):
    cfg, out = _setup(tmp_path, truth, render={"intensity": False})
    sl = pd.read_csv(out / "work" / "check" / "slices.csv", dtype={"tile": str})
    rng = np.random.default_rng(0)
    st = sl[["z", "tile"]].assign(p0_5=rng.uniform(26000, 27000, len(sl)), p99_5=rng.uniform(39000, 41000, len(sl)))
    (out / "work" / "preview").mkdir(parents=True, exist_ok=True)
    st.to_csv(out / "work" / "preview" / "stats.csv", index=False)
    assert render.main(["init", "--config", str(cfg)]) == 0
    plan = pd.read_csv(out / "work" / "render" / "synthetic" / "tiles.csv")
    sel = st.merge(plan[["z", "tile"]].astype({"tile": str}), on=["z", "tile"])
    assert plan["lo"].nunique() == 1 and plan["lo"].iloc[0] == pytest.approx(np.percentile(sel["p0_5"], 1))
    assert plan["hi"].iloc[0] == pytest.approx(np.percentile(sel["p99_5"], 99))


def test_cut_switches_tiles_with_no_transition(truth, tmp_path):
    """blend cut: across the 20 px overlap of tiles 0-0 and 0-1, pixels come from 0-0 up to the
    middle and from 0-1 after it, with nothing in between."""
    zs = list(range(4))
    cfg, out = _setup(tmp_path, truth, selection={"z_end": zs[-1]}, shift={"0-1": 0.1}, render={"blend": "cut"})
    _render(cfg)
    vol = _read(out)
    img, _ = _aligned(truth, zs)
    tw = truth.tile_shape[1]
    x1, y1 = truth.tile_origin["0-1"][0], truth.tile_origin["1-0"][1]
    errs = []
    for i, (dx, dy) in enumerate(truth.drift[zs] - truth.drift[zs].min(axis=0)):
        win = (i, slice(dy, dy + y1), slice(dx + x1, dx + tw))
        errs.append(np.where(img[win] > 0.15, vol[win] - 255.0 * img[win], np.nan))
    profile = np.nanmean(np.concatenate(errs), axis=0)      # 0 where 0-0 wins, -25.5 where 0-1 wins
    n = tw - x1
    assert np.abs(profile[: n // 2]).max() < 1.5
    assert np.abs(profile[n // 2:] + 25.5).max() < 1.5


def test_local_tiles_replace_align_and_stitch(truth, tmp_path):
    """Slices in align/local_tiles.csv (align's tile-level solve) use those transforms and
    render.local_blend; the others align o stitch and render.blend."""
    from pipeline.config import load_config
    cfg, out = _setup(tmp_path, truth, selection={"z_end": 5}, render={"blend": "seam"})
    A = transforms.compose(transforms.translation(*truth.drift[2]), transforms.translation(*truth.tile_origin["0-1"]))
    A = A + [[0.001, 0, 3.0], [0, 0, -2.0]]
    transforms.to_frame([({"z": 2, "tile": "0-1"}, A)]).to_csv(out / "work" / "align" / "local_tiles.csv", index=False)
    plan = render._tile_plan(load_config(cfg, step_defaults=render.DEFAULTS))
    row = plan[(plan["z"] == 2) & (plan["tile"] == "0-1")].iloc[0]
    np.testing.assert_allclose(transforms.from_row(row), A)
    assert set(plan.loc[plan["z"] == 2, "blend"]) == {"cut"} and set(plan.loc[plan["z"] != 2, "blend"]) == {"seam"}
    other = plan[(plan["z"] == 3) & (plan["tile"] == "0-1")].iloc[0]
    np.testing.assert_allclose(transforms.from_row(other)[:, 2], truth.drift[3] + truth.tile_origin["0-1"])
    _render(cfg)   # renders with the mixed plan


def test_elastic_field_moves_slice_content(truth, tmp_path):
    """A slice with an elastic weight is warped by its share of the field after its tiles are
    placed: a constant field (6, -4) px at weight 0.5 moves its content by (3, -2) px."""
    from pipeline import elastic
    zs = list(range(4))
    cfg, out = _setup(tmp_path / "a", truth, selection={"z_end": zs[-1]}, render={"blend": "cut"})
    _render(cfg)
    plain = _read(out)
    cfg, out = _setup(tmp_path / "b", truth, selection={"z_end": zs[-1]}, render={"blend": "cut"})
    field = {"x0": -1000.0, "y0": -1000.0, "spacing": 1000.0, "g": [[[6.0, -4.0]] * 4] * 4}
    (out / "work" / "align" / "elastic.json").write_text(json.dumps({"fields": [field], "weights": {"2": [[0, 0.5]]}}))
    _render(cfg)
    warped = _read(out)
    np.testing.assert_array_equal(warped[[0, 1, 3]], plain[[0, 1, 3]])
    a, b = plain[2].astype(float), warped[2].astype(float)
    np.testing.assert_allclose(b[10:-10, 10:-10], np.roll(a, (-2, 3), axis=(0, 1))[10:-10, 10:-10], atol=1)
    assert elastic.displacement(json.loads((out / "work" / "align" / "elastic.json").read_text()), 1, [0], [0]) is None


def test_warp_maps_invert_the_tile_transform_and_warp():
    """warp_maps gives, for every output pixel, the crop pixel whose tile pixel q lands there under
    T(q) + F(q): checked by mapping back, at downsample 1 and 2."""
    from pipeline import tilesolve
    T = np.array([[1.002, 0.001, 523.4], [-0.0015, 0.999, -211.7]])
    g = np.zeros((9, 12, 2))
    yy, xx = np.mgrid[0:9, 0:12]
    g[..., 0] = 7 * np.sin(xx / 3.0)
    g[..., 1] = -5 * np.cos(yy / 2.5)
    field = {"x0": 0.0, "y0": 0.0, "spacing": 100.0, "g": g.tolist()}
    origin = np.array([400.0, -300.0])
    rng = np.random.default_rng(0)
    for f in (1, 2):
        c = (f - 1) / 2
        c0, r0 = 40, 20
        L = T[:, :2]
        M = np.hstack([L, ((L @ (np.array([c0, r0]) + c) + T[:, 2] - origin - c) / f)[:, None]])
        window = (60 // f, 1000 // f, 260 // f, 700 // f)
        mx, my = render.warp_maps(T, M, field, origin, f, (c0, r0), window)
        assert mx.shape == my.shape == (window[3] - window[2], window[1] - window[0])
        iy, ix = rng.integers(0, mx.shape[0], 300), rng.integers(0, mx.shape[1], 300)
        q = np.column_stack([c0 + c + f * mx[iy, ix], r0 + c + f * my[iy, ix]])
        landed = transforms.apply(T, q) + tilesolve.warp_at(field, q)
        want = origin + c + f * np.column_stack([window[0] + ix, window[2] + iy])
        assert np.abs(landed - want).max() < 0.1 * f   # 0.1 output px: interpolation across the grid's kinks
        zero = {**field, "g": np.zeros_like(g).tolist()}
        mx0, my0 = render.warp_maps(T, M, zero, origin, f, (c0, r0), window)
        Mi = transforms.invert(M)
        np.testing.assert_allclose(mx0[5, 7], Mi[0, 0] * (window[0] + 7) + Mi[0, 1] * (window[2] + 5) + Mi[0, 2], atol=1e-3)


def test_local_warps_move_tile_content(truth, tmp_path):
    """Tiles with a warp in align/local_warps.json are placed by their transform plus the warp: a
    constant warp (6, -4) px on every tile of slice 2 moves its content by (6, -4) px; the other
    slices, and the plan digest of volumes without warps, are unchanged."""
    from pipeline.config import load_config
    zs = list(range(4))
    cfg, out = _setup(tmp_path, truth, selection={"z_end": zs[-1]}, render={"blend": "cut"})
    plan = render._tile_plan(load_config(cfg, step_defaults=render.DEFAULTS))
    rows = plan[plan["z"] == 2]
    transforms.to_frame([({"z": 2, "tile": r["tile"]}, transforms.from_row(r)) for r in rows.to_dict("records")]
                        ).to_csv(out / "work" / "align" / "local_tiles.csv", index=False)
    _render(cfg)
    plain, digest = _read(out), _meta(out)["digest"]
    (out / "work" / "align" / "local_warps.json").write_text(json.dumps({}))
    assert render.main(["init", "--config", str(cfg)]) == 0     # no warps: the same plan, volume kept
    assert _meta(out)["digest"] == digest and "local_warps" not in _meta(out)
    field = {"x0": 0.0, "y0": 0.0, "spacing": 1000.0, "g": [[[6.0, -4.0]] * 3] * 3}
    (out / "work" / "align" / "local_warps.json").write_text(json.dumps({f"2/{t}": field for t in rows["tile"]}))
    assert render.main(["init", "--config", str(cfg), "--overwrite"]) == 0
    _render(cfg)
    warped = _read(out)
    assert list(_meta(out)["local_warps"]) == [f"2/{t}" for t in rows["tile"]]
    np.testing.assert_array_equal(warped[[0, 1, 3]], plain[[0, 1, 3]])
    a, b = plain[2].astype(float), warped[2].astype(float)
    np.testing.assert_allclose(b[10:-10, 10:-10], np.roll(a, (-4, 6), axis=(0, 1))[10:-10, 10:-10], atol=1)


def _append(path, truth, z_end, **kw):
    """_setup for the slices up to z_end with render.append on."""
    return _setup(path, truth, selection={"z_end": z_end}, render={"append": True, **kw.pop("render", {})}, **kw)


def test_append_keeps_rendered_planes_and_adds_new_slices(truth, full, tmp_path, caplog):
    """render.append: 12 slices rendered (slabs of 8), then all 20 with every transform moved by (+3, -2) px
    (as a new global align solve may move them). Slab 0 is kept untouched (blanked here behind its
    marker's back, it stays blank); planes 8-19 come from the new plan moved back into the volume's frame,
    so they equal a full render of the 20 slices where the two canvases overlap."""
    cfg, out = _append(tmp_path, truth, 11)
    _render(cfg)
    meta0 = _meta(out)
    omezarr.open_scale(out / "synthetic.ome.zarr", 0)[0:8].write(np.zeros((8, *_read(out).shape[1:]), np.uint8)).result()
    cfg, out = _append(tmp_path, truth, N - 1, align=lambda dx, dy: transforms.translation(dx + 3, dy - 2))
    with caplog.at_level(logging.WARNING):
        _render(cfg)
    vol, meta = _read(out), _meta(out)
    assert meta["shape"] == [N, *meta0["shape"][1:]] and vol.shape[0] == N
    assert meta["origin_xy"] == meta0["origin_xy"] and meta["created"] == meta0["created"]
    assert not vol[:8].any()
    ref, fmeta = full[1], _meta(full[0])
    dx, dy = np.subtract(meta["origin_xy"], fmeta["origin_xy"])
    assert dx >= 0 and dy >= 0
    sub = ref[8:, dy:dy + vol.shape[1], dx:dx + vol.shape[2]]
    np.testing.assert_array_equal(vol[8:, :sub.shape[1], :sub.shape[2]], sub)
    if (dx, dy) != (0, 0) or fmeta["canvas_size_xy"] != meta0["canvas_size_xy"]:   # later slices drift past it
        assert "beyond the volume's canvas" in caplog.text
    done = out / "work" / "render" / "synthetic" / "done"
    assert all(m.read_text().strip() == meta["digest"] for m in done.glob("slab_*"))


def test_append_refuses_changed_rendered_slices_and_settings(truth, tmp_path):
    cfg, out = _append(tmp_path, truth, 11)
    _render(cfg)
    vol = _read(out)
    cfg, _ = _append(tmp_path, truth, N - 1, exclude=(3,))            # a kept plane's slice gone (z renumbered)
    assert render.main(["init", "--config", str(cfg)]) == 1
    cfg, _ = _append(tmp_path, truth, N - 1, render={"blend": "cut"})
    assert render.main(["init", "--config", str(cfg)]) == 1
    np.testing.assert_array_equal(_read(out), vol)
    cfg, _ = _append(tmp_path, truth, N - 1)
    _render(cfg)
    meta = _meta(out)
    assert render.main(["init", "--config", str(cfg)]) == 0      # nothing new: kept as it is
    assert _meta(out) == meta


def test_append_keeps_the_fixed_window(truth, tmp_path):
    """render.intensity false: the appended slices keep the volume's window, not one from the new stats."""
    def stats(out, lo, hi):
        sl = pd.read_csv(out / "work" / "check" / "slices.csv", dtype={"tile": str})
        (out / "work" / "preview").mkdir(parents=True, exist_ok=True)
        sl[["z", "tile"]].assign(p0_5=lo, p99_5=hi).to_csv(out / "work" / "preview" / "stats.csv", index=False)

    cfg, out = _append(tmp_path, truth, 11, render={"intensity": False})
    stats(out, 26000, 41000)
    assert render.main(["init", "--config", str(cfg)]) == 0
    cfg, out = _append(tmp_path, truth, N - 1, render={"intensity": False})
    stats(out, 20000, 50000)
    assert render.main(["init", "--config", str(cfg)]) == 0
    plan = pd.read_csv(out / "work" / "render" / "synthetic" / "tiles.csv")
    assert plan["z"].max() == N - 1 and (plan["lo"] == 26000).all() and (plan["hi"] == 41000).all()


def test_append_leaves_out_elastic_fields_that_touch_rendered_planes(truth, tmp_path, caplog):
    """A field warping slices 6-13 (kept planes too) isn't applied to the new planes; one warping
    slice 16 only is."""
    field = {"x0": -1000.0, "y0": -1000.0, "spacing": 1000.0, "g": [[[6.0, -4.0]] * 4] * 4}
    weights = {**{str(z): [[0, 0.5]] for z in range(6, 14)}, "16": [[1, 0.5]]}
    vols = {}
    for name, fields in (("plain", None), ("warped", {"fields": [field, field], "weights": weights})):
        cfg, out = _append(tmp_path / name, truth, 11, render={"blend": "cut"})
        _render(cfg)
        cfg, out = _append(tmp_path / name, truth, N - 1, render={"blend": "cut"})
        if fields:
            (out / "work" / "align" / "elastic.json").write_text(json.dumps(fields))
        with caplog.at_level(logging.WARNING):
            _render(cfg)
        vols[name] = _read(out)
    a, b = vols["plain"], vols["warped"]
    np.testing.assert_array_equal(b[:16], a[:16])
    np.testing.assert_array_equal(b[17:], a[17:])
    np.testing.assert_allclose(b[16][10:-10, 10:-10].astype(float),
                               np.roll(a[16], (-2, 3), axis=(0, 1))[10:-10, 10:-10].astype(float), atol=1)
    assert "elastic field 0 (slices 6-13) also warps planes already rendered" in caplog.text
