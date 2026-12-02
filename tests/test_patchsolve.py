"""Tests for pipeline.patchsolve: per-slice gain and offset of every tile patch, tied within slices, along z and
across a tile layout change, on synthetic thumbnails with known shading."""

import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import scipy.linalg
from scipy import ndimage

import synth
from pipeline import intensity, overlaps, patchgrid, patchsolve, preflight, refstats, transforms
from pipeline.config import load_config

GRID = 4
R0 = 30000.0
H, W = 48, 72            # the field, px (tile px = thumbnail px here)
N0, N1 = 14, 14          # slices of the two layouts
LAYOUTS = [   # segment: {tile: (x0, y0, h, w)}; 0: two tiles side by side, 1: two tiles one above the other
    {"0-0": (0, 0, 48, 40), "0-1": (32, 0, 48, 40)},
    {"0-0": (0, 0, 28, 72), "1-0": (0, 20, 28, 72)},
]


def world(z):
    """True brightness of the field in slice z: tissue texture changing slowly along z, plain resin at the right."""
    rng = np.random.default_rng(5)
    a, b = (ndimage.gaussian_filter(rng.standard_normal((H, W)), 2.0) for _ in range(2))
    a, b = a / a.std(), b / b.std()
    t = z / 25.0
    x = R0 + 1500.0 * (np.cos(t) * a + np.sin(t) * b)
    x[:, 62:] = R0 + 6000.0
    return x


def truth_maps(seed=0):
    """Per (z, tile) the true patch maps (G, C) with c = G (u - R0) + R0 + C: a shading of its own per layout and
    tile (gradients across the tile), a jump per tile and per slice, and a slow drift of the shading in layout 0."""
    rng = np.random.default_rng(seed)
    out = {}
    yy, xx = np.meshgrid(np.linspace(-1, 1, GRID), np.linspace(-1, 1, GRID), indexing="ij")
    shade = {(s, t): (rng.normal(0, 0.03, 2), rng.normal(0, 500, 2)) for s, lay in enumerate(LAYOUTS) for t in lay}
    z = 0
    for s, lay in enumerate(LAYOUTS):
        for k in range(N0 if s == 0 else N1):
            shared = rng.normal(0, 300)
            for t in lay:
                (gx, gy), (cx, cy) = shade[(s, t)]
                drift = (k / N0) if s == 0 else 0.0
                lg = gx * xx + gy * yy + rng.normal(0, 0.01)
                C = cx * xx + cy * yy + 600 * drift * xx + shared + rng.normal(0, 300)
                out[(z, t)] = (np.exp(lg), C)
            z += 1
    return out


def tile_u(z, tile, seg, maps, noise=None):
    """(float u of the tile slice, its world box): u = (X - R0 - C) / G + R0 with G, C bilinear."""
    x0, y0, h, w = LAYOUTS[seg][tile]
    X = world(z)[y0:y0 + h, x0:x0 + w]
    G, C = maps[(z, tile)]
    ys, xs = np.arange(h), np.arange(w)
    g, c = patchgrid.on_grid(G, ys, xs, h, w), patchgrid.on_grid(C, ys, xs, h, w)
    u = (X - R0 - c) / g + R0
    if noise is not None:
        u = u + noise.normal(0, 20, u.shape)
    return u, (x0, y0, h, w)


def write_run(out, maps):
    """slices.csv, stitch / align transforms, preview thumbnails and stats, and the overlaps' patch bins."""
    for d in ("check", "stitch", "align", "preview/thumbs", "overlaps"):
        (out / "work" / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    t0 = datetime(2026, 9, 1)
    slices, stitch, align, index, stats, bins = [], [], [], [], [], []
    stacks = {}
    z = 0
    for seg, lay in enumerate(LAYOUTS):
        for _ in range(N0 if seg == 0 else N1):
            us = {}
            for tile, (x0, y0, h, w) in lay.items():
                r, c = map(int, tile.split("-"))
                u, _ = tile_u(z, tile, seg, maps, rng)
                us[tile] = u
                slices.append({"z": z, "timestamp": (t0 + timedelta(seconds=60 * z)).isoformat(), "tile": tile,
                               "tile_row": r, "tile_col": c, "file": f"M09_D01_tile{tile}.tif", "index": z, "height": h,
                               "width": w, "segment": seg, "seam": False, "excluded": False, "exclude_reason": "",
                               "label": ""})
                stitch.append(({"z": z, "tile": tile, "segment": seg}, transforms.translation(x0, y0)))
                lo, hi = np.percentile(u, [0.5, 99.5])
                t8 = np.clip(np.floor((u - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)
                name = f"seg{seg}_tile{tile}.npy"
                stacks.setdefault(name, []).append(t8)
                index.append({"z": z, "tile": tile, "npy": name, "i": len(stacks[name]) - 1})
                q = np.percentile(u, [1, 50, 99, 5, 95])
                stats.append({"z": z, "tile": tile, "p0_5": lo, "p1": q[0], "p50": q[1], "p99": q[2], "p99_5": hi,
                              "t_p5": q[3], "t_p50": q[1], "t_p95": q[4], "tissue_fraction": 0.8})
            align.append(({"z": z, "timestamp": (t0 + timedelta(seconds=60 * z)).isoformat()},
                          transforms.translation(0, 0)))
            bins += overlap_bins(z, seg, us)
            z += 1
    pd.DataFrame(slices).to_csv(out / "work" / "check" / "slices.csv", index=False)
    transforms.to_frame(stitch).to_csv(out / "work" / "stitch" / "tiles.csv", index=False)
    transforms.to_frame(align).to_csv(out / "work" / "align" / "transforms.csv", index=False)
    for name, st in stacks.items():
        np.save(out / "work" / "preview" / "thumbs" / name, np.stack(st))
    pd.DataFrame(index).to_csv(out / "work" / "preview" / "thumbs" / "index.csv", index=False)
    pd.DataFrame(stats).to_csv(out / "work" / "preview" / "stats.csv", index=False)
    pd.DataFrame(bins, columns=overlaps.PATCH_COLUMNS).to_csv(out / "work" / "overlaps" / "patches.csv", index=False)
    (out / "work" / "overlaps" / "patches.json").write_text(json.dumps({"patch_grid": GRID, "patch_min_pairs": 20}))


def overlap_bins(z, seg, us):
    """The overlap's patch bins of one slice, as the overlaps step measures them (pairs at the same place)."""
    (ta, (ax, ay, ah, aw)), (tb, (bx, by, bh, bw)) = sorted(LAYOUTS[seg].items())
    x0, x1, y0, y1 = max(ax, bx), min(ax + aw, bx + bw), max(ay, by), min(ay + ah, by + bh)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    va, vb = us[ta][yy - ay, xx - ax].ravel(), us[tb][yy - by, xx - bx].ravel()
    xa, ya, xb, yb = (xx - ax).ravel(), (yy - ay).ravel(), (xx - bx).ravel(), (yy - by).ravel()
    rows = overlaps.patch_relations(va, vb, xa.astype(float), ya.astype(float), xb.astype(float), yb.astype(float),
                                    (ah, aw), (bh, bw), {"patch_grid": GRID, "patch_min_pairs": 20, "reject": 3.0})
    return [{"z": z, "a": ta, "b": tb, **r} for r in rows]


def config(tmp_path, out, **patchsolve_settings):
    return synth.write_config(
        tmp_path / "config.yaml", tmp_path, out, old_defaults=False,
        overlaps={"enabled": True, "patch_grid": GRID, "patch_min_pairs": 20},
        patchgrid={"enabled": False}, shading={"enabled": False}, refmask={"enabled": False},
        refstats={"enabled": False},
        intensity={"window": "median", "balance_source": "overlaps", "per_slice": False, "balance_z_distance": 1,
                   "smooth_slices": 5},
        patchsolve={"enabled": True, "min_pairs": 30, "chunk_slices": 10, **patchsolve_settings})


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("patchsolve")
    out = tmp / "out"
    maps = truth_maps()
    write_run(out, maps)
    cfg = config(tmp, out)
    assert patchsolve.main(["run", "--config", str(cfg)]) == 0
    assert patchsolve.main(["solve", "--config", str(cfg)]) == 0
    return tmp, out, cfg, maps


def corrected(cfg_path, maps, use_solution=True):
    """{(z, tile): (c, world box)}: every tile slice's noise-free values on the common scale (the solution's shape
    and tile level, or the raw values)."""
    cfg = load_config(cfg_path)
    if use_solution:
        sol, R = patchsolve.load(cfg)
        levels = patchsolve.tile_levels(cfg).set_index(["z", "tile"])
    out, z = {}, 0
    for seg, lay in enumerate(LAYOUTS):
        for _ in range(N0 if seg == 0 else N1):
            for tile in lay:
                u, box = tile_u(z, tile, seg, maps)
                if use_solution:
                    sg, sc = sol.get((z, tile))
                    h, w = u.shape
                    ys, xs = np.arange(h), np.arange(w)
                    u2 = patchgrid.on_grid(sg, ys, xs, h, w) * (u - R) + R + patchgrid.on_grid(sc, ys, xs, h, w)
                    g, o = levels.loc[(z, tile), ["g", "o"]]
                    u = g * u2 + o
                out[(z, tile)] = (u, box)
            z += 1
    return out


def error_field(c, z):
    """Per pixel of the field: the mean over the covering tiles of c - true brightness (NaN where none covers)."""
    acc, n = np.zeros((H, W)), np.zeros((H, W))
    X = world(z)
    for (zz, _), (v, (x0, y0, h, w)) in c.items():
        if zz == z:
            acc[y0:y0 + h, x0:x0 + w] += v - X[y0:y0 + h, x0:x0 + w]
            n[y0:y0 + h, x0:x0 + w] += 1
    return np.where(n > 0, acc / np.maximum(n, 1), np.nan)


def measures(c):
    """(seam mismatch, slice-to-slice jump, layout step) in raw units: the median |c_a - c_b| where two tiles of a
    slice overlap; the robust SD over z of the change of each tile's mean error; the mean |change| of the error
    field from the last 3 slices of layout 0 to the first 3 of layout 1."""
    seams, means = [], {}
    for z in range(N0 + N1):
        here = [(t, v, b) for (zz, t), (v, b) in c.items() if zz == z]
        (ta, va, (ax, ay, ah, aw)), (tb, vb, (bx, by, bh, bw)) = here
        x0, x1, y0, y1 = max(ax, bx), min(ax + aw, bx + bw), max(ay, by), min(ay + ah, by + bh)
        seams.append(np.median(np.abs(va[y0 - ay:y1 - ay, x0 - ax:x1 - ax] - vb[y0 - by:y1 - by, x0 - bx:x1 - bx])))
        X = world(z)
        for t, v, (x, y, h, w) in here:
            means[(z, t)] = float(np.mean(v - X[y:y + h, x:x + w]))
    jumps = [means[(z + 1, t)] - means[(z, t)] for (z, t) in means if (z + 1, t) in means and z + 1 != N0]
    before = np.mean([error_field(c, z) for z in range(N0 - 3, N0)], axis=0)
    after = np.mean([error_field(c, z) for z in range(N0, N0 + 3)], axis=0)
    return float(np.median(seams)), float(1.4826 * np.median(np.abs(jumps - np.median(jumps)))), \
        float(np.nanmean(np.abs(after - before)))


# ----- the solver on its own ----------------------------------------------------------------------------------

def test_block_solve_equals_a_dense_solve():
    """Block elimination along z gives the dense solution, with blocks of different sizes and the dense per-group
    pull on the mean that the sparse matrix does not hold."""
    rng = np.random.default_rng(0)
    sizes = [6, 6, 9, 4, 4, 8]
    bounds = np.r_[0, np.cumsum(sizes)]
    n = bounds[-1]
    A = np.zeros((n, n))
    for i, k in enumerate(sizes):
        r0, r1 = bounds[i], bounds[i + 1]
        M = rng.normal(size=(k, k))
        A[r0:r1, r0:r1] = M @ M.T + k * np.eye(k)
        if i + 1 < len(sizes):
            E = rng.normal(size=(k, sizes[i + 1])) * (rng.random((k, sizes[i + 1])) < 0.4)
            A[r0:r1, r1:bounds[i + 2]] = E
            A[r1:bounds[i + 2], r0:r1] = E.T
    groups = [[(0, k // 2), (k // 2, k)] for k in sizes]
    dense = A.copy()
    for i, gs in enumerate(groups):
        for g0, g1 in gs:
            dense[bounds[i] + g0:bounds[i] + g1, bounds[i] + g0:bounds[i] + g1] += 0.7 / (g1 - g0)
    b = rng.normal(size=n)
    from scipy.sparse import csr_matrix
    x = patchsolve.block_solve(csr_matrix(A), b, bounds, groups, 0.7)
    np.testing.assert_allclose(x, scipy.linalg.solve(dense, b), rtol=1e-9, atol=1e-9)
    A[0, bounds[2]] = A[bounds[2], 0] = 0.1          # a link two blocks away: refused, not dropped
    with pytest.raises(ValueError, match="other than its neighbours"):
        patchsolve.block_solve(csr_matrix(A), b, bounds)


def test_an_unstable_solution_is_refused():
    G, C = np.ones(8), np.zeros(8)
    patchsolve.check_solution(G, C, R0)
    for bad in ((np.r_[G[:-1], np.inf], C), (np.r_[G[:-1], 5.0], C), (G, np.r_[C[:-1], 1e16])):
        with pytest.raises(RuntimeError, match="numerically unstable"):
            patchsolve.check_solution(*bad, R0)


def test_compose_gives_the_solved_map_on_the_flat_fielded_values(tmp_path):
    """The solved maps (on u, after the patchgrid shape) composed into one shape on the flat-fielded raw plus a tile
    gain and offset give the same common-scale values at the patch centres."""
    rng = np.random.default_rng(1)
    G, C = np.exp(rng.normal(0, 0.05, (3, GRID, GRID))), rng.normal(0, 300, (3, GRID, GRID))
    shapes = {(0, "0-0"): (np.exp(rng.normal(0, 0.03, (GRID, GRID))), rng.normal(0, 200, (GRID, GRID)))}
    nodes = pd.DataFrame({"z": [0, 1, 2], "tile": ["0-0", "0-0", "0-1"], "segment": [0, 0, 0]})
    cfg = {"patchgrid": {"enabled": True}, "output_dir": str(tmp_path)}
    patchgrid.write_shapes(tmp_path / "work" / "patchgrid" / "shapes.npz", shapes, R0, GRID)
    m = patchsolve.compose(cfg, nodes, G, C, R0)
    v = R0 + rng.normal(0, 2000, (3, GRID, GRID))
    for i, (seg, tile) in enumerate(zip(nodes["segment"], nodes["tile"])):
        sg, sc = shapes.get((seg, tile), patchgrid.identity(GRID))
        u = sg * (v[i] - R0) + R0 + sc
        want = G[i] * (u - R0) + R0 + C[i]
        got = m["g"][i] * (m["sg"][i] * (v[i] - R0) + R0 + m["sc"][i]) + m["o"][i]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
        assert abs(m["sg"][i].mean() - 1) < 1e-12 and abs(m["sc"][i].mean()) < 1e-9


def test_pair_bins_finds_each_patch_relation_at_the_same_place():
    """Two thumbnails of the same place, the second shifted by 3 px and with a brightness change of its own per
    patch: every bin's line is the change of the patch it falls in, matched where the pixels are the same."""
    rng = np.random.default_rng(2)
    h, w = 40, 40
    X = R0 + 2000 * ndimage.gaussian_filter(rng.standard_normal((h + 10, w + 10)), 1.5)
    X = (X - R0) / (X - R0).std() * 1500 + R0
    gain = 1.0 + 0.05 * rng.standard_normal((GRID, GRID))
    off = 400 * rng.standard_normal((GRID, GRID))
    ub = X[:h, :w].astype(np.float32)                                   # earlier slice, at aligned (0, 0)
    xa = X[3:3 + h, :w]                                                 # later slice, placed at aligned (0, 3)
    k = overlaps.patch_index(*np.meshgrid(np.arange(w), np.arange(h)), w, h, GRID)
    ua = (gain.ravel()[k] * (xa - R0) + R0 + off.ravel()[k]).astype(np.float32)
    ok = np.ones((h, w), bool)
    rows = patchsolve.pair_bins((ua, ok, ok), (ub, ok, ok), transforms.translation(0, 3), transforms.translation(0, 0),
                                (h, w), (h, w), GRID, 30, 3.0)
    assert len(rows) >= 12
    for r in rows:
        pa = r["p2"]
        assert r["p1"] in (pa, pa + GRID)                                # the same place is 3 px further down in b
        if r["n"] > 60:
            g, o = gain.ravel()[pa], off.ravel()[pa]
            m = r["centre"]
            want = g * (m - R0) + R0 + o                                  # u_a at u_b = m where b equals the truth
            assert abs(r["gain"] - g) < 0.02
            assert abs(r["gain"] * m + r["offset"] - want) < 15


def test_pair_bins_gain_is_not_biased_by_a_sub_pixel_shift():
    """The same fine texture in both slices, the later one placed 0.4, 0.3 px off: the bins' gains stay at 1 (an
    interpolated pairing blurs the earlier slice and biased every gain upwards, about 0.7 % per slice pair on 35h)."""
    h, w = 160, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    rng = np.random.default_rng(4)
    waves = [(rng.uniform(2.2, 6.0), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)) for _ in range(12)]

    def tex(x, y):
        return R0 + sum(300 * np.cos(2 * np.pi * (x * np.cos(t) + y * np.sin(t)) / L + p) for L, t, p in waves)

    ub = tex(xx, yy).astype(np.float32)
    ua = tex(xx + 0.4, yy + 0.3).astype(np.float32)
    ok = np.ones((h, w), bool)
    rows = patchsolve.pair_bins((ua, ok, ok), (ub, ok, ok), transforms.translation(0.4, 0.3),
                                transforms.translation(0, 0), (h, w), (h, w), GRID, 400, 3.0)
    gains = np.array([r["gain"] for r in rows if r["n"] > 1000])
    assert len(gains) >= 9 and abs(np.median(np.log(gains))) < 0.002
    # the same pairs with the earlier slice interpolated at the shifted places: biased (what the ties had before)
    from scipy import ndimage
    interp = ndimage.map_coordinates(ub.astype(float), [yy + 0.3, xx + 0.4], order=1, mode="nearest")
    rel = overlaps.fit_relation(ua[2:-2, 2:-2].ravel(), interp[2:-2, 2:-2].ravel())
    assert rel[0] > 1.03


# ----- the whole step on a synthetic run ------------------------------------------------------------------------

def test_solve_removes_seams_jumps_and_the_step_at_the_layout_change(run):
    """Two layouts (two tiles side by side, then one above the other) with shading of their own, jumps per tile and
    slice and a drift: after the patch solve the tiles match at their overlaps, the tiles' slice-to-slice jumps are
    gone and the same place has the same value on both sides of the layout change."""
    _, out, cfg, maps = run
    raw = measures(corrected(cfg, maps, use_solution=False))
    new = measures(corrected(cfg, maps))
    info = json.loads((out / "work" / "patchsolve" / "solve.json").read_text())
    assert info["relations"]["cross_layout"] > 0 and info["relations"]["along_z"] > 0
    seam, jump, step = new
    assert seam < 0.1 * raw[0], (raw, new)
    assert jump < 0.2 * raw[1], (raw, new)
    assert step < 0.25 * raw[2], (raw, new)
    assert (out / "qc" / "patchsolve.png").exists()


def test_without_cross_layout_ties_the_step_stays(run, tmp_path):
    """The same run with the ties across the layout change given almost no weight: the step at the change stays
    (what ties the two layouts is those ties, not the priors)."""
    _, out, _, maps = run
    cfg = config(tmp_path, out, cross_weight=1e-6, output="loose")
    assert patchsolve.main(["solve", "--config", str(cfg)]) == 0
    tied = measures(corrected(run[2], maps))[2]
    loose = measures(corrected(cfg, maps))[2]
    assert loose > 3 * tied


def test_intensity_takes_the_tile_levels_and_one_window_over_the_run(run):
    """intensity with patchsolve on: every tile slice's g, o from the solution, and the common window smoothed over
    the whole run, so it does not restart at the layout change."""
    tmp, out, cfg, _ = run
    assert intensity.main(["--config", str(cfg)]) == 0
    lv = pd.read_csv(out / "work" / "intensity" / "levels.csv", dtype={"tile": str})
    assert len(lv) == 2 * (N0 + N1) and lv[["lo", "hi"]].notna().all().all()
    c = load_config(cfg)
    df = intensity.balanced_scale(c)
    sol = patchsolve.tile_levels(c).set_index(["z", "tile"])
    np.testing.assert_allclose(df.set_index(["z", "tile"])["g"], sol.loc[df.set_index(["z", "tile"]).index, "g"])
    # in-slice relations for the QC tools: on the values the per-slice shapes give
    rel = intensity.inslice_relations(c)
    assert len(rel) == len(pd.read_csv(out / "work" / "overlaps" / "patches.csv"))


def test_joined_windows_do_not_restart_at_segment_changes():
    """With one scale over the whole run, the common window is smoothed across a segment change (a step in it
    becomes a ramp) and the reference smoothing's blocks change only at reference.breaks."""
    z = np.arange(40)
    b = pd.DataFrame({"z": z, "block": (z >= 20).astype(int), "g": 1.0, "o": 0.0,
                      "lo_raw": np.where(z >= 20, 100.0, 0.0), "hi_raw": 1000.0})
    apart = intensity.joint_window(b, 9)["lo"]
    joined = intensity.joint_window(b, 9, joined=True)["lo"]
    assert apart.loc[19] == 0 and apart.loc[20] == 100                   # restarts: a step at the change
    assert 0 < joined.loc[19] < joined.loc[20] < 100                     # one series: a ramp across it
    per_z = pd.DataFrame({"z": z, "segment": (z >= 20).astype(int)})
    assert list(np.unique(intensity.block_ids(per_z, [30]))) == [0, 1, 2]
    blocks = intensity.block_ids(per_z, [30], segments=False)
    assert blocks[19] == blocks[20] and blocks[29] != blocks[30]


def test_windows_restart_at_segment_changes_without_join_windows(run, tmp_path, monkeypatch):
    """patchsolve.join_windows false: the tile levels still come from the solve, but intensity's common window
    restarts at the layout change as it does without the step."""
    _, out, _, _ = run
    cfg = config(tmp_path, out, join_windows=False)
    c = load_config(cfg)
    assert patchsolve.enabled(c) and not patchsolve.joined(c)
    assert patchsolve.joined(load_config(run[2]))
    seen = []
    original = intensity.joint_window
    monkeypatch.setattr(intensity, "joint_window", lambda b, s, joined=False: seen.append(joined) or original(b, s, joined))
    df = intensity.balanced_scale(c)
    assert seen == [False] and df["g"].notna().all()


def test_solve_refuses_ties_measured_from_other_inputs(run, tmp_path):
    _, out, _, _ = run
    cfg = config(tmp_path, out, min_pairs=31, output="other")
    with pytest.raises(RuntimeError, match="patchsolve run"):
        patchsolve.solve(load_config(cfg))


# ----- off by default: nothing else changes -----------------------------------------------------------------------

def test_off_by_default_and_settings_checked(tmp_path):
    cfg = load_config(synth.write_config(tmp_path / "c.yaml", tmp_path, tmp_path / "out", old_defaults=False))
    assert cfg["patchsolve"]["enabled"] is False
    assert patchsolve.load(cfg) == ({}, None) and patchsolve.digest(cfg) is None
    bad = synth.write_config(tmp_path / "bad.yaml", tmp_path, tmp_path / "out", old_defaults=False,
                             patchsolve={"enabled": True}, intensity={"per_slice": "slice"})
    errors, _ = preflight.combinations(load_config(bad))
    assert any("patchsolve.enabled needs intensity.per_slice: false" in m for m in errors)


def test_refstats_measures_on_the_patch_solve_scale(run, tmp_path):
    """With patchsolve on, refstats' measurer applies each tile slice's own shape (and intensity's tile levels from
    the solve), and statistics measured without it count as stale: windows set from them would misplace the
    neuropil."""
    _, out, cfg_path, maps = run
    cfg = load_config(cfg_path)
    off = {**cfg, "patchsolve": {**cfg["patchsolve"], "enabled": False}}
    go = {(3, "0-0"): (1.0, 0.0)}
    assert refstats.inputs_digest(cfg, go, [3], None) != refstats.inputs_digest(off, go, [3], None)
    m = refstats.Measurer.__new__(refstats.Measurer)
    m.cfg, m.fields, m.destreak, m.reference, m._tile_fields = cfg, {}, None, None, {}
    m.per_slice = True
    m.shapes, m.R = patchsolve.load(cfg)
    u, _ = tile_u(20, "1-0", 1, maps)

    class Cache:
        def read(self, row):
            return u.astype(np.float32)

    m.cache = Cache()
    got = m.corrected({"z": 20, "tile": "1-0", "segment": 1, "file": "f", "index": 20})
    h, w = u.shape
    fields = patchgrid.tile_fields(m.shapes.get((20, "1-0")), m.R, None, (h, w))     # as render applies it
    want = patchgrid.apply_fields(u.astype(np.float32), fields, (h, w), slice(0, h), slice(0, w))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-3)
    assert np.abs(got - u).max() > 100                                 # the slice's own map, not the identity


def test_refstats_digest_without_patchsolve_is_the_one_from_before(tmp_path):
    """refstats' chunk digests leave patchsolve out entirely when it is off, so statistics measured before the
    setting existed still count as current (the same six parts, hashed the same way)."""
    import hashlib
    from pipeline import refmask, shading
    cfg = load_config(synth.write_config(tmp_path / "c.yaml", tmp_path, tmp_path / "out", old_defaults=False,
                                         patchsolve={"enabled": False, "prior": 0.5}))
    go = {(3, "0-0"): (1.01, -20.0), (3, "0-1"): (0.99, 15.0), (4, "0-0"): (1.0, 0.0)}
    old = hashlib.sha256(json.dumps([refstats.settings_of(cfg), refmask.digest(refmask.settings_of(cfg)),
                                     shading.digest(cfg), patchgrid.digest(cfg), None,
                                     sorted((z, t, round(float(g), 6), round(float(o), 3))
                                            for (z, t), (g, o) in go.items() if z in [3])],
                                    sort_keys=True, default=str).encode()).hexdigest()[:16]
    assert refstats.inputs_digest(cfg, go, [3], None) == old
