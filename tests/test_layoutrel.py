"""Tests for pipeline.layoutrel: an 8 x 8 (here 4 x 4) map per tile of each later tile layout, from the slices either
side of the layout change, applied to the whole layout and chained through the changes; on synthetic thumbnails whose
layouts each have a shading across the field that the overlaps cannot see."""

import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

import synth
from pipeline import intensity, layoutrel, overlaps, patchgrid, preflight, transforms, zrelations
from pipeline.config import load_config

GRID = 4
R0 = 30000.0
H, W = 48, 72                       # the field, px (tile px = thumbnail px here)
N = 12                              # slices per layout
LAYOUTS = [   # segment: {tile: (x0, y0, h, w)}
    {"0-0": (0, 0, 48, 40), "0-1": (32, 0, 48, 40)},           # two tiles side by side
    {"0-0": (0, 0, 28, 72), "1-0": (0, 20, 28, 72)},           # two tiles one above the other
    {"0-0": (4, 2, 44, 38), "0-1": (34, 2, 44, 36)},           # side by side again, the field smaller
]
YY, XX = np.mgrid[0:H, 0:W].astype(float)


def shade(seg):
    """Each layout's brightness error across the field (raw units): smooth on the scale of the patches and
    continuous across the overlaps, so the overlaps (and with them patchgrid and the tile balance) cannot see it.
    Layout 0: none; 1: a left-right ramp and darker field edges (a bowl); 2: the ramp the other way, brighter edges."""
    ramp = XX / (W - 1) - 0.5
    bowl = ramp ** 2 + (YY / (H - 1) - 0.5) ** 2
    return [np.zeros((H, W)), 1600.0 * ramp - 3000.0 * bowl, -900.0 * ramp + 2000.0 * bowl][seg]


GAIN = [1.0, 1.02, 0.97]                                            # each layout's gain about R0


def world(z):
    """True brightness of the field in slice z: tissue texture changing slowly along z, plain resin at the right."""
    rng = np.random.default_rng(5)
    a, b = (ndimage.gaussian_filter(rng.standard_normal((H, W)), 1.5) for _ in range(2))
    a, b = a / a.std(), b / b.std()
    t = z / 30.0
    x = R0 + 1500.0 * (np.cos(t) * a + np.sin(t) * b)
    x[:, 64:] = R0 + 5000.0
    return x


def segment_of(z):
    return z // N


def observed(z, rng=None):
    """{tile: (u, box)}: what each tile of slice z records (its flat-fielded values): the truth through the layout's
    gain and shading, plus a jump of the tile's own and pixel noise."""
    seg = segment_of(z)
    X = GAIN[seg] * (world(z) - R0) + R0 + shade(seg)
    jr = np.random.default_rng(1000 + z)
    out = {}
    for tile, (x0, y0, h, w) in LAYOUTS[seg].items():
        u = X[y0:y0 + h, x0:x0 + w] + jr.normal(0, 400)
        if rng is not None:
            u = u + rng.normal(0, 30, u.shape)
        out[tile] = (u, (x0, y0, h, w))
    return out


def overlap_bins(z, seg, us):
    (ta, (ua, (ax, ay, ah, aw))), (tb, (ub, (bx, by, bh, bw))) = sorted(us.items())
    x0, x1, y0, y1 = max(ax, bx), min(ax + aw, bx + bw), max(ay, by), min(ay + ah, by + bh)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    va, vb = ua[yy - ay, xx - ax].ravel(), ub[yy - by, xx - bx].ravel()
    xa, ya, xb, yb = (xx - ax).ravel(), (yy - ay).ravel(), (xx - bx).ravel(), (yy - by).ravel()
    rows = overlaps.patch_relations(va, vb, xa.astype(float), ya.astype(float), xb.astype(float), yb.astype(float),
                                    (ah, aw), (bh, bw), {"patch_grid": GRID, "patch_min_pairs": 20, "reject": 3.0})
    return [{"z": z, "a": ta, "b": tb, **r} for r in rows]


def write_run(out):
    """slices.csv, stitch / align transforms, preview thumbnails and stats, and the overlaps' patch bins."""
    for d in ("check", "stitch", "align", "preview/thumbs", "overlaps"):
        (out / "work" / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    t0 = datetime(2026, 9, 1)
    slices, stitch, align, index, stats, bins = [], [], [], [], [], []
    stacks = {}
    for z in range(N * len(LAYOUTS)):
        seg = segment_of(z)
        us = observed(z, rng)
        for tile, (u, (x0, y0, h, w)) in us.items():
            r, c = map(int, tile.split("-"))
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
    pd.DataFrame(slices).to_csv(out / "work" / "check" / "slices.csv", index=False)
    transforms.to_frame(stitch).to_csv(out / "work" / "stitch" / "tiles.csv", index=False)
    transforms.to_frame(align).to_csv(out / "work" / "align" / "transforms.csv", index=False)
    for name, st in stacks.items():
        np.save(out / "work" / "preview" / "thumbs" / name, np.stack(st))
    pd.DataFrame(index).to_csv(out / "work" / "preview" / "thumbs" / "index.csv", index=False)
    pd.DataFrame(stats).to_csv(out / "work" / "preview" / "stats.csv", index=False)
    pd.DataFrame(bins, columns=overlaps.PATCH_COLUMNS).to_csv(out / "work" / "overlaps" / "patches.csv", index=False)
    (out / "work" / "overlaps" / "patches.json").write_text(json.dumps({"patch_grid": GRID, "patch_min_pairs": 20}))


def config(tmp_path, out, name="config.yaml", **layoutrel_settings):
    return synth.write_config(
        tmp_path / name, tmp_path, out, old_defaults=False,
        overlaps={"enabled": True, "patch_grid": GRID, "patch_min_pairs": 20},
        patchgrid={"enabled": True, "every": 3, "reference": R0}, shading={"enabled": False},
        refmask={"enabled": False}, refstats={"enabled": False},
        intensity={"window": "median", "balance_source": "overlaps", "per_slice": False, "balance_z_distance": 0,
                   "balance_smooth_slices": 1, "smooth_slices": 5},
        layoutrel={"min_pairs": 30, **layoutrel_settings})


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("layoutrel")
    out = tmp / "out"
    write_run(out)
    off = config(tmp, out, "off.yaml", enabled=False)
    assert patchgrid.main(["--config", str(off)]) == 0
    on = config(tmp, out, "on.yaml", enabled=True, smooth=0.02)
    assert layoutrel.main(["--config", str(on)]) == 0
    return tmp, out, off, on


def corrected(cfg_path):
    """{z: (H, W) error field}: every slice on the common scale its tiles are balanced to (the shapes in use,
    intensity's per-slice tile balance), minus the truth, the mean over the covering tiles, and its median over the
    field taken out (the window sets each slice's level)."""
    cfg = load_config(cfg_path)
    shapes, R = patchgrid.load(cfg)
    bal = intensity.balanced_scale(cfg).set_index(["z", "tile"])
    out = {}
    for z in range(N * len(LAYOUTS)):
        seg = segment_of(z)
        acc, n = np.zeros((H, W)), np.zeros((H, W))
        for tile, (u, (x0, y0, h, w)) in observed(z).items():
            sg, sc = shapes.get((seg, tile), patchgrid.identity(GRID))
            ys, xs = np.arange(h), np.arange(w)
            u2 = patchgrid.on_grid(sg, ys, xs, h, w) * (u - R) + R + patchgrid.on_grid(sc, ys, xs, h, w)
            g, o = bal.loc[(z, tile), ["g", "o"]]
            c = g * u2 + o
            acc[y0:y0 + h, x0:x0 + w] += c - world(z)[y0:y0 + h, x0:x0 + w]
            n[y0:y0 + h, x0:x0 + w] += 1
        e = np.where(n > 0, acc / np.maximum(n, 1), np.nan)
        out[z] = e - np.nanmedian(e)
    return out


def step(err, z, gap, length):
    """Mean |change| over the field covered on both sides, between slices z + gap .. z + gap + length - 1 and
    z - gap - length .. z - gap - 1."""
    before = np.mean([err[q] for q in range(z - gap - length, z - gap)], axis=0)
    after = np.mean([err[q] for q in range(z + gap, z + gap + length)], axis=0)
    return float(np.nanmean(np.abs(after - before)))


def seams(cfg_path, segments=(1, 2)):
    """Per slice of the segments, the two tiles' values (as ``corrected``, before the median) where they overlap:
    the mean over slices of the median |c_a - c_b| along the overlap, and of the median |difference - its median|
    (a seam that varies along its length)."""
    cfg = load_config(cfg_path)
    shapes, R = patchgrid.load(cfg)
    bal = intensity.balanced_scale(cfg).set_index(["z", "tile"])
    level, spread = [], []
    for z in range(N * len(LAYOUTS)):
        seg = segment_of(z)
        if seg not in segments:
            continue
        vals = {}
        for tile, (u, (x0, y0, h, w)) in observed(z).items():
            sg, sc = shapes.get((seg, tile), patchgrid.identity(GRID))
            ys, xs = np.arange(h), np.arange(w)
            u2 = patchgrid.on_grid(sg, ys, xs, h, w) * (u - R) + R + patchgrid.on_grid(sc, ys, xs, h, w)
            g, o = bal.loc[(z, tile), ["g", "o"]]
            full = np.full((H, W), np.nan)
            full[y0:y0 + h, x0:x0 + w] = g * u2 + o
            vals[tile] = full
        a, b = vals.values()
        d = (a - b)[np.isfinite(a) & np.isfinite(b)]
        level.append(np.median(np.abs(d)))
        spread.append(np.median(np.abs(d - np.median(d))))
    return float(np.mean(level)), float(np.mean(spread))


# ----- parts ---------------------------------------------------------------------------------------------------

def test_changes_and_pairs():
    sl = pd.DataFrame({"z": np.repeat(np.arange(10), 2), "tile": ["a", "b"] * 10,
                       "segment": np.repeat([0] * 4 + [1] * 3 + [2] * 3, 2)})
    ch = layoutrel.changes(sl)
    assert ch == [(3, 4, 0, 1), (6, 7, 1, 2)]
    assert layoutrel.pair_list(sl, ch[0], 1) == [(3, 4)]
    assert layoutrel.pair_list(sl, ch[0], 3) == [(3, 4), (2, 5), (1, 6)]
    assert layoutrel.pair_list(sl, ch[1], 5) == [(6, 7), (5, 8), (4, 9)]     # held to the later segment's 3 slices


def _bins_of(G, C, rng):
    """Bins of one new tile against a fixed old side, two old patches per new patch, from a known map per patch."""
    rows = []
    for p in range(G.size):
        for k in range(2):
            m = R0 + rng.normal(0, 2000)                            # the bin's centre on the old side (c1)
            # c1 = G (c2 - R) + R + C  ->  c2 = (c1 - R - C) / G + R  =  gain c1 + offset
            g, c = G.ravel()[p], C.ravel()[p]
            rows.append({"tile2": "0-0", "p2": p, "gain": 1 / g, "offset": R0 - (R0 + c) / g, "centre": m,
                         "n": 1000 + 500 * k, "cnr": 20.0})
    return pd.DataFrame(rows)


def test_solve_maps_recovers_a_known_relation():
    """With hardly any smoothness or pull the solve gives a map of independent patches back exactly; with render's
    (each neighbour tie half a patch's data, the old side fixed) a smooth map keeps its shape, its ends drawn in a
    little (the neighbour ties pull each border patch towards the one inside it)."""
    rng = np.random.default_rng(0)
    G = np.exp(rng.normal(0, 0.03, (GRID, GRID)))
    C = 300 * rng.normal(size=(GRID, GRID))
    bins = _bins_of(G, C, rng)
    Gs, Cs = layoutrel.solve_maps(bins, ["0-0"], GRID, R0, 1e-8, 0.0, np.ones(len(bins)))["0-0"]
    assert np.abs(np.log(Gs / G)).max() < 1e-6 and np.abs(Cs - C).max() < 1e-3
    yy, xx = np.mgrid[0:GRID, 0:GRID] / (GRID - 1) - 0.5
    G, C = np.exp(0.04 * xx), 800 * xx - 500 * yy
    bins = _bins_of(G, C, rng)
    maps = layoutrel.solve_maps(bins, ["0-0"], GRID, R0, 0.5, 0.005, np.ones(len(bins)))
    Gs, Cs = maps["0-0"]
    slope = np.polyfit(C.ravel(), Cs.ravel(), 1)[0]
    assert np.corrcoef(C.ravel(), Cs.ravel())[0, 1] > 0.98 and 0.6 < slope <= 1.0
    assert 0.6 < np.polyfit(np.log(G).ravel(), np.log(Gs).ravel(), 1)[0] <= 1.0
    assert np.abs(layoutrel.mismatch(bins, maps, R0, GRID)).max() < 0.3 * np.abs(
        layoutrel.mismatch(bins, None, R0, GRID)).max()


def test_pooled_pairs_each_get_a_level_of_their_own():
    """Bins of two slice pairs, the second's old slice brighter by 400 and 2 % in gain as a whole: with a level per
    pair the map is the first pair's; without, it is pulled half way to the second's."""
    rng = np.random.default_rng(2)
    G = np.exp(rng.normal(0, 0.02, (GRID, GRID)))
    C = 300 * rng.normal(size=(GRID, GRID))
    one = _bins_of(G, C, rng)
    two = _bins_of(G, C, rng)
    # the second pair's old slice reads c1' = 1.02 (c1 - R) + R + 400: c2 = gain c1 + offset = gain / 1.02 c1'
    # + offset + gain (R - (R + 400) / 1.02)
    two["offset"] = two["offset"] + two["gain"] * (R0 - (R0 + 400) / 1.02)
    two["gain"] = two["gain"] / 1.02
    two["centre"] = 1.02 * (two["centre"] - R0) + R0 + 400
    bins = pd.concat([one, two], ignore_index=True)
    group = np.r_[np.zeros(len(one), int), np.ones(len(two), int)]
    kw = dict(grid=GRID, R=R0, smooth=1e-8, pull=0.0, gw=np.ones(len(bins)))
    Gs, Cs = layoutrel.solve_maps(bins, ["0-0"], group=group, **kw)["0-0"]
    # (the second pair's C is 1.02 C + 400: a level per pair takes the 400 and leaves 2 % of C, up to ~20 here)
    assert np.abs(np.log(Gs / G)).max() < 1e-3 and np.abs(Cs - C).max() < 0.03 * np.abs(C).max()
    _, Cn = layoutrel.solve_maps(bins, ["0-0"], **kw)["0-0"]
    assert np.median(np.abs(Cn - C)) > 100


def test_compose_is_the_map_after_the_shape_up_to_a_tile_level():
    rng = np.random.default_rng(1)
    base = (np.exp(rng.normal(0, 0.03, (GRID, GRID))), rng.normal(0, 200, (GRID, GRID)))
    G, C = np.exp(rng.normal(0, 0.03, (GRID, GRID))), rng.normal(0, 300, (GRID, GRID))
    sg, sc = layoutrel.compose(base, G, C)
    assert abs(sg.mean() - 1) < 1e-12 and abs(sc.mean()) < 1e-9
    v = R0 + rng.normal(0, 2000, (GRID, GRID))
    want = G * (base[0] * (v - R0) + R0 + base[1] - R0) + R0 + C
    got = sg * (v - R0) + R0 + sc
    # want = a got + b with one a and b for the tile (the level the tile balance sets)
    A = np.c_[got.ravel(), np.ones(got.size)]
    coef = np.linalg.lstsq(A, want.ravel(), rcond=None)[0]
    np.testing.assert_allclose(A @ coef, want.ravel(), atol=1e-6)


def test_carry_moves_a_relation_onto_both_sides_scales():
    bins = pd.DataFrame({"gain": [1.05], "offset": [-900.0], "centre": [31000.0]})
    a1, b1, a2, b2 = np.array([0.98]), np.array([500.0]), np.array([1.03]), np.array([-200.0])
    c = layoutrel.carry(bins, a1, b1, a2, b2)
    u1 = np.array([29000.0, 31000.0, 34000.0])
    u2 = 1.05 * u1 - 900
    c1, c2 = a1 * u1 + b1, a2 * u2 + b2
    np.testing.assert_allclose(c["gain"][0] * c1 + c["offset"][0], c2)
    assert abs(c["centre"][0] - (0.98 * 31000 + 500)) < 1e-9


# ----- the whole step on a synthetic run ----------------------------------------------------------------------

def test_relations_remove_the_steps_at_both_layout_changes(run):
    """Three layouts, each with its own shading across the field (invisible to the overlaps): without the relations
    the field steps at both changes, with them the step is small next to and far from each change (a map fixed per
    layout, not a ramp), and at the second change too (the relations chain). Weak smoothness here (0.02), so the
    test sees the mechanism; render's (the default) draws a curved shading in, below."""
    tmp, out, off, on = run
    e_off, e_on = corrected(off), corrected(on)
    for zc in (N, 2 * N):
        for gap, length in ((0, 3), (4, 3)):
            before, after = step(e_off, zc, gap, length), step(e_on, zc, gap, length)
            assert before > 250, (zc, gap, before)
            assert after < 0.3 * before, (zc, gap, before, after)
    info = json.loads((out / "work" / "layoutrel" / "relations.json").read_text())
    assert [c["change"] for c in info["changes"]] == [N, 2 * N]
    for c in info["changes"]:
        assert c["mismatch_robust_sd_raw"]["after"] < 0.5 * c["mismatch_robust_sd_raw"]["before"]
    assert (out / "qc" / "layoutrel.png").exists() and (out / "work" / "layoutrel" / "bins.csv").exists()


def test_render_smoothness_leaves_part_of_a_curved_shading(run, tmp_path):
    """With render's neighbour ties (the default smooth 0.5: each tie half a patch's data) the relations still take
    out most of the steps, but a shading curved on the scale of a few patches (the bowl here) is drawn in."""
    tmp, out, off, on = run
    cfg = config(tmp_path, out, "default.yaml", enabled=True, output="default")
    assert layoutrel.main(["--config", str(cfg)]) == 0
    e_off, e_on, e_def = corrected(off), corrected(on), corrected(cfg)
    for zc in (N, 2 * N):
        before, weak, default = (step(e, zc, 4, 3) for e in (e_off, e_on, e_def))
        assert default < 0.6 * before and default > weak, (zc, before, weak, default)


def test_the_second_relation_is_relative_to_the_corrected_first_layout(run, tmp_path):
    """Chaining: the second change's relation brings layout 2 onto layout 1 as corrected by its own relation. With
    the first relation left out, layout 1 steps against layout 0 again and layout 2, matched to corrected layout 1,
    steps against uncorrected layout 1 at the second change."""
    tmp, out, off, on = run
    rel, R = layoutrel.load(load_config(on))
    second = config(tmp_path, out, "second.yaml", enabled=True, output="second")
    layoutrel.write(load_config(second), {k: v for k, v in rel.items() if k[0] == 2}, R, GRID)
    e_off, e_on, e_second = corrected(off), corrected(on), corrected(second)
    assert step(e_second, N, 0, 3) > 0.8 * step(e_off, N, 0, 3)
    assert step(e_second, 2 * N, 0, 3) > 3 * step(e_on, 2 * N, 0, 3)


def test_more_slice_pairs_give_the_same_relations(run, tmp_path):
    """Three slice pairs pooled (each pair with a level of its own: every slice's tiles are balanced to their own
    mean) take the steps out as render's single pair does."""
    tmp, out, off, on = run
    cfg = config(tmp_path, out, "pairs3.yaml", enabled=True, output="pairs3", pairs=3, smooth=0.02)
    assert layoutrel.main(["--config", str(cfg)]) == 0
    a, _ = layoutrel.load(load_config(on))
    b, _ = layoutrel.load(load_config(cfg))
    assert set(a) == set(b)
    e_off, e_one, e_three = corrected(off), corrected(on), corrected(cfg)
    for zc in (N, 2 * N):
        for gap in (0, 4):
            before, one, three = (step(e, zc, gap, 3) for e in (e_off, e_one, e_three))
            assert three < 0.3 * before and abs(three - one) < 0.15 * before, (zc, gap, before, one, three)
    info = json.loads((out / "work" / "layoutrel" / "pairs3" / "relations.json").read_text())
    assert info["changes"][0]["pairs"] == [[N - 1, N], [N - 2, N + 1], [N - 3, N + 2]]


def test_shapes_and_digests_with_and_without(run):
    """Off: patchgrid's shapes and digest are the ones without the step; on: the later layouts' shapes are
    composed and the digest names them (render's plan, refstats and zrelations change with it; tests/test_render.py
    checks the plan)."""
    tmp, out, off, on = run
    c_off, c_on = load_config(off), load_config(on)
    s_off, R1 = patchgrid.load(c_off)
    s_on, R2 = patchgrid.load(c_on)
    assert R1 == R2 and set(s_off) == set(s_on)
    for key in s_off:
        same = all(np.array_equal(a, b) for a, b in zip(s_off[key], s_on[key]))
        assert same == (key[0] == 0), key                              # layout 0 has no relation
    assert patchgrid.digest(c_off) != patchgrid.digest(c_on)
    assert layoutrel.digest(c_off) is None and len(layoutrel.digest(c_on)) == 64
    bare = {k: v for k, v in c_off.items() if k != "layoutrel"}
    assert patchgrid.digest(bare) == patchgrid.digest(c_off)
    assert patchgrid.load(bare)[1] == R1 and all(
        np.array_equal(a, b) for k in s_off for a, b in zip(patchgrid.load(bare)[0][k], s_off[k]))


# ----- settings, outputs, off by default ------------------------------------------------------------------------

def test_off_by_default_and_settings_checked(tmp_path):
    cfg = load_config(synth.write_config(tmp_path / "c.yaml", tmp_path, tmp_path / "out", old_defaults=False))
    assert cfg["layoutrel"]["enabled"] is False and cfg["zrelations"]["output"] is None
    assert layoutrel.load(cfg) == ({}, None) and layoutrel.digest(cfg) is None
    for extra, msg in (({"patchsolve": {"enabled": True}}, "cannot both be on"),
                       ({"patchgrid": {"enabled": False}}, "needs patchgrid.enabled"),
                       ({"layoutrel": {"enabled": True, "pairs": 0}}, "pairs must be at least 1")):
        sections = {"layoutrel": {"enabled": True}, "overlaps": {"enabled": True, "patch_grid": 8}}
        for k, v in extra.items():
            sections[k] = {**sections.get(k, {}), **v}
        bad = synth.write_config(tmp_path / "bad.yaml", tmp_path, tmp_path / "out", old_defaults=False, **sections)
        errors, _ = preflight.combinations(load_config(bad))
        assert any(msg in m for m in errors), (extra, errors)
    for extra, msg in (({"grid": "fields"}, "grid must be one of"), ({"grid": "field", "pairs": 2}, "one slice pair"),
                       ({"lambda1": 1.0}, "below 1")):
        bad = synth.write_config(tmp_path / "bad.yaml", tmp_path, tmp_path / "out", old_defaults=False,
                                 layoutrel={"enabled": True, **extra}, overlaps={"enabled": True, "patch_grid": 8})
        errors, _ = preflight.combinations(load_config(bad))
        assert any(msg in m for m in errors), (extra, errors)


# ----- grid: field (render's cells on the intersection of the two slices' bounds) ------------------------------

def test_overlap_box_is_clipped_at_its_left_and_top_as_render_does():
    assert layoutrel.overlap_box((0, 0, 1000, 800), (100, 50, 1200, 900), 200) == (300.0, 250.0, 700.0, 550.0)
    assert layoutrel.overlap_box((0, 0, 300, 300), (0, 0, 300, 300), 200) == (0.0, 0.0, 300.0, 300.0)
    assert layoutrel.overlap_box((0, 0, 10, 10), (20, 20, 30, 30), 0) is None


def test_solve_field_gives_the_relation_of_q_to_p():
    """Two coinciding 8 x 8 grids, cells related by a known affine (smooth across the grid): with hardly any
    neighbour ties or pulls the relation is the cells' own; with render's (ties as strong as a cell pair, both sides
    free, 1 % pulls) it keeps the pattern and draws its ends in a little."""
    n = layoutrel.FIELD_CELLS
    yy, xx = np.mgrid[0:n, 0:n] / (n - 1) - 0.5
    g = np.exp(0.03 * xx).ravel()                               # c2 = g c1 + o: the new image against the old
    o = (600 * yy - 400 * xx).ravel() - (g - 1) * R0
    s0, s1 = R0 - 8000, R0 + 8000
    cells = pd.DataFrame({"cell": np.arange(n * n), "gain": g, "offset": o, "centre": R0, "lo": R0 - 5000.0,
                          "hi": R0 + 5000.0})
    # (some pull is needed: p = q = 0 meets every match, the pulls towards no change fix the maps' common scale)
    a, b, has = layoutrel.solve_field(cells, 1e-8, 1e-6, 1e-6, s0, s1)
    G, C = layoutrel.field_to_c(a, b, s0, s1, R0)
    np.testing.assert_allclose(G, 1 / g, rtol=1e-4)            # c1 = (c2 - o) / g
    np.testing.assert_allclose(C, (R0 - o) / g - R0, atol=0.5)
    assert has.all()
    a, b, _ = layoutrel.solve_field(cells, 1.0, 0.01, 0.01, s0, s1)
    G, C = layoutrel.field_to_c(a, b, s0, s1, R0)
    want = (R0 - o) / g - R0
    assert np.corrcoef(want, C)[0, 1] > 0.98 and 0.5 < np.polyfit(want, C, 1)[0] <= 1.02


def test_ransac_line_ols_is_biased_where_both_slices_differ_and_rma_is_not():
    """Two slices of the same texture with differences of their own on both sides (as two slices 8 nm apart): the
    least-squares line (render's) comes out with a gain below the true one, the reduced major axis does not; both
    find the line through a minority of outliers."""
    rng = np.random.default_rng(3)
    t = rng.normal(0, 1000, 20000)
    x = R0 + t + rng.normal(0, 600, t.size)
    y = R0 + 1.02 * t + 300 + rng.normal(0, 600, t.size)
    y[:2000] += 5000                                            # a tenth far off the line
    g_ols, _, inl = layoutrel.ransac_line(x, y, 8000.0, np.random.default_rng(0))
    g_rma, o_rma, _ = layoutrel.ransac_line(x, y, 8000.0, np.random.default_rng(0), line="rma")
    assert inl[:2000].mean() < 0.05 and inl[2000:].mean() > 0.5     # within 0.1 of the range: most of the rest
    assert g_ols < 0.85 and abs(g_rma - 1.02) < 0.04
    assert abs(g_rma * R0 + o_rma - (R0 + 300)) < 60


def test_field_on_tile_samples_the_field_at_the_tile_patch_centres():
    n = layoutrel.FIELD_CELLS
    C = np.arange(n * n, dtype=float)
    G = np.ones(n * n)
    box = (100.0, 50.0, 800.0, 400.0)                           # cells of 100 x 50 px
    # a tile covering exactly the box: its 8 x 8 patch centres are the cell centres
    Gt, Ct = layoutrel.field_on_tile(G, C, box, transforms.translation(100, 50), (400, 800), 8)
    np.testing.assert_allclose(Ct, C.reshape(n, n), atol=1e-9)
    # the right half of the box as a tile of its own: its patch centres fall between the cells' (bilinear)
    Gt, Ct = layoutrel.field_on_tile(G, C, box, transforms.translation(500, 50), (400, 400), 8)
    assert Ct[0, 0] == pytest.approx(4 - 0.25) and Ct[0, -1] == pytest.approx(7.0)


def test_field_grid_takes_out_the_steps_and_keeps_the_seams(run, tmp_path):
    """render's grid (one map over the field, every new tile its part of it; a RANSAC line per cell, as render's
    filter): the steps at both changes fall, near and far, with weak ties and with render's; where the new tiles
    overlap they agree better than the maps fitted per tile (grid tile at render's weights), whose seams vary along
    their length."""
    tmp, out, off, on = run
    weak = config(tmp_path, out, "weak.yaml", enabled=True, output="weak", grid="field", neighbour=0.05)
    fcfg = config(tmp_path, out, "field.yaml", enabled=True, output="field", grid="field")
    tcfg = config(tmp_path, out, "tile.yaml", enabled=True, output="tile")
    for c in (weak, fcfg, tcfg):
        assert layoutrel.main(["--config", str(c)]) == 0
    # with weak ties the mechanism alone: the field map at the first change is layout 1's shading taken back out
    with np.load(out / "work" / "layoutrel" / "weak" / "fields.npz") as f:
        box, Cf = f["box"][0], f["C"][0]
    n = layoutrel.FIELD_CELLS
    cx = box[0] + (np.arange(n) + 0.5) * box[2] / n - 0.5
    cy = box[1] + (np.arange(n) + 0.5) * box[3] / n - 0.5
    want = -shade(1)[np.clip(np.rint(cy).astype(int), 0, H - 1)][:, np.clip(np.rint(cx).astype(int), 0, W - 1)]
    tissue = cx < 60                                            # the resin columns at the right left out
    assert np.corrcoef(Cf[:, tissue].ravel(), want[:, tissue].ravel())[0, 1] > 0.9
    e_off, e_weak, e_field = corrected(off), corrected(weak), corrected(fcfg)
    for zc in (N, 2 * N):
        for gap in (0, 4):
            before, w_, r_ = (step(e, zc, gap, 3) for e in (e_off, e_weak, e_field))
            assert w_ < 0.25 * before and r_ < 0.35 * before, (zc, gap, before, w_, r_)
    s_off, s_field, s_tile = seams(off), seams(fcfg), seams(tcfg)
    assert s_field[0] < 0.8 * s_tile[0] and s_field[1] < 0.8 * s_tile[1], (s_off, s_field, s_tile)
    info = json.loads((out / "work" / "layoutrel" / "field" / "relations.json").read_text())
    rec = info["changes"][0]
    assert rec["grid"] == "field" and rec["cells_with_data"] > 50
    assert rec["mismatch_robust_sd_raw"]["after"] < 0.5 * rec["mismatch_robust_sd_raw"]["before"]
    with np.load(out / "work" / "layoutrel" / "field" / "fields.npz") as f:
        assert list(f["change"]) == [N, 2 * N] and f["G"].shape == (2, 8, 8)
    # the reduced major axis through the RANSAC cells instead of least squares: the same, end to end
    rcfg = config(tmp_path, out, "rma.yaml", enabled=True, output="rma", grid="field", line="rma")
    assert layoutrel.main(["--config", str(rcfg)]) == 0
    e_rma = corrected(rcfg)
    for zc in (N, 2 * N):
        assert step(e_rma, zc, 4, 3) < 0.35 * step(e_off, zc, 4, 3)
    assert seams(rcfg)[1] < 0.8 * s_tile[1]


def test_zrelations_output_keeps_its_own_files_and_the_old_identity(tmp_path):
    """zrelations.output puts a variant's relations in their own folder; the identity recorded with each chunk is the
    one from before the setting existed (its two settings), so existing chunks stay current."""
    out = tmp_path / "out"
    base = load_config(synth.write_config(tmp_path / "a.yaml", tmp_path, out, old_defaults=False))
    var = load_config(synth.write_config(tmp_path / "b.yaml", tmp_path, out, old_defaults=False,
                                         zrelations={"output": "lr"}))
    assert zrelations.zr_path(base, "relations.csv") == out / "work" / "zrelations" / "relations.csv"
    assert zrelations.zr_path(var, "relations.csv") == out / "work" / "zrelations" / "lr" / "relations.csv"
    assert zrelations._settings(base) == {"min_tissue": 0.05, "chunk_slices": 100} == zrelations._settings(var)
