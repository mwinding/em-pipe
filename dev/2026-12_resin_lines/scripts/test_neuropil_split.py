"""neuropil_split.py's measuring parts on synthetic planes: the classes keep their margin from the mask's edge,
a step is found in the class it is put in, and the band fit separates an offset from a gain about 150.

  python -m pytest dev/2026-12_resin_lines/scripts/test_neuropil_split.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
import neuropil_split as ns  # noqa: E402

G, B = 4, 32                      # 4 x 4 boxes of 32 px
N = G * B


def _planes(rng, nb=4, na=4):
    base = rng.uniform(70, 190, size=(N, N))          # tissue greys
    base[:, :8] = 230                                  # a resin strip on the left
    F = np.repeat(base[None], nb + na, axis=0) + rng.normal(0, 1, size=(nb + na, N, N))
    return np.clip(F, 1, 254), base


def test_class_masks_margin():
    med = np.full((N, N), 150.0)
    data = np.ones((N, N), bool)
    npm = np.zeros((N, N), bool)
    npm[:, :64] = True
    m = ns.class_masks(med, data, npm, npm, data, buffer_px=5)
    cols_np = np.flatnonzero(m["neuropil"].any(axis=0))
    cols_ot = np.flatnonzero(m["other"].any(axis=0))
    assert cols_np.max() == 63 - 5 and cols_ot.min() == 64 + 5
    assert not (m["neuropil"] & m["other"]).any()


def test_step_in_its_class_and_gain_fit():
    rng = np.random.default_rng(1)
    F, base = _planes(rng)
    nb = 4
    npm = np.zeros((N, N), bool)
    npm[:, 64:] = True                                 # right half neuropil
    # boxes in row 0: an offset of +6 everywhere; row 1: a gain about 150 (step 0.1 (grey - 150)) after the boundary
    F[nb:, :B] += 6
    F[nb:, B:2 * B] += 0.1 * (base[B:2 * B] - 150)
    med = np.median(F, axis=0)
    data = (F > 0).all(axis=0)
    m = ns.class_masks(med, data, npm, npm, data, buffer_px=2)
    s_np, lev_np, _ = ns.box_steps(F, nb, m["neuropil"], G, 50)
    s_ot, _, _ = ns.box_steps(F, nb, m["other"], G, 50)
    s_rs, _, _ = ns.box_steps(F, nb, m["resin"], G, 20)
    assert np.allclose(s_np[2:4], 6, atol=0.3) and np.allclose(s_ot[0:2], 6, atol=0.3)
    assert np.allclose(s_rs[0], 6, atol=0.3)            # the resin strip in box 0 has the offset too
    rest = np.r_[s_np[8:], s_ot[8:]]
    assert np.all(np.abs(rest[np.isfinite(rest)]) < 0.3) and np.isfinite(rest).sum() == 8   # rows 2-3: no step
    assert np.isnan(s_np[0]) and np.isnan(s_ot[3])      # no neuropil on the left, no other tissue on the right
    edges = [60, 120, 140, 160, 175, 196]
    lv, st = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s, lev, _ = ns.box_steps(F, nb, m["tissue"] & (med >= lo) & (med < hi), G, 30)
        lv.append(lev)
        st.append(s)
    c, g = ns.gain_fit(np.array(lv), np.array(st))
    assert np.allclose(c[:4], 6, atol=0.4) and np.allclose(g[:4], 0, atol=0.01)        # row 0: offset
    assert np.allclose(c[4:8], 0, atol=0.4) and np.allclose(g[4:8], 0.1, atol=0.01)    # row 1: gain about 150


class _Mask:
    """A neuropil mask placed in the plane: the right half, scored tissue everywhere."""

    def place(self, z, f, h, w, y0=0):
        npm = np.zeros((h, w), bool)
        npm[:, w // 2:] = True
        return npm, np.ones((h, w), bool), z


def test_second_volume_on_the_same_pixels(tmp_path):
    """A slab of the full volume's slices 10-33 (its z = full z - 10) without the full volume's step at z 20: the
    step is found in the full volume and not in the slab, on the same boxes; data missing in the slab is left out
    of both; the control finds nothing in either."""
    from types import SimpleNamespace
    from pipeline import omezarr
    from volume_compare import Volume
    rng = np.random.default_rng(4)
    base = rng.uniform(70, 190, size=(N, N))
    base[:, :8] = 230
    full = np.repeat(base[None], 40, axis=0) + rng.normal(0, 1, size=(40, N, N))
    slab = full[10:34].copy()
    full[20:, :, :64] += 6                                  # the step: left half, from z 20, in the full volume only
    full, slab = (np.clip(np.rint(d), 1, 254).astype(np.uint8) for d in (full, slab))
    slab[:, :B, :B] = 0                                     # no data in the slab's box 0-0
    for name, d in (("full", full), ("slab", slab)):
        omezarr.create(tmp_path / f"{name}.ome.zarr", d.shape, (8.0, 8.0, 8.0), num_scales=1, chunk=(8, 64, 64),
                       shard=(8, 128, 128))
        omezarr.open_scale(tmp_path / f"{name}.ome.zarr", 0)[...].write(d).result()
    args = SimpleNamespace(scale=0, grid=G, half=4, min_frac=0.1, band_min_frac=0.05,
                           bands=[60, 120, 140, 160, 175, 196], buffer_px=2, label="final")
    second = ("slab", Volume(tmp_path / "slab.ome.zarr"), -10)
    tab, info, *_ = ns.measure_place(Volume(tmp_path / "full.ome.zarr"), _Mask(), 20, args, "boundary", 40, 20, second)
    assert info["planes_before"] == [16, 19] and info["second_planes_before"] == [6, 9]
    f, s = (tab[tab["volume"] == v].set_index("box") for v in ("final", "slab"))
    assert np.isnan(f.loc["0-0", "step_tissue"]) and np.isnan(s.loc["0-0", "step_tissue"])   # not in the slab: neither
    assert np.allclose(f.loc[["0-1", "1-0", "1-1"], "step_other"], 6, atol=0.3)
    assert np.allclose(s[["step_other", "step_resin"]].dropna(), 0, atol=0.3)
    assert np.allclose(f.loc[["0-2", "0-3"], "step_neuropil"], 0, atol=0.3)
    cmp = ns.second_vs_first(tab, "final", "slab").set_index("class")
    assert cmp.loc["other", "final_median_abs"] > 5.5 and cmp.loc["other", "slab_median_abs"] < 0.3
    tab, info, *_ = ns.measure_place(Volume(tmp_path / "full.ome.zarr"), _Mask(), 30, args, "control -10", 40, 20,
                                     second)
    assert info["second_planes_after"] == [20, 23] and tab["boundary"].eq(20).all()
    assert np.allclose(tab["step_tissue"].dropna(), 0, atol=0.3)


def test_same_count_keeps_the_planes_nearest_the_boundary():
    assert ns.same_count([1, 2, 3, 4], [5, 6, 7, 8], [3, 4], [5, 6, 7]) == ([3, 4], [5, 6, 7], [3, 4], [5, 6, 7])


def test_paired():
    rng = np.random.default_rng(2)
    a = rng.normal(0, 5, 200)
    b = 1.5 * a + rng.normal(0, 0.2, 200)
    a[:10] = np.nan
    r = ns.paired(a, b)
    assert r["boxes"] == 190 and r["corr"] > 0.99
    assert abs(r["slope_other_on_neuropil"] - 1.5) < 0.05 and abs(r["slope_principal_axis"] - 1.5) < 0.05
