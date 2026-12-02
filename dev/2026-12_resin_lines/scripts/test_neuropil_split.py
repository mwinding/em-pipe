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


def test_paired():
    rng = np.random.default_rng(2)
    a = rng.normal(0, 5, 200)
    b = 1.5 * a + rng.normal(0, 0.2, 200)
    a[:10] = np.nan
    r = ns.paired(a, b)
    assert r["boxes"] == 190 and r["corr"] > 0.99
    assert abs(r["slope_other_on_neuropil"] - 1.5) < 0.05 and abs(r["slope_principal_axis"] - 1.5) < 0.05
