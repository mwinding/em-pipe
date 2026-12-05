"""smears.py helpers: the z weights pair plane centres; the masked smoothing ignores what lies off the mask; the z
band keeps a bump and drops a slow trend; the local gain recovers b = 1.1 a + 5 on a texture; the masked
autocorrelation of a smooth field falls with the lag.

  python -m pytest dev/2026-12_patch_solve/scripts/test_smears.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smears as sm  # noqa: E402


def test_z_weights():
    assert sm.z_weights(3151, 16) == (196, 0.9375)    # slices 3151-3166 ~ final planes 196 (1/16) and 197 (15/16)
    assert sm.z_weights(3152, 16) == (197, 0.0)


def test_masked_smoothing_ignores_off_mask():
    v = np.full((60, 60), 220.0)
    m = np.zeros((60, 60), bool)
    m[:, :30] = True
    v[:, 30:] = 90.0                                   # tissue next to the resin: must not pull the resin down
    s = sm.msmooth(v, m, 5)
    assert np.allclose(s[:, :30], 220.0)


def test_box_mean_and_moments_gain():
    rng = np.random.default_rng(0)
    a = 120 + 30 * rng.standard_normal((64, 64))
    b = 1.1 * a + 5
    m = np.ones_like(a, bool)
    M = sm.Moments(a, b, m, 4)
    assert M.m.shape == (16, 16) and M.cells().all()
    g = M.gain(3)
    assert np.allclose(g[4:-4, 4:-4], 1.1, atol=1e-6)
    fa, fb = M.smooth(3)
    assert np.allclose(fb, 1.1 * fa + 5, atol=1e-6)


def test_z_band_keeps_bump_drops_trend():
    z = np.arange(400, dtype=float)
    s = 0.05 * z + np.where((z >= 190) & (z < 210), 3.0, 0.0)
    s[50] = np.nan
    bd = sm.z_band(s[:, None], 40)[:, 0]
    assert np.isnan(bd[50])
    assert bd[200] > 2.0
    assert abs(np.nanmedian(bd[300:380])) < 0.5


def test_autocorr_falls_with_lag():
    rng = np.random.default_rng(1)
    from scipy import ndimage
    x = ndimage.gaussian_filter(rng.standard_normal((80, 80)), 4)
    m = np.ones_like(x, bool)
    m[:, 60:] = False
    num, den = sm.autocorr_sums(x - x[m].mean(), m, 20)
    c = num / den
    assert c[0] > c[4] > c[12]
