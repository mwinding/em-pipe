"""slab_profiles.py: a sharp step counts whole in the near and the far step; the same change spread as a ramp over
about 6 planes counts only in part near the boundary and whole far from it; the profile follows each.

  python -m pytest dev/2026-12_patch_solve/scripts/test_slab_profiles.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slab_profiles as sp  # noqa: E402


def test_step_and_ramp(tmp_path):
    n, b = 32, 16
    z = np.arange(n)
    step = np.where(z >= b, 6.0, 0.0)
    ramp = np.clip((z - (b - 3) + 0.5) / 6, 0, 1) * 6.0              # 0 to 6 over planes 13-18
    rows = []
    for box, sgn in (("0-0", 1), ("0-1", -1), ("1-0", 1)):
        for cls in ("resin", "tissue"):
            rows += [("final " + cls, int(i), box, 100 + sgn * step[i], 0.0) for i in z]
            rows += [("slab " + cls, int(i), box, 100 + sgn * ramp[i], 0.0) for i in z]
    rows += [("slab resin", int(i), "1-1", 140.0, 0.0) for i in z]   # a box the final has only in planes 0-9:
    rows += [("final resin", int(i), "1-1", 140.0, 0.0) for i in z[:10]]   # no far step there, left out
    d = tmp_path / "zf"
    d.mkdir()
    pd.DataFrame(rows, columns=["series", "z", "box", "value", "resid"]).to_csv(d / "zflicker.csv", index=False)
    sp.main(["--zflicker", str(d), "--boundary-plane", str(b), "--z0", "3151", "--out", str(tmp_path / "out")])
    s = pd.read_csv(tmp_path / "out" / "profile_summary.csv").set_index(["class", "volume"])
    assert s.loc[("resin", "final"), "near_median_abs"] == 6 and s.loc[("resin", "final"), "far_median_abs"] == 6
    assert 3 < s.loc[("resin", "slab"), "near_median_abs"] < 5.5 and s.loc[("resin", "slab"), "far_median_abs"] == 6
    assert s.loc[("tissue", "slab"), "far_signed_by_final_median"] == 6      # the same direction in every box
    assert s.loc[("resin", "slab"), "far_signed_by_final_median"] == 6 and s.loc[("resin", "slab"), "boxes"] == 3
    M = np.array([100 + step, 100 - step]).T
    np.testing.assert_allclose(sp.profile(M, b, 6, 6, np.array([1, -1])), step)
    assert (tmp_path / "out" / "profiles.png").exists()
