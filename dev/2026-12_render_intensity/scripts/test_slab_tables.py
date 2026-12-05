"""slab_tables.py: a step from one plane to the next has a ramp of under one plane; the same change spread linearly over
64 slices reads about 51 slices from 10 % to 90 %; near, far48 and far96 steps of a step are the step itself.

  python -m pytest dev/2026-12_render_intensity/scripts/test_slab_tables.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slab_tables as st  # noqa: E402


def zf(tmp_path, name, series):
    rows = []
    for vol, vals in series.items():
        for cls in ("resin", "tissue"):
            for box, sgn in (("0-0", 1), ("0-1", -1), ("1-0", 1)):
                rows += [(f"{vol} {cls}", z, box, 150 + sgn * v, 0.0) for z, v in enumerate(vals)]
    d = tmp_path / name
    d.mkdir()
    pd.DataFrame(rows, columns=["series", "z", "box", "value", "resid"]).to_csv(d / "zflicker.csv", index=False)
    return d


def test_step_and_ramp(tmp_path):
    z = np.arange(32)
    step = np.where(z >= 16, 6.0, 0.0)
    centres = 8 * z + 4                                        # slices, boundary at slice 128
    ramp = np.clip((centres - 96) / 64, 0, 1) * 6.0            # 0 at slice 96, 6 at slice 160
    d = zf(tmp_path, "s3", {"final": step, "slab": ramp})
    out = tmp_path / "t.md"
    assert st.main(["--zflicker-s3", str(d), "--volumes", "final,slab", "--out", str(out)]) == 0
    s = pd.read_csv(out.with_suffix(".steps_s3.csv")).set_index(["class", "volume"])
    f = s.loc[("tissue", "final")]
    assert f["near_median_abs"] == 6.0 and f["far48_median_abs"] == 6.0 and f["far96_median_abs"] == 6.0
    assert f["far48_signed_median"] == 6.0 and f["ramp_10_90_slices"] < 8
    r = s.loc[("tissue", "slab")]
    assert 45 <= r["ramp_10_90_slices"] <= 58
    assert r["near_median_abs"] < 6.0 and r["far96_median_abs"] == 6.0


def test_ramp_width_flat_is_nan():
    assert np.isnan(st.ramp_width(np.zeros(32), 16, 6, 6))
