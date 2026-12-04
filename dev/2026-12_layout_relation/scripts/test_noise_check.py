"""noise_check.py on the synthetic three-layout run of tests/test_layoutrel.py: every kind of relation is solved, the
single pairs at a change agree with each other far better than the change's pattern is large, and the controls (no
layout change) find hardly any pattern."""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(HERE))
import noise_check  # noqa: E402
import test_layoutrel as tl  # noqa: E402
from pipeline import intensity, patchgrid  # noqa: E402


def test_noise_check_on_the_synthetic_run(tmp_path):
    out = tmp_path / "out"
    tl.write_run(out)
    off = tl.config(tmp_path, out, "off.yaml", enabled=False)
    on = tl.config(tmp_path, out, "on.yaml", enabled=True, smooth=0.02)
    assert patchgrid.main(["--config", str(off)]) == 0
    assert intensity.main(["--config", str(off)]) == 0
    noise_check.main(["--config", str(on), "--final", str(off), "--out", str(tmp_path / "nc"), "--offsets", "2",
                      "--control-gap", "3"])
    s = pd.read_csv(tmp_path / "nc" / "summary.csv")
    for zc in (tl.N, 2 * tl.N):
        here = s[s["change"] == zc]
        assert set(here["kind"]) == {"pair", "pooled", "control_old", "control_new", "between single pairs"}
        size = float(here.loc[(here["kind"] == "pair") & (here["i"] == 0), "robust_sd"].iloc[0])
        between = float(here.loc[here["kind"] == "between single pairs", "sd_median"].iloc[0])
        controls = here.loc[here["kind"].str.startswith("control"), "robust_sd"].max()
        assert between < 0.3 * size and controls < 0.3 * size, here
    assert (tmp_path / "nc" / "patterns.png").exists()
