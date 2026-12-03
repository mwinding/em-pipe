"""keyframe_check.py on the synthetic run of tests/test_kfshading.py (a shading that drifts across tile 0-0 within
the segment; tile 0-1 steady): the outputs are written, the drifting tile's keyframes change along z far more than
they scatter about a line, the steady tile's hardly change."""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tests"))
import keyframe_check  # noqa: E402
import test_kfshading as tk  # noqa: E402


def test_check_runs_and_sees_the_drift(tmp_path):
    out = tmp_path / "out"
    tk.write_run(out)
    cfg = tk.config(tmp_path, out)
    assert tk.shading.main(["--config", str(cfg)]) == 0
    sl = pd.read_csv(out / "work" / "check" / "slices.csv", dtype={"tile": str})
    (out / "work" / "intensity").mkdir(parents=True)
    sl[["z", "tile"]].assign(lo=25000.0, hi=35000.0).to_csv(out / "work" / "intensity" / "levels.csv", index=False)
    keyframe_check.main(["--config", str(cfg), "--out", str(tmp_path / "check"), "--window", "20", "--halves",
                         "--shapes", ""])
    df = pd.read_csv(tmp_path / "check" / "fields_W20.csv", dtype={"tile": str})
    mixed = df[df["variant"] == "mixed"].set_index("tile")
    # 0-0: a slope of 10 % over the segment (keyframes 40 slices apart: about 6.8 % across the tile, edge to edge)
    assert mixed.loc["0-0", "change_p90_abs"] > 5 * mixed.loc["0-0", "jitter_p90"]
    assert mixed.loc["0-1", "change_p90_abs"] < 0.2 * mixed.loc["0-0", "change_p90_abs"]
    assert (df["variant"] == "halves (even - odd)").sum() == 2
    for name in ("W20_mixed/keyframes.npz", "W20_tissue/keyframes.json", "W20_resin/keyframes.npz",
                 "profiles_W20.png", "variants_W20.csv", "windows_W20.csv"):
        assert (tmp_path / "check" / name).exists(), name
    info = json.loads((tmp_path / "check" / "check_W20.json").read_text())
    assert info["window"] == 20 and info["greys_per_unit"]["0"] > 0
