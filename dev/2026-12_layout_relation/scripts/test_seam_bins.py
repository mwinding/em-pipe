"""seam_bins.py on the synthetic three-layout run of tests/test_layoutrel.py: a row per version and segment, and the
steps are those of the levels (the tiles of the base run balanced on their overlaps: small)."""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(HERE))
import seam_bins  # noqa: E402
import test_layoutrel as tl  # noqa: E402
from pipeline import intensity, layoutrel, patchgrid  # noqa: E402


def test_seam_bins_on_the_synthetic_run(tmp_path):
    out = tmp_path / "out"
    tl.write_run(out)
    off = tl.config(tmp_path, out, "off.yaml", enabled=False)
    on = tl.config(tmp_path, out, "on.yaml", enabled=True, smooth=0.02)
    assert patchgrid.main(["--config", str(off)]) == 0
    assert intensity.main(["--config", str(off)]) == 0
    assert layoutrel.main(["--config", str(on)]) == 0
    import yaml
    from pipeline.config import load_config
    raw = yaml.safe_load(on.read_text())
    raw["intensity"]["output"] = "lr"                  # its own levels beside the base run's
    on.write_text(yaml.safe_dump(raw))
    assert intensity.levels_path(load_config(on)) != intensity.levels_path(load_config(off))
    assert intensity.main(["--config", str(on)]) == 0
    seam_bins.main(["--version", f"off={off}", "--version", f"on={on}", "--out", str(tmp_path / "s.csv"),
                    "--every", "1"])
    t = pd.read_csv(tmp_path / "s.csv")
    assert set(zip(t["version"], t["segment"])) == {(v, s) for v in ("off", "on") for s in (0, 1, 2)}
    assert (t["median_abs"] < 5).all() and (t["bins"] > 0).all()
