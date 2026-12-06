"""raw_follow.py: a volume that keeps the raw slice levels (scaled) correlates with them in both bands at the scale's
slope; one that has them removed does not.

  python -m pytest dev/2026-12_render_intensity/scripts/test_raw_follow.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raw_follow as rf  # noqa: E402


def test_kept_and_removed(tmp_path):
    rng = np.random.default_rng(3)
    z0, n = 1000, 256
    raw = 36000 + np.cumsum(rng.normal(0, 30, n)) + rng.normal(0, 40, n)       # slow wander + jumps, raw units
    stats = pd.DataFrame({"z": np.repeat(np.arange(z0, z0 + n), 2), "tile": ["0-0", "0-1"] * n,
                          "t_p50": np.repeat(raw, 2)})
    stats.to_csv(tmp_path / "stats.csv", index=False)
    kept = 150 + (raw - 36000) / 20.0                                         # 5 greys per 100 raw
    removed = 150 + rng.normal(0, 0.05, n)
    rows = []
    for name, vals, zs in (("final", removed, np.arange(z0, z0 + n)), ("slab", kept, np.arange(n))):
        for box in ("0-0", "0-1", "1-0"):
            rows += [(f"{name} tissue", int(z), box, float(v), 0.0) for z, v in zip(zs, vals)]
    d = tmp_path / "zf"
    d.mkdir()
    pd.DataFrame(rows, columns=["series", "z", "box", "value", "resid"]).to_csv(d / "zflicker.csv", index=False)
    out = tmp_path / "f.csv"
    assert rf.main(["--zflicker-s0", str(d), "--stats", str(tmp_path / "stats.csv"), "--z0", str(z0),
                    "--boundary", str(z0 + 128), "--volumes", "final,slab", "--out", str(out)]) == 0
    r = pd.read_csv(out).set_index(["volume", "band"])
    assert r.loc[("slab", "slice"), "corr_with_raw"] > 0.99 and abs(r.loc[("slab", "slow"), "greys_per_100_raw"] - 5) < 0.1
    assert abs(r.loc[("final", "slice"), "corr_with_raw"]) < 0.3
