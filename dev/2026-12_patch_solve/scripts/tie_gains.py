"""Do the patch solve's ties along z carry a drift of gain? Per pair of consecutive slices, the median log gain of the
tie bins (within a layout, each patch against itself) by their share of tissue pairs: tissue (>= 0.9), mixed
(0.2-0.8) and resin (<= 0.1); summed along z per segment, what the solve would integrate if nothing else held it.

    python dev/2026-12_patch_solve/scripts/tie_gains.py CONFIG OUT_DIR

Writes OUT_DIR/tie_gains.csv (per pair: z1, segment, class, median log gain, bins) and tie_gains.png (cumulative sums
per class and segment), and prints the cumulative log gain at each segment's end per class.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline import patchsolve  # noqa: E402
from pipeline.config import load_config  # noqa: E402
from pipeline.slices import load_slices  # noqa: E402

CLASSES = {"tissue": (0.9, 1.01), "mixed": (0.2, 0.8), "resin": (-0.01, 0.1)}


def main(argv=None):
    cfg_path, out = (argv if argv is not None else sys.argv[1:])[:2]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(cfg_path)
    sl = load_slices(cfg)
    seg = sl.groupby("z")["segment"].first()
    ties = patchsolve.read_ties(cfg, sl)
    ties = ties[~ties["cross"].astype(bool) & (ties["gain"] > 0)]
    rows = []
    for name, (lo, hi) in CLASSES.items():
        t = ties[(ties["tissue"] >= lo) & (ties["tissue"] <= hi)]
        g = t.assign(lg=np.log(t["gain"])).groupby("z1")["lg"].agg(["median", "count"]).reset_index()
        g["class"], g["segment"] = name, g["z1"].map(seg)
        rows.append(g)
    d = pd.concat(rows, ignore_index=True).rename(columns={"median": "log_gain", "count": "bins"})
    d.to_csv(out / "tie_gains.csv", index=False, float_format="%.6g")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    for name, g in d.groupby("class", sort=False):
        g = g.sort_values("z1")
        cum = g.groupby("segment")["log_gain"].cumsum()
        ax.plot(g["z1"], 100 * cum, ".", ms=1, label=name)
        for s, gs in g.assign(cum=cum).groupby("segment"):
            print(f"segment {s} {name}: {len(gs)} pairs, median log gain per pair {gs['log_gain'].median():+.5f}, "
                  f"summed over the segment {100 * gs['cum'].iloc[-1]:+.1f} %", flush=True)
    ax.set_xlabel("z")
    ax.set_ylabel("summed log gain of the ties (%), per segment")
    ax.legend(markerscale=10)
    ax.grid(alpha=0.3)
    fig.suptitle("Ties along z: gain from slice to slice, summed along each segment, by the bins' share of tissue")
    fig.savefig(out / "tie_gains.png", dpi=100)


if __name__ == "__main__":
    main()
