"""Is the resin's drift against the tissue in the raw tiles? From preview statistics only (no rendering involved).

Per tile and slice (work/preview/stats.csv, 16x downsampled raw values): the bright end (p99.5 of all pixels: plain
resin where a tile holds more than half a percent of it) minus the tissue median (t_p50), in units of the tissue's
own spread (t_p95 - t_p5). A window that holds the tissue's median and spread fixed (as the contrast standard does
for the neuropil) shows the resin at a grey that moves with this ratio, so a drift of the ratio along z within a
segment is a drift of the resin against the tissue that comes from the raw data.

  python raw_resin_contrast.py --stats STATS.csv --slices SLICES.csv --out DIR [--ends 400]

Writes DIR/raw_resin_contrast.csv (per segment and tile: the ratio's median over the first and last --ends slices
and the change in percent) and DIR/raw_resin_contrast.png (the ratio over z per tile, running median of 51 slices).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stats", required=True)
    p.add_argument("--slices", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ends", type=int, default=400, help="slices at each end of a segment")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(args.stats, dtype={"tile": str}, usecols=["z", "tile", "p99_5", "t_p5", "t_p50", "t_p95"])
    sl = pd.read_csv(args.slices, dtype={"tile": str}, usecols=["z", "tile", "segment", "seam"])
    df = st.merge(sl, on=["z", "tile"])
    df["ratio"] = (df["p99_5"] - df["t_p50"]) / (df["t_p95"] - df["t_p5"])
    rows = []
    for (s, t), g in df.sort_values("z").groupby(["segment", "tile"]):
        if len(g) < 3 * args.ends // 2:
            continue
        n = min(args.ends, len(g) // 3)
        a, b = float(g["ratio"].iloc[:n].median()), float(g["ratio"].iloc[-n:].median())
        rows.append({"segment": s, "tile": t, "z_first": int(g["z"].min()), "z_last": int(g["z"].max()),
                     "ratio_start": round(a, 3), "ratio_end": round(b, 3), "change_pct": round(100 * (b / a - 1), 1)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "raw_resin_contrast.csv", index=False)
    print(res.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(15, 4.5), layout="constrained")
    for t, g in df.sort_values("z").groupby("tile"):
        ax.plot(g["z"], g["ratio"].rolling(51, center=True, min_periods=10).median(), lw=0.7, label=t)
    for z in sl.loc[sl["seam"], "z"].unique():
        ax.axvline(z, color="0.8", lw=0.6, zorder=0)
    ax.set_xlabel("z (slice); grey lines: seams and layout changes")
    ax.set_ylabel("(p99.5 - tissue median) / tissue p5-p95")
    ax.set_title("Raw tiles: the bright end (resin) against the tissue, in units of the tissue's spread "
                 "(running median of 51 slices)", loc="left", fontsize=10)
    ax.legend(ncol=9, fontsize=8, loc="upper left")
    fig.savefig(out / "raw_resin_contrast.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
