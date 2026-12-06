"""How much of the raw tiles' slice-to-slice level changes a rendered slab keeps: per slice, the volume's tissue level
(median over a tools/zflicker.py scale-0 run's squares of their tissue mean) against the raw level (median over the
slice's tiles of the preview's tissue median t_p50, before any correction), each split into two bands within each
side of the boundary (no fit across it):
  slice   the level minus its running mean over 9 slices (the jumps from slice to slice; zflicker's residual)
  slow    the 9-slice running mean minus the 65-slice running mean (waves of about 10-60 slices)
Per volume and band: the correlation with the raw level and the slope (greys per 100 raw units) of a least-squares
line through the slices, and the robust SD of the volume's band (greys).

  python raw_follow.py --zflicker-s0 DIR --stats PREVIEW_STATS_CSV --z0 Z0 --boundary B --volumes final,ps,render
                       --out FILE.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.stats import robust_sd  # noqa: E402


def running_mean(x, n):
    """Centred running mean over n samples (shorter at the ends)."""
    s = pd.Series(np.asarray(x, float))
    return s.rolling(n, center=True, min_periods=1).mean().to_numpy()


def bands(x):
    r9 = running_mean(x, 9)
    return {"slice": np.asarray(x, float) - r9, "slow": r9 - running_mean(x, 65)}


def side_bands(x, b):
    """Bands computed on each side of index b apart, joined."""
    lo, hi = bands(x[:b]), bands(x[b:])
    return {k: np.r_[lo[k], hi[k]] for k in lo}


def follow(vol, raw):
    ok = np.isfinite(vol) & np.isfinite(raw)
    v, r = vol[ok], raw[ok]
    corr = float(np.corrcoef(v, r)[0, 1]) if ok.sum() > 2 else np.nan
    slope = float(np.polyfit(r, v, 1)[0]) * 100 if ok.sum() > 2 else np.nan
    return corr, slope, float(robust_sd(v)) if ok.any() else np.nan


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zflicker-s0", required=True)
    p.add_argument("--stats", required=True, help="the dataset's work/preview/stats.csv")
    p.add_argument("--z0", type=int, required=True, help="the final's slice that is the slab's slice 0")
    p.add_argument("--boundary", type=int, required=True, help="first slice after the boundary (final's numbering)")
    p.add_argument("--volumes", required=True, help="zflicker series names; the first is read at the final's z")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    df = pd.read_csv(Path(args.zflicker_s0) / "zflicker.csv")
    vols = args.volumes.split(",")
    levels = {}
    for i, v in enumerate(vols):
        d = df[df["series"] == f"{v} tissue"]
        lev = d.groupby("z")["value"].median().sort_index()
        z = lev.index.to_numpy()
        if z.min() < args.z0:      # a slab: slices 0..n-1
            z = z + args.z0
        levels[v] = pd.Series(lev.to_numpy(), index=z)
    zs = np.arange(args.z0, args.z0 + max(len(s) for s in levels.values()))
    st = pd.read_csv(args.stats, usecols=["z", "tile", "t_p50"])
    raw = st[st["z"].between(zs[0], zs[-1])].groupby("z")["t_p50"].median().reindex(zs).to_numpy()
    b = int(args.boundary - args.z0)
    rb = side_bands(raw, b)
    rows = []
    for v in vols:
        vb = side_bands(levels[v].reindex(zs).to_numpy(), b)
        for band in ("slice", "slow"):
            corr, slope, sd = follow(vb[band], rb[band])
            rows.append({"volume": v, "band": band, "corr_with_raw": round(corr, 3),
                         "greys_per_100_raw": round(slope, 3), "robust_sd_greys": round(sd, 3)})
    rows += [{"volume": "raw", "band": band, "corr_with_raw": 1.0, "greys_per_100_raw": np.nan,
              "robust_sd_greys": np.nan, "robust_sd_raw": round(float(robust_sd(rb[band][np.isfinite(rb[band])])), 2)}
             for band in ("slice", "slow")]
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
