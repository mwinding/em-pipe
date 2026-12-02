"""Step or ramp: brightness across a boundary in a test slab and in the final volume, box by box, near the boundary
and far from it, from a tools/zflicker.py run on both (scale 3, the same grid, the final read over the slab's
slices with --z-range; series '<final> resin', '<final> tissue', '<slab> resin', '<slab> tissue').

A step measured with the 4 planes (32 slices) either side of a boundary takes in a sharp change whole, but only part
of a change spread over tens of slices. So per box and series, besides that near step, the far step: the mean of
planes --gap .. --gap + --far - 1 after the boundary minus the same before it (by default slices 48-95 from it on
either side), which takes in a ramp of up to about 2 x 48 slices whole and leaves out the boundary's own slices.
The profile: per plane, the median over boxes of the box's grey minus its mean over the far planes before the
boundary, each box's profile turned by the sign of the final's far step there (so that the final's change counts
upwards in every box; the slab's in the same direction if it keeps it).

  python slab_profiles.py --zflicker DIR --boundary-plane B [--final final --slab slab] [--z0 Z0] --out DIR

B: the slab's plane at scale 3 that starts at the boundary's first slice (e.g. 16 for a boundary at slab slice 128);
the slab's plane p and the final's plane p + offset are paired in order (the planes each run's --z-range read). Z0:
the final's slice that is the slab's slice 0 (for the figure's axis). Writes DIR/profile_steps.csv (per box),
DIR/profile_summary.csv and DIR/profiles.png.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def series_matrix(df):
    """(planes in order, boxes, (planes, boxes) values) of one series."""
    m = df.pivot(index="z", columns="box", values="value").sort_index()
    return m.index.to_numpy(), m.columns.to_numpy(), m.to_numpy(float)


def window_step(M, b, start, n):
    """Per column: mean of rows b + start .. b + start + n - 1 minus rows b - start - n .. b - start - 1."""
    after = M[b + start:b + start + n]
    before = M[b - start - n:b - start]
    with np.errstate(all="ignore"):
        return np.nanmean(after, axis=0) - np.nanmean(before, axis=0)


def profile(M, b, gap, far, sign):
    """Median over columns of (M minus the column's mean over the far planes before b) x sign, per row."""
    base = np.nanmean(M[b - gap - far:b - gap], axis=0)
    with np.errstate(all="ignore"):
        return np.nanmedian((M - base) * sign, axis=1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zflicker", required=True)
    p.add_argument("--boundary-plane", type=int, required=True)
    p.add_argument("--final", default="final")
    p.add_argument("--slab", default="slab")
    p.add_argument("--z0", type=int, default=0)
    p.add_argument("--near", type=int, default=4, help="planes either side for the near step")
    p.add_argument("--gap", type=int, default=6, help="planes from the boundary to the far windows")
    p.add_argument("--far", type=int, default=6, help="planes in each far window")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    df = pd.read_csv(Path(args.zflicker) / "zflicker.csv")
    b, out = args.boundary_plane, Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if b - args.gap - args.far < 0:
        sys.exit("the far window before the boundary starts before the slab")
    rows, summ, prof = [], [], {}
    for cls in ("resin", "tissue"):
        mats = {}
        for name in (args.final, args.slab):
            zs, boxes, M = series_matrix(df[df["series"] == f"{name} {cls}"])
            mats[name] = pd.DataFrame(M, columns=boxes)
            if len(zs) < b + args.gap + args.far:
                sys.exit(f"{name} {cls}: {len(zs)} planes, too few for the far window after plane {b}")
        common = sorted(set(mats[args.final].columns) & set(mats[args.slab].columns))
        Mf, Ms = (mats[n][common].to_numpy() for n in (args.final, args.slab))
        near = {n: window_step(M, b, 0, args.near) for n, M in ((args.final, Mf), (args.slab, Ms))}
        far = {n: window_step(M, b, args.gap, args.far) for n, M in ((args.final, Mf), (args.slab, Ms))}
        sign = np.sign(far[args.final])
        sign[sign == 0] = 1
        for i, box in enumerate(common):
            rows.append({"class": cls, "box": box, **{f"{n}_near": near[n][i] for n in near},
                         **{f"{n}_far": far[n][i] for n in far}})
        for n in (args.final, args.slab):
            ok = np.isfinite(near[n]) & np.isfinite(far[n]) & np.isfinite(sign)      # boxes the final has too
            a, f = near[n][ok], far[n][ok]
            summ.append({"class": cls, "volume": n, "boxes": int(ok.sum()),
                         "near_median_abs": round(float(np.median(np.abs(a))), 2),
                         "far_median_abs": round(float(np.median(np.abs(f))), 2),
                         "near_p95_abs": round(float(np.percentile(np.abs(a), 95)), 2),
                         "far_p95_abs": round(float(np.percentile(np.abs(f), 95)), 2),
                         "far_signed_by_final_median": round(float(np.median(f * sign[ok])), 2),
                         "near_signed_by_final_median": round(float(np.median(a * sign[ok])), 2)})
        prof[cls] = {n: profile(M, b, args.gap, args.far, sign) for n, M in ((args.final, Mf), (args.slab, Ms))}
    pd.DataFrame(rows).to_csv(out / "profile_steps.csv", index=False, float_format="%.3f")
    s = pd.DataFrame(summ)
    s.to_csv(out / "profile_summary.csv", index=False)
    print(s.to_string(index=False), flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, cls in zip(axes, ("resin", "tissue")):
        for n, col in ((args.final, "#1b3a6b"), (args.slab, "#e0a030")):
            v = prof[cls][n]
            z = args.z0 + 8 * np.arange(len(v)) + 4
            ax.plot(z, v, marker="o", ms=3, color=col, label=n)
        ax.axvline(args.z0 + 8 * b, color="#999999", lw=0.8)
        for lo in (b - args.gap - args.far, b + args.gap):
            ax.axvspan(args.z0 + 8 * lo, args.z0 + 8 * (lo + args.far), color="#eeeeee", zorder=0)
        ax.set_title(f"{cls}: median over boxes, signed by the final's far step", fontsize=9, loc="left")
        ax.set_xlabel("slice (final's numbering; plane centres)", fontsize=8)
        ax.set_ylabel("greys, minus the far planes before", fontsize=8)
        ax.legend(fontsize=8)
    fig.suptitle("Across the boundary (grey line), scale 3 planes; shaded: the far windows", fontsize=10)
    fig.savefig(out / "profiles.png", dpi=110)
    plt.close(fig)
    print(f"wrote {out}: profile_steps.csv, profile_summary.csv, profiles.png", flush=True)


if __name__ == "__main__":
    main()
