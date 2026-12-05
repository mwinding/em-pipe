"""The render intensity test's tables: the final volume, the patch solve slab and the render slab side by side at
one boundary, from the measurement runs on all three (tools/zflicker.py with one series per volume and grey range;
dev/2026-12_patch_solve/scripts/slab_seams.py and dev/2026-12_resin_lines/scripts/neuropil_split.py once per slab).

Steps across the boundary (slab_profiles.py's measures, on the boxes every volume has): per box the mean of planes
after minus the mean of planes before, at scale 3 (planes of 8 slices) by default
  near    the 4 planes either side (slices 0-31 from the boundary),
  far48   planes 6-11 either side (slices 48-95),
  far96   planes 12-15 either side (slices 96-127, the farthest a 256-slice slab holds; 150-299 is outside it),
each as the median |step| over boxes (p95 in the CSV) and the median step signed by the final's far48 step.
The ramp: the median profile over boxes (each box minus its mean over the far48 planes before, turned by the sign
of the final's far48 step there), and the slices over which it goes from 10 % to 90 % of its level over the far48
planes after (linear between plane centres; from the scale-0 run too, slice by slice, when given). Flicker from the
zflicker runs' summaries; seams and neuropil from the per-slab runs.

  python slab_tables.py --zflicker-s3 DIR [--zflicker-s0 DIR] --boundary-plane 16 --volumes final,ps,render
                        [--labels final,"patch solve",render] [--seams NAME=DIR ...] [--neuropil NAME=DIR ...]
                        --out FILE.md

zflicker series are '<volume> resin' and '<volume> tissue'; --seams / --neuropil: a slab's output folder from
slab_seams.py / neuropil_split.py (its final columns are taken from the first one given; for --neuropil, NAME is the
--second NAME the run was made with, which names its columns).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-12_patch_solve" / "scripts"))
from slab_profiles import profile, series_matrix, window_step  # noqa: E402

WINDOWS = {"near": (0, 4), "far48": (6, 6), "far96": (12, 4)}   # (gap, planes) at scale 3


def matrices(df, volumes, cls):
    """{volume: (planes, boxes) array} on the boxes every volume has, planes in order."""
    mats = {}
    for v in volumes:
        _, boxes, M = series_matrix(df[df["series"] == f"{v} {cls}"])
        mats[v] = pd.DataFrame(M, columns=boxes)
    common = sorted(set.intersection(*(set(m.columns) for m in mats.values())))
    return {v: mats[v][common].to_numpy(float) for v in volumes}


def ramp_width(prof, b, gap, far, step=8.0, lo=0.1, hi=0.9):
    """Slices over which the profile (one value per plane of ``step`` slices, the boundary at plane b) goes from
    lo to hi of its mean over the far planes after; NaN when that level is under 1 grey."""
    level = np.nanmean(prof[b + gap:b + gap + far])
    if not abs(level) >= 1.0:
        return float("nan")
    p = np.asarray(prof, float) / level
    x = step * np.arange(len(p))

    def crossing(t):
        # the last crossing of t before the far window after (the profile may wobble before it)
        end = b + gap
        for i in range(end - 1, 0, -1):
            if np.isfinite(p[i - 1]) and np.isfinite(p[i]) and p[i - 1] < t <= p[i]:
                return x[i - 1] + (t - p[i - 1]) / (p[i] - p[i - 1]) * step
        return float("nan")

    return float(crossing(hi) - crossing(lo))


def steps_table(df, volumes, b, scale_planes=8):
    rows, profiles, widths = [], {}, {}
    for cls in ("resin", "tissue"):
        mats = matrices(df, volumes, cls)
        g48, f48 = WINDOWS["far48"]
        sign = np.sign(window_step(mats[volumes[0]], b, g48, f48))
        sign[sign == 0] = 1
        for v in volumes:
            M = mats[v]
            row = {"class": cls, "volume": v, "boxes": int(M.shape[1])}
            for name, (gap, n) in WINDOWS.items():
                s = window_step(M, b, gap, n)
                ok = np.isfinite(s) & np.isfinite(sign)
                row[f"{name}_median_abs"] = round(float(np.median(np.abs(s[ok]))), 2) if ok.any() else np.nan
                row[f"{name}_p95_abs"] = round(float(np.percentile(np.abs(s[ok]), 95)), 2) if ok.any() else np.nan
                row[f"{name}_signed_median"] = round(float(np.median(s[ok] * sign[ok])), 2) if ok.any() else np.nan
            prof = profile(M, b, g48, f48, sign)
            profiles[(cls, v)] = prof
            row["ramp_10_90_slices"] = round(ramp_width(prof, b, g48, f48, scale_planes), 1)
            rows.append(row)
    return pd.DataFrame(rows), profiles


def flicker(path, volumes):
    f = Path(path) / "zflicker.json"
    if not f.exists():
        return {}
    d = json.loads(f.read_text())["series"]
    out = {}
    for v in volumes:
        for cls in ("resin", "tissue"):
            s = d.get(f"{v} {cls}")
            if s:
                out[(v, cls)] = (s["flicker_common_sd"], s["flicker_own_sd"])
    return out


def fmt(vals, nd=1):
    return " -> ".join("-" if not np.isfinite(x) else f"{x:.{nd}f}" for x in vals)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zflicker-s3", required=True)
    p.add_argument("--zflicker-s0")
    p.add_argument("--boundary-plane", type=int, default=16, help="scale-3 plane starting at the boundary")
    p.add_argument("--boundary-slice", type=int, default=128, help="slab slice of the boundary (scale-0 run)")
    p.add_argument("--volumes", required=True, help="series names in the zflicker runs, the final first")
    p.add_argument("--labels", help="names for the tables, in the same order")
    p.add_argument("--seams", action="append", default=[], metavar="NAME=DIR")
    p.add_argument("--neuropil", action="append", default=[], metavar="NAME=DIR")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    vols = args.volumes.split(",")
    labels = dict(zip(vols, args.labels.split(","))) if args.labels else {v: v for v in vols}
    out = Path(args.out)
    lines = [f"Volumes: {' -> '.join(labels[v] for v in vols)}", ""]

    s3, prof3 = steps_table(pd.read_csv(Path(args.zflicker_s3) / "zflicker.csv"), vols, args.boundary_plane)
    s3.to_csv(out.with_suffix(".steps_s3.csv"), index=False)
    lines += ["Median |step| over boxes (64 nm boxes, scale-3 planes), greys:", "",
              "| Class | near (0-31) | far48 (48-95) | far96 (96-127) | signed far48 | ramp 10-90 % (slices) |",
              "|---|---|---|---|---|---|"]
    for cls in ("resin", "tissue"):
        t = s3[s3["class"] == cls].set_index("volume").loc[vols]
        lines.append(f"| {cls} | {fmt(t['near_median_abs'])} | {fmt(t['far48_median_abs'])} | "
                     f"{fmt(t['far96_median_abs'])} | {fmt(t['far48_signed_median'])} | "
                     f"{fmt(t['ramp_10_90_slices'], 0)} |")
    pd.DataFrame({f"{c} {v}": pr for (c, v), pr in prof3.items()}).to_csv(out.with_suffix(".profiles_s3.csv"),
                                                                          index_label="plane")
    if args.zflicker_s0:
        df0 = pd.read_csv(Path(args.zflicker_s0) / "zflicker.csv")
        b0 = args.boundary_slice
        rows = []
        for cls in ("resin", "tissue"):
            mats = matrices(df0, vols, cls)
            sign = np.sign(window_step(mats[vols[0]], b0, 48, 48))
            sign[sign == 0] = 1
            for v in vols:
                pr = profile(mats[v], b0, 48, 48, sign)
                rows.append({"class": cls, "volume": v, "boxes": mats[v].shape[1],
                             "ramp_10_90_slices": round(ramp_width(pr, b0, 48, 48, 1.0), 1),
                             "step_at_boundary_signed": round(float(np.nanmedian(
                                 (mats[v][b0] - mats[v][b0 - 1]) * sign)), 2)})
        r0 = pd.DataFrame(rows)
        r0.to_csv(out.with_suffix(".ramp_s0.csv"), index=False)
        lines += ["", "Slice by slice (scale 0, 6 x 6 squares of 512 px): ramp 10-90 % (slices) and the step from the "
                  "last slice before to the first after (median over squares, signed by the final's far48 step):", ""]
        for cls in ("resin", "tissue"):
            t = r0[r0["class"] == cls].set_index("volume").loc[vols]
            lines.append(f"- {cls}: ramp {fmt(t['ramp_10_90_slices'], 0)}; one-slice step "
                         f"{fmt(t['step_at_boundary_signed'], 2)}")
    lines += ["", "Flicker (robust SD of the residual from a 9-plane running mean, shared by the plane / own):", ""]
    for name, path in (("scale 0", args.zflicker_s0), ("scale 3", args.zflicker_s3)):
        if not path:
            continue
        f = flicker(path, vols)
        for cls in ("resin", "tissue"):
            if all((v, cls) in f for v in vols):
                lines.append(f"- {name} {cls}: shared {fmt([f[(v, cls)][0] for v in vols], 3)}; own "
                             f"{fmt([f[(v, cls)][1] for v in vols], 3)}")
    if args.seams:
        lines += ["", "Seams (slab_seams.py; median / p95 of |step| over seams, greys):", ""]
        runs = [(n, pd.read_csv(Path(d) / "summary.csv")) for n, d in (s.split("=", 1) for s in args.seams)]
        for _, r in runs[0][1].iterrows():
            vals = [f"{r['final_median_abs']:.1f} / {r['final_p95_abs']:.1f}"]
            for n, df in runs:
                q = df[(df["side"] == r["side"]) & (df["class"] == r["class"])].iloc[0]
                vals.append(f"{q['slab_median_abs']:.1f} / {q['slab_p95_abs']:.1f}")
            lines.append(f"- {r['side']} {r['class']} ({r['seams']} seams): " + " -> ".join(vals))
    if args.neuropil:
        lines += ["", "On the final's pixels by class (neuropil_split.py; median |step| over boxes, signed median in "
                  "brackets, greys):", ""]
        runs = [(n, pd.read_csv(Path(d) / "second_vs_first.csv")) for n, d in (s.split("=", 1) for s in args.neuropil)]
        base = runs[0][1]
        for _, r in base[base["kind"] == "boundary"].iterrows():
            vals = [f"{r['final_median_abs']:.1f} ({r['final_median']:+.1f})"]
            for n, df in runs:   # neuropil_split.py names the second volume's columns by its --second NAME
                q = df[(df["kind"] == "boundary") & (df["class"] == r["class"])].iloc[0]
                vals.append(f"{q[f'{n}_median_abs']:.1f} ({q[f'{n}_median']:+.1f})")
            lines.append(f"- {r['class']}: " + " -> ".join(vals))
        for _, r in base[base["kind"] != "boundary"].iterrows():
            vals = [f"{r['final_median_abs']:.1f}"]
            for n, df in runs:
                q = df[(df["kind"] == r["kind"]) & (df["class"] == r["class"])].iloc[0]
                vals.append(f"{q[f'{n}_median_abs']:.1f}")
            lines.append(f"- {r['kind']} {r['class']}: " + " -> ".join(vals))
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
