"""Before building keyframed shading: the flat-field and the within-tile shapes estimated with the existing estimators
on windows of slices along z, per tile position, and what those keyframes do.

    python dev/2026-12_keyframed_shading/scripts/keyframe_check.py --config CONFIG --out DIR [--window 1000]
        [--variants mixed,tissue,resin] [--shapes mixed,tissue] [--halves]

Per window length (pipeline/kfshading.py: each segment split into round(n / window) windows, a keyframe at each
window's middle) the flat-field is estimated as shading.py does on the window's every shading.every-th slice, with
three weightings of its pixels: mixed (tissue 1, plain resin shading.resin_weight, as the existing flat-field),
tissue (resin 0) and resin (tissue 0: plain resin is uniform material, so its brightness is shading only, where a
tile has resin). With --shapes the within-tile shapes are solved per window too (patchgrid's estimator on the
overlaps' bins carried to the keyframed flat-field). Each estimate is written as DIR/W<window>_<variant>/
keyframes.npz, for dev/2026-12_patch_solve/scripts/predict.py --keyframes.

What is measured (fields.csv, per segment, tile and variant), in greys of the segment's median window (the final
levels' hi - lo, at the raw value R = patchgrid's reference), on a 9 x 9 grid of tile positions, each keyframe field
relative to its mean over the grid (its pattern; the tile's level is the balance's):
- linear change: per position a line over the segment's keyframes in z, its change from the first keyframe to the
  last (a slow drift); median |change| and p90 over the positions;
- jitter: per position the keyframes' rms about that line; median and p90 over the positions (what a slow drift
  cannot explain: anatomy moving through a window, or noise);
- step to the next keyframe: per position |difference between consecutive keyframes|, median over positions and
  steps;
- with --halves (mixed): the same window estimated from its even and its odd measured slices apart: their difference
  (the estimate's noise; the anatomy is nearly the same in both halves);
- the segment's own flat-field (work/shading) against the keyframes' mean, as a check that the window estimates
  agree with it.
Also variants.csv: per tile position of segment 2 the change of the field's pattern from the first keyframe to the
last, tissue against resin estimate, on the positions where the tile has plain resin in at least a third of the
measured slices (their correlation and slope: does the tissue-based estimate follow what uniform resin shows?), and
figures: profiles_W<window>.png (each tile's field at its four edge middles against its centre along z, per variant),
maps_W<window>.png (segment 2 tile 0-0 and 1-1: the measured mean relative brightness of three windows, before the
fit, with the fitted fields and their differences, so anatomy in the maps can be seen).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline import intensity, kfshading, patchgrid, render, shading  # noqa: E402
from pipeline.config import load_config, step_path  # noqa: E402
from pipeline.slices import load_slices  # noqa: E402

VARIANTS = {"mixed": (1.0, None), "tissue": (1.0, 0.0), "resin": (0.0, 1.0)}
NPTS = 9


def grid_points(shape):
    """(rows, cols) of an NPTS x NPTS grid over a thumbnail-grid field (inset by half a step)."""
    h, w = shape
    ys = (np.arange(NPTS) + 0.5) / NPTS * (h - 1)
    xs = (np.arange(NPTS) + 0.5) / NPTS * (w - 1)
    return np.meshgrid(ys.round().astype(int), xs.round().astype(int), indexing="ij")


def pattern(field):
    """The field on the grid relative to its mean there, flattened."""
    yy, xx = grid_points(field.shape)
    v = field[yy, xx].ravel().astype(float)
    return v / v.mean()


def greys_per_unit(cfg, R):
    """Per segment: greys per unit of relative field change, R x 255 / the median window width (the render plan's
    levels, else intensity's); R: patchgrid's reference, else the median tissue median of the preview."""
    plan = render.volume_paths(cfg)[1] / "tiles.csv"
    levels = pd.read_csv(plan if plan.exists() else intensity.levels_path(cfg), dtype={"tile": str})
    if R is None:
        R = float(pd.read_csv(step_path(cfg, "preview", "stats.csv"))["t_p50"].median())
    sl = load_slices(cfg)[["z", "tile", "segment"]]
    d = levels[["z", "tile", "lo", "hi"]].merge(sl, on=["z", "tile"])
    width = (d["hi"] - d["lo"]).groupby(d["segment"]).median()
    return {int(s): R * 255.0 / float(w) for s, w in width.items()}


def series_stats(zk, pats, gpu):
    """Linear change, jitter and step statistics (greys) of patterns pats (K, P) at keyframes zk."""
    K = len(zk)
    out = {"keyframes": K}
    if K >= 2:
        steps = np.abs(np.diff(pats, axis=0)) * gpu
        out["step_median"] = round(float(np.median(steps)), 2)
        out["step_p90"] = round(float(np.percentile(steps, 90)), 2)
    if K >= 3:
        A = np.c_[np.ones(K), np.asarray(zk, float) - np.mean(zk)]
        coef, *_ = np.linalg.lstsq(A, pats, rcond=None)
        resid = pats - A @ coef
        change = coef[1] * (zk[-1] - zk[0]) * gpu
        jitter = np.sqrt(np.mean(resid ** 2, axis=0)) * gpu
        out.update({"change_median_abs": round(float(np.median(np.abs(change))), 2),
                    "change_p90_abs": round(float(np.percentile(np.abs(change), 90)), 2),
                    "jitter_median": round(float(np.median(jitter)), 2),
                    "jitter_p90": round(float(np.percentile(jitter, 90)), 2)})
    elif K == 2:
        change = (pats[1] - pats[0]) * gpu
        out.update({"change_median_abs": round(float(np.median(np.abs(change))), 2),
                    "change_p90_abs": round(float(np.percentile(np.abs(change), 90)), 2)})
    return out


def keyframe_fields(table, arrays, seg, tile):
    """(z, fields) of the keyframes of (segment, tile) that have a field, in z order."""
    sel = table[(table["segment"] == seg) & (table["tile"] == tile) & table["has_field"]].sort_values("z")
    fs = [kfshading.field_from(arrays["coef"][i], arrays["thumb_shape"][i], arrays["degree"], arrays["max_gain"])
          for i in sel.index]
    return sel["z"].to_numpy(float), fs


def draw_profiles(results, slices, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tiles = sorted(slices["tile"].unique())
    fig, axes = plt.subplots(len(tiles), 1, figsize=(13, 2.0 * len(tiles) + 0.8), squeeze=False, sharex=True,
                             layout="constrained")
    names = {"top": (0.0, 0.5), "bottom": (1.0, 0.5), "left": (0.5, 0.0), "right": (0.5, 1.0)}
    styles = {"mixed": "-", "tissue": "--", "resin": ":"}
    for ax, tile in zip(axes[:, 0], tiles):
        for variant, (table, arrays) in results.items():
            for seg in sorted(table.loc[table["tile"] == tile, "segment"].unique()):
                zk, fs = keyframe_fields(table, arrays, seg, tile)
                if not len(fs):
                    continue
                for k, (name, (fy, fx)) in enumerate(names.items()):
                    rel = [f[int(fy * (f.shape[0] - 1)), int(fx * (f.shape[1] - 1))]
                           / f[(f.shape[0] - 1) // 2, (f.shape[1] - 1) // 2] for f in fs]
                    ax.plot(zk, 100 * (np.asarray(rel) - 1), styles[variant], marker=".", ms=3, lw=0.8, color=f"C{k}",
                            label=f"{name} ({variant})" if seg == sorted(table["segment"].unique())[-1] else None)
        for z in slices.loc[slices["segment"].ne(slices["segment"].shift()), "z"].iloc[1:]:
            ax.axvline(z, color="0.7", lw=0.6)
        ax.set_ylabel(f"{tile}: edge / centre - 1 (%)", fontsize=8)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=6, ncol=6)
    axes[-1, 0].set_xlabel("z")
    fig.suptitle("Keyframe flat-fields: each tile's field at its edge middles against its centre (solid: mixed, "
                 "dashed: tissue only, dotted: resin only)", fontsize=10)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def draw_maps(table, arrays, maps, seg, tiles, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = matplotlib.colormaps["RdBu_r"].copy()
    cmap.set_bad("0.8")
    fig, axes = plt.subplots(len(tiles) * 2, 3, figsize=(11, 3.4 * 2 * len(tiles)), squeeze=False,
                             layout="constrained")
    for n, tile in enumerate(tiles):
        sel = table[(table["segment"] == seg) & (table["tile"] == tile)].sort_values("z")
        if sel.empty:
            continue
        pick = sel.index[[0, len(sel) // 2, len(sel) - 1]]
        fields = []
        for j, i in enumerate(pick):
            mm, count = maps.get((int(table.loc[i, "row"]), tile), (None, None))
            ax = axes[2 * n, j]
            if mm is not None:
                ax.imshow(np.where(count >= 5, mm, np.nan), cmap=cmap, vmin=0.9, vmax=1.1)
            ax.set_title(f"seg {seg} tile {tile} z {table.loc[i, 'z0']}-{table.loc[i, 'z1']}: measured", fontsize=8)
            f = kfshading.field_from(arrays["coef"][i], arrays["thumb_shape"][i], arrays["degree"], arrays["max_gain"]) \
                if table.loc[i, "has_field"] else None
            fields.append(f)
        for j, (a, b, label) in enumerate(((0, 1, "fitted: middle / first"), (1, 2, "fitted: last / middle"),
                                           (0, 2, "fitted: last / first"))):
            ax = axes[2 * n + 1, j]
            if fields[a] is not None and fields[b] is not None:
                ax.imshow(fields[b] / fields[a], cmap=cmap, vmin=0.98, vmax=1.02)
            ax.set_title(f"tile {tile} {label} (+-2 %)", fontsize=8)
        for ax in axes[2 * n:2 * n + 2].ravel():
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Measured mean relative brightness of three windows (tissue and weighted resin, +-10 %) and the "
                 "change of the fitted field between them", fontsize=10)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--window", type=int, default=1000)
    p.add_argument("--variants", default="mixed,tissue,resin")
    p.add_argument("--shapes", default="mixed,tissue", help="variants whose shapes are solved too")
    p.add_argument("--halves", action="store_true", help="mixed from even and odd measured slices apart")
    args = p.parse_args(argv)
    t0 = time.monotonic()
    cfg = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    slices = load_slices(cfg)
    c = cfg["shading"]
    every = int(c["every"])
    _, R = patchgrid.load(cfg)
    gpu = greys_per_unit(cfg, R)
    W = args.window
    kf_rows = kfshading.windows(slices, W)
    kf_rows.to_csv(args.out / f"windows_W{W}.csv", index=False)
    acc = kfshading.measure_fields(cfg, kf_rows, every)
    print(f"W {W}: {len(kf_rows)} keyframes, fields measured ({time.monotonic() - t0:.0f} s)", flush=True)
    seg_fields = shading.load(cfg)
    results, rows, maps_mixed = {}, [], None
    shapes_for = set(v for v in args.shapes.split(",") if v)
    for variant in [v for v in args.variants.split(",") if v]:
        tw, rw = VARIANTS[variant]
        table, arrays, maps, settings = estimate_from(cfg, kf_rows, acc, tw, rw, variant in shapes_for, W)
        if variant == "mixed":
            maps_mixed = maps
        out = args.out / f"W{W}_{variant}"
        kfshading.write(out / "keyframes.npz", table, arrays,
                        {"settings": settings, "inputs": kfshading.inputs(cfg), "config": args.config,
                         "variant": variant})
        results[variant] = (table, arrays)
        print(f"W {W} {variant}: written ({time.monotonic() - t0:.0f} s)", flush=True)
        for (seg, tile), _ in table.groupby(["segment", "tile"]):
            zk, fs = keyframe_fields(table, arrays, seg, tile)
            if not len(fs):
                continue
            pats = np.array([pattern(f) for f in fs])
            row = {"window": W, "variant": variant, "segment": int(seg), "tile": tile, **series_stats(zk, pats, gpu[seg])}
            base = seg_fields.get((int(seg), tile))
            if base is not None:
                row["segment_field_vs_mean_median_abs"] = round(float(np.median(np.abs(
                    pattern(base) - pats.mean(axis=0))) * gpu[seg]), 2)
            rows.append(row)
    if args.halves and "mixed" in results:
        for half, offset in (("even", 0), ("odd", 1)):
            acc_h = measure_half(cfg, kf_rows, every, offset)
            table, arrays, _, _ = estimate_from(cfg, kf_rows, acc_h, 1.0, None, False, W)
            results[f"half_{half}"] = (table, arrays)
        te, ae = results["half_even"]
        to, ao = results["half_odd"]
        for (seg, tile), _ in te.groupby(["segment", "tile"]):
            ze, fe = keyframe_fields(te, ae, seg, tile)
            zo, fo = keyframe_fields(to, ao, seg, tile)
            if len(fe) and len(fe) == len(fo):
                d = np.array([pattern(a) - pattern(b) for a, b in zip(fe, fo)]) * gpu[seg]
                rows.append({"window": W, "variant": "halves (even - odd)", "segment": int(seg), "tile": tile,
                             "keyframes": len(fe), "halves_median_abs": round(float(np.median(np.abs(d))), 2),
                             "halves_p90_abs": round(float(np.percentile(np.abs(d), 90)), 2)})
        print(f"W {W}: halves done ({time.monotonic() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / f"fields_W{W}.csv", index=False)
    var_rows = tissue_vs_resin(results, acc, kf_rows, gpu)
    pd.DataFrame(var_rows).to_csv(args.out / f"variants_W{W}.csv", index=False)
    draw_profiles({k: v for k, v in results.items() if k in VARIANTS}, slices, args.out / f"profiles_W{W}.png")
    if maps_mixed is not None:
        t, a = results["mixed"]
        draw_maps(t, a, maps_mixed, 2, ["0-0", "1-1"], args.out / f"maps_W{W}.png")
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 30):
        print(df.to_string(index=False))
        print(pd.DataFrame(var_rows).to_string(index=False))
    (args.out / f"check_W{W}.json").write_text(json.dumps({"config": args.config, "window": W, "every": every,
                                                           "R": R, "greys_per_unit": gpu,
                                                           "seconds": round(time.monotonic() - t0)}, indent=1))
    print(f"wrote {args.out} ({time.monotonic() - t0:.0f} s)", flush=True)


def estimate_from(cfg, kf_rows, acc, tw, rw, shapes, window):
    """kfshading.estimate's table and arrays from an accumulation made here (one pass for all weightings)."""
    return kfshading.estimate(cfg, window=window, tissue_weight=tw, resin_weight=rw, shapes=shapes, kf_rows=kf_rows,
                              acc=acc)


def measure_half(cfg, kf_rows, every, offset):
    """measure_fields on every 2 x every-th slice of each window, starting at its offset-th measured slice."""
    df, _ = shading.thumbnail_rows(cfg)
    by_seg = {int(s): sorted(g["z"].unique()) for s, g in df.groupby("segment")}
    per_row = {}
    for z, i in sorted(kfshading.window_slices(by_seg, kf_rows, every).items()):
        per_row.setdefault(i, []).append(z)
    chosen = {z: i for i, zs in per_row.items() for z in zs[offset::2]}
    return kfshading.measure_fields(cfg, kf_rows, every, chosen=chosen)


def tissue_vs_resin(results, acc, kf_rows, gpu):
    """Per tile of each segment with 2+ keyframes: the first-to-last change of the field's pattern, tissue-only
    against resin-only estimate, on positions where the tile had plain resin in a third of the measured slices of
    both end windows."""
    if "tissue" not in results or "resin" not in results:
        return []
    out = []
    tt, at = results["tissue"]
    tr, ar = results["resin"]
    for (seg, tile), g in tt.groupby(["segment", "tile"]):
        sel = g.sort_values("z")
        if len(sel) < 2:
            continue
        zt, ft = keyframe_fields(tt, at, seg, tile)
        zr, fr = keyframe_fields(tr, ar, seg, tile)
        if len(ft) < 2 or len(fr) < 2 or zt[0] != zr[0] or zt[-1] != zr[-1]:
            continue
        resin_frac = []
        for i in (sel["row"].iloc[0], sel["row"].iloc[-1]):
            parts = acc.get((int(i), tile))
            if parts is None:
                resin_frac.append(None)
                continue
            yy, xx = grid_points(parts[3].shape)
            resin_frac.append(parts[3][yy, xx].ravel() / max(parts[4], 1))
        if any(r is None for r in resin_frac):
            continue
        ok = (resin_frac[0] >= 1 / 3) & (resin_frac[1] >= 1 / 3)
        if ok.sum() < 4:
            out.append({"segment": int(seg), "tile": tile, "resin_points": int(ok.sum())})
            continue
        # the change of each estimate relative to its own mean over the resin positions (both see only those there)
        def change(fs):
            yy, xx = grid_points(fs[0].shape)
            a, b = fs[0][yy, xx].ravel()[ok], fs[-1][yy, xx].ravel()[ok]
            return (b / b.mean() - a / a.mean()) * gpu[int(seg)]
        ct, cr = change(ft), change(fr)
        slope = float(np.polyfit(cr, ct, 1)[0]) if np.std(cr) > 0 else float("nan")
        out.append({"segment": int(seg), "tile": tile, "resin_points": int(ok.sum()),
                    "z_first": float(zt[0]), "z_last": float(zt[-1]),
                    "resin_change_spread": round(float(np.ptp(cr)), 2), "tissue_change_spread": round(float(np.ptp(ct)), 2),
                    "corr": round(float(np.corrcoef(ct, cr)[0, 1]), 3) if np.std(ct) > 0 and np.std(cr) > 0 else None,
                    "slope_tissue_on_resin": round(slope, 3),
                    "median_abs_difference": round(float(np.median(np.abs(ct - cr))), 2)})
    return out


if __name__ == "__main__":
    main()
