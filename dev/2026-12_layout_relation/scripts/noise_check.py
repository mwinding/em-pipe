"""How noisy is a layout relation from a single slice pair (render's choice)? The relation at every layout change
solved from each of several single slice pairs on its own, and the same relation solved between two slices of one
layout (a control: no layout change, so what it finds is noise and one slice's real change).

    python dev/2026-12_layout_relation/scripts/noise_check.py --config LAYOUTREL_CONFIG --final FINAL_CONFIG \
        --out DIR [--offsets 4] [--control-gap 20]

Per layout change (z1 the last slice before, z2 the first after), with pipeline/layoutrel.py's measurement and solve
and the config's settings, on the base values (no relation composed in anywhere, so nothing chains: each change on
its own):
- pair i (i = 0 .. offsets): slices z1 - i and z2 + i, alone (i = 0 is render's pair);
- pooled: all of them together (layoutrel.pairs = offsets + 1);
- controls: slices (z1 - gap - 1, z1 - gap) in the old layout and (z2 + gap, z2 + gap + 1) in the new, related as if
  there were a change between them (every tile of the later slice against every tile of the earlier one it overlaps).
What each relation would apply: its map composed with the tile's patchgrid shape and scaled to mean gain 1 and mean
change 0 per tile (layoutrel.compose), as the change of the shape at R (raw), per patch; in greys of the final
volume's median window of the later segment (the final levels' hi - lo).

Writes DIR/patterns.csv (change, kind, i, tile, patch, pattern raw and greys), DIR/summary.csv (per change and kind:
the pattern's robust SD and p95 of |.| over the patches; for the pairs the scatter between them: per patch the SD over
the single pairs, its median and p95 over the patches; the pooled pattern against pair 0), DIR/summary.json and
DIR/patterns.png (the patterns of pair 0, pair `offsets`, the pooled one and the two controls at each change).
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
from pipeline import intensity, layoutrel, patchgrid  # noqa: E402
from pipeline.config import load_config  # noqa: E402
from pipeline.slices import load_slices  # noqa: E402
from pipeline.stats import robust_sd  # noqa: E402


def greys_per_raw(cfg_final, slices):
    """{segment: greys per raw unit} from the final's levels (median over its tile slices of 255 / (hi - lo))."""
    lv = pd.read_csv(intensity.levels_path(cfg_final), dtype={"tile": str})
    lv = lv.merge(slices[["z", "tile", "segment"]], on=["z", "tile"])
    return {int(s): float(np.median(255.0 / (g["hi"] - g["lo"]))) for s, g in lv.groupby("segment")}


def pattern(rel, base, seg, grid):
    """{tile: (grid, grid)}: what a relation changes at R once composed with the tile's shape and scaled per tile."""
    out = {}
    for t, (G, C) in rel.items():
        b = base.get((seg, t)) or patchgrid.identity(grid)
        out[t] = layoutrel.compose(b, G, C)[1] - b[1]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="a config with layoutrel (its settings are used; not its output)")
    p.add_argument("--final", required=True, help="the final volume's config (its levels give the greys)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--offsets", type=int, default=4)
    p.add_argument("--control-gap", type=int, default=20)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    cfg = load_config(args.config)
    grid = int(cfg["overlaps"]["patch_grid"])
    slices = load_slices(cfg)
    per_g = greys_per_raw(load_config(args.final), slices)
    base, R = patchgrid.load(layoutrel.base_cfg(cfg))
    per_z = slices.drop_duplicates("z").set_index("z")["segment"]
    zs = sorted(int(z) for z in per_z.index)
    tiles_of = {int(z): sorted(g["tile"]) for z, g in slices.groupby("z")}
    changes = layoutrel.changes(slices)
    plan = {}          # (change, kind, i): (pairs, tiles of the later slice, segment of the later slice)
    for z1, z2, s1, s2 in changes:
        single = layoutrel.pair_list(slices, (z1, z2, s1, s2), args.offsets + 1)
        for i, pr in enumerate(single):
            plan[(z2, "pair", i)] = ([pr], tiles_of[pr[1]], s2)
        plan[(z2, "pooled", 0)] = (single, tiles_of[z2], s2)
        for kind, a, seg in (("control_old", z1 - args.control_gap, s1), ("control_new", z2 + args.control_gap, s2)):
            i0 = zs.index(min(zs, key=lambda q: abs(q - a)))
            pr = (zs[i0 - 1], zs[i0]) if kind == "control_old" else (zs[i0], zs[i0 + 1])
            if per_z[pr[0]] == per_z[pr[1]] == seg:
                plan[(z2, kind, 0)] = ([pr], tiles_of[pr[1]], seg)
    distinct = sorted({pr for pairs, _, _ in plan.values() for pr in pairs})
    # one measurement per distinct slice pair (labelled by its later slice)
    pairs_by = {}
    for pr in distinct:
        pairs_by.setdefault(pr[1], []).append(pr)
    bins = layoutrel.measure(cfg, slices, pairs_by)
    print(f"{len(bins)} bins over {len(distinct)} slice pairs ({time.monotonic() - t0:.0f} s)", flush=True)
    in_slice = layoutrel.in_slice_bins(cfg, slices, {z for pr in distinct for z in pr})
    key = list(zip(bins["z1"].astype(int), bins["z2"].astype(int))) if len(bins) else []
    rows, recs = [], []
    for (zc, kind, i), (pairs, tiles2, seg) in sorted(plan.items()):
        want = set(pairs)
        sub = bins[np.array([k in want for k in key], bool)] if len(bins) else bins
        got = layoutrel.relate(cfg, sub, pairs, tiles2, seg, dict(base), base, R, in_slice)
        if got is None:
            continue
        rel, cb, rec = got
        pat = pattern(rel, base, seg, grid)
        for t, v in pat.items():
            for k, val in enumerate(v.ravel()):
                rows.append({"change": zc, "kind": kind, "i": i, "pairs": str(pairs), "segment": seg, "tile": t,
                             "patch": k, "raw": val, "greys": val * per_g.get(seg, np.nan)})
        recs.append({"change": zc, "kind": kind, "i": i, "pairs": str(pairs), **{k: rec[k] for k in
                     ("bins", "patches_with_data", "mismatch_robust_sd_raw", "mismatch_median_raw")}})
        print(f"z {zc} {kind} {i} {pairs}: {rec['bins']} bins, mismatch {rec['mismatch_robust_sd_raw']} "
              f"({time.monotonic() - t0:.0f} s)", flush=True)
    pats = pd.DataFrame(rows)
    pats.to_csv(args.out / "patterns.csv", index=False, float_format="%.3f")
    summ = []
    for zc, g in pats.groupby("change"):
        for kind, h in g.groupby("kind"):
            for i, q in h.groupby("i"):
                a = q["greys"].to_numpy()
                summ.append({"change": zc, "kind": kind, "i": i, "patches": len(a),
                             "robust_sd": round(float(robust_sd(a)), 2),
                             "p95_abs": round(float(np.percentile(np.abs(a - np.median(a)), 95)), 2)})
        pr = g[g["kind"] == "pair"].pivot_table(index=["tile", "patch"], columns="i", values="greys")
        if pr.shape[1] > 1:
            sd = pr.std(axis=1, ddof=1)
            ref = pr[0]
            pooled = g[g["kind"] == "pooled"].set_index(["tile", "patch"])["greys"].reindex(pr.index)
            summ.append({"change": zc, "kind": "between single pairs", "i": -1, "patches": int(sd.notna().sum()),
                         "sd_median": round(float(sd.median()), 2), "sd_p95": round(float(sd.quantile(0.95)), 2),
                         "pair0_vs_pooled_median_abs": round(float((ref - pooled).abs().median()), 2),
                         "pair0_vs_pooled_p95_abs": round(float((ref - pooled).abs().quantile(0.95)), 2),
                         "corr_pair0_pooled": round(float(np.corrcoef(ref, pooled)[0, 1]), 3)})
    summary = pd.DataFrame(summ)
    summary.to_csv(args.out / "summary.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps({"config": args.config, "final": args.final,
                                                       "greys_per_raw": per_g, "relations": recs,
                                                       "seconds": round(time.monotonic() - t0, 1)}, indent=1,
                                                      default=str))
    draw(pats, slices, args.offsets, args.out / "patterns.png")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(summary.to_string(index=False))
    print(f"wrote {args.out} ({time.monotonic() - t0:.0f} s)")


def draw(pats, slices, offsets, path, samples=24):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kinds = [("pair", 0), ("pair", offsets), ("pooled", 0), ("control_old", 0), ("control_new", 0)]
    changes = sorted(pats["change"].unique())
    size = slices.groupby(["segment", "tile"])[["height", "width"]].first()
    fig, axes = plt.subplots(len(changes), len(kinds), figsize=(2.6 * len(kinds), 2.5 * len(changes) + 0.6),
                             squeeze=False, layout="constrained")
    cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="0.85")
    im = None
    for r, zc in enumerate(changes):
        for c, (kind, i) in enumerate(kinds):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            q = pats[(pats["change"] == zc) & (pats["kind"] == kind) & (pats["i"] == i)]
            if q.empty:
                ax.set_title(f"z {zc}: {kind} {i}: none", fontsize=7)
                continue
            seg = int(q["segment"].iloc[0])
            tiles = sorted(q["tile"].unique())
            rc = {t: tuple(int(v) for v in t.split("-")) for t in tiles}
            nr, nc = max(a for a, _ in rc.values()) + 1, max(b for _, b in rc.values()) + 1
            gap = 2
            mos = np.full((nr * (samples + gap), nc * (samples + gap)), np.nan)
            for t in tiles:
                v = q[q["tile"] == t].sort_values("patch")["greys"].to_numpy()
                gsz = int(round(np.sqrt(len(v))))
                h, w = size.loc[(seg, t)] if (seg, t) in size.index else (1000, 1000)
                ys, xs = (np.linspace(0, n - 1, samples) for n in (h, w))
                a, b = rc[t]
                y0, x0 = a * (samples + gap), b * (samples + gap)
                mos[y0:y0 + samples, x0:x0 + samples] = patchgrid.on_grid(v.reshape(gsz, gsz), ys, xs, h, w)
            im = ax.imshow(mos, cmap=cmap, vmin=-15, vmax=15)
            ax.set_title(f"z {zc}: {kind}{'' if kind != 'pair' else f' {i}'}", fontsize=7)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="greys (pattern at R)")
    fig.suptitle("Layout relations: what each would apply (shape change at R per tile, unrotated)", fontsize=9)
    fig.savefig(path, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
