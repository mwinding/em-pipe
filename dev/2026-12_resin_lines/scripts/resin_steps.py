"""Brightness steps in plain resin against tissue at the same places, what they line up with, and whether they
come from the raw tiles or from the display windows.

Input: tools/zflicker.py run on one volume with two grey ranges, e.g.
    --scale 3 --grid 16 --min-frac 0.25 --grey-range resin:200:254 --grey-range tissue:60:195 V=VOLUME
(series 'V resin' and 'V tissue': per plane and grid box, the mean grey of the pixels in each range), the
dataset's work/check/slices.csv (segments, seams, files) and the render plan folder
work/render/<volume stem>/ (tiles.csv: each tile slice's transform and window lo-hi; render.json).

  python resin_steps.py --zflicker DIR --slices SLICES.csv --plan RENDER_DIR --out DIR [--half 4] [--window 9]

1. Owner tile of every box and plane: the tile render gave the box centre to (blend cut: the covering tile
   with the largest row + column distance to its own edges), from the plan; 'mixed' when the box corners
   have other owners. Planes of a pyramid scale k average 2^k slices: owner, window and file are those of
   most of its slices.
2. Steps: per box, the mean of the --half planes after a plane boundary minus the --half planes before
   (a plane holding slices from both sides is left out), for resin and tissue; at every plane boundary
   (the background spread of the estimator) and at the dataset's boundaries: seams (restarts, pauses,
   layout changes: slices.csv seam), segment changes and file changes (a new day file or part). Writes
   steps_all.csv (per plane boundary: median and largest |step| over boxes), boundaries.csv and
   boundary_boxes.csv (every box's step at every boundary, with its centre in scale-0 voxels and its tile
   before and after).
3. Raw or window: in a box owned by one tile (not mixed) that holds both resin and tissue, the rendered
   resin-minus-tissue difference D = 255 (u_resin - u_tissue) / (hi - lo) (u: the flat-fielded raw value).
   D's flicker and steps along z are split into the window width's part (hi - lo) and the raw difference's
   part (dU = D (hi - lo) / 255), as logs: log D = log dU - log (hi - lo). Writes window_vs_raw.json.
4. Figures: steps.png (common and largest step at every plane boundary, resin and tissue, boundaries
   marked) and boxes.png (resin, tissue and window width over z for the boxes with the largest steps).
5. Drift: per segment and box, the mean of its last --drift-planes planes minus its first (segment_drift.csv);
   the step at each layout change against -(drift before + drift after) / 2, what a correction fixed per
   segment leaves where the true shading drifts steadily (layout_steps_vs_drift.csv); maps.png: the steps at
   the layout changes and the largest segment's drift, per box.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def robust_sd(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) if a.size else float("nan")


def load_series(zdir):
    meta = json.loads((Path(zdir) / "zflicker.json").read_text())
    df = pd.read_csv(Path(zdir) / "zflicker.csv")
    names = sorted(df["series"].unique())
    resin = [n for n in names if n.endswith(" resin")]
    tissue = [n for n in names if n.endswith(" tissue")]
    if len(resin) != 1 or len(tissue) != 1:
        sys.exit(f"expected one '... resin' and one '... tissue' series, found {names}")
    piv = {k: df[df["series"] == s].pivot(index="z", columns="box", values="value")
           for k, s in (("resin", resin[0]), ("tissue", tissue[0]))}
    planes = int(max(p.index.max() for p in piv.values())) + 1
    boxes = sorted(set(piv["resin"].columns) | set(piv["tissue"].columns),
                   key=lambda b: tuple(int(v) for v in b.split("-")))
    piv = {k: p.reindex(index=range(planes), columns=boxes) for k, p in piv.items()}
    return meta, piv, boxes


def owners(plan, meta_r, boxes, grid, scale):
    """DataFrame per (z, box): owner tile ('' none) of the box centre, and whether a corner has another owner."""
    W, H = meta_r["canvas_size_xy"]
    ox, oy = meta_r["origin_xy"]
    rot = meta_r["settings"].get("rotate_deg", 0) == 180
    f = 2 ** scale
    ny_s, nx_s = -(-H // f), -(-W // f)
    by, bx = ny_s // grid, nx_s // grid
    gy = np.array([int(b.split("-")[0]) for b in boxes])
    gx = np.array([int(b.split("-")[1]) for b in boxes])
    # centre and four corners (inset by a tenth of the box) of each box, in stored scale-0 px (x, y)
    offs = [(0.5, 0.5), (0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9)]
    pts = np.stack([np.c_[(gx + ox_) * bx * f, (gy + oy_) * by * f] for ox_, oy_ in offs])     # (5, nb, 2)
    if rot:
        pts = np.stack([W - 1 - pts[..., 0], H - 1 - pts[..., 1]], axis=-1)
    pts = pts + [ox, oy]
    rows = []
    for z, g in plan.groupby("z"):
        best = np.full(pts.shape[:2], -np.inf)
        own = np.full(pts.shape[:2], "", dtype=object)
        for t in g.itertuples():
            A = np.array([[t.a, t.b], [t.c, t.d]])
            loc = (pts - [t.tx, t.ty]) @ np.linalg.inv(A).T                 # tile (col, row)
            c, r = loc[..., 0], loc[..., 1]
            inside = (c >= 0) & (c <= t.width - 1) & (r >= 0) & (r <= t.height - 1)
            score = np.minimum(c, t.width - 1 - c) + np.minimum(r, t.height - 1 - r)
            better = inside & (score > best)
            best = np.where(better, score, best)
            own = np.where(better, t.tile, own)
        rows.append(pd.DataFrame({"z": z, "box": boxes, "tile": own[0],
                                  "mixed": (own[1:] != own[0]).any(axis=0)}))
    return pd.concat(rows, ignore_index=True)


def plane_table(plan, own, scale, planes):
    """Per (plane, box): owner tile (most of the plane's slices), mixed, the owner's mean lo, hi, its segment
    and file."""
    f = 2 ** scale
    d = own.merge(plan[["z", "tile", "lo", "hi", "segment", "file"]], on=["z", "tile"], how="left")
    d["plane"] = d["z"] // f
    d = d[d["plane"] < planes]
    cnt = d.groupby(["plane", "box", "tile"]).size().rename("n").reset_index()
    mode = cnt.sort_values("n").drop_duplicates(["plane", "box"], keep="last")[["plane", "box", "tile"]]
    d = d.merge(mode.rename(columns={"tile": "owner"}), on=["plane", "box"])
    d["mixed"] = d["mixed"] | (d["tile"] != d["owner"])
    out = d[d["tile"] == d["owner"]].groupby(["plane", "box"]).agg(
        tile=("owner", "first"), lo=("lo", "mean"), hi=("hi", "mean"), segment=("segment", "first"),
        file=("file", "first"))
    out["mixed"] = d.groupby(["plane", "box"])["mixed"].any()
    return out.reset_index()


def steps_at(v, k, half):
    """Per box (column of v, planes x boxes): mean of planes k..k+half-1 minus mean of k-half..k-1 (NaN with
    fewer than half/2 planes on a side)."""
    a, b = v[max(0, k - half):k], v[k:k + half]
    ok = (np.isfinite(a).sum(axis=0) >= max(1, half // 2)) & (np.isfinite(b).sum(axis=0) >= max(1, half // 2))
    with np.errstate(all="ignore"):
        s = np.nanmean(b, axis=0) - np.nanmean(a, axis=0)
    return np.where(ok, s, np.nan)


def boundaries(slices, scale):
    """{z: kinds} of the dataset's boundaries at scale 0: seams, segment changes, file changes."""
    per_z = slices.sort_values("z").groupby("z").agg(seam=("seam", "any"), segment=("segment", "first"),
                                                     file=("file", lambda s: ";".join(sorted(s))))
    day = per_z["file"].str.replace(r"tile\d+-\d+", "", regex=True)
    out = {}
    for z in per_z.index[1:]:
        kinds = []
        if per_z.at[z, "segment"] != per_z.at[z - 1, "segment"]:
            kinds.append("segment")
        if per_z.at[z, "seam"]:
            kinds.append("seam")
        if day.at[z] != day.at[z - 1]:
            kinds.append("file")
        if kinds:
            out[int(z)] = "+".join(kinds)
    return out


def plane_edge(z, f):
    """(last plane before, first plane after) boundary z at downsample f, leaving out a straddling plane."""
    p = z // f
    return (p, p) if z % f == 0 else (p, p + 1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zflicker", required=True)
    p.add_argument("--slices", required=True)
    p.add_argument("--plan", required=True, help="work/render/<volume stem>/ (tiles.csv, render.json)")
    p.add_argument("--out", required=True)
    p.add_argument("--half", type=int, default=4, help="planes each side of a boundary")
    p.add_argument("--window", type=int, default=9, help="running mean over planes, for the flicker split")
    p.add_argument("--drift-planes", type=int, default=50, help="planes at each end of a segment, for its drift")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, piv, boxes = load_series(args.zflicker)
    scale, grid, f = int(meta["scale"]), int(meta["grid"]), 2 ** int(meta["scale"])
    planes = len(piv["resin"])
    meta_r = json.loads((Path(args.plan) / "render.json").read_text())
    plan = pd.read_csv(Path(args.plan) / "tiles.csv", dtype={"tile": str})
    slices = pd.read_csv(args.slices, dtype={"tile": str})
    plan = plan.drop(columns=[c for c in ("segment", "file") if c in plan]).merge(
        slices[["z", "tile", "segment", "file"]], on=["z", "tile"], how="left")
    own = owners(plan, meta_r, boxes, grid, scale)
    pt = plane_table(plan, own, scale, planes)
    pt.to_csv(out / "box_planes.csv", index=False, float_format="%.2f")
    R, T = piv["resin"].to_numpy(float), piv["tissue"].to_numpy(float)

    # 2. steps at every plane boundary, and at the dataset's boundaries
    allrows = []
    for k in range(1, planes):
        sr, st = steps_at(R, k, args.half), steps_at(T, k, args.half)
        allrows.append({"plane": k, "z": k * f,
                        "resin_common": float(np.nanmedian(sr)) if np.isfinite(sr).any() else np.nan,
                        "resin_max": float(np.nanmax(np.abs(sr))) if np.isfinite(sr).any() else np.nan,
                        "resin_p90": float(np.nanpercentile(np.abs(sr), 90)) if np.isfinite(sr).any() else np.nan,
                        "tissue_common": float(np.nanmedian(st)) if np.isfinite(st).any() else np.nan,
                        "tissue_max": float(np.nanmax(np.abs(st))) if np.isfinite(st).any() else np.nan,
                        "tissue_p90": float(np.nanpercentile(np.abs(st), 90)) if np.isfinite(st).any() else np.nan,
                        "n_resin": int(np.isfinite(sr).sum()), "n_tissue": int(np.isfinite(st).sum())})
    sa = pd.DataFrame(allrows)
    bnd = boundaries(slices, scale)
    sa["boundary"] = ""
    for z, kind in bnd.items():
        sa.loc[sa["plane"].between(z // f, -(-z // f)), "boundary"] = kind
    sa.to_csv(out / "steps_all.csv", index=False, float_format="%.3f")
    noise = {k: robust_sd(sa[f"{k}_common"]) for k in ("resin", "tissue")}
    noise_box = {k: robust_sd(np.concatenate([steps_at(V, kk, args.half) for kk in range(1, planes, 7)]))
                 for k, V in (("resin", R), ("tissue", T))}
    brow, per_box, same_tile = [], [], {}
    W, H = meta_r["canvas_size_xy"]
    by0, bx0 = (-(-H // f)) // grid * f, (-(-W // f)) // grid * f
    centres = [(int((int(b.split("-")[0]) + 0.5) * by0), int((int(b.split("-")[1]) + 0.5) * bx0)) for b in boxes]
    for z, kind in sorted(bnd.items()):
        a, b = plane_edge(z, f)
        V = {}
        for k, M in (("resin", R), ("tissue", T)):
            Mx = np.vstack([M[:a], M[b:]]) if b > a else M
            s = steps_at(Mx, a, args.half)
            V[k] = s
        tiles_before = pt[pt["plane"] == a - 1].set_index("box")["tile"]
        tiles_after = pt[pt["plane"] == b].set_index("box")["tile"]
        same = (tiles_before.reindex(boxes) == tiles_after.reindex(boxes)).to_numpy()
        same_tile[z] = same
        row = {"z": z, "kind": kind}
        for k in ("resin", "tissue"):
            s = V[k]
            row.update({f"{k}_n": int(np.isfinite(s).sum()),
                        f"{k}_median": round(float(np.nanmedian(s)), 2) if np.isfinite(s).any() else np.nan,
                        f"{k}_median_abs": round(float(np.nanmedian(np.abs(s))), 2) if np.isfinite(s).any() else np.nan,
                        f"{k}_max_abs": round(float(np.nanmax(np.abs(s))), 2) if np.isfinite(s).any() else np.nan})
            if np.isfinite(s).any():
                i = int(np.nanargmax(np.abs(s)))
                row[f"{k}_max_box"] = boxes[i]
        row["boxes_same_tile"] = int(same.sum())
        brow.append(row)
        for j, bx_ in enumerate(boxes):
            if np.isfinite(V["resin"][j]) or np.isfinite(V["tissue"][j]):
                per_box.append({"z": z, "kind": kind, "box": bx_, "y": centres[j][0], "x": centres[j][1],
                                "tile_before": tiles_before.get(bx_, ""), "tile_after": tiles_after.get(bx_, ""),
                                "resin_step": round(float(V["resin"][j]), 2),
                                "tissue_step": round(float(V["tissue"][j]), 2)})
    bd = pd.DataFrame(brow)
    bd.to_csv(out / "boundaries.csv", index=False)
    pd.DataFrame(per_box).to_csv(out / "boundary_boxes.csv", index=False)

    # 3. raw or window: log D = log dU - log w, per box owned by one tile
    ptw = pt.set_index(["plane", "box"])
    w = ptw["hi"].sub(ptw["lo"]).unstack("box").reindex(index=range(planes), columns=boxes).to_numpy(float)
    mixed = ptw["mixed"].astype(float).unstack("box").reindex(index=range(planes), columns=boxes).to_numpy(float)
    seg = ptw["segment"].unstack("box").reindex(index=range(planes), columns=boxes).to_numpy(float)
    tile = ptw["tile"].unstack("box").reindex(index=range(planes), columns=boxes).to_numpy(object)
    D = R - T
    ok = np.isfinite(D) & (D > 5) & np.isfinite(w) & (mixed == 0)
    logD = np.where(ok, np.log(np.where(ok, D, 1)), np.nan)
    logw = np.where(ok, np.log(np.where(ok, w, 1)), np.nan)
    logU = logD + logw

    def resid(M):
        """M minus its running mean over --window planes, per box, restarting where the owner tile or
        segment changes (so a layout change is not counted as flicker)."""
        out_ = np.full_like(M, np.nan)
        for j in range(M.shape[1]):
            key = pd.Series([f"{s}/{t}" for s, t in zip(seg[:, j], tile[:, j])])
            run = (key != key.shift()).cumsum().to_numpy()
            s = pd.Series(M[:, j])
            out_[:, j] = (s - s.groupby(run).transform(
                lambda x: x.rolling(args.window, center=True, min_periods=3).mean())).to_numpy()
        return out_

    rD, rw, rU = resid(logD), resid(logw), resid(logU)
    good = np.isfinite(rD) & np.isfinite(rw) & np.isfinite(rU)
    Dm = np.nanmedian(np.where(ok, D, np.nan))

    def corr(a, b):
        return float(np.corrcoef(a[good], b[good])[0, 1]) if good.sum() > 10 else float("nan")
    # Same split for the steps at the dataset's boundaries within a box's own tile (owner unchanged)
    st_rows = []
    for z, kind in sorted(bnd.items()):
        a, b = plane_edge(z, f)
        sl = {}
        for name, M in (("D", logD), ("w", logw), ("U", logU)):
            Mx = np.vstack([M[:a], M[b:]]) if b > a else M
            sl[name] = steps_at(Mx, a, args.half)
        okb = np.isfinite(sl["D"]) & np.isfinite(sl["w"]) & same_tile[z]   # within one tile only
        if okb.sum():
            st_rows.append({"z": z, "kind": kind, "boxes": int(okb.sum()),
                            "D_step_greys_median_abs": round(float(np.median(np.abs(sl["D"][okb]))) * Dm, 2),
                            "from_window_median_abs": round(float(np.median(np.abs(sl["w"][okb]))) * Dm, 2),
                            "from_raw_median_abs": round(float(np.median(np.abs(sl["U"][okb]))) * Dm, 2),
                            "corr_D_minus_w": round(float(np.corrcoef(sl["D"][okb], -sl["w"][okb])[0, 1]), 3)
                            if okb.sum() > 3 else np.nan})
    wv = {"resin_minus_tissue_median_greys": round(float(Dm), 2),
          "box_planes_used": int(good.sum()),
          "flicker_robust_sd_greys": {"rendered D": round(robust_sd(rD[good]) * Dm, 3),
                                      "window width part (-log w)": round(robust_sd(rw[good]) * Dm, 3),
                                      "raw difference part (log dU)": round(robust_sd(rU[good]) * Dm, 3)},
          "corr_rendered_with_window_part": round(corr(rD, -rw), 3),
          "corr_rendered_with_raw_part": round(corr(rD, rU), 3),
          "steps_at_boundaries": st_rows,
          "noise": {"common_step_robust_sd": noise, "box_step_robust_sd": noise_box},
          "scale": scale, "grid": grid, "half": args.half, "window": args.window}
    (out / "window_vs_raw.json").write_text(json.dumps(wv, indent=1))
    print(json.dumps({k: v for k, v in wv.items() if k != "steps_at_boundaries"}, indent=1))
    print(bd.to_string(index=False))

    # 4. figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True, layout="constrained")
    for ax, k in zip(axes, ("resin", "tissue")):
        ax.plot(sa["z"], sa[f"{k}_p90"], color="0.7", lw=0.6, label="90th percentile |step| over boxes")
        ax.plot(sa["z"], sa[f"{k}_common"], color="black", lw=0.7, label="median step over boxes (shared)")
        for z, kind in bnd.items():
            ax.axvline(z, color="#d9822b" if "segment" in kind else "#3b6fd4" if "seam" in kind else "#2e9e6b",
                       lw=0.6, alpha=0.6, zorder=0)
        ax.set_ylabel("greys")
        ax.set_title(f"{k}: step over {args.half} planes either side (scale {scale}, {f} slices per plane)",
                     loc="left", fontsize=10)
        ax.legend(loc="upper right", fontsize=8)
    lim = np.nanpercentile(np.abs(sa[["resin_p90", "tissue_p90"]].to_numpy()), 99.5)
    for ax in axes:
        ax.set_ylim(-lim, lim * 1.3)
    axes[-1].set_xlabel("z (slice); lines: orange segment change, blue seam, green file (day) change")
    fig.savefig(out / "steps.png", dpi=110)
    plt.close(fig)
    top = bd.dropna(subset=["resin_max_box"]).sort_values("resin_max_abs", ascending=False)["resin_max_box"]
    pick = list(dict.fromkeys(top))[:4]
    fig, axes = plt.subplots(len(pick), 1, figsize=(15, 2.6 * len(pick) + 0.5), sharex=True, layout="constrained",
                             squeeze=False)
    zs = np.arange(planes) * f + f / 2
    for ax, b in zip(axes[:, 0], pick):
        j = boxes.index(b)
        ax.plot(zs, R[:, j], color="#3b6fd4", lw=0.6, label="resin")
        ax.plot(zs, T[:, j] + (np.nanmedian(R[:, j]) - np.nanmedian(T[:, j])), color="0.3", lw=0.6,
                label="tissue (shifted to the resin's median)")
        ax2 = ax.twinx()
        ax2.plot(zs, w[:, j], color="#d9822b", lw=0.6)
        ax2.set_ylabel("window hi-lo (raw)", color="#d9822b", fontsize=8)
        for z, kind in bnd.items():
            ax.axvline(z, color="0.8", lw=0.5, zorder=0)
        ax.set_ylabel("greys")
        tiles = ", ".join(sorted(set(str(t) for t in tile[:, j] if t is not None and t == t)))
        ax.set_title(f"box {b} (tiles {tiles})", loc="left", fontsize=10)
        ax.legend(loc="upper left", fontsize=8)
    axes[-1, 0].set_xlabel("z (slice); grey lines: seams, segment and file changes")
    fig.savefig(out / "boxes.png", dpi=110)
    plt.close(fig)

    # 5. drift within each segment, and the steps at layout changes against it: a correction fixed per segment
    # (flat-field, patch shapes) that is right on the segment's average leaves -d/2 at its start and +d/2 at its
    # end where the true shading drifts by d, so the step from segment a to b would be -(d_a + d_b) / 2.
    nz = int(slices["z"].max()) + 1
    seg_z = slices.groupby("z")["segment"].first()
    seg_of_plane = seg_z.reindex(np.minimum(np.arange(planes) * f + f // 2, nz - 1)).to_numpy()
    drows, drift = [], {}
    for s in np.unique(seg_of_plane[np.isfinite(seg_of_plane)]):
        idx = np.flatnonzero(seg_of_plane == s)[1:-1]             # planes holding a neighbour segment left out
        h = min(args.drift_planes, len(idx) // 3)
        if h < 2:
            continue
        for k, M in (("resin", R), ("tissue", T)):
            a, b = M[idx[:h]], M[idx[-h:]]
            okd = (np.isfinite(a).sum(axis=0) >= h // 2) & (np.isfinite(b).sum(axis=0) >= h // 2)
            with np.errstate(all="ignore"):
                d = np.where(okd, np.nanmean(b, axis=0) - np.nanmean(a, axis=0), np.nan)
            drift[(int(s), k)] = d
            # the box's tile at both ends (one tile, never mixed, or ''), and that tile's window width change
            t0, t1 = tile[idx[:h]], tile[idx[-h:]]
            mx = np.nanmax(mixed[np.r_[idx[:h], idx[-h:]]], axis=0)
            with np.errstate(all="ignore"):
                dw = 100 * (np.nanmedian(w[idx[-h:]], axis=0) / np.nanmedian(w[idx[:h]], axis=0) - 1)
            for j, bx_ in enumerate(boxes):
                if not np.isfinite(d[j]):
                    continue
                one = (mx[j] == 0) and len(set(t0[:, j]) | set(t1[:, j])) == 1
                drows.append({"segment": int(s), "series": k, "box": bx_, "y": centres[j][0], "x": centres[j][1],
                              "tile": t0[0, j] if one else "", "drift": round(float(d[j]), 2),
                              "window_width_change_pct": round(float(dw[j]), 2) if one else np.nan,
                              "z_first": int(idx[0] * f), "z_last": int(idx[-1] * f + f - 1)})
    dr = pd.DataFrame(drows)
    dr.to_csv(out / "segment_drift.csv", index=False)
    # Within one tile the window is one linear map per slice, so boxes of the same tile drifting apart (more than
    # the window's width change can scale their difference) drifted apart in the raw data
    within = dr[dr["tile"] != ""].groupby(["segment", "series", "tile"]).agg(
        boxes=("drift", "size"), drift_min=("drift", "min"), drift_median=("drift", "median"),
        drift_max=("drift", "max"), window_width_change_pct=("window_width_change_pct", "median")).reset_index()
    within = within[within["boxes"] >= 3]
    within.to_csv(out / "segment_drift_within_tiles.csv", index=False)
    print(within.to_string(index=False))
    pb = pd.DataFrame(per_box)
    saw = []
    changes = [z for z, kind in sorted(bnd.items()) if "segment" in kind]
    for z in changes:
        s0, s1 = int(seg_z.get(z - 1)), int(seg_z.get(z))
        for k in ("resin", "tissue"):
            st_ = pb[pb["z"] == z].set_index("box")[f"{k}_step"].reindex(boxes).to_numpy(float)
            pred = -(drift.get((s0, k), np.full(len(boxes), np.nan)) + drift.get((s1, k), np.full(len(boxes), np.nan))) / 2
            okp = np.isfinite(st_) & np.isfinite(pred)
            saw.append({"z": z, "segments": f"{s0}->{s1}", "series": k, "boxes": int(okp.sum()),
                        "step_median_abs": round(float(np.median(np.abs(st_[okp]))), 2) if okp.any() else np.nan,
                        "corr_step_with_drift_prediction": round(float(np.corrcoef(st_[okp], pred[okp])[0, 1]), 3)
                        if okp.sum() > 3 else np.nan,
                        "slope": round(float(np.polyfit(pred[okp], st_[okp], 1)[0]), 3) if okp.sum() > 3 else np.nan,
                        "step_minus_prediction_median_abs": round(float(np.median(np.abs(st_[okp] - pred[okp]))), 2)
                        if okp.any() else np.nan})
    saw = pd.DataFrame(saw)
    saw.to_csv(out / "layout_steps_vs_drift.csv", index=False)
    print(saw.to_string(index=False))

    def grid_map(vals):
        m = np.full((grid, grid), np.nan)
        for j, bx_ in enumerate(boxes):
            gy_, gx_ = (int(v) for v in bx_.split("-"))
            m[gy_, gx_] = vals[j]
        return m
    rows_ = [(f"step at z {z}", {k: pb[pb["z"] == z].set_index("box")[f"{k}_step"].reindex(boxes).to_numpy(float)
                                 for k in ("resin", "tissue")}) for z in changes]
    big = max(drift, key=lambda key: np.isfinite(drift[key]).sum())[0] if drift else None
    if big is not None:
        rows_.append((f"drift over segment {big}", {k: drift[(big, k)] for k in ("resin", "tissue")}))
    fig, axes = plt.subplots(len(rows_), 2, figsize=(7.5, 3.2 * len(rows_) + 0.6), layout="constrained", squeeze=False)
    for (title, vals), axr in zip(rows_, axes):
        for ax, k in zip(axr, ("resin", "tissue")):
            im = ax.imshow(grid_map(vals[k]), cmap="RdBu_r", vmin=-20, vmax=20, interpolation="nearest")
            ax.set_title(f"{k}: {title}", fontsize=9, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.4, label="greys (after minus before)")
    fig.suptitle(f"Per box ({grid} x {grid} grid of the stored volume, x across, y down)", fontsize=10)
    fig.savefig(out / "maps.png", dpi=110)
    plt.close(fig)
    print(f"wrote {out}/steps_all.csv, boundaries.csv, boundary_boxes.csv, box_planes.csv, window_vs_raw.json, "
          f"segment_drift.csv, layout_steps_vs_drift.csv, steps.png, boxes.png, maps.png")


if __name__ == "__main__":
    main()
