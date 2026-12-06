"""Seam contrast: does the tissue contrast change across the tile seams, in a patch-solve volume and in the final
volume, each measured on its own? Read-only.

  python seam_contrast.py measure --config FINAL_CONFIG --final NAME --patch PATH --patch-z0 Z0 --boundary Z [...]
                          [--task K] [--planes-per-task 64] [--every 4] [--neuropil] --out DIR
  python seam_contrast.py summarise --zone-edges Z,Z,... [--flagged A:B ...] --out DIR

NAME: the final volume's folder in the config's output_dir (its render plan is work/render/<stem>). PATH: the
patch-solve OME-Zarr on the same canvas, its slice 0 the final's slice Z0. Z: the first slice of a tile layout change
(planes holding slices of both sides are left out). Task K (default: SLURM_ARRAY_TASK_ID) takes the patch volume's
scale-2 planes K * 64 .. K * 64 + 63, every --every-th of them.

Planes: scale 2 of both stored volumes (32 nm; each plane the mean of 4 slices); the patch plane p is compared with
the final's plane holding most of the same slices, the seams placed for a slice both hold (slab_seams.planes_pair).
Where the seams are: tools/seam_steps.py's ownership render of the final's render plan (each tile a constant code,
at 32 nm), turned to the stored volumes' frame (slab_seams.to_canvas). The render blends cut (one tile per pixel, no
transition), so the strips start next to the seam.

Classes, one set for both volumes, from the mean of both smoothed CLASS_SIGMA_UM: tissue greys TISSUE_LO-TISSUE_HI
eroded TISSUE_ERODE_UM, resin RESIN_LO-RESIN_HI eroded RESIN_ERODE_UM, both off no data (eroded 2 px); neuropil (with
--neuropil): tissue inside the dataset's neuropil mask (work/refmask, placed as neuropil_split.py does).

Measure, per plane and seam (each pair of tiles whose ownership regions touch over at least 2000 px per side): strips
NEAR_UM to NEAR_UM + STRIP_UM from the seam on either side (pixels of each tile by their distance to the other tile),
cut into STRETCH_UM stretches along the seam; per stretch and side the SD of the class's greys (at least MIN_PX
pixels per side), the step c = log(SD on the second tile's side / SD on the first's); per seam the median over the
stretches (at least MIN_STRETCHES), for each volume on its own, and the median over the stretches of the two volumes'
difference (patch - final: their contrast ratio). Pixels within CONTROL_UM + NEAR_UM + STRIP_UM of a third tile are
left out (tile corners). Control: the same measure across a line inside each of the two tiles, CONTROL_UM from the
seam and parallel to it (no seam: what the content and the shading within a tile give), on the same stretch of seam.
A gain changes the SD by its factor and an offset not at all, so c is the change of contrast (100 c ~ percent).

Writes DIR/parts/part_KKK.csv (one row per plane, seam, group (seam, control_first, control_second) and class:
stretches, final, patch, diff). summarise reads all parts and writes DIR/summary.csv (per zone, group, class and
volume: median and p95 of |c| over seam-planes and over seam-blocks, a block being the median over the planes of one
task; per block |patch| - |final| on the same content, its median and the share below 0), DIR/blocks.csv and
DIR/seam_contrast.png.
"""
import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "dev" / "2026-12_resin_lines" / "scripts"))     # neuropil_split.NeuropilMask

F = 4                       # scale 2 of the stored pyramid = the ownership render's downsample
PX_UM = 8 * F / 1000.0
RESIN_LO, RESIN_HI = 200, 254
TISSUE_LO, TISSUE_HI = 60, 195
CLASS_SIGMA_UM = 0.25
TISSUE_ERODE_UM = 0.5
RESIN_ERODE_UM = 1.0
NEAR_UM = 0.2
STRIP_UM = 1.4
STRETCH_UM = 1.0
CONTROL_UM = 3.2
MIN_PX = 300                # per side and stretch (of about 31 x 44 px)
MIN_STRETCHES = 10
MIN_SIDE_PX = 2000
GROUPS = ("seam", "control_first", "control_second")


def um(x):
    return int(round(x / PX_UM))


def distances(lab, n):
    """Per tile label k (1..n): the distance of every pixel to the nearest pixel of k (inf if k has none)."""
    import cv2
    out = {}
    for k in range(1, n + 1):
        if not (lab == k).any():
            out[k] = np.full(lab.shape, np.inf, np.float32)
            continue
        out[k] = cv2.distanceTransform((lab != k).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return out


def stretch_sd(mask, img, axis, length, n_bins):
    """(SD of img over mask per stretch of `length` px along axis 0 (rows) or 1 (columns), pixel count per
    stretch)."""
    coords = np.nonzero(mask)
    idx = (coords[axis] // length).astype(np.int64)
    v = img[coords].astype(np.float64)
    n = np.bincount(idx, minlength=n_bins)[:n_bins].astype(np.float64)
    s1 = np.bincount(idx, v, minlength=n_bins)[:n_bins]
    s2 = np.bincount(idx, v * v, minlength=n_bins)[:n_bins]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        var = np.maximum(s2 / n - mean * mean, 0)
    return np.sqrt(var), n


def side_pairs(lab, a, b, dist, n_tiles, near, strip, control):
    """The strips of a seam between tiles a and b: {group: (first side mask, second side mask)} and the seam's
    axis the seam runs along (0: y, stretches cut along the rows; 1: x), or (None, None) if too short."""
    others = np.full(lab.shape, np.inf, np.float32)
    for c in range(1, n_tiles + 1):
        if c not in (a, b):
            others = np.minimum(others, dist[c])
    far = others > control + near + strip
    in_a, in_b = (lab == a) & far, (lab == b) & far
    da, db = dist[a], dist[b]
    A = in_a & (db >= near) & (db < near + strip)
    B = in_b & (da >= near) & (da < near + strip)
    if A.sum() < MIN_SIDE_PX or B.sum() < MIN_SIDE_PX:
        return None, None
    ys, xs = np.nonzero(A | B)
    axis = 0 if np.ptp(ys) > np.ptp(xs) else 1
    lo, hi = control - near - strip, control - near
    groups = {"seam": (A, B),
              "control_first": (in_a & (db >= lo) & (db < hi), in_a & (db >= control + near) & (db < control + near + strip)),
              "control_second": (in_b & (da >= control + near) & (da < control + near + strip),
                                 in_b & (da >= lo) & (da < hi))}
    return groups, axis


def seam_rows(lab, tiles, images, classes, z, near, strip, control, length):
    """Rows (z, seam, axis, group, class, stretches, <one column per image>, diff) for every seam of one plane.

    images: {name: float plane}, the first two named 'final' and 'patch' (diff = median over stretches of
    patch - final); classes: {name: bool mask}."""
    n = len(tiles)
    dist = distances(lab, n)
    rows = []
    names = list(images)
    for a in range(1, n + 1):
        for b in range(a + 1, n + 1):
            groups, axis = side_pairs(lab, a, b, dist, n, near, strip, control)
            if groups is None:
                continue
            union = np.zeros(lab.shape, bool)
            for m1, m2 in groups.values():
                union |= m1 | m2
            ys, xs = np.nonzero(union)
            box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))   # all masks of this seam
            imgs = {name: images[name][box] for name in names}
            cls_box = {cls: cm[box] for cls, cm in classes.items()}
            n_bins = int((box[axis].stop - box[axis].start) // length) + 1
            for g, (m1, m2) in groups.items():
                m1, m2 = m1[box], m2[box]
                for cls, cm in cls_box.items():
                    s1, s2 = m1 & cm, m2 & cm
                    c = {}
                    ok = None
                    for name in names:
                        sd1, n1 = stretch_sd(s1, imgs[name], axis, length, n_bins)
                        sd2, n2 = stretch_sd(s2, imgs[name], axis, length, n_bins)
                        good = (n1 >= MIN_PX) & (n2 >= MIN_PX) & (sd1 > 0) & (sd2 > 0)
                        ok = good if ok is None else ok & good
                        with np.errstate(invalid="ignore", divide="ignore"):
                            c[name] = np.log(sd2) - np.log(sd1)
                    k = int(ok.sum())
                    if k < MIN_STRETCHES:
                        continue
                    row = {"z": z, "seam": f"{tiles[a - 1]}|{tiles[b - 1]}", "axis": "y" if axis == 0 else "x",
                           "group": g, "class": cls, "stretches": k}
                    row.update({name: float(np.median(c[name][ok])) for name in names})
                    row["diff"] = float(np.median((c["patch"] - c["final"])[ok]))
                    rows.append(row)
    return rows


def plane_classes(a, b, valid, neuropil=None):
    """{tissue, resin[, neuropil]}: bool masks from the mean of both planes (see the module docstring)."""
    import cv2
    m = cv2.GaussianBlur((a + b) / 2, (0, 0), CLASS_SIGMA_UM / PX_UM)

    def erode(mask, r):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.erode(mask.astype(np.uint8), k, borderValue=0) > 0

    tissue = erode((m >= TISSUE_LO) & (m <= TISSUE_HI) & valid, um(TISSUE_ERODE_UM))
    resin = erode((m >= RESIN_LO) & (m <= RESIN_HI) & valid, um(RESIN_ERODE_UM))
    out = {"tissue": tissue, "resin": resin}
    if neuropil is not None:
        out["neuropil"] = tissue & neuropil
    return out


def straddles(slices, boundaries):
    lo, hi = min(slices), max(slices)
    return any(lo < bd <= hi for bd in boundaries)


def task_planes(k, per_task, every, n_planes):
    return list(range(k * per_task, min((k + 1) * per_task, n_planes), every))


# ---- measure -------------------------------------------------------------------------------------------------------

def measure(args):
    import cv2
    import json
    import seam_steps
    from pipeline import render, shading
    from pipeline.config import deep_merge, load_config
    from slab_seams import planes_pair, to_canvas
    from volume_compare import Volume
    cfg = load_config(args.config, step_defaults=deep_merge(render.DEFAULTS, shading.DEFAULTS))
    root = Path(cfg["output_dir"])
    meta = json.loads((root / "work" / "render" / args.final.removesuffix(".zarr").removesuffix(".ome")
                       / "render.json").read_text())
    W, H = meta["canvas_size_xy"]
    rotated = meta["settings"].get("rotate_deg", 0) == 180
    if meta["settings"].get("blend", "cut") != "cut":
        print(f"note: the final's blend is {meta['settings'].get('blend')}, not cut: the strips may reach into the "
              f"blend", flush=True)
    fin, pat = Volume(root / args.final), Volume(args.patch)
    if fin.shape(0)[1:] != pat.shape(0)[1:] or fin.shape(0)[1:] != (H, W):
        raise SystemExit(f"canvases differ: final {fin.shape(0)}, patch {pat.shape(0)}, plan {H} x {W}")
    k = args.task if args.task is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    n_planes = pat.shape(0)[0] // F                    # planes holding F slices
    ps = []
    for p in task_planes(k, args.planes_per_task, args.every, n_planes):
        q, _ = planes_pair(args.patch_z0, p)
        sl = list(range(args.patch_z0 + F * p, args.patch_z0 + F * p + F)) + list(range(F * q, F * q + F))
        if not straddles(sl, args.boundary):
            ps.append(p)
    if args.max_planes:
        ps = ps[:args.max_planes]
    out = Path(args.out) / "parts"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"part_{k:03d}.csv"
    if not ps:
        pd.DataFrame().to_csv(path, index=False)
        print(f"task {k}: no planes", flush=True)
        return
    qs = [planes_pair(args.patch_z0, p)[0] for p in ps]
    step = ps[1] - ps[0] if len(ps) > 1 else 1
    if any(b - a != step for a, b in zip(ps, ps[1:])) or any(b - a != step for a, b in zip(qs, qs[1:])):
        idx_p, idx_q = ps, qs                          # irregular (a boundary dropped planes): read plane by plane
        P = np.stack([np.asarray(pat.scale(2)[p].read().result()) for p in idx_p])
        Q = np.stack([np.asarray(fin.scale(2)[q].read().result()) for q in idx_q])
    else:
        t0 = time.time()
        P = np.asarray(pat.scale(2)[ps[0]:ps[-1] + 1:step].read().result())
        Q = np.asarray(fin.scale(2)[qs[0]:qs[-1] + 1:step].read().result())
        print(f"read {len(ps)} planes of each volume in {time.time() - t0:.0f} s", flush=True)
    npm = None
    if args.neuropil:
        from neuropil_split import NeuropilMask
        npm = NeuropilMask(cfg, args.final)
    plan = render._tile_plan(cfg)
    near, strip, control, length = um(NEAR_UM), um(STRIP_UM), um(CONTROL_UM), um(STRETCH_UM)
    rows = []
    for i, p in enumerate(ps):
        t0 = time.time()
        q, z = planes_pair(args.patch_z0, p)
        lab, tiles = seam_steps.ownership(cfg, args.final, z, plan)
        lab = seam_steps.clean(lab)
        a = to_canvas(Q[i], (H, W), F, rotated)
        b = to_canvas(P[i], (H, W), F, rotated)
        h, w = min(lab.shape[0], a.shape[0]), min(lab.shape[1], a.shape[1])
        lab = lab[:h, :w]
        a = np.ascontiguousarray(a[:h, :w]).astype(np.float32)
        b = np.ascontiguousarray(b[:h, :w]).astype(np.float32)
        valid = (a > 0) & (b > 0)
        valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0) > 0
        neuropil = None
        if npm is not None:
            m, _, _ = npm.place(z, F, *Q[i].shape)
            neuropil = np.ascontiguousarray(to_canvas(m, (H, W), F, rotated)[:h, :w])
        classes = plane_classes(a, b, valid, neuropil)
        r = seam_rows(lab, tiles, {"final": a, "patch": b}, classes, z, near, strip, control, length)
        rows += [{**x, "plane": p, "final_plane": q, "task": k, "tiles": len(tiles)} for x in r]
        seam_t = [x for x in r if x["group"] == "seam" and x["class"] == "tissue"]
        print(f"plane {p} (final plane {q}, slice {z}): {len(tiles)} tiles, {len(seam_t)} seams in tissue; |c| final "
              f"{np.median([abs(x['final']) for x in seam_t]) if seam_t else np.nan:.3f}, patch "
              f"{np.median([abs(x['patch']) for x in seam_t]) if seam_t else np.nan:.3f}; {time.time() - t0:.1f} s",
              flush=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"wrote {path} ({len(rows)} rows)", flush=True)


# ---- summarise -----------------------------------------------------------------------------------------------------

def zone_labels(z, edges):
    """'a-b' (b exclusive, shown as b - 1) for each z by the sorted edges; '' outside them."""
    edges = sorted(edges)
    out = np.full(len(z), "", dtype=object)
    for lo, hi in zip(edges, edges[1:]):
        out[(z >= lo) & (z < hi)] = f"{lo}-{hi - 1}"
    return out


def describe(v):
    v = np.abs(np.asarray(v, float))
    v = v[np.isfinite(v)]
    if not v.size:
        return np.nan, np.nan, 0
    return float(np.median(v)), float(np.percentile(v, 95)), int(v.size)


def blocks(df):
    """Per seam and task (one block of planes): the median of each column over the block's planes."""
    g = df.groupby(["task", "seam", "group", "class"], sort=True)
    out = g[["final", "patch", "diff"]].median()
    out["z"] = g["z"].median()
    out["planes"] = g.size()
    return out.reset_index()


def summary_table(df, bl, zones):
    rows = []
    for zn in ["all", *zones]:
        d = df if zn == "all" else df[df["zone"] == zn]
        b = bl if zn == "all" else bl[bl["zone"] == zn]
        for (grp, cls), dd in d.groupby(["group", "class"], sort=True):
            bb = b[(b["group"] == grp) & (b["class"] == cls)]
            r = {"zone": zn, "group": grp, "class": cls, "seam_planes": len(dd), "seam_blocks": len(bb)}
            for col in ("final", "patch", "diff"):
                m, p95, _ = describe(dd[col])
                r[f"{col}_median_abs_pct"] = round(100 * m, 2)
                r[f"{col}_p95_abs_pct"] = round(100 * p95, 2)
                m, p95, _ = describe(bb[col])
                r[f"{col}_block_median_abs_pct"] = round(100 * m, 2)
                r[f"{col}_block_p95_abs_pct"] = round(100 * p95, 2)
            d_abs = (bb["patch"].abs() - bb["final"].abs()).dropna()     # same content: what the gains add
            r["block_patch_minus_final_abs_median_pct"] = round(100 * float(d_abs.median()), 2) if len(d_abs) else np.nan
            r["block_patch_smaller_share"] = round(float((d_abs < 0).mean()), 2) if len(d_abs) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def figure(df, bl, boundaries, flagged, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"final": "#257de0", "patch": "#f47230"}
    lab = {"final": "final", "patch": "patch solve"}
    t = bl[(bl["group"] == "seam") & (bl["class"] == "tissue")]
    ctl = bl[bl["group"].str.startswith("control") & (bl["class"] == "tissue")]
    seams = sorted(t["seam"].unique(), key=lambda s: -len(t[t["seam"] == s]))
    seams = [s for s in seams if len(t[t["seam"] == s]) >= 3]
    fig, ax = plt.subplots(4, 1, figsize=(13, 14), sharex=True)
    styles = ["-", "--", ":", "-."]
    for j, s in enumerate(seams[:4]):
        d = t[t["seam"] == s].sort_values("z")
        for i, v in enumerate(("final", "patch")):
            ax[i].plot(d["z"], 100 * d[v], styles[j], color=col[v], lw=1.6, label=f"seam {s}")
    for i, v in enumerate(("final", "patch")):
        ax[i].axhline(0, color="0.3", lw=0.8)
        ax[i].set_ylabel(f"{lab[v]}: contrast step\nat each seam (%)")
        ax[i].legend(loc="upper right", fontsize=8, ncol=2, frameon=False)
    lim = np.nanmax(np.abs(100 * t[["final", "patch"]].to_numpy())) * 1.05 if len(t) else 1
    for i in (0, 1):
        ax[i].set_ylim(-lim, lim)
    for v in ("final", "patch"):
        m = t.groupby("task").agg(z=("z", "median"), c=(v, lambda s: np.median(np.abs(s))))
        ax[2].plot(m["z"], 100 * m["c"], "-o", color=col[v], lw=2, ms=4, label=f"{lab[v]}, seams")
        mc = ctl.groupby("task").agg(z=("z", "median"), c=(v, lambda s: np.median(np.abs(s))))
        ax[2].plot(mc["z"], 100 * mc["c"], ":", color=col[v], lw=1.6, label=f"{lab[v]}, control lines inside tiles")
    ax[2].set_ylabel("median |step| over seams (%)")
    ax[2].set_ylim(bottom=0)
    ax[2].legend(loc="upper right", fontsize=8, ncol=2, frameon=False)
    for j, s in enumerate(seams[:4]):
        d = t[t["seam"] == s].sort_values("z")
        ax[3].plot(d["z"], 100 * d["diff"], styles[j], color="0.25", lw=1.4, label=f"seam {s}")
    dc = ctl.groupby("task").agg(z=("z", "median"), c=("diff", lambda s: np.median(np.abs(s))))
    ax[3].plot(dc["z"], 100 * dc["c"], color="#00b894", lw=1.6, label="median |.| on the control lines inside tiles")
    ax[3].axhline(0, color="0.3", lw=0.8)
    ax[3].set_ylabel("patch solve - final\n(step of their contrast ratio, %)")
    ax[3].legend(loc="upper right", fontsize=8, ncol=3, frameon=False)
    ax[3].set_xlabel("z (final's slices)")
    for a_ in ax:
        for lo, hi in flagged:
            a_.axvspan(lo, hi, color="0.92", zorder=0)
        for bd in boundaries:
            a_.axvline(bd, color="0.5", lw=0.8, ls="--")
        a_.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.suptitle("Tissue contrast step across tile seams, each volume on its own: log(SD second tile / SD first tile) "
                 "x 100,\nstrips 0.2-1.6 um either side, median along the seam and over the planes of each 256-slice "
                 "block; grey: zones flagged by the smears check.\nBottom: the same for patch solve - final on the same pixels "
                 "(the tissue content cancels)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summarise(args):
    out = Path(args.out)
    parts = sorted(glob.glob(str(out / "parts" / "part_*.csv")))
    frames = []
    for f in parts:
        try:
            frames.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:
            pass
    df = pd.concat([d for d in frames if len(d)], ignore_index=True)
    print(f"{len(parts)} parts, {len(df)} rows, {df['plane'].nunique()} planes, z {df['z'].min()}-{df['z'].max()}",
          flush=True)
    edges = sorted({int(v) for v in args.zone_edges.split(",") if v})
    zones = [f"{lo}-{hi - 1}" for lo, hi in zip(edges, edges[1:])]
    df["zone"] = zone_labels(df["z"].to_numpy(), edges)
    bl = blocks(df)
    bl["zone"] = zone_labels(bl["z"].to_numpy(), edges)
    tab = summary_table(df, bl, zones)
    tab.to_csv(out / "summary.csv", index=False)
    bl.to_csv(out / "blocks.csv", index=False)
    flagged = [tuple(int(v) for v in f.split(":")) for f in args.flagged]
    figure(df, bl, args.boundary, flagged, out / "seam_contrast.png")
    keep = ["zone", "group", "class", "seam_planes", "final_median_abs_pct", "patch_median_abs_pct",
            "final_p95_abs_pct", "patch_p95_abs_pct", "diff_median_abs_pct", "diff_p95_abs_pct",
            "final_block_median_abs_pct", "patch_block_median_abs_pct", "final_block_p95_abs_pct",
            "patch_block_p95_abs_pct", "block_patch_minus_final_abs_median_pct", "block_patch_smaller_share"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500):
        print(tab[keep].to_string(index=False), flush=True)
    print(f"wrote {out}: summary.csv, blocks.csv, seam_contrast.png", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--config", required=True, help="the final volume's config")
    m.add_argument("--final", required=True, help="the final volume's folder name in the config's output_dir")
    m.add_argument("--patch", required=True, help="the patch-solve volume (OME-Zarr path)")
    m.add_argument("--patch-z0", type=int, required=True, help="the final's slice that is the patch volume's slice 0")
    m.add_argument("--boundary", type=int, action="append", default=[], help="first slice of a layout change")
    m.add_argument("--task", type=int, help="task index (default SLURM_ARRAY_TASK_ID)")
    m.add_argument("--planes-per-task", type=int, default=64)
    m.add_argument("--every", type=int, default=4)
    m.add_argument("--max-planes", type=int, default=0, help="only the first n planes of the task (a quick try)")
    m.add_argument("--neuropil", action="store_true", help="also the neuropil only (work/refmask)")
    m.add_argument("--out", required=True)
    s = sub.add_parser("summarise")
    s.add_argument("--zone-edges", required=True, help="z edges of the zones, comma-separated")
    s.add_argument("--flagged", action="append", default=[], help="A:B, a z range shaded in the figure")
    s.add_argument("--boundary", type=int, action="append", default=[], help="marked in the figure")
    s.add_argument("--out", required=True)
    args = p.parse_args(argv)
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    measure(args) if args.cmd == "measure" else summarise(args)


if __name__ == "__main__":
    main()
