"""Brightness steps at tile-layout changes and restarts, in the neuropil against the other tissue (cell bodies,
muscle, gut and the like), on the same pixels either side of each boundary.

Per boundary (a slice z, the first after it) at --scale (default 3: 64 nm, each plane the mean of 8 slices), the
--half planes before and after it (a plane holding slices of both sides left out), as old_vs_final.py:
- pixel classes, one set for both sides. Resin and tissue by the pixel's median grey over those planes (200-254,
  60-195; data in every plane). Neuropil from the dataset's neuropil mask (work/refmask: per tile slice a yes/no
  per ~2 um cell of its 128 nm preview thumbnail; the mask the contrast standard is measured on), placed in the
  volume with the render plan (work/render/<volume stem>: each tile slice's transform, the 180 degree turn), for
  the middle slice of every plane used. Neuropil: tissue pixels inside the mask in every one of those slices and
  more than --buffer-um inside its edge. Other tissue: tissue pixels that the mask scored as tissue (not
  background: resin, off-sample) in every slice and more than --buffer-um outside the neuropil in all of them.
  Pixels near the mask's edge, or where the slices disagree, are in neither class.
- per --grid x --grid box, the step (mean of the planes after minus the planes before) in neuropil, other tissue,
  resin and all tissue (boxes with at least --min-frac of their pixels in the class);
- per box, the step in tissue grey bands (--bands, by the pixel's median grey) and a line step = c + g (grey -
  150) fitted over the bands: c is the step at the neuropil's grey, g the part that grows with the distance from
  it (a gain about 150);
- the same at a control place --control-offset slices before each boundary (repeatable; negative: after it), where
  nothing changes: the spread of the measure from the content alone.

With --second NAME=VOLUME (another render of the same slices on the same canvas, e.g. a test slab; its z = the
volume's z + --second-dz), the second volume is measured on the same pixels: the classes come from the first volume
(and need data in both), the planes are the second's holding the same slices, the same number either side.

  python neuropil_split.py --config CONFIG --volume NAME [--output-dir DIR] --boundary Z [...] [--xz Z:Y ...]
                           [--label L] [--second NAME=VOLUME --second-dz DZ] --out DIR

NAME: the volume's folder in the config's output_dir (its render plan is work/render/<stem>). --xz Z:Y: an x-z view
through scale-0 row Y around boundary Z with the neuropil mask outlined (Y 'auto': the row with the most neuropil
in the measured mask). Writes DIR/boxes.csv (every box; column volume: --label or the second's NAME),
summary.csv, neuropil_split.json, overlay_z<Z>.png (the classes on the plane at the boundary), maps.png,
neuropil_vs_other.png, bands.png and the x-z views; with --second also <NAME>_maps.png (etc.) and
second_vs_first.csv (per place and class, the two volumes' steps on the boxes both have). Read-only: nothing is
written to the volumes or the dataset's work folder.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(HERE))
from old_vs_final import box_sums, plane_range, read_box  # noqa: E402

RANGES = {"resin": (200, 254), "tissue": (60, 195)}
PIVOT = 150.0
CLASSES = ("neuropil", "other", "resin", "tissue")


# ---------------------------------------------------------------- measuring (no I/O; tested)
def class_masks(med, data, np_all, np_any, covered, buffer_px):
    """{class: bool mask} from the median grey over the planes, the data mask, the neuropil mask in every slice
    (np_all) and in any (np_any), and where the mask scored tissue (not background) in every slice."""
    tissue = data & (med >= RANGES["tissue"][0]) & (med <= RANGES["tissue"][1])
    resin = data & (med >= RANGES["resin"][0]) & (med <= RANGES["resin"][1])
    inner = ndimage.distance_transform_edt(np_all) > buffer_px if np_all.any() else np_all
    outer = (ndimage.distance_transform_edt(~np_any) > buffer_px) if np_any.any() else np.ones_like(np_any)
    return {"neuropil": tissue & inner, "other": tissue & covered & outer, "resin": resin, "tissue": tissue}


def box_steps(F, nb, mask, grid, min_px):
    """(step, level, pixels) per box (row-major): mean of planes nb.. minus planes ..nb on the mask's pixels, the
    mean over all planes; NaN in boxes with fewer than min_px pixels."""
    n = box_sums(F[0], mask, grid)[1]
    means = np.array([box_sums(F[i], mask, grid)[0] for i in range(len(F))]) / np.maximum(n, 1)
    ok = n >= min_px
    return (np.where(ok, means[nb:].mean(axis=0) - means[:nb].mean(axis=0), np.nan),
            np.where(ok, means.mean(axis=0), np.nan), n)


def gain_fit(levels, steps, min_bands=3):
    """Per box (columns of the (bands, boxes) arrays): the line step = c + g (level - PIVOT) over the bands with a
    step; (c, g), NaN with fewer than min_bands bands."""
    c = np.full(steps.shape[1], np.nan)
    g = np.full(steps.shape[1], np.nan)
    for j in range(steps.shape[1]):
        ok = np.isfinite(steps[:, j]) & np.isfinite(levels[:, j])
        if ok.sum() >= min_bands:
            g[j], c[j] = np.polyfit(levels[ok, j] - PIVOT, steps[ok, j], 1)
    return c, g


def describe(s):
    s = np.asarray(s, float)
    s = s[np.isfinite(s)]
    if not s.size:
        return {"boxes": 0}
    a = np.abs(s)
    return {"boxes": int(s.size), "median": round(float(np.median(s)), 2), "median_abs": round(float(np.median(a)), 2),
            "p95_abs": round(float(np.percentile(a, 95)), 2), "max_abs": round(float(a.max()), 2),
            "robust_sd": round(float(1.4826 * np.median(np.abs(s - np.median(s)))), 2)}


def paired(a, b):
    """Box by box, b (other tissue) against a (neuropil): on the boxes with both."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 4:
        return {"boxes": int(a.size)}
    w, v = np.linalg.eigh(np.cov(a, b))
    axis = v[:, np.argmax(w)]
    return {"boxes": int(a.size), "neuropil_median_abs": round(float(np.median(np.abs(a))), 2),
            "other_median_abs": round(float(np.median(np.abs(b))), 2),
            "median_other_minus_neuropil": round(float(np.median(b - a)), 2),
            "median_abs_other_minus_abs_neuropil": round(float(np.median(np.abs(b) - np.abs(a))), 2),
            "share_abs_other_larger": round(float(np.mean(np.abs(b) > np.abs(a))), 2),
            "corr": round(float(np.corrcoef(a, b)[0, 1]), 3),
            "slope_other_on_neuropil": round(float(np.polyfit(a, b, 1)[0]), 3),
            "slope_principal_axis": round(float(axis[1] / axis[0]), 3) if axis[0] else float("nan")}


# ---------------------------------------------------------------- the neuropil mask in the volume
class NeuropilMask:
    """The stored neuropil cells of a slice (work/refmask) placed in the stored volume's plane grid."""

    def __init__(self, cfg, volume):
        from refmask_check import Dataset
        from pipeline import refmask
        self.refmask = refmask
        self.ds = Dataset(cfg, volume)
        self.cells = refmask.Cells(cfg)
        self.c = self.cells.cell_px
        self.by_z = {z: g for z, g in self.ds.index.groupby("z")}
        self._shapes = {}

    def _thumb_shape(self, npy):
        if npy not in self._shapes:
            self._shapes[npy] = np.load(self.ds.thumbs_dir / npy, mmap_mode="r").shape[1:]
        return self._shapes[npy]

    def place(self, z, f, h, w, y0=0):
        """(neuropil, scored tissue): bool (h, w), rows y0.. of the plane grid at downsample f, for slice z (or the
        nearest slice within 4 that has masks); and the slice used."""
        import cv2
        for dz in (0, -1, 1, -2, 2, -3, 3, -4, 4):
            zz = z + dz
            if zz in self.by_z and any(self.cells.get(zz, t) is not None for t in self.by_z[zz]["tile"]):
                break
        else:
            raise SystemExit(f"no neuropil mask within 4 slices of z {z}")
        npm, cov = np.zeros((h, w), bool), np.zeros((h, w), bool)
        for r in self.by_z[zz].itertuples():
            code = self.cells.get(zz, r.tile)
            if code is None or (zz, r.tile) not in self.ds.plan.index:
                continue
            ts = self._thumb_shape(r.npy)
            m = self.refmask.to_pixels(code == self.refmask.CELL_REFERENCE, ts, self.c)
            t = self.refmask.to_pixels(code != self.refmask.CELL_BACKGROUND, ts, self.c)
            M = self.ds.to_volume(zz, r.tile, ts, f)
            M[1, 2] -= y0
            for a, out in ((m, npm), (t, cov)):
                out |= cv2.warpAffine(a.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        return npm, cov, zz


# ---------------------------------------------------------------- one place
def same_count(fb, fa, sb, sa):
    """The planes either side kept in both volumes: the same number in each, those nearest the boundary."""
    nb, na = min(len(fb), len(sb)), min(len(fa), len(sa))
    return fb[len(fb) - nb:], fa[:na], sb[len(sb) - nb:], sa[:na]


def measure_place(vol, nm, zb, args, kind, nz0, boundary=None, second=None):
    """Steps at place zb (the first slice after it) in vol and, with second (name, volume, dz: its z minus vol's),
    in the second volume on the same pixels; one table per volume (column volume), info, and the first's median
    plane, classes and neuropil mask in any slice."""
    S, grid, f = args.scale, args.grid, 2 ** args.scale
    nz, ny, nx = vol.shape(S)
    by, bx = ny // grid, nx // grid
    Y, X = by * grid, bx * grid
    fb, fa = plane_range(zb, 0, 0, f, args.half)
    fb, fa = [p for p in fb if 0 <= p < nz], [p for p in fa if 0 <= p < nz]
    if second:
        nzs = second[1].shape(S)[0]
        sb, sa = plane_range(zb, second[2], second[2], f, args.half)
        fb, fa, sb, sa = same_count(fb, fa, [p for p in sb if 0 <= p < nzs], [p for p in sa if 0 <= p < nzs])
    if len(fb) < max(1, args.half // 2) or len(fa) < max(1, args.half // 2):
        raise SystemExit(f"z {zb}: too few planes ({len(fb)} before, {len(fa)} after)")
    nb = len(fb)
    F = np.concatenate([read_box(vol, S, fb[0], fb[-1] + 1, 0, Y, 0, X), read_box(vol, S, fa[0], fa[-1] + 1, 0, Y, 0, X)])
    med = np.median(F, axis=0)
    data = (F > 0).all(axis=0)
    images = [(args.label, F)]
    if second:
        G = np.concatenate([read_box(second[1], S, sb[0], sb[-1] + 1, 0, Y, 0, X),
                            read_box(second[1], S, sa[0], sa[-1] + 1, 0, Y, 0, X)])
        data &= (G > 0).all(axis=0)
        images.append((second[0], G))
    placed = [nm.place(min(p * f + f // 2, nz0 - 1), f, Y, X) for p in fb + fa]
    np_all = np.logical_and.reduce([p[0] for p in placed])
    np_any = np.logical_or.reduce([p[0] for p in placed])
    cov = np.logical_and.reduce([p[1] for p in placed])
    masks = class_masks(med, data, np_all, np_any, cov, args.buffer_px)
    box_px = by * bx
    boxes = [f"{gy}-{gx}" for gy in range(grid) for gx in range(grid)]
    tabs = []
    for name, V in images:
        tab = pd.DataFrame({"volume": name, "boundary": zb if boundary is None else boundary, "kind": kind,
                            "z": zb, "box": boxes,
                            "y": [int((gy + 0.5) * by * f) for gy in range(grid) for _ in range(grid)],
                            "x": [int((gx + 0.5) * bx * f) for _ in range(grid) for gx in range(grid)]})
        for k in CLASSES:
            s, lev, n = box_steps(V, nb, masks[k], grid, args.min_frac * box_px)
            tab[f"n_{k}"], tab[f"step_{k}"], tab[f"level_{k}"] = n, s, lev
        edges = args.bands
        bl, bs = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = masks["tissue"] & (med >= lo) & (med < hi)
            s, lev, n = box_steps(V, nb, m, grid, args.band_min_frac * box_px)
            tab[f"n_band{lo}-{hi}"], tab[f"step_band{lo}-{hi}"], tab[f"level_band{lo}-{hi}"] = n, s, lev
            bl.append(lev)
            bs.append(s)
        tab["gain_c"], tab["gain_g"] = gain_fit(np.array(bl), np.array(bs))
        tabs.append(tab)
    info = {"z": zb, "kind": kind, "planes_before": [fb[0], fb[-1]], "planes_after": [fa[0], fa[-1]],
            "mask_slices": [p[2] for p in placed],
            "pixels": {k: int(m.sum()) for k, m in masks.items()},
            "neuropil_share_of_tissue": round(float(masks["neuropil"].sum() / max(masks["tissue"].sum(), 1)), 3),
            "other_share_of_tissue": round(float(masks["other"].sum() / max(masks["tissue"].sum(), 1)), 3),
            "mask_disagreement_share_of_tissue": round(float((masks["tissue"] & np_any & ~np_all).sum()
                                                             / max(masks["tissue"].sum(), 1)), 3)}
    if second:
        info["second_planes_before"], info["second_planes_after"] = [sb[0], sb[-1]], [sa[0], sa[-1]]
    return pd.concat(tabs, ignore_index=True), info, med, masks, np_any


def second_vs_first(tab, first, second):
    """Per place and class: both volumes' steps on the boxes both have (median |step|, signed median, p95 |step|),
    and how the second's box steps follow the first's."""
    rows = []
    key = ["boundary", "kind", "z", "box"]
    a = tab[tab["volume"] == first].set_index(key)
    b = tab[tab["volume"] == second].set_index(key)
    for (zb, kind, z), _ in a.groupby(level=["boundary", "kind", "z"], sort=True):
        for k in CLASSES:
            sa = a.loc[(zb, kind, z), f"step_{k}"]
            sb = b.loc[(zb, kind, z), f"step_{k}"].reindex(sa.index)
            ok = sa.notna() & sb.notna()
            x, y = sa[ok].to_numpy(), sb[ok].to_numpy()
            rec = {"boundary": zb, "kind": kind, "z": z, "class": k, "boxes": int(ok.sum())}
            if ok.sum():
                for name, v in ((first, x), (second, y)):
                    rec[f"{name}_median_abs"] = round(float(np.median(np.abs(v))), 2)
                    rec[f"{name}_median"] = round(float(np.median(v)), 2)
                    rec[f"{name}_p95_abs"] = round(float(np.percentile(np.abs(v), 95)), 2)
                    rec[f"{name}_max_abs"] = round(float(np.abs(v).max()), 2)
            if ok.sum() > 3:
                rec["corr"] = round(float(np.corrcoef(x, y)[0, 1]), 3)
                rec["slope_second_on_first"] = round(float(np.polyfit(x, y, 1)[0]), 3)
            rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def overlay(med, masks, grid, path, label):
    import cv2
    img = np.clip(med, 0, 255).astype(np.uint8)
    rgb = np.repeat(img[:, :, None], 3, axis=2).astype(np.float32)
    for k, col in (("neuropil", (0, 230, 255)), ("other", (255, 0, 200))):   # BGR: yellow, magenta
        m = masks[k]
        rgb[m] = 0.7 * rgb[m] + 0.3 * np.array(col)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)[::2, ::2]
    Y, X = img.shape
    for g in range(1, grid):            # the boxes' edges, after halving
        rgb[g * Y // grid // 2, :] = (90, 90, 90)
        rgb[:, g * X // grid // 2] = (90, 90, 90)
    bar = np.full((60, rgb.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([bar, rgb]), [cv2.IMWRITE_PNG_COMPRESSION, 6])


def xz_view(vol, nm, args, zb, y, nz0, path, label):
    """x-z through scale-0 row y, --view-planes planes either side of zb, as stored and with the neuropil mask
    (each plane's middle slice, no buffer) outlined; a tick on the left at the boundary."""
    import cv2
    S, f, n = args.scale, 2 ** args.scale, args.view_planes
    nz, _, nx = vol.shape(S)
    p = zb // f
    z0, z1 = max(p - n, 0), min(p + n, nz)
    ys = y // f
    A = read_box(vol, S, z0, z1, ys, ys + 1, 0, nx)[:, 0, :]
    npm = np.zeros(A.shape, bool)
    for i, q in enumerate(range(z0, z1)):
        npm[i] = nm.place(min(q * f + f // 2, nz0 - 1), f, 1, nx, y0=ys)[0][0]
    cols = np.flatnonzero((A > 0).any(axis=0))
    c0, c1 = max(cols[0] - 20, 0), min(cols[-1] + 21, nx)
    A, npm = A[:, c0:c1], npm[:, c0:c1]
    row = p - z0

    def framed(img):
        out = np.full((img.shape[0], img.shape[1] + 16, 3), 255, np.uint8)
        out[:, 16:] = img
        out[max(0, row - 1):row + 2, 2:14] = 0
        return out

    plain = np.repeat(A[:, :, None], 3, axis=2)
    lined = plain.copy()
    edge = npm & ~ndimage.binary_erosion(npm, border_value=1)     # the mask's edge, not the panel's
    lined[edge] = (0, 230, 255)
    parts = []
    for img, text in ((plain, f"{label}: as stored"), (lined, "same, neuropil mask outlined (yellow)")):
        bar = np.full((50, img.shape[1] + 16, 3), 255, np.uint8)
        cv2.putText(bar, text, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
        parts += [bar, framed(img), np.full((12, img.shape[1] + 16, 3), 255, np.uint8)]
    cv2.imwrite(str(path), np.vstack(parts[:-1]), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    return {"z": zb, "y": int(y), "x_range": [int(c0 * f), int(c1 * f)], "planes": [int(z0), int(z1 - 1)],
            "png": path.name}


def figures(tab, grid, out, prefix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = tab[tab["kind"] == "boundary"]
    zs = sorted(t["boundary"].unique())
    cols = [("step_neuropil", "neuropil"), ("step_other", "other tissue"), ("diff", "other minus neuropil"),
            ("step_resin", "resin")]
    cmap = matplotlib.colormaps["RdBu_r"].copy()
    cmap.set_bad("#cfcfcf")
    fig, axes = plt.subplots(len(zs), 4, figsize=(11, 2.8 * len(zs) + 0.6), layout="constrained", squeeze=False)
    for axr, zb in zip(axes, zs):
        d = t[t["boundary"] == zb].assign(diff=lambda d: d["step_other"] - d["step_neuropil"])
        for ax, (c, name) in zip(axr, cols):
            m = np.full((grid, grid), np.nan)
            for r in d.itertuples():
                gy, gx = (int(v) for v in r.box.split("-"))
                m[gy, gx] = getattr(r, c)
            im = ax.imshow(m, cmap=cmap, vmin=-20, vmax=20, interpolation="nearest")
            ax.set_title(f"z {zb}: {name}", fontsize=9, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.4, label="step, greys (after minus before)")
    fig.suptitle(f"Step per box ({grid} x {grid} grid of the stored plane; grey: too few pixels of the class)",
                 fontsize=10)
    fig.savefig(out / f"{prefix}maps.png", dpi=100)
    plt.close(fig)

    n = len(zs)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3.2 * ((n + 1) // 2), 6.6), layout="constrained", squeeze=False)
    for ax, zb in zip(axes.ravel(), zs):
        d = t[t["boundary"] == zb][["step_neuropil", "step_other"]].dropna()
        lim = max(5.0, float(np.abs(d.to_numpy()).max()) * 1.05) if len(d) else 5.0
        ax.plot([-lim, lim], [-lim, lim], color="#999999", lw=0.8)
        ax.scatter(d["step_neuropil"], d["step_other"], s=9, color="#2a78d6")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(f"z {zb} ({len(d)} boxes)", fontsize=9, loc="left")
        ax.set_xlabel("neuropil step", fontsize=8)
        ax.set_ylabel("other tissue step", fontsize=8)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Per box: other tissue's step against the neuropil's (greys; line: equal)", fontsize=10)
    fig.savefig(out / f"{prefix}neuropil_vs_other.png", dpi=100)
    plt.close(fig)

    bands = [c[len("step_band"):] for c in t.columns if c.startswith("step_band")]
    mid = [c for c in bands if float(c.split("-")[0]) <= PIVOT < float(c.split("-")[1])]
    if not mid:
        return
    ref = f"step_band{mid[0]}"
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3.2 * ((n + 1) // 2), 6.6), layout="constrained", squeeze=False)
    colours = ["#1b3a6b", "#2a78d6", "#7fb2e8", "#e0a030", "#b5441c", "#6b2a8a"]
    for ax, zb in zip(axes.ravel(), zs):
        d = t[t["boundary"] == zb]
        lim = 5.0
        for b, col in zip(bands, colours):
            if b == mid[0]:
                continue
            dd = d[[ref, f"step_band{b}"]].dropna()
            if len(dd):
                ax.scatter(dd[ref], dd[f"step_band{b}"], s=7, color=col, label=f"greys {b}")
                lim = max(lim, float(np.abs(dd.to_numpy()).max()) * 1.05)
        ax.plot([-lim, lim], [-lim, lim], color="#999999", lw=0.8)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(f"z {zb}", fontsize=9, loc="left")
        ax.set_xlabel(f"step of greys {mid[0]}", fontsize=8)
        ax.set_ylabel("step of other greys", fontsize=8)
    axes.ravel()[0].legend(fontsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Per box: tissue steps by grey band against the band holding the neuropil's grey (an offset puts "
                 "every band on the line; a gain about 150 spreads them to either side)", fontsize=9)
    fig.savefig(out / f"{prefix}bands.png", dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------- summary
def summarise(tab):
    rows = []
    for (vname, zb, kind), d in tab.groupby(["volume", "boundary", "kind"], sort=True):
        for k in CLASSES:
            rows.append({"volume": vname, "boundary": zb, "kind": kind, "series": k, **describe(d[f"step_{k}"]),
                         "level": round(float(d[f"level_{k}"].median()), 1) if d[f"level_{k}"].notna().any() else None})
        for c in [c for c in d.columns if c.startswith("step_band")]:
            rows.append({"volume": vname, "boundary": zb, "kind": kind, "series": c[len("step_"):], **describe(d[c]),
                         "level": round(float(d["level_" + c[len("step_"):]].median()), 1)
                         if d["level_" + c[len("step_"):]].notna().any() else None})
        a, b = d["step_neuropil"].to_numpy(), d["step_other"].to_numpy()
        rows.append({"volume": vname, "boundary": zb, "kind": kind, "series": "other vs neuropil, same boxes",
                     **paired(a, b)})
        ok = np.isfinite(a) & np.isfinite(b) & d["gain_g"].notna().to_numpy()
        pred = (d["gain_g"] * (d["level_other"] - d["level_neuropil"])).to_numpy()
        g, c = d["gain_g"].dropna(), d["gain_c"].dropna()
        cg = d[["gain_c", "gain_g"]].dropna()
        # boxes differ in how large their step is: if each box's step were k (grey - x0), g = c / (150 - x0); x0 from
        # the slope of g on c over the boxes (through 0), and how closely g follows c
        s = float((cg["gain_c"] * cg["gain_g"]).sum() / max((cg["gain_c"] ** 2).sum(), 1e-12)) if len(cg) else 0.0
        rec = {"volume": vname, "boundary": zb, "kind": kind, "series": "gain fit over grey bands",
               "boxes": int(g.size),
               "corr_c_g": round(float(np.corrcoef(cg["gain_c"], cg["gain_g"])[0, 1]), 3) if len(cg) > 3 else None,
               "pivot_grey": round(PIVOT - 1.0 / s, 0) if s else None,
               "c_median": round(float(c.median()), 2) if c.size else None,
               "c_median_abs": round(float(c.abs().median()), 2) if c.size else None,
               "g_median": round(float(g.median()), 4) if g.size else None,
               "g_median_abs": round(float(g.abs().median()), 4) if g.size else None,
               "g_x_45_median_abs": round(float((45 * g).abs().median()), 2) if g.size else None}
        if ok.sum() > 3:
            obs = (b - a)[ok]
            rec.update({"diff_observed_median": round(float(np.median(obs)), 2),
                        "diff_from_gain_median": round(float(np.median(pred[ok])), 2),
                        "diff_corr_observed_from_gain": round(float(np.corrcoef(obs, pred[ok])[0, 1]), 3)})
        rows.append(rec)
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--volume", required=True, help="the volume's folder in the config's output_dir")
    p.add_argument("--output-dir", help="the dataset's output_dir, if not the config's")
    p.add_argument("--boundary", type=int, action="append", required=True, help="first slice after a boundary")
    p.add_argument("--xz", action="append", default=[], help="Z:Y, an x-z view at boundary Z through scale-0 row Y "
                   "(or 'auto')")
    p.add_argument("--out", required=True)
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--grid", type=int, default=16)
    p.add_argument("--half", type=int, default=4)
    p.add_argument("--buffer-um", type=float, default=1.0, help="distance from the mask's edge left out, both sides")
    p.add_argument("--min-frac", type=float, default=0.1, help="a box's class step needs this share of its pixels")
    p.add_argument("--band-min-frac", type=float, default=0.05)
    p.add_argument("--bands", type=lambda s: [int(v) for v in s.split(",")], default=[60, 120, 140, 160, 175, 196],
                   help="grey band edges (each band lo <= grey < hi)")
    p.add_argument("--control-offset", type=int, action="append", help="slices before each boundary for a control "
                   "(repeatable; negative: after it; default 160)")
    p.add_argument("--view-planes", type=int, default=100)
    p.add_argument("--no-overlay", action="store_true", help="no overlay_z<Z>.png (e.g. a second run on a finer grid)")
    p.add_argument("--label", default="volume", help="the --volume's name in the tables")
    p.add_argument("--second", metavar="NAME=VOLUME", help="another render of the same slices on the same canvas (an "
                   "OME-Zarr path), measured on the same pixels")
    p.add_argument("--second-dz", type=int, default=0, help="the second volume's z minus the --volume's")
    args = p.parse_args(argv)
    args.control_offset = args.control_offset or [160]
    from pipeline.config import load_config
    from volume_compare import Volume
    cfg = load_config(args.config, output_dir=args.output_dir)
    nm = NeuropilMask(cfg, args.volume)
    vol = Volume(Path(cfg["output_dir"]) / args.volume)
    nz0 = vol.shape(0)[0]
    second = None
    if args.second:
        sname, _, spath = args.second.partition("=")
        if not sname or not spath or sname == args.label:
            p.error(f"--second {args.second!r}: expected NAME=VOLUME with a NAME other than --label")
        second = (sname, Volume(spath), args.second_dz)
    voxel = float(nm.ds.meta["voxel_nm"][1])
    args.buffer_px = args.buffer_um * 1000.0 / (voxel * 2 ** args.scale)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    views = {}
    for spec in args.xz:
        z, y = spec.split(":")
        views.setdefault(int(z), []).append(y)
    tabs, infos, xz = [], [], []
    for zb in sorted(args.boundary):
        places = [("boundary", zb)] + [("control" if len(args.control_offset) == 1 else f"control {-o:+d}", zb - o)
                                       for o in args.control_offset]
        for kind, z in places:
            tab, info, med, masks, np_any = measure_place(vol, nm, z, args, kind, nz0, zb, second)
            tabs.append(tab)
            infos.append(info)
            print(json.dumps(info), flush=True)
            if kind != "boundary":
                continue
            if not args.no_overlay:
                overlay(med, masks, args.grid, out / f"overlay_z{zb}.png",
                        f"z {zb} (median of planes {info['planes_before'][0]}-{info['planes_after'][1]}, scale "
                        f"{args.scale}, half size): neuropil yellow, other tissue magenta; untinted: resin, "
                        f"background, {args.buffer_um:g} um margins, slices that disagree, data on one side only")
            f = 2 ** args.scale
            for y in views.get(zb, []):
                if y == "auto":
                    y = int(np.argmax(masks["neuropil"].sum(axis=1))) * f + f // 2
                xz.append(xz_view(vol, nm, args, zb, int(y), nz0, out / f"z{zb}_xz_y{int(y)}.png",
                                  f"z {zb}, x-z at y {int(y)} (scale {args.scale}; tick: boundary)"))
                print(json.dumps(xz[-1]), flush=True)
    tab = pd.concat(tabs, ignore_index=True)
    tab.to_csv(out / "boxes.csv", index=False, float_format="%.3f")
    summ = summarise(tab)
    summ.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summ.to_string(index=False), flush=True)
    (out / "neuropil_split.json").write_text(json.dumps(
        {"volume": args.volume, "label": args.label, "second": args.second, "second_dz": args.second_dz,
         "scale": args.scale, "grid": args.grid, "half": args.half,
         "buffer_um": args.buffer_um, "buffer_px": args.buffer_px, "min_frac": args.min_frac,
         "band_min_frac": args.band_min_frac, "bands": args.bands, "control_offset": args.control_offset,
         "ranges": RANGES, "pivot": PIVOT, "places": infos, "views": xz}, indent=1, default=float))
    figures(tab[tab["volume"] == args.label], args.grid, out)
    if second:
        figures(tab[tab["volume"] == second[0]], args.grid, out, prefix=f"{second[0]}_")
        cmp = second_vs_first(tab, args.label, second[0])
        cmp.to_csv(out / "second_vs_first.csv", index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(cmp.to_string(index=False), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
