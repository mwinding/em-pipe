"""What the patch solve would change in a rendered volume, predicted from the preview thumbnails without rendering:
brightness steps at block boundaries (layout changes and restarts) in resin and in tissue per box, the drift over a
segment, seam steps and slice-to-slice flicker, for the final volume's levels and for patch-solve variants.

    python dev/2026-12_patch_solve/scripts/predict.py --final CONFIG [--variant NAME=CONFIG ...] --out DIR
        [--keyframes NAME=KEYFRAMES_NPZ ...] [--far 48:48,150:150] [--far-every 2] [--classes]
        [--boundaries 828,3279,12529,13771,15378,15057,17670] [--half 32] [--drift 3279:12528]
        [--drift-slices 400] [--drift-every 4] [--measured STEPS_DIR] [--grid 16]

A slice as render would write it, at the thumbnails' scale (16 aligned px per pixel): every tile's preview
thumbnail (uint8, autoscaled per tile slice; dithered within its grey levels as the zrelations step does) is
flat-fielded and given its within-tile shape (the final: patchgrid's per segment; a variant: patchsolve's per
slice, kfshading's keyframed flat-field and shape at the slice, or patchgrid's per segment with layoutrel's relation
composed in), put through the tile slice's window (lo, hi) to
greys 0-255 (rounded, clipped), and placed on the volume's canvas with the final render plan's transforms, each pixel
from the tile whose edges are farthest (blend: cut), rotated as stored. Not modelled: decurtaining (stripes, not
levels) and align's elastic fields. A variant is a config with patchsolve.enabled, kfshading.enabled or
layoutrel.enabled; --keyframes
NAME=PATH a kfshading keyframes.npz (e.g. from dev/2026-12_keyframed_shading/scripts/keyframe_check.py) applied with
the final's levels (what the keyframed corrections change before any window is set anew).

Boxes as tools/zflicker.py --scale 3 --grid 16 lays them on the stored volume; a box's value in a slice is the mean
grey of its pixels in a range (resin 200-254, tissue 60-195) when at least a quarter of the box is in it. With
--classes the tissue is also split by the dataset's neuropil mask (work/refmask cells placed with the tile, as the
thumbnail): neuropil (tissue greys in reference cells, more than 1 um inside them) and other tissue (tissue greys in
tissue cells more than 1 um from reference cells), each counted where at least a tenth of the box holds it
(dev/2026-12_resin_lines/scripts/neuropil_split.py does the same in a rendered volume). Every box is also called
"edge" when its centre lies within 1.5 box heights of the field's outer edge (the nearest canvas pixel without data in
any slice it is measured in) and "inner" otherwise. A near step is
the mean over the --half slices after a boundary minus the --half before, per box; a far step (--far GAP:LEN, each)
the mean over slices b + GAP .. b + GAP + LEN - 1 minus b - GAP - LEN .. b - GAP - 1 (every --far-every-th slice): 48:48
is slab_profiles.py's far window (slices 48-95 either side), which takes in a ramp of up to ~2 x 48 slices whole.
Drift: per box the mean over the
last --drift-slices of the segment minus the first (every --drift-every-th slice). Flicker: in the slices around
every boundary, each box's value minus its running mean over 9 slices, split into the part shared by the slice
(median over boxes) and the rest (tools/zflicker.py), and from the levels over the whole run (each tile's tissue
median in its window, as zflicker.py --config). Seam steps: for every in-slice patch relation (intensity's
inslice_relations, on each version's corrected values) the grey difference between the two tiles at its centre.

Levels of a variant: intensity.compute_levels of its config, with the reference tissue's statistics (refstats)
predicted instead of measured: the final's statistics (measured at full resolution on the final's scale) shifted by
the change of the neuropil's median between the two scales and scaled by the change of its p5-p95 width, both
measured on the thumbnails inside the reference mask (work/refmask) at the same sampled slices. Nothing is written
to work/. This proxy scatters (on 35h the width ratio's p5-p95 was 0.87-1.13 between sampled slices), so its windows
are rough; with --work-levels a variant whose refstats and intensity have been run with its own config is predicted
with its own levels instead.

With --measured (tools/../dev/2026-12_resin_lines resin_steps.py output of the final volume): the predicted steps
of the final against the measured ones, box by box (validation of the prediction).

Writes DIR/steps.csv (per boundary, version, window (near, far<GAP>), range and zone (all, edge, inner): median,
median |step|, p95 and largest |step|, boxes), step_boxes.csv, drift.csv (per box, with its zone), flicker.csv,
seams.csv, validation.csv, refstats_<variant>.csv, levels_<variant>.csv, predict.json and steps.png, maps.png.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from pipeline import (intensity, kfshading, layoutrel, patchgrid, patchsolve, refmask, refstats, render,  # noqa: E402
                      shading, transforms)
from pipeline.config import load_config  # noqa: E402
from pipeline.preview import thumb_to_tile  # noqa: E402
from pipeline.slices import load_slices  # noqa: E402
from pipeline.stats import robust_sd  # noqa: E402
from pipeline.zrelations import Thumbs, _seed, dithered  # noqa: E402
from zflicker import residuals, summarise  # noqa: E402

S = 16                       # aligned px per canvas px (the thumbnails' scale)
RANGES = {"resin": (200, 254), "tissue": (60, 195)}
CLASSES = ("neuropil", "other")   # tissue split by the neuropil mask (--classes)
MIN_FRAC = 0.25
MIN_FRAC_CLASS = 0.1         # a box counts for neuropil or other tissue with a tenth of it in the class
CLASS_MARGIN = 8             # canvas px (128 nm): 1 um inside the reference cells / away from them
EDGE_BOXES = 1.5             # a box is "edge" when its centre is within this many box heights of the field's edge


def rsd(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(robust_sd(a)) if a.size else float("nan")


class Version:
    """One set of corrections and levels: flat-field, within-tile shapes (per segment, per slice from patchsolve, or
    keyframed from kfshading), lo/hi."""

    def __init__(self, name, cfg, levels, per_slice=False, keyframes=None):
        self.name, self.cfg, self.per_slice, self.kf = name, cfg, per_slice, keyframes
        self.fields = shading.load(cfg)
        self.shapes, self.R = patchsolve.load(cfg) if per_slice else patchgrid.load(cfg)
        self.lv = levels.set_index(["z", "tile"])[["lo", "hi"]]
        self._cache = {}

    def gain_offset(self, z, tile, seg, tile_shape, thumb_shape):
        """(gain, offset) at thumbnail resolution: u = gain v + offset (flat-field and shape)."""
        if self.kf is not None:
            if self.kf.R is not None:
                g, o = self.kf.tile_fields(z, seg, tile, tile_shape)
            else:
                f = self.kf.field(z, seg, tile)
                g = (1.0 / f).astype(np.float32) if f is not None else np.ones((1, 1), np.float32)
                o = np.zeros(g.shape, np.float32)
            if g.shape != tuple(thumb_shape):
                size = (thumb_shape[1], thumb_shape[0])
                g = cv2.resize(g, size, interpolation=cv2.INTER_LINEAR)
                o = cv2.resize(o, size, interpolation=cv2.INTER_LINEAR)
            return g, o
        key = (z, tile) if self.per_slice else (seg, tile)
        if not self.per_slice and (key, thumb_shape) in self._cache:
            return self._cache[(key, thumb_shape)]
        field = self.fields.get((seg, tile))
        if self.R is not None:
            g, o = patchgrid.tile_fields(self.shapes.get(key) or patchgrid.identity(1), self.R, field, tile_shape)
        elif field is not None:
            g, o = (1.0 / field).astype(np.float32), np.zeros(field.shape, np.float32)
        else:
            g, o = np.ones((1, 1), np.float32), np.zeros((1, 1), np.float32)
        if g.shape != tuple(thumb_shape):
            size = (thumb_shape[1], thumb_shape[0])
            g = cv2.resize(g, size, interpolation=cv2.INTER_LINEAR)
            o = cv2.resize(o, size, interpolation=cv2.INTER_LINEAR)
        if not self.per_slice:
            self._cache[(key, thumb_shape)] = (g, o)
        return g, o


class Canvas:
    """The final volume's canvas at 1/S, its tile transforms and its box grid (zflicker --scale 3 --grid G)."""

    def __init__(self, plan_dir, grid):
        meta = json.loads((Path(plan_dir) / "render.json").read_text())
        self.plan = pd.read_csv(Path(plan_dir) / "tiles.csv", dtype={"tile": str, "file": str})
        self.by_z = {int(z): g.to_dict("records") for z, g in self.plan.groupby("z")}
        self.origin = np.array(meta["origin_xy"], float)
        W, H = meta["canvas_size_xy"]
        self.W, self.H = int(W), int(H)
        self.shape = (int(np.ceil(H / S)), int(np.ceil(W / S)))
        self.rotated = meta["settings"].get("rotate_deg", 0) == 180
        ny3, nx3 = (int(np.ceil(np.ceil(np.ceil(v / 2) / 2) / 2)) for v in (H, W))
        by, bx = ny3 // grid, nx3 // grid
        # box edges in canvas px of the stored (rotated) volume: scale-3 px x 8 / S
        self.ys = [int(round(gy * by * 8 / S)) for gy in range(grid + 1)]
        self.xs = [int(round(gx * bx * 8 / S)) for gx in range(grid + 1)]
        self.grid = grid

    def to_canvas(self, T, tile_shape, thumb_shape):
        """2x3: thumbnail px -> canvas px (pixel centres)."""
        A = transforms.compose(T, thumb_to_tile(thumb_shape, tile_shape))
        M = A.copy()
        M[:, 2] -= self.origin + (S - 1) / 2.0
        return M / S

    def boxes(self, grey, cls=None):
        """{range: (grid, grid) mean grey of the box's pixels in the range, NaN with too few}; with ``cls`` (the
        slice's cell classes on the canvas: refmask.CELL_*) also neuropil and other tissue."""
        masks = {name: ((grey >= lo) & (grey <= hi), MIN_FRAC) for name, (lo, hi) in RANGES.items()}
        if cls is not None:
            tissue = masks["tissue"][0]
            ref = cls == refmask.CELL_REFERENCE
            near_ref = ndimage.binary_dilation(ref, iterations=CLASS_MARGIN)
            masks["neuropil"] = (tissue & ndimage.binary_erosion(ref, iterations=CLASS_MARGIN), MIN_FRAC_CLASS)
            masks["other"] = (tissue & (cls == refmask.CELL_TISSUE) & ~near_ref, MIN_FRAC_CLASS)
        out = {}
        g = self.grid
        for name, (m, frac) in masks.items():
            v = np.full((g, g), np.nan)
            for i in range(g):
                for j in range(g):
                    sl = (slice(self.ys[i], self.ys[i + 1]), slice(self.xs[j], self.xs[j + 1]))
                    mm = m[sl]
                    n = int(mm.sum())
                    if n and n >= frac * mm.size:
                        v[i, j] = float(grey[sl][mm].mean())
            out[name] = v
        return out

    def edge_distance(self, grey):
        """(grid, grid): each box centre's distance (canvas px) to the nearest canvas pixel without data."""
        d = ndimage.distance_transform_edt(np.isfinite(grey))
        g = self.grid
        cy = [(self.ys[i] + self.ys[i + 1]) // 2 for i in range(g)]
        cx = [(self.xs[j] + self.xs[j + 1]) // 2 for j in range(g)]
        return d[np.ix_(np.clip(cy, 0, d.shape[0] - 1), np.clip(cx, 0, d.shape[1] - 1))]

    def box_height(self):
        return float(np.median(np.diff(self.ys)))


def slice_grey(z, canvas, thumbs, slices, ver, cells=None):
    """The slice's predicted greys on the canvas (float, NaN where no tile), stored orientation; with ``cells``
    (refmask.Cells) also (greys, cell classes on the canvas)."""
    best = np.full(canvas.shape, -np.inf, np.float32)
    out = np.full(canvas.shape, np.nan, np.float32)
    cls = np.zeros(canvas.shape, np.uint8) if cells is not None else None
    recs = slices.get(z, {})
    for r in canvas.by_z.get(z, []):
        t = r["tile"]
        if not thumbs.has(z, t) or t not in recs:
            continue
        rec = recs[t]
        lo, hi = ver.lv.loc[(z, t)] if (z, t) in ver.lv.index else (np.nan, np.nan)
        if not (np.isfinite(lo) and np.isfinite(hi)):
            continue
        t8 = thumbs.raw8(z, t)
        row = thumbs.rows.loc[(z, t)]
        v = dithered(t8, float(row["p0_5"]), float(row["p99_5"]), _seed(z, t))
        tile_shape = (int(rec["height"]), int(rec["width"]))
        g, o = ver.gain_offset(z, t, int(rec["segment"]), tile_shape, t8.shape)
        grey = np.clip(np.rint(255.0 * (g * v + o - lo) / (hi - lo)), 0, 255).astype(np.float32)
        Tt = thumb_to_tile(t8.shape, tile_shape)
        xt = Tt[0, 0] * np.arange(t8.shape[1]) + Tt[0, 2]
        yt = Tt[1, 1] * np.arange(t8.shape[0]) + Tt[1, 2]
        score = (np.minimum(yt + 0.5, tile_shape[0] - 0.5 - yt)[:, None]
                 + np.minimum(xt + 0.5, tile_shape[1] - 0.5 - xt)[None, :]).astype(np.float32)
        M = canvas.to_canvas(transforms.from_row(r), tile_shape, t8.shape)
        size = (canvas.shape[1], canvas.shape[0])
        wg = cv2.warpAffine(grey, M, size, flags=cv2.INTER_NEAREST, borderValue=0)
        ws = cv2.warpAffine(score, M, size, flags=cv2.INTER_NEAREST, borderValue=0)
        cov = cv2.warpAffine(np.ones(t8.shape, np.float32), M, size, flags=cv2.INTER_NEAREST, borderValue=0) > 0.5
        better = cov & (ws > best)
        best[better], out[better] = ws[better], wg[better]
        if cls is not None:
            code = cells.get(z, t)
            if code is not None:
                px = refstats._on_grid(code, cells.cell_px, t8.shape, t8.shape).astype(np.uint8)
                wc = cv2.warpAffine(px, M, size, flags=cv2.INTER_NEAREST, borderValue=0)
                cls[better] = wc[better]
            else:
                cls[better] = 0
    if canvas.rotated:
        out = out[::-1, ::-1]
        cls = cls[::-1, ::-1] if cls is not None else None
    return out if cells is None else (out, cls)


def box_series(zs, canvas, thumbs, slices, ver, cells=None):
    """DataFrame (z, box, range, value, edge) of the predicted box means of slices zs (edge: the box centre's
    distance to the field's edge in that slice, canvas px)."""
    rows = []
    for z in zs:
        got = slice_grey(z, canvas, thumbs, slices, ver, cells)
        grey, cls = got if cells is not None else (got, None)
        b = canvas.boxes(grey, cls)
        ed = canvas.edge_distance(grey)
        for name, v in b.items():
            for (i, j), val in np.ndenumerate(v):
                if np.isfinite(val):
                    rows.append((z, f"{i}-{j}", name, val, ed[i, j]))
    return pd.DataFrame(rows, columns=["z", "box", "range", "value", "edge"])


# ----- predicted reference statistics of a variant ---------------------------------------------------------------

def proxy_refstats(cfg_f, ver_f, bal_f, ver_v, bal_v, thumbs, slices, st):
    """The final's refstats moved to the variant's scale: per sampled slice the change of the neuropil's median
    (and of all tissue's) between the two scales and the ratio of the neuropil's p5-p95 widths, from the
    thumbnails inside the reference cells."""
    cells = refmask.Cells(cfg_f)
    erode = int(refstats.settings_of(cfg_f)["erode_cells"])
    go_f = {(int(z), t): (g, o) for z, t, g, o in zip(bal_f["z"], bal_f["tile"], bal_f["g"], bal_f["o"])}
    go_v = {(int(z), t): (g, o) for z, t, g, o in zip(bal_v["z"], bal_v["tile"], bal_v["g"], bal_v["o"])}
    rq = [c for c in st.columns if c.startswith("rq_")]
    tq = [c for c in st.columns if c.startswith("tq_")]
    out = []
    for r in st.to_dict("records"):
        z = int(r["z"])
        ref = {"f": [], "v": []}
        tis = {"f": [], "v": []}
        for t, rec in slices.get(z, {}).items():
            code = cells.get(z, t)
            if code is None or not thumbs.has(z, t):
                continue
            t8 = thumbs.raw8(z, t)
            row = thumbs.rows.loc[(z, t)]
            v = dithered(t8, float(row["p0_5"]), float(row["p99_5"]), _seed(z, t))
            tile_shape = (int(rec["height"]), int(rec["width"]))
            sel = refstats.cell_selection(code, t8.shape, tile_shape, cells.cell_px, erode)
            px = refstats._on_grid(sel, cells.cell_px, t8.shape, t8.shape) > 0
            tp = refstats._on_grid(code > refmask.CELL_BACKGROUND, cells.cell_px, t8.shape, t8.shape) > 0
            for k, ver, go in (("f", ver_f, go_f), ("v", ver_v, go_v)):
                g, o = ver.gain_offset(z, t, int(rec["segment"]), tile_shape, t8.shape)
                gg, oo = go.get((z, t), (np.nan, np.nan))
                gg, oo = (1.0, 0.0) if not np.isfinite(gg) else (gg, oo)
                c = gg * (g * v + o) + oo
                ref[k].append(c[px])
                tis[k].append(c[tp])
        new = dict(r)
        if all(len(x) and sum(map(len, x)) for x in ref.values()):
            a, b = np.concatenate(ref["f"]), np.concatenate(ref["v"])
            dm = float(np.median(b) - np.median(a))
            wa, wb = np.subtract(*np.percentile(a, [95, 5])), np.subtract(*np.percentile(b, [95, 5]))
            ratio = float(wb / wa) if wa > 0 else 1.0
            new["median"] = r["median"] + dm
            for c in rq:
                new[c] = new["median"] + (r[c] - r["median"]) * ratio
            new["lc32"] = r["lc32"] * ratio
            new["proxy_shift"], new["proxy_ratio"] = dm, ratio
        if tq and all(len(x) and sum(map(len, x)) for x in tis.values()):
            a, b = np.concatenate(tis["f"]), np.concatenate(tis["v"])
            dt = float(np.median(b) - np.median(a))
            ratio_t = float(np.subtract(*np.percentile(b, [95, 5])) / max(np.subtract(*np.percentile(a, [95, 5])), 1e-6))
            mid = r.get("tq_50", np.nan)
            for c in tq:
                new[c] = mid + dt + (r[c] - mid) * ratio_t
        out.append(new)
    return pd.DataFrame(out).drop(columns=["digest"], errors="ignore")


def variant_levels(cfg_v, proxy):
    """intensity.compute_levels of the variant with the predicted statistics (nothing read from or written to
    work/refstats); returns (levels, reference QC dict)."""
    cfg = copy.deepcopy(cfg_v)
    cfg["intensity"].setdefault("reference", {})["allow_stale_refstats"] = True
    original = intensity.load_refstats
    intensity.load_refstats = lambda c: proxy.copy()
    try:
        df = intensity.compute_levels(cfg)
        qc = intensity.reference_qc(cfg, df)[0] if cfg["intensity"]["window"] == "reference" else {}
    finally:
        intensity.load_refstats = original
    return df[["z", "tile", "lo", "hi"]], qc


def fixed_version(ver):
    """The version through one window on its common scale: lo, hi = (L - o) / g, (H - o) / g per (z, tile), L and H
    the medians over the run of its common window (g lo + o, g hi + o, median over a slice's tiles)."""
    lv = ver.lv.reset_index().merge(ver.bal[["z", "tile", "g", "o"]], on=["z", "tile"], how="inner")
    g, o = lv["g"].fillna(1.0), lv["o"].fillna(0.0)
    L = float((g * lv["lo"] + o).groupby(lv["z"]).median().median())
    H = float((g * lv["hi"] + o).groupby(lv["z"]).median().median())
    out = copy.copy(ver)
    out.name = f"{ver.name} fixed"
    out.lv = lv.assign(lo=(L - o) / g, hi=(H - o) / g).set_index(["z", "tile"])[["lo", "hi"]]
    return out


# ----- measures --------------------------------------------------------------------------------------------------

def steps_at(series, z, half, zs_all):
    """Per (range, box): mean over the half selected slices from z minus the half before (NaN with fewer than half/2
    values on a side), and the box's smallest distance to the field's edge in those slices."""
    before = [q for q in zs_all if q < z][-half:]
    after = [q for q in zs_all if q >= z][:half]
    return window_step(series, before, after, half / 2)


def far_step(series, z, gap, length, zs_all):
    """As steps_at, between the slices z + gap .. z + gap + length - 1 and z - gap - length .. z - gap - 1 (those in
    the series), each side needing half of the series' slices there."""
    have = set(series["z"].unique())
    before = [q for q in zs_all if z - gap - length <= q <= z - gap - 1 and q in have]
    after = [q for q in zs_all if z + gap <= q <= z + gap + length - 1 and q in have]
    if not before or not after:
        return pd.DataFrame(columns=["range", "box", "step", "edge"])
    return window_step(series, before, after, max(1, min(len(before), len(after)) / 2))


def window_step(series, before, after, need):
    s = series[series["z"].isin(list(before) + list(after))].copy()
    s["side"] = np.where(s["z"].isin(after), "after", "before")
    m = s.groupby(["range", "box", "side"])["value"].agg(["mean", "count"]).unstack("side")
    if ("count", "before") not in m.columns or ("count", "after") not in m.columns:   # no box in range on a side
        return pd.DataFrame(columns=["range", "box", "step", "edge"])
    ok = (m[("count", "before")] >= need) & (m[("count", "after")] >= need)
    st = (m[("mean", "after")] - m[("mean", "before")])[ok].rename("step").reset_index()
    edge = s.groupby(["range", "box"])["edge"].min().rename("edge").reset_index()
    return st.merge(edge, on=["range", "box"], how="left")


def zone_rows(st, edge_px, **keys):
    """summary_row of the steps over all boxes, the edge boxes and the inner ones, per range."""
    rows = []
    for rng in st["range"].unique() if len(st) else []:
        s = st[st["range"] == rng]
        for zone, sel in (("all", np.ones(len(s), bool)), ("edge", (s["edge"] < edge_px).to_numpy()),
                          ("inner", (s["edge"] >= edge_px).to_numpy())):
            rows.append({**keys, "range": rng, "zone": zone, **summary_row(s.loc[sel, "step"])})
    return rows


def seam_steps(rel, lv):
    w = lv.set_index(["z", "tile"])[["lo", "hi"]]
    a = w.reindex(pd.MultiIndex.from_arrays([rel["z"], rel["a"]])).to_numpy()
    b = w.reindex(pd.MultiIndex.from_arrays([rel["z"], rel["b"]])).to_numpy()
    m = rel["centre"].to_numpy(float)
    ga = (rel["gain"].to_numpy(float) * m + rel["offset"].to_numpy(float) - a[:, 0]) * 255.0 / (a[:, 1] - a[:, 0])
    gb = (m - b[:, 0]) * 255.0 / (b[:, 1] - b[:, 0])
    s = pd.DataFrame({"z": rel["z"].to_numpy(), "a": rel["a"].to_numpy(), "b": rel["b"].to_numpy(), "step": ga - gb})
    return s.dropna().groupby(["z", "a", "b"], as_index=False)["step"].median()


def levels_flicker(stats, lv, window=9):
    d = stats.merge(lv, on=["z", "tile"], how="inner")
    d["value"] = (d["t_p50"] - d["lo"]) * 255.0 / (d["hi"] - d["lo"])
    r, common = residuals(d.rename(columns={"tile": "box"})[["z", "box", "value"]], window)
    return summarise(r, common)


def summary_row(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return {"boxes": 0}
    a = np.abs(v)
    return {"boxes": int(v.size), "median": round(float(np.median(v)), 2), "median_abs": round(float(np.median(a)), 2),
            "p95_abs": round(float(np.percentile(a, 95)), 2), "max_abs": round(float(a.max()), 2)}


def draw(steps, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = steps[(steps["window"] == "near") & (steps["zone"] == "all")]
    bounds = sorted(steps["z"].unique())
    vers = list(dict.fromkeys(steps["version"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained", sharey=True)
    w = 0.8 / max(len(vers), 1)
    for ax, rng in zip(axes, RANGES):
        for k, v in enumerate(vers):
            s = steps[(steps["version"] == v) & (steps["range"] == rng)].set_index("z").reindex(bounds)
            ax.bar(np.arange(len(bounds)) + k * w, s["median_abs"], w, label=v)
            ax.plot(np.arange(len(bounds)) + k * w, s["p95_abs"], "_", color="black", ms=8)
        ax.set_xticks(np.arange(len(bounds)) + w * (len(vers) - 1) / 2, [str(b) for b in bounds])
        ax.set_title(f"{rng}: median |step| over boxes (bars), 95th percentile (dashes)", fontsize=10, loc="left")
        ax.set_xlabel("boundary z")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("greys")
    axes[0].legend(fontsize=8)
    fig.savefig(out / "steps.png", dpi=110)
    plt.close(fig)


def draw_maps(boxes, drift, grid, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    boxes = boxes[boxes["window"] == "near"]
    vers = list(dict.fromkeys(boxes["version"]))
    panels = [(z, rng) for z in sorted(boxes["z"].unique()) if z in (3279, 12529) for rng in RANGES]
    panels += [("drift", rng) for rng in RANGES]
    fig, axes = plt.subplots(len(vers), len(panels), figsize=(2.6 * len(panels), 2.7 * len(vers) + 0.6),
                             squeeze=False, layout="constrained")
    im = None
    for i, v in enumerate(vers):
        for j, (z, rng) in enumerate(panels):
            src = drift if z == "drift" else boxes[boxes["z"] == z]
            s = src[(src["version"] == v) & (src["range"] == rng)]
            m = np.full((grid, grid), np.nan)
            for b, val in zip(s["box"], s["drift" if z == "drift" else "step"]):
                gy, gx = map(int, b.split("-"))
                m[gy, gx] = val
            im = axes[i, j].imshow(m, cmap="RdBu_r", vmin=-25, vmax=25)
            axes[i, j].set_title(f"{v}: {rng} {'drift' if z == 'drift' else f'step z {z}'}", fontsize=8)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="greys")
    fig.suptitle("Predicted per-box steps at the two big layout changes and drift over the segment (stored "
                 "orientation, 16 x 16 boxes)", fontsize=10)
    fig.savefig(out / "maps.png", dpi=100)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final", required=True, help="the config the final volume was rendered with")
    p.add_argument("--variant", action="append", default=[], metavar="NAME=CONFIG",
                   help="a config with patchsolve.enabled (solved), kfshading.enabled (keyframes estimated) or "
                   "layoutrel.enabled (relations solved)")
    p.add_argument("--keyframes", action="append", default=[], metavar="NAME=NPZ",
                   help="kfshading keyframes applied with the final's config and levels")
    p.add_argument("--far", default="48:48,150:150", help="far windows GAP:LEN (comma-separated; empty: none)")
    p.add_argument("--far-every", type=int, default=2, help="every N-th slice in the far windows")
    p.add_argument("--classes", action="store_true", help="also neuropil and other tissue (the refmask cells)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--boundaries", default="828,3279,12529,13771,15378,15057,17670")
    p.add_argument("--half", type=int, default=32)
    p.add_argument("--flicker-half", type=int, default=64, help="slices either side of each boundary for flicker")
    p.add_argument("--drift", default="3279:12528", help="first:last z of the segment whose drift is measured")
    p.add_argument("--drift-slices", type=int, default=400)
    p.add_argument("--drift-every", type=int, default=4)
    p.add_argument("--seam-half", type=int, default=200)
    p.add_argument("--grid", type=int, default=16)
    p.add_argument("--measured", type=Path, help="resin_steps.py output of the final volume (validation)")
    p.add_argument("--work-levels", action="store_true",
                   help="a variant whose own levels exist (intensity run with its config, after refstats measured on its "
                   "scale) is predicted with those levels and its reference QC instead of the predicted statistics")
    p.add_argument("--fixed-window", action="store_true",
                   help="also every version through one window on its common scale (the median over the run of its "
                   "common window, mapped into each tile by its gain and offset): what the balance does on its own, "
                   "without the windows' changes along z (versions named '<name> fixed')")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    cfg_f = load_config(args.final)
    sl = load_slices(cfg_f)
    zs_all = sorted(int(z) for z in sl["z"].unique())
    slices = {int(z): {r["tile"]: r for r in g.to_dict("records")} for z, g in sl.groupby("z")}
    canvas = Canvas(render.volume_paths(cfg_f)[1], args.grid)
    thumbs = Thumbs(cfg_f)
    stats = pd.read_csv(Path(cfg_f["output_dir"]) / "work" / "preview" / "stats.csv",
                        dtype={"tile": str})[["z", "tile", "t_p50"]]
    lv_f = canvas.plan[["z", "tile", "lo", "hi"]]
    versions = [Version("final", cfg_f, lv_f, per_slice=False)]
    summary = {"final": args.final, "variants": {}, "refstats_qc": {}}
    bal_f = None
    for spec in args.keyframes:
        name, _, path = spec.partition("=")
        base_shapes, _ = patchgrid.load(cfg_f)
        kf = kfshading.Keyframes(path, shading.load(cfg_f), base_shapes)
        versions.append(Version(name, cfg_f, lv_f, keyframes=kf))
        summary["variants"][name] = f"keyframes {path} with the final's levels"
    for spec in args.variant:
        name, _, path = spec.partition("=")
        cfg_v = load_config(path)
        if not (patchsolve.enabled(cfg_v) or kfshading.enabled(cfg_v) or layoutrel.enabled(cfg_v)):
            sys.exit(f"{path}: none of patchsolve.enabled, kfshading.enabled, layoutrel.enabled")
        bal_v = intensity.balanced_scale(cfg_v)
        kf_v = kfshading.load(cfg_v)[0] if kfshading.enabled(cfg_v) else None
        ver_v = Version(name, cfg_v, pd.DataFrame(columns=["z", "tile", "lo", "hi"]),
                        per_slice=patchsolve.enabled(cfg_v), keyframes=kf_v)
        own = intensity.levels_path(cfg_v)
        if args.work_levels and own.exists():
            lv = pd.read_csv(own, dtype={"tile": str})[["z", "tile", "lo", "hi"]]
            ver_v.lv, ver_v.bal = lv.set_index(["z", "tile"])[["lo", "hi"]], bal_v
            versions.append(ver_v)
            qc_json = Path(cfg_v["output_dir"]) / "qc" / f"{intensity._qc_name(cfg_v, 'intensity_reference')}.json"
            qc = json.loads(qc_json.read_text()) if qc_json.exists() else {}
            summary["variants"][name] = f"{path} (its own levels, {own})"
            summary["refstats_qc"][name] = {k: qc.get(k) for k in ("predicted_new", "segment_changes", "flags")}
            print(f"{name}: its own levels {own}", flush=True)
            continue
        bal_f = intensity.balanced_scale(cfg_f) if bal_f is None else bal_f
        st = intensity.load_refstats(cfg_f)
        st = st[st["n_cells"] >= int(intensity.reference_settings(cfg_f)["min_cells"])]
        proxy = proxy_refstats(cfg_f, versions[0], bal_f, ver_v, bal_v, thumbs, slices, st)
        proxy.to_csv(args.out / f"refstats_{name}.csv", index=False, float_format="%.4f")
        lv, qc = variant_levels(cfg_v, proxy)
        lv.to_csv(args.out / f"levels_{name}.csv", index=False, float_format="%.3f")
        ver_v.lv = lv.set_index(["z", "tile"])[["lo", "hi"]]
        versions.append(ver_v)
        summary["variants"][name] = path
        summary["refstats_qc"][name] = {k: qc.get(k) for k in ("predicted_new", "segment_changes", "flags")}
        print(f"{name}: levels predicted ({time.monotonic() - t0:.0f} s); proxy shift median "
              f"{proxy['proxy_shift'].median():.1f}, width ratio {proxy['proxy_ratio'].median():.4f}", flush=True)
        ver_v.bal = bal_v
    if args.fixed_window:
        bal_f = intensity.balanced_scale(cfg_f) if bal_f is None else bal_f
        for ver in versions:
            if not hasattr(ver, "bal"):   # the final and the keyframes applied with its levels
                ver.bal = bal_f
        for ver in list(versions):
            versions.append(fixed_version(ver))

    bounds = [int(b) for b in args.boundaries.split(",") if b]
    fars = [tuple(int(v) for v in f.split(":")) for f in args.far.split(",") if f]
    d0, d1 = (int(v) for v in args.drift.split(":"))
    seg_z = [z for z in zs_all if d0 <= z <= d1]
    drift_first = seg_z[:args.drift_slices][::args.drift_every]
    drift_last = seg_z[-args.drift_slices:][::args.drift_every]
    near = {q for b in bounds for q in zs_all if abs(q - b) <= max(args.flicker_half, args.half)}
    for gap, length in fars:
        for b in bounds:
            far_z = [q for q in zs_all if b + gap <= q <= b + gap + length - 1
                     or b - gap - length <= q <= b - gap - 1]
            near |= set(far_z[::max(1, args.far_every)])
    near = sorted(near)
    cells = refmask.Cells(cfg_f) if args.classes else None
    ranges = list(RANGES) + (list(CLASSES) if args.classes else [])
    edge_px = EDGE_BOXES * canvas.box_height()
    step_rows, box_rows, drift_rows, flick_rows, seam_rows = [], [], [], [], []
    for ver in versions:
        series = box_series(near, canvas, thumbs, slices, ver, cells)
        print(f"{ver.name}: {len(near)} slices around the boundaries ({time.monotonic() - t0:.0f} s)", flush=True)
        for b in bounds:
            found = [("near", steps_at(series, b, args.half, zs_all))]
            found += [(f"far{gap}", far_step(series, b, gap, length, zs_all)) for gap, length in fars]
            for wname, st in found:
                st["z"], st["version"], st["window"] = b, ver.name, wname
                box_rows.append(st)
                step_rows += zone_rows(st, edge_px, z=b, version=ver.name, window=wname)
            win = series[(series["z"] >= b - args.flicker_half) & (series["z"] < b + args.flicker_half)]
            for rng in ranges:
                s = win[win["range"] == rng][["z", "box", "value"]]
                if s["z"].nunique() > 10:
                    r, common = residuals(s, 9)
                    flick_rows.append({"z": b, "version": ver.name, "range": rng, "common_sd": round(rsd(common), 3),
                                       "own_sd": round(rsd(r["own"]), 3)})
        ds = box_series(drift_first + drift_last, canvas, thumbs, slices, ver, cells)
        ds["side"] = np.where(ds["z"].isin(drift_last), "last", "first")
        m = ds.groupby(["range", "box", "side"])["value"].mean().unstack("side")
        dr = (m["last"] - m["first"]).rename("drift").reset_index()
        dr = dr.merge(ds.groupby(["range", "box"])["edge"].min().reset_index(), on=["range", "box"], how="left")
        dr["zone"] = np.where(dr["edge"] < edge_px, "edge", "inner")
        dr["version"] = ver.name
        drift_rows.append(dr)
        print(f"{ver.name}: drift slices done ({time.monotonic() - t0:.0f} s)", flush=True)
        cfg = ver.cfg
        if ver.kf is not None and not kfshading.enabled(cfg):   # keyframes applied with the final's config
            p_ = patchgrid.DEFAULTS["patchgrid"] | (cfg.get("patchgrid") or {})
            rel = kfshading.carry(patchgrid.read_bins(cfg), ver.kf, ver.kf.base_fields, shapes=True)
            rel["gw"] = patchgrid.bin_weights(rel, p_["gain_power"], p_["gain_cnr_min"])[1]
        else:
            rel = intensity.inslice_relations(cfg)
        lv = ver.lv.reset_index()
        ss = seam_steps(rel, lv)
        seam_rows.append({"version": ver.name, "where": "all", **summary_row(ss["step"])})
        for b in bounds:
            w = ss[(ss["z"] >= b - args.seam_half) & (ss["z"] < b + args.seam_half)]
            seam_rows.append({"version": ver.name, "where": f"z {b} +-{args.seam_half}", **summary_row(w["step"])})
        lf = levels_flicker(stats, lv)
        flick_rows.append({"z": "all (levels)", "version": ver.name, "range": "tissue median",
                           "common_sd": lf["flicker_common_sd"], "own_sd": lf["flicker_own_sd"]})

    steps = pd.DataFrame(step_rows)
    boxes = pd.concat(box_rows, ignore_index=True)
    drift = pd.concat(drift_rows, ignore_index=True)
    flick = pd.DataFrame(flick_rows)
    seams = pd.DataFrame(seam_rows)
    steps.to_csv(args.out / "steps.csv", index=False)
    boxes.to_csv(args.out / "step_boxes.csv", index=False, float_format="%.3f")
    drift.to_csv(args.out / "drift.csv", index=False, float_format="%.3f")
    flick.to_csv(args.out / "flicker.csv", index=False)
    seams.to_csv(args.out / "seams.csv", index=False)
    summary["drift"] = {f"{v} {rng}": {"median": round(float(g["drift"].median()), 2),
                                        "p10_p90": [round(float(q), 2) for q in g["drift"].quantile([0.1, 0.9])],
                                        "median_abs_from_median": round(float((g["drift"] - g["drift"].median())
                                                                              .abs().median()), 2),
                                        "boxes": int(g["drift"].notna().sum())}
                        for (v, rng), g in drift.groupby(["version", "range"], sort=False)}
    summary["drift_by_zone"] = {f"{v} {rng} {zone}": {"median": round(float(g["drift"].median()), 2),
                                                      "boxes": int(g["drift"].notna().sum())}
                                for (v, rng, zone), g in drift.groupby(["version", "range", "zone"], sort=False)}

    if args.measured:
        meas = pd.read_csv(args.measured / "boundary_boxes.csv")
        pred = boxes[(boxes["version"] == "final") & (boxes["window"] == "near")]
        val = []
        for b in bounds:
            mb = meas[meas["z"] == b]
            for rng in RANGES:
                pb = pred[(pred["z"] == b) & (pred["range"] == rng)].set_index("box")["step"]
                j = mb.set_index("box")[f"{rng}_step"].dropna().to_frame("measured").join(pb.rename("predicted"),
                                                                                         how="inner")
                if len(j) > 3:
                    val.append({"z": b, "range": rng, "boxes": len(j), "corr": round(float(j.corr().iloc[0, 1]), 3),
                                "measured_median": round(float(j["measured"].median()), 2),
                                "predicted_median": round(float(j["predicted"].median()), 2),
                                "measured_median_abs": round(float(j["measured"].abs().median()), 2),
                                "predicted_median_abs": round(float(j["predicted"].abs().median()), 2)})
        pd.DataFrame(val).to_csv(args.out / "validation.csv", index=False)
        dm = args.measured / "segment_drift.csv"
        if dm.exists():
            md = pd.read_csv(dm)
            seg = int(sl.loc[sl["z"] == d0, "segment"].iloc[0])
            md = md[md["segment"] == seg]
            pdft = drift[drift["version"] == "final"]
            dv = {}
            for rng in RANGES:
                j = (md[md["series"] == rng].set_index("box")["drift"].to_frame("measured")
                     .join(pdft[pdft["range"] == rng].set_index("box")["drift"].rename("predicted"), how="inner"))
                if len(j) > 3:
                    dv[rng] = {"boxes": len(j), "corr": round(float(j.corr().iloc[0, 1]), 3),
                               "measured_median": round(float(j["measured"].median()), 2),
                               "predicted_median": round(float(j["predicted"].median()), 2)}
            summary["drift_validation"] = dv
    summary["seconds"] = round(time.monotonic() - t0, 1)
    (args.out / "predict.json").write_text(json.dumps(summary, indent=1, default=str))
    draw(steps, args.out)
    draw_maps(boxes, drift, args.grid, args.out)
    with pd.option_context("display.width", 200, "display.max_rows", 2000):
        print(steps[steps["zone"] == "all"].to_string(index=False))
        print(seams.to_string(index=False))
        print(flick.to_string(index=False))
        print(json.dumps(summary["drift"], indent=1))
        if (args.out / "validation.csv").exists():
            print(pd.read_csv(args.out / "validation.csv").to_string(index=False))
    print(f"wrote {args.out} ({time.monotonic() - t0:.0f} s)")


if __name__ == "__main__":
    main()
