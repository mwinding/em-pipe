"""Keyframed shading: the flat-field and the within-tile shapes measured at keyframes along z within each tile
layout (segment) and interpolated linearly between them, in place of one flat-field and one shape per segment.

After Janelia render's FIB-SEM shading correction (saalfeldlab/render pull request 197, package ``emshading``,
read 3 Dec 2026; no code taken): low-order polynomial shading models are given at keyframe z values, "since the
model is expected to vary in z"; at a z between two keyframes the two models are evaluated and their values blended
linearly (``InterpolatedShading``: a t + b (1 - t)), and before the first and after the last keyframe the end model
is held. render fits its models by hand to regions of one slice and applies them additively to the whole layer;
here each keyframe's models are em-pipe's own estimators, per tile position, on a window of slices around it.

Why (35h): the flat-field (``shading``) and the shapes (``patchgrid``) are one per (segment, tile position). Within
segment 2 (9,250 slices) the field's edges brighten by about 20 greys against its centre, and the steps at the
layout changes follow that drift: a correction fixed per segment is wrong at a segment's ends where the shading has
moved away from the segment's average.

Keyframes: each segment's selected slices are split into max(1, round(n / ``window``)) consecutive windows of
(nearly) equal length; a keyframe sits at each window's middle, (first + last selected z) / 2. Per keyframe and tile
position, from the window's slices only:
- flat-field: shading's estimator (``shading.slice_ratios``: each thumbnail over its tissue median on tissue, plain
  bright resin over its own median at shading.resin_weight; ``shading.fit_log``: a polynomial of shading.poly_degree
  fitted to the log of the mean, pulled towards 1 where little is measured) on every ``field_every``-th selected
  slice of the window (null: shading.every), scaled to a tissue-weighted mean of 1. A keyframe with fewer than
  shading.min_slices measured slices has no field (the others are interpolated past it); a tile position with none
  keeps the segment's flat-field.
- shape: patchgrid's estimator (``patchgrid.solve_slice`` per slice, ``shape_of``, the median over slices, scaled to
  mean 1 and 0) on every ``shape_every``-th measured slice of the window (null: patchgrid.every), from the overlaps'
  patch bins carried from the segment's flat-field (on which overlaps measured them) to the keyframed flat-field at
  the bin's slice (``carry``: each side's ratio of the two fields at the bin's mean position). A tile position with
  no shape keyframe keeps patchgrid's shape for the segment.
At z between two keyframes of a segment: field = (1 - t) f_a + t f_b and shape (sg, sc) likewise, t = (z - z_a) /
(z_b - z_a); before the first and after the last keyframe of the segment, held. Nothing crosses a segment change.

Use (with ``enabled``): intensity's in-slice relations (the patch bins carried to the keyframed field and shape at
their slice), zrelations (measured on the keyframed values, in work/kfshading[/<output>]/zrelations/), refstats and
render (each tile slice's own field and shape), predicted by dev/2026-12_patch_solve/scripts/predict.py. refstats must
be measured anew (its digest includes the keyframes). Off by default: with ``enabled: false`` nothing is recorded in
render's plan or refstats' and zrelations' digests, so existing volumes keep theirs.

A step of its own after patchgrid (``python -m pipeline.kfshading --config C``; run_pipeline.sh runs it when
``enabled``). Writes work/kfshading[/<output>]/keyframes.npz (per keyframe and tile: segment, tile, k, z, window,
the field's polynomial coefficients, sg, sc; degree, max_gain, R, grid), keyframes.json (settings, inputs, per
keyframe the slices used and ranges) and qc/kfshading[_<output>].png.
"""

import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from . import overlaps, patchgrid, shading
from .cli import atomic_write, base_parser, setup
from .config import deep_merge, get, qc_path, step_path
from .preview import thumb_to_tile
from .slices import load_slices

log = logging.getLogger(__name__)

DEFAULTS = {
    "kfshading": {
        # true: flat-field and within-tile shapes at keyframes along z within each segment, interpolated linearly
        # (this step); intensity, zrelations, refstats and render use them in place of the per-segment ones
        "enabled": False,
        "output": None,         # a variant's name: work/kfshading/<output>/
        "window": 1000,         # selected slices per keyframe window (each segment split into round(n / window))
        "field_every": None,    # flat-field from every N-th selected slice of a window; null: shading.every
        "shape_every": None,    # shapes from every N-th measured slice of a window; null: patchgrid.every
    },
}


def settings_of(cfg):
    return {**DEFAULTS["kfshading"], **(cfg.get("kfshading") or {})}


def enabled(cfg):
    return bool(get(cfg, "kfshading.enabled", False))


def out_path(cfg, *parts):
    """work/kfshading[/<output>]/<parts>: this config's keyframes."""
    out = settings_of(cfg)["output"]
    return step_path(cfg, "kfshading", *([str(out)] if out else []), *parts)


def _qc_name(cfg):
    out = settings_of(cfg)["output"]
    return f"kfshading_{out}.png" if out else "kfshading.png"


def check_settings(cfg):
    """Raise ValueError when kfshading is on with settings it does not work with."""
    if not enabled(cfg):
        return
    if not get(cfg, "shading.enabled", False):
        raise ValueError("kfshading.enabled needs shading.enabled: the overlaps' bins are measured on the segment's "
                         "flat-field and carried from it")
    if get(cfg, "patchsolve.enabled", False):
        raise ValueError("kfshading.enabled and patchsolve.enabled cannot both be on (both replace the per-segment "
                         "shapes)")
    s = settings_of(cfg)
    if not int(s["window"]) >= 1:
        raise ValueError("kfshading.window must be at least 1")
    for key in ("field_every", "shape_every"):
        if s[key] is not None and not int(s[key]) >= 1:
            raise ValueError(f"kfshading.{key} must be null or at least 1")


# ----- keyframes and interpolation ---------------------------------------------------------------------------

def windows(slices, window):
    """DataFrame (segment, k, z0, z1, z) of the keyframes: each segment's selected z split into max(1, round(n /
    window)) consecutive windows of nearly equal length, z0 and z1 the first and last selected z of each, z their
    middle (z0 + z1) / 2."""
    per_z = slices.drop_duplicates("z").sort_values("z")
    rows = []
    for seg, g in per_z.groupby("segment", sort=True):
        zs = g["z"].to_numpy()
        n = max(1, int(round(len(zs) / float(window))))
        for k, part in enumerate(np.array_split(zs, n)):
            rows.append({"segment": int(seg), "k": k, "z0": int(part[0]), "z1": int(part[-1]),
                         "z": (int(part[0]) + int(part[-1])) / 2.0})
    return pd.DataFrame(rows, columns=["segment", "k", "z0", "z1", "z"])


def blend_weights(kz, z):
    """(i, j, t) arrays: the value at z is (1 - t) v[i] + t v[j] for keyframes at kz (sorted); held beyond the ends."""
    kz = np.asarray(kz, float)
    z = np.atleast_1d(np.asarray(z, float))
    n = len(kz)
    j = np.clip(np.searchsorted(kz, z, side="right"), 1, max(n - 1, 1))
    i = j - 1
    if n == 1:
        return np.zeros(z.shape, int), np.zeros(z.shape, int), np.zeros(z.shape)
    t = np.clip((z - kz[i]) / (kz[j] - kz[i]), 0.0, 1.0)
    return i, j, t


def field_from(coef, shape, degree, max_gain, design=None):
    """A keyframe's flat-field (float32, thumbnail grid ``shape``) from its log-polynomial coefficients."""
    A = shading._design(tuple(shape), degree) if design is None else design
    return np.clip(np.exp(A @ coef).reshape(tuple(shape)), 1 / max_gain, max_gain).astype(np.float32)


class Keyframes:
    """One solution's keyframes, evaluated at any (z, segment, tile): the flat-field and the shape blended linearly
    between the segment's keyframes, held beyond its first and last. Where a tile position has no keyframe the
    segment's own flat-field (``base_fields``, shading's) and shape (``base_shapes``, patchgrid's) are used."""

    def __init__(self, path, base_fields=None, base_shapes=None):
        with np.load(path) as f:
            self.segment, self.tile = f["segment"].astype(int), f["tile"].astype(str)
            self.z = f["z"].astype(float)
            self.coef, self.thumb = f["coef"], f["thumb_shape"].astype(int)
            self.sg, self.sc = f["sg"], f["sc"]
            self.has_field, self.has_shape = f["has_field"].astype(bool), f["has_shape"].astype(bool)
            self.degree, self.max_gain = int(f["degree"]), float(f["max_gain"])
            self.R = float(f["R"]) if np.isfinite(f["R"]) else None
            self.grid = int(f["grid"])
        self.base_fields = base_fields or {}
        self.base_shapes = base_shapes or {}
        self.rows = {}
        for i, key in enumerate(zip(self.segment, self.tile)):
            self.rows.setdefault((int(key[0]), str(key[1])), []).append(i)
        self._field_rows, self._shape_rows = {}, {}
        for key, idx in self.rows.items():
            idx = sorted(idx, key=lambda i: self.z[i])
            self._field_rows[key] = [i for i in idx if self.has_field[i]]
            self._shape_rows[key] = [i for i in idx if self.has_shape[i]]
        self._fields, self._designs = {}, {}

    def keys(self):
        return list(self.rows)

    def keyframe_field(self, i):
        if i not in self._fields:
            shape = tuple(int(v) for v in self.thumb[i])
            if shape not in self._designs:
                self._designs[shape] = shading._design(shape, self.degree)
            self._fields[i] = field_from(self.coef[i], shape, self.degree, self.max_gain, self._designs[shape])
        return self._fields[i]

    def field(self, z, segment, tile):
        """The flat-field at slice z (float32, thumbnail grid), the segment's own where no keyframe has one."""
        key = (int(segment), str(tile))
        rows = self._field_rows.get(key)
        if not rows:
            return self.base_fields.get(key)
        i, j, t = (v[0] for v in blend_weights(self.z[rows], z))
        a = self.keyframe_field(rows[i])
        if t == 0.0 or i == j:
            return a
        return ((1.0 - t) * a + t * self.keyframe_field(rows[j])).astype(np.float32)

    def shape(self, z, segment, tile):
        """(sg, sc) at slice z, the segment's own (patchgrid) where no keyframe has one; None without either."""
        key = (int(segment), str(tile))
        rows = self._shape_rows.get(key)
        if not rows:
            return self.base_shapes.get(key)
        i, j, t = (v[0] for v in blend_weights(self.z[rows], z))
        a, b = rows[i], rows[j]
        return (1.0 - t) * self.sg[a] + t * self.sg[b], (1.0 - t) * self.sc[a] + t * self.sc[b]

    def tile_fields(self, z, segment, tile, tile_shape):
        """render's (gain, offset) fields of the tile slice: flat-field and shape at z in one
        (``patchgrid.tile_fields``)."""
        shape = self.shape(z, segment, tile) or patchgrid.identity(1)
        return patchgrid.tile_fields(shape, self.R, self.field(z, segment, tile), tile_shape)

    # vectorised for the overlaps' bins: values at each bin's slice and position

    def field_at(self, z, segment, tile, x, y, tile_shape):
        """The flat-field of (segment, tile) at slices z and tile pixels (x, y) (arrays), bilinear on its thumbnail
        grid as render resamples it."""
        key = (int(segment), str(tile))
        rows = self._field_rows.get(key)
        if not rows:
            base = self.base_fields.get(key)
            return np.ones(len(z)) if base is None else sample(base, x, y, tile_shape)
        i, j, t = blend_weights(self.z[rows], z)
        vals = np.stack([sample(self.keyframe_field(r), x, y, tile_shape) for r in rows])
        n = np.arange(len(z))
        return (1.0 - t) * vals[i, n] + t * vals[j, n]

    def shape_at(self, z, segment, tile, x, y, h, w):
        """(sg, sc) of (segment, tile) at slices z and tile pixels (x, y) (arrays; bilinear between patch centres)."""
        key = (int(segment), str(tile))
        rows = self._shape_rows.get(key)
        if not rows:
            base = self.base_shapes.get(key)
            if base is None:
                return np.ones(len(z)), np.zeros(len(z))
            return patchgrid.at_points(base[0], x, y, h, w), patchgrid.at_points(base[1], x, y, h, w)
        i, j, t = blend_weights(self.z[rows], z)
        n = np.arange(len(z))
        out = []
        for maps in (self.sg, self.sc):
            vals = np.stack([patchgrid.at_points(maps[r], x, y, h, w) for r in rows])
            out.append((1.0 - t) * vals[i, n] + t * vals[j, n])
        return out[0], out[1]


def sample(field, x, y, tile_shape):
    """A thumbnail-grid field at tile pixels (x, y), bilinear, edges held (as shading.gain_window)."""
    T = thumb_to_tile(field.shape, tile_shape)
    cols = (np.asarray(x, float) - T[0, 2]) / T[0, 0]
    rows = (np.asarray(y, float) - T[1, 2]) / T[1, 1]
    return ndimage.map_coordinates(np.asarray(field, np.float64), [rows, cols], order=1, mode="nearest")


# ----- the overlaps' bins on the keyframed values -----------------------------------------------------------------

def carry(bins, kf, base_fields, shapes=True, R=None):
    """The patch bins (patchgrid.read_bins: on the segment's flat-field) carried to the keyframed values at their
    slice: v' = v f_segment / f_keyframed on each side (the fields' ratio at the bin's mean position), then, with
    ``shapes``, u = sg (v' - R) + R + sc with the keyframed shape. Returns patchgrid.carried's copy."""
    R = kf.R if R is None else R
    if R is None:
        R = float(np.median(bins["centre"])) if len(bins) else 0.0
    vals = {}
    for side in ("a", "b"):
        sg, sc = np.ones(len(bins)), np.zeros(len(bins))
        groups = bins.groupby(["segment", side]).indices.items() if len(bins) else ()
        for (seg, tile), idx in groups:
            sub = bins.iloc[idx]
            x, y = sub[f"x{side}"].to_numpy(float), sub[f"y{side}"].to_numpy(float)
            h, w = int(sub[f"h{side}"].iloc[0]), int(sub[f"w{side}"].iloc[0])
            z = sub["z"].to_numpy(float)
            base = base_fields.get((int(seg), tile))
            f0 = sample(base, x, y, (h, w)) if base is not None else np.ones(len(idx))
            r = f0 / kf.field_at(z, seg, tile, x, y, (h, w))
            if shapes:
                g, c = kf.shape_at(z, seg, tile, x, y, h, w)
            else:
                g, c = np.ones(len(idx)), np.zeros(len(idx))
            # u = g (r v - R) + R + c = (g r) (v - R) + R + c + g R (r - 1)
            sg[idx], sc[idx] = g * r, c + g * R * (r - 1.0)
        vals[side] = (sg, sc)
    return patchgrid.carried(bins, *vals["a"], *vals["b"], R)


# ----- estimation -------------------------------------------------------------------------------------------------

def window_slices(zs_by_segment, kf, every):
    """{z: keyframe row index}: every ``every``-th of each window's z (the first included), from the segment's z."""
    out = {}
    for i, r in enumerate(kf.itertuples()):
        zs = np.asarray(sorted(zs_by_segment.get(int(r.segment), [])))
        inside = zs[(zs >= r.z0) & (zs <= r.z1)]
        for z in inside[::max(1, int(every))]:
            out[int(z)] = i
    return out


def measure_fields(cfg, kf, every, chosen=None):
    """Per (keyframe row, tile): [tissue sum, tissue count, resin sum, resin count, slices] of shading's relative
    brightness (``shading.slice_ratios``) over every ``every``-th selected slice of the keyframe's window (or the
    slices ``chosen``: {z: keyframe row})."""
    df, thumbs_dir = shading.thumbnail_rows(cfg)
    if chosen is None:
        by_seg = {int(s): sorted(g["z"].unique()) for s, g in df.groupby("segment")}
        chosen = window_slices(by_seg, kf, every)
    df = df[df["z"].isin(chosen)].sort_values(["z", "tile"])
    acc = {}
    for r in df.itertuples():
        t8 = np.asarray(np.load(thumbs_dir / r.npy, mmap_mode="r")[int(r.i)])
        found = shading.slice_ratios(t8, r.p0_5, r.p99_5)
        if found is None:
            continue
        tissue, rt, resin, rr = found
        a = acc.setdefault((chosen[int(r.z)], r.tile), [np.zeros(t8.shape), np.zeros(t8.shape),
                                                         np.zeros(t8.shape), np.zeros(t8.shape), 0])
        a[0][tissue] += rt
        a[1][tissue] += 1
        if resin is not None:
            a[2][resin] += rr
            a[3][resin] += 1
        a[4] += 1
    return acc


def mean_map(parts, tissue_weight=1.0, resin_weight=0.3):
    """(mean relative brightness, count, slices) of one accumulator, tissue and resin weighted as shading.measure."""
    st, nt, sr, nr, k = parts
    s = tissue_weight * st + resin_weight * sr
    n = tissue_weight * nt + resin_weight * nr
    return np.divide(s, n, out=np.ones_like(s), where=n > 0), n, k


def fit_keyframe(mm, count, k, c):
    """Normalised log-polynomial coefficients of a keyframe's field (shading's fit and its tissue-weighted mean 1),
    or None (too few slices or pixels)."""
    if k < int(c["min_slices"]):
        return None
    found = shading.fit_log(mm, count, int(c["poly_degree"]), int(c["min_count"]), float(c["max_gain"]),
                            float(c["prior_weight"]))
    if found is None:
        return None
    A, coef, ok = found
    field = np.exp(A @ coef).reshape(mm.shape)
    coef = coef.copy()
    coef[0] -= np.log(np.average(field[ok], weights=count[ok]))   # the constant term (shading._terms' first)
    return coef


def solve_shapes(bins, kf_rows, kf, base_fields, every, R, grid, p):
    """{(keyframe row, tile): (sg, sc, slices)}: patchgrid's per-slice solves of every ``every``-th measured slice of
    each window, on the bins carried to the keyframed flat-field, their shapes' median scaled to mean 1 and 0."""
    by_seg = {int(s): sorted(g["z"].unique()) for s, g in bins.groupby("segment")}
    chosen = window_slices(by_seg, kf_rows, every)
    sub = bins[bins["z"].isin(chosen)]
    carried = carry(sub, kf, base_fields, shapes=False, R=R)
    kw = dict(smooth=float(p["smooth"]), prior=float(p["prior"]), gain_power=float(p["gain_power"]),
              gain_cnr_min=float(p["gain_cnr_min"]))
    acc = {}
    for z, g in carried.groupby("z"):
        for t, (gg, cc) in patchgrid.solve_slice(g, grid, R, **kw).items():
            acc.setdefault((chosen[int(z)], t), []).append(patchgrid.shape_of(gg, cc))
    out = {}
    for key, found in acc.items():
        sg = np.median([s[0] for s in found], axis=0)
        sc = np.median([s[1] for s in found], axis=0)
        out[key] = (sg / sg.mean(), sc - sc.mean(), len(found))
    return out


def tiles_of(slices):
    return {int(s): sorted(g["tile"].unique()) for s, g in slices.groupby("segment")}


def estimate(cfg, window=None, field_every=None, shape_every=None, tissue_weight=1.0, resin_weight=None,
             shapes=True, kf_rows=None, acc=None):
    """Keyframes of this config (or of the settings given): (table, arrays, mean maps, settings) for ``write``.
    tissue_weight and resin_weight: the flat-field's weights of tissue and resin pixels (default 1 and
    shading.resin_weight). kf_rows, acc: the keyframe windows and measure_fields' sums, when made already."""
    s, c = settings_of(cfg), cfg["shading"]
    p = deep_merge(patchgrid.DEFAULTS, {"patchgrid": cfg.get("patchgrid") or {}})["patchgrid"]
    window = int(window or s["window"])
    field_every = int(field_every or s["field_every"] or c["every"])
    shape_every = int(shape_every or s["shape_every"] or p["every"])
    rw = float(c["resin_weight"]) if resin_weight is None else float(resin_weight)
    slices = load_slices(cfg)
    kf_rows = windows(slices, window) if kf_rows is None else kf_rows
    tiles = tiles_of(slices)
    acc = measure_fields(cfg, kf_rows, field_every) if acc is None else acc
    table, coefs, thumbs, maps = [], [], [], {}
    for i, r in enumerate(kf_rows.itertuples()):
        for t in tiles.get(int(r.segment), []):
            parts = acc.get((i, t))
            coef, shape, k = None, (0, 0), 0
            if parts is not None:
                mm, count, k = mean_map(parts, tissue_weight, rw)
                coef, shape = fit_keyframe(mm, count, k, c), mm.shape
                maps[(i, t)] = (mm.astype(np.float32), count.astype(np.float32))
            table.append({"row": i, "segment": int(r.segment), "tile": t, "k": int(r.k), "z": float(r.z),
                          "z0": int(r.z0), "z1": int(r.z1), "field_slices": int(k), "has_field": coef is not None})
            coefs.append(coef if coef is not None else np.full(len(shading._terms(int(c["poly_degree"]))), np.nan))
            thumbs.append(shape)
    table = pd.DataFrame(table)
    grid = int(get(cfg, "overlaps.patch_grid", 0) or 0)
    base_shapes, R = patchgrid.load(cfg)
    G = max(grid, 1)
    sg = np.ones((len(table), G, G))
    sc = np.zeros((len(table), G, G))
    table["shape_slices"], table["has_shape"] = 0, False
    arrays = {"coef": np.array(coefs, float), "thumb_shape": np.array(thumbs, int), "sg": sg, "sc": sc,
              "degree": int(c["poly_degree"]), "max_gain": float(c["max_gain"]),
              "R": float(R) if R is not None else float("nan"), "grid": grid}
    if shapes and R is not None and grid > 0:
        base_fields = shading.load(cfg)
        kf = from_arrays(table, arrays, base_fields, {})   # the keyframed fields alone, for carrying the bins
        found = solve_shapes(patchgrid.read_bins(cfg, slices), kf_rows, kf, base_fields, shape_every, R, grid, p)
        for n, (i, t) in enumerate(zip(table["row"], table["tile"])):
            if (i, t) in found:
                sg[n], sc[n], table.loc[n, "shape_slices"] = found[(i, t)]
                table.loc[n, "has_shape"] = True
    settings = {"window": window, "field_every": field_every, "shape_every": shape_every,
                "tissue_weight": tissue_weight, "resin_weight": rw, "shapes": bool(shapes)}
    return table, arrays, maps, settings


def from_arrays(table, arrays, base_fields, base_shapes):
    """A Keyframes over the estimate in memory (through a temporary in-memory npz)."""
    import io
    buf = io.BytesIO()
    _save(buf, table, arrays)
    buf.seek(0)
    return Keyframes(buf, base_fields, base_shapes)


def _save(f, table, arrays):
    np.savez(f, segment=table["segment"].to_numpy(int), tile=table["tile"].to_numpy(str),
             k=table["k"].to_numpy(int), z=table["z"].to_numpy(float), z0=table["z0"].to_numpy(int),
             z1=table["z1"].to_numpy(int), has_field=table["has_field"].to_numpy(bool),
             has_shape=table["has_shape"].to_numpy(bool), coef=arrays["coef"], thumb_shape=arrays["thumb_shape"],
             sg=arrays["sg"], sc=arrays["sc"], degree=np.int64(arrays["degree"]),
             max_gain=np.float64(arrays["max_gain"]), R=np.float64(arrays["R"]), grid=np.int64(arrays["grid"]))


def write(path, table, arrays, meta):
    """keyframes.npz and keyframes.json (meta: settings and inputs; the table per keyframe and tile)."""
    path = Path(path)
    atomic_write(path, lambda f: _save(f, table, arrays))
    info = {**meta, "keyframes": table.drop(columns=["row"]).to_dict("records")}
    atomic_write(path.with_suffix(".json"), lambda f: Path(f).write_text(json.dumps(info, indent=1, default=str)))


def _file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs(cfg):
    """What the keyframes are estimated from: the segment flat-fields, the patch bins and the patchgrid shapes."""
    out = {"shading": shading.digest(cfg), "patchgrid": patchgrid.digest(cfg)}
    patches = step_path(cfg, "overlaps", "patches.csv")
    out["patches"] = _file_digest(patches) if patches.exists() else None
    return out


def solve(cfg):
    """Estimate and write this config's keyframes; returns the table."""
    check_settings(cfg)
    table, arrays, maps, settings = estimate(cfg)
    path = out_path(cfg, "keyframes.npz")
    write(path, table, arrays, {"settings": settings, "inputs": inputs(cfg)})
    plot(load(cfg)[0], load_slices(cfg), qc_path(cfg, _qc_name(cfg)))
    log.info("%d keyframes of %d tile positions written to %s", int(table["row"].nunique()),
             int(table[["segment", "tile"]].drop_duplicates().shape[0]), path)
    return table


# ----- reading -------------------------------------------------------------------------------------------------------

def load(cfg):
    """(Keyframes, R) of this config, or (None, None) when kfshading is off."""
    if not enabled(cfg):
        return None, None
    path = out_path(cfg, "keyframes.npz")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: kfshading.enabled needs the kfshading step run first")
    base_shapes, _ = patchgrid.load(cfg)
    kf = Keyframes(path, shading.load(cfg), base_shapes)
    return kf, kf.R


def digest(cfg):
    """Identifies the keyframes in use (render's plan, refstats' and zrelations' digests); None when off."""
    if not enabled(cfg):
        return None
    path = out_path(cfg, "keyframes.npz")
    return _file_digest(path) if path.exists() else "missing"


def inslice_relations(cfg):
    """The overlaps' patch bins carried to the keyframed values (as intensity.inslice_relations): z, a, b, gain,
    offset, n, gw, centre."""
    kf, R = load(cfg)
    p = deep_merge(patchgrid.DEFAULTS, {"patchgrid": cfg.get("patchgrid") or {}})["patchgrid"]
    bins = carry(patchgrid.read_bins(cfg), kf, kf.base_fields, shapes=True)
    bins["gw"] = patchgrid.bin_weights(bins, p["gain_power"], p["gain_cnr_min"])[1]
    return bins[["z", "a", "b", "gain", "offset", "n", "gw", "centre"]].reset_index(drop=True)


# ----- QC ---------------------------------------------------------------------------------------------------------

def plot(kf, slices, path):
    """Per tile position along z: the flat-field at its centre and at the middles of its four edges (relative to the
    centre), and the shape's range at R; keyframes as dots, grey lines at the segment changes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tiles = sorted(set(kf.tile))
    sizes = slices.groupby(["segment", "tile"])[["height", "width"]].first()
    fig, axes = plt.subplots(len(tiles), 2, figsize=(13, 2.2 * len(tiles) + 0.8), squeeze=False, sharex=True,
                             layout="constrained")
    names = {"top": (0.0, 0.5), "bottom": (1.0, 0.5), "left": (0.5, 0.0), "right": (0.5, 1.0)}
    for ax_row, tile in zip(axes, tiles):
        for seg in sorted({int(s) for s, t in kf.keys() if t == tile}):
            h, w = sizes.loc[(seg, tile)] if (seg, tile) in sizes.index else (1000, 1000)
            zs = sorted(slices.loc[slices["segment"] == seg, "z"].unique())
            zz = np.asarray(zs[::max(1, len(zs) // 60)] + [zs[-1]], float)
            for k, (name, (fy, fx)) in enumerate(names.items()):
                x, y = np.full(len(zz), fx * (w - 1)), np.full(len(zz), fy * (h - 1))
                xc, yc = np.full(len(zz), (w - 1) / 2), np.full(len(zz), (h - 1) / 2)
                rel = kf.field_at(zz, seg, tile, x, y, (h, w)) / kf.field_at(zz, seg, tile, xc, yc, (h, w))
                ax_row[0].plot(zz, 100 * (rel - 1), lw=0.8, color=f"C{k}", label=name if seg == 0 else None)
            if kf.R is not None:
                rng = [np.ptp(kf.shape(z, seg, tile)[1]) if kf.shape(z, seg, tile) is not None else np.nan for z in zz]
                ax_row[1].plot(zz, rng, lw=0.8, color="black")
            rows = kf.rows.get((seg, tile), [])
            ax_row[0].plot(kf.z[rows], np.zeros(len(rows)), "k.", ms=3)
        ax_row[0].set_ylabel(f"{tile}: edge / centre - 1 (%)", fontsize=8)
        ax_row[1].set_ylabel("shape sc max - min (raw)", fontsize=8)
        for ax in ax_row:
            for z in slices.loc[slices["segment"].ne(slices["segment"].shift()), "z"].iloc[1:]:
                ax.axvline(z, color="0.75", lw=0.6)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, ncol=4)
    axes[-1, 0].set_xlabel("z")
    axes[-1, 1].set_xlabel("z")
    fig.suptitle("Keyframed shading: the flat-field at each tile's edges against its centre, and the within-tile "
                 "shape's range, along z (dots: keyframes)")
    atomic_write(path, lambda f: fig.savefig(f, dpi=80))
    plt.close(fig)


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    args = p.parse_args(argv)
    cfg = setup(args, deep_merge(deep_merge(DEFAULTS, shading.DEFAULTS), deep_merge(patchgrid.DEFAULTS,
                                                                                  overlaps.DEFAULTS)))
    if not enabled(cfg):
        log.error("kfshading.enabled is false: nothing to do")
        return 1
    solve(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
