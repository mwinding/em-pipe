"""Patch solve: every tile's patch grid gets its own gain and offset in every slice, solved over the whole run at
once from the relations between patches within slices, ties of every patch to the same place in the next slice,
and ties across tile layout changes by position in the aligned volume.

After the intensity correction of Janelia's render (saalfeldlab/render, ``newsolver`` branch, with ``--zDistance``;
TrakEM2's "Match intensities (layer-wise)" before it), written here from their description (no code taken):
render gives each tile in each slice an affine intensity map per cell of a grid (8 x 8 by default), fitted to
pixel pairs at the same place of the montage, between overlapping tiles of a slice and between tiles of
neighbouring slices whose footprints overlap (so the same tile in the next slice, and across a change of tile
sizes or positions whichever tiles cover the same place), with weak pulls towards no change.

Why (35h): em-pipe's flat-field (``shading``) and within-tile shapes (``patchgrid``) are one per tile position and
segment (tile layout), and intensity's joint balance (``balance_z_distance``) gives one gain and offset per tile and
slice, ties tiles to themselves in the next slice from their tissue only, and solves each block (segment, split at
seams) on its own. The within-tile brightness therefore cannot follow a drift inside a segment, and nothing ties
one layout to the next: 35h's final volume steps by 9-12 greys (median over 64 nm boxes, up to 57) at the layout
changes, in resin and in tissue.

Model: patch p of tile t in slice z maps the values intensity's relations are on, u (flat-fielded raw with the tile
position's patchgrid shape, as render corrects a tile without this step), to c = G (u - R) + R + C on one common
scale for the whole run; G and C are bilinear between patch centres as patchgrid's maps are.

Relations (each u_a ~ gain u_b + offset between two patches, matched at the relation's centre m):
- in the slice: the overlaps step's patch bins (work/overlaps/patches.csv), carried to u (patchgrid.shape_corrected);
  weight sqrt(n), the gain's also min(1, cnr / 10) ** patchgrid.gain_power (none below patchgrid.gain_cnr_min);
- along z (``run``): every pair of consecutive selected slices, from the preview thumbnails turned into u
  (zrelations.Thumbs: flat-field and shape as render applies them): each thumbnail pixel of a tile in the later
  slice is paired with the earlier slice's pixel nearest to the same place of the montage (render's tile transforms;
  nearest, as an interpolated pixel is blurred and biases the gain); the pairs are binned by the patch they fall in on each side and every bin with ``min_pairs`` pairs gets a line
  (overlaps.fit_relation: reduced major axis, pairs off the line by more than ``reject`` robust sigmas dropped).
  Within a tile layout the tile is paired with itself; at a layout change (a new segment) with every tile of the
  last slice before it whose footprint overlaps (the cross-layout ties). Resin and tissue alike (pixels at 0 or 255
  of a thumbnail left out): plain resin is uniform material, so a resin bin pins the brightness (its offset) and,
  with little contrast, hardly the gain, as in the overlaps' bins; ``resin_weight`` scales a bin's weight by its
  share of pairs off the tissue. Weight ``z_weight`` x the median in-slice weight x sqrt(n / the median n of the z
  bins), times ``cross_weight`` across a layout change.
- smoothness: neighbouring patches of a tile slice equal (log G and C), weight ``smooth`` x the median in-slice
  weight: weak (render ties neighbouring cells with a weight of 0.1 point match), as every patch has ties of its
  own; patchgrid's per-slice solve, where inner patches had none, needed it as strong as a bin;
- pulls towards no change (G = 1, C = 0, i.e. the flat-field and patchgrid shape alone): each tile slice's mean over
  its patches with weight ``prior``, each patch's deviation from that mean with ``shape_prior``, both relative to a
  median z relation. Along a run of ties a change relaxes back towards no change over about 1 / prior slices (the
  tile's level) and 1 / shape_prior slices (its within-tile shape).

Solved as intensity's joint balance: log gains first, then the offsets given the gains (c = G u + O, O = R (1 - G)
+ C), each a sparse linear least-squares problem. Every relation links patches of one slice or of two consecutive
selected slices, so the normal matrix is block tridiagonal over the slices: it is solved exactly by block
elimination along z (one dense Cholesky factor per slice; 35h: 17,689 slices of 256 or 576 patches, about 16 GB).

Result per (z, tile): the map composed with the patchgrid shape, as a shape on the flat-fielded raw (sg, sc: mean
1 and 0 over the patches) and the tile's gain g and offset o onto the common scale (c = g u' + o, u' the raw with
flat-field and this shape), so intensity's windows, refstats and render use it as they use the tile levels and
shapes now: intensity takes g and o in place of its own balance, render and refstats the per-slice shape in place
of the per-segment one. With the scale continuous over the whole run, intensity's common window and reference
smoothing no longer restart at segment changes (only at intensity.reference.breaks).

Commands (python -m pipeline.patchsolve run|solve --config C):
    run    (array over z-chunks of ``chunk_slices``): work/patchsolve/ties/chunks/chunk_<z0>-<z1>.csv (TIE_COLUMNS),
           each with a .json of what it was measured from; the relations of every slice of the chunk to the next
           selected slice
    solve: reads the chunks (refusing any measured from other inputs), solves, writes
           work/patchsolve[/<output>]/maps.npz (z, tile, sg, sc, g, o, R, grid), solve.json and
           qc/patchsolve[_<output>].png
``output``: a variant's name (other solve settings on the same ties); intensity, refstats and render read it.
"""

import hashlib
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg
from scipy.sparse import coo_matrix

from . import overlaps, patchgrid, shading, transforms
from .cli import atomic_write, base_parser, my_chunks, setup, task_info
from .config import deep_merge, get, qc_path, step_path
from .preview import chunk_name, thumb_to_tile, z_chunks
from .slices import load_slices
from .stats import robust_sd

log = logging.getLogger(__name__)

DEFAULTS = {
    "patchsolve": {
        # true: every tile's patches get a gain and offset per slice, solved over the whole run (this step); intensity,
        # refstats and render use them in place of intensity's tile balance and the per-segment patchgrid shapes
        "enabled": False,
        "output": None,           # a variant's name: the solution in work/patchsolve/<output>/ (the ties are shared)
        # run: the ties along z, from the preview thumbnails
        "chunk_slices": 100,      # selected z per array-task chunk (fixed blocks of global z)
        "min_pairs": 500,         # thumbnail pixel pairs a bin (patch of one slice, patch of the next) needs
        "reject": 3.0,            # pairs further than this many robust sigmas off a bin's line are dropped
        # solve: weights relative to the median in-slice patch relation (sqrt of its pixel pairs)
        "z_weight": 0.1,          # a median tie along z
        "cross_weight": 1.0,      # ties across a tile layout change, times a tie along z
        "resin_weight": 1.0,      # a tie bin's weight scaled by tissue share + resin_weight x the rest
        # neighbouring patches of a tile slice equal: weak (a tenth of a z tie), as every patch has ties of its own;
        # patchgrid's 1.0 held the maps flat against real shading differences, so the ties across a layout change
        # lost to it (synthetic test: the step there grew instead of going)
        "smooth": 0.01,
        "prior": 0.01,            # a tile slice's mean over its patches pulled to no change, relative to a z tie
        "shape_prior": 0.01,      # each patch's deviation from its tile's mean pulled to no change, likewise
        # intensity's windows on this scale: true: smoothed over the whole run (common window and reference statistics
        # restart only at intensity.reference.breaks) | false: they restart at segment changes as without the step, so
        # each layout's neuropil keeps its own width and position (35h: the joined windows left neuropil contrast steps
        # of 5-11 greys at layout changes where the per-layout noise and contrast differ)
        "join_windows": True,
    },
}

MEASURE_KEYS = ("chunk_slices", "min_pairs", "reject")   # what the ties depend on (the rest is the solve's)
TIE_COLUMNS = ["z1", "tile1", "p1", "z2", "tile2", "p2", "cross", "gain", "offset", "n", "n_total", "rms", "cnr",
               "centre", "tissue"]
VALID = (1, 254)   # thumbnail greys used (0 and 255 may be clipped)
PAIRING = "nearest"   # how the earlier slice's pixel is found at a place (recorded with the ties; was bilinear)


def settings_of(cfg):
    return {**DEFAULTS["patchsolve"], **(cfg.get("patchsolve") or {})}


def enabled(cfg):
    return bool(get(cfg, "patchsolve.enabled", False))


def joined(cfg):
    """True when intensity's windows run over the whole run without restarting at segment changes (patchsolve on
    with join_windows)."""
    return enabled(cfg) and bool(settings_of(cfg)["join_windows"])


def check_settings(cfg):
    """Raise ValueError when patchsolve is on with settings it does not work with."""
    if not enabled(cfg):
        return
    if not int(get(cfg, "overlaps.patch_grid", 0) or 0) > 0:
        raise ValueError("patchsolve.enabled needs overlaps.patch_grid > 0 (the patch bins within slices it solves from)")
    c = cfg.get("intensity") or {}
    if not c.get("balance_tiles", True) or c.get("balance_source", "overlaps") != "overlaps":
        raise ValueError("patchsolve.enabled needs intensity.balance_tiles: true and balance_source: overlaps (it "
                         "replaces that balance)")
    if c.get("per_slice", False) is not False:
        raise ValueError("patchsolve.enabled needs intensity.per_slice: false: the solve follows the slice-to-slice "
                         "jumps itself")
    s = settings_of(cfg)
    if str(s.get("output")) == "ties":
        raise ValueError("patchsolve.output cannot be 'ties' (the folder of the shared ties)")
    for key in ("z_weight", "cross_weight", "smooth", "prior", "shape_prior", "min_pairs", "reject"):
        if not float(s[key]) > 0:
            raise ValueError(f"patchsolve.{key} must be positive")
    if not float(s["resin_weight"]) >= 0:
        raise ValueError("patchsolve.resin_weight must be 0 or more")


def ties_path(cfg, *parts):
    return step_path(cfg, "patchsolve", "ties", *parts)


def out_path(cfg, *parts):
    """work/patchsolve[/<output>]/<parts>: this config's solution."""
    out = settings_of(cfg)["output"]
    return step_path(cfg, "patchsolve", *([str(out)] if out else []), *parts)


def _qc_name(cfg):
    out = settings_of(cfg)["output"]
    return f"patchsolve_{out}.png" if out else "patchsolve.png"


# ----- geometry and slice pairs ----------------------------------------------------------------------------

def slice_pairs(slices):
    """[(z1, z2, cross)]: every selected z and the next selected one, cross where the segment changes."""
    per_z = slices.drop_duplicates("z").sort_values("z")
    zs, seg = per_z["z"].to_numpy(), per_z["segment"].to_numpy()
    return [(int(zs[i]), int(zs[i + 1]), bool(seg[i] != seg[i + 1])) for i in range(len(zs) - 1)]


def geometry(cfg):
    """{(z, tile): tile px -> aligned 2x3} as render places the tiles (render.plan_geometry)."""
    from .render import plan_geometry
    plan = plan_geometry(cfg)
    return {(int(r["z"]), r["tile"]): transforms.from_row(r) for r in plan.to_dict("records")}, plan


def _footprint(T, h, w):
    return transforms.bbox(T, w, h)


def overlapping(box_a, box_b):
    return box_a[0] < box_b[2] and box_b[0] < box_a[2] and box_a[1] < box_b[3] and box_b[1] < box_a[3]


# ----- measuring the ties ------------------------------------------------------------------------------------

def pair_bins(a, b, Ta, Tb, shape_a, shape_b, grid, min_pairs, reject):
    """Rows (dicts: p1, p2, gain, offset, n, n_total, rms, cnr, centre, tissue, x1, y1, x2, y2) of the bins between
    tile slice b (the earlier slice, side 1) and tile slice a (the later, side 2), u_a ~ gain u_b + offset; x, y: the
    bin's mean tile px on each side.

    a, b: (u, valid, tissue) thumbnail arrays of each; Ta, Tb: tile px -> aligned; shape_*: (height, width) of the
    tiles. Every thumbnail pixel of a is paired with b's pixel nearest to the same aligned place; pairs where
    either side is not valid are left out; each pair's patch on either side is the patch its place falls in.

    Nearest, not interpolated: b resampled bilinearly at sub-pixel shifts is slightly blurred, so its spread and
    with it the line's gain come out biased (35h: about +0.7 % per pair of consecutive slices in tissue, which the
    solve turned into gain changes of about 10 % over a hundred slices)."""
    (ua, va, ta), (ub, vb, tb) = a, b
    Sa, Sb = thumb_to_tile(ua.shape, shape_a), thumb_to_tile(ub.shape, shape_b)
    M = transforms.compose(transforms.invert(Sb), transforms.compose(transforms.invert(Tb), transforms.compose(Ta, Sa)))
    ii, jj = np.nonzero(va)
    q = np.rint(transforms.apply(M, np.c_[jj, ii])).astype(int)           # b's nearest pixel (col, row)
    inside = (q[:, 0] >= 0) & (q[:, 0] < ub.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < ub.shape[0])
    ii, jj, q = ii[inside], jj[inside], q[inside]
    keep = vb[q[:, 1], q[:, 0]]
    ii, jj, q = ii[keep], jj[keep], q[keep]
    if len(ii) < min_pairs:
        return []
    pa = transforms.apply(Sa, np.c_[jj, ii])                               # tile px of a
    pb = transforms.apply(Sb, q)                                           # tile px of b's paired pixel
    k_a = overlaps.patch_index(pa[:, 0], pa[:, 1], shape_a[1], shape_a[0], grid)
    k_b = overlaps.patch_index(pb[:, 0], pb[:, 1], shape_b[1], shape_b[0], grid)
    u2, u1 = ua[ii, jj].astype(np.float64), ub[q[:, 1], q[:, 0]].astype(np.float64)
    tis = ta[ii, jj] & tb[q[:, 1], q[:, 0]]
    key = k_b * grid * grid + k_a
    order = np.argsort(key, kind="stable")
    keys, starts = np.unique(key[order], return_index=True)
    rows = []
    for k, sel in zip(keys, np.split(order, starts[1:])):
        if len(sel) < min_pairs:
            continue
        rel = overlaps.fit_relation(u2[sel], u1[sel], reject, min_pixels=max(1, min_pairs // 2))
        if rel is None:
            continue
        gain, offset, n, rms, cnr = rel
        rows.append({"p1": int(k // (grid * grid)), "p2": int(k % (grid * grid)), "gain": gain, "offset": offset,
                     "n": n, "n_total": int(len(sel)), "rms": rms, "cnr": cnr, "centre": float(np.median(u1[sel])),
                     "tissue": float(tis[sel].mean()),
                     # the bin's mean tile px on either side (not in TIE_COLUMNS; layoutrel carries bins with them)
                     "x1": float(pb[sel, 0].mean()), "y1": float(pb[sel, 1].mean()),
                     "x2": float(pa[sel, 0].mean()), "y2": float(pa[sel, 1].mean())})
    return rows


class Values:
    """Thumbnail values of tile slices on u (zrelations.Thumbs), with the valid and tissue masks, cached."""

    def __init__(self, cfg, slices):
        from .zrelations import Thumbs
        self.thumbs = Thumbs(cfg)
        self.recs = {(int(r["z"]), r["tile"]): r for r in slices.to_dict("records")}
        self.tiles_of = {int(z): sorted(g) for z, g in slices.groupby("z")["tile"]}
        self.cache = {}

    def tiles(self, z):
        return [t for t in self.tiles_of.get(int(z), []) if self.thumbs.has(z, t)]

    def has(self, z, tile):
        return (z, tile) in self.recs and self.thumbs.has(z, tile)

    def get(self, z, tile):
        if (z, tile) not in self.cache:
            r = self.recs[(z, tile)]
            _, u, tissue = self.thumbs.get(z, tile, (int(r["segment"]), tile), (int(r["height"]), int(r["width"])))
            t8 = self.thumbs.raw8(z, tile)
            self.cache[(z, tile)] = (u.astype(np.float32), (t8 >= VALID[0]) & (t8 <= VALID[1]), tissue)
        return self.cache[(z, tile)]

    def shape(self, z, tile):
        r = self.recs[(z, tile)]
        return int(r["height"]), int(r["width"])

    def drop_before(self, z):
        for k in [k for k in self.cache if k[0] < z]:
            del self.cache[k]


def measure_pair(values, geo, z1, z2, cross, grid, s):
    """Tie rows (dicts, TIE_COLUMNS) between slices z1 and z2: within a layout each tile with itself, across a
    layout change every pair of tiles whose aligned footprints overlap."""
    t1s = [t for t in values.tiles(z1) if (z1, t) in geo]
    t2s = [t for t in values.tiles(z2) if (z2, t) in geo]
    if cross:
        box = {(z, t): _footprint(geo[(z, t)], *values.shape(z, t)) for z, ts in ((z1, t1s), (z2, t2s)) for t in ts}
        pairs = [(t1, t2) for t2 in t2s for t1 in t1s if overlapping(box[(z1, t1)], box[(z2, t2)])]
    else:
        pairs = [(t, t) for t in t2s if t in t1s]
    rows = []
    for t1, t2 in pairs:
        got = pair_bins(values.get(z2, t2), values.get(z1, t1), geo[(z2, t2)], geo[(z1, t1)], values.shape(z2, t2),
                        values.shape(z1, t1), grid, int(s["min_pairs"]), float(s["reject"]))
        rows += [{"z1": z1, "tile1": t1, "z2": z2, "tile2": t2, "cross": cross, **r} for r in got]
    return rows


def _chunk_identity(cfg, zs, pairs, plan, thumbs):
    s = settings_of(cfg)
    z_all = set(zs) | {z2 for z1, z2, _ in pairs}
    geo_rows = plan[plan["z"].isin(z_all)][["z", "tile", "height", "width", *transforms.COLUMNS]]
    keys = [(int(z), t) for z, t in zip(geo_rows["z"], geo_rows["tile"])]
    return {"settings": {k: s[k] for k in MEASURE_KEYS}, "grid": int(cfg["overlaps"]["patch_grid"]),
            "valid": list(VALID), "pairing": PAIRING, "pairs": [list(p) for p in pairs], "thumbs": thumbs.identity(keys),
            "geometry": hashlib.sha256(geo_rows.round(6).to_csv(index=False).encode()).hexdigest(),
            "shading": shading.digest(cfg), "patchgrid": patchgrid.digest(cfg)}


def _chunks(slices, s):
    """[(chunk z, its pairs)]: z-chunks of the selected slices, each with the pairs (z1, z2, cross) of its z1."""
    pairs = {z1: (z1, z2, cross) for z1, z2, cross in slice_pairs(slices)}
    return [(zs, [pairs[z] for z in zs if z in pairs]) for zs in z_chunks(slices, int(s["chunk_slices"]))]


def run(cfg, args):
    check_settings(cfg)
    s = settings_of(cfg)
    grid = int(cfg["overlaps"]["patch_grid"])
    slices = load_slices(cfg)
    geo, plan = geometry(cfg)
    values = Values(cfg, slices)
    mine = my_chunks(_chunks(slices, s), *task_info(args))
    log.info("%d chunks for this task", len(mine))
    for zs, pairs in mine:
        name = chunk_name(zs)
        out = ties_path(cfg, "chunks", f"chunk_{name}.csv")
        meta = out.with_suffix(".json")
        ident = _chunk_identity(cfg, zs, pairs, plan, values.thumbs)
        if out.exists() and meta.exists() and not args.overwrite and json.loads(meta.read_text()) == ident:
            log.info("chunk %s is current, skipping", name)
            continue
        out.unlink(missing_ok=True)
        t0, rows = time.monotonic(), []
        for z1, z2, cross in pairs:
            rows += measure_pair(values, geo, z1, z2, cross, grid, s)
            values.drop_before(z2)
        values.cache.clear()
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(meta, lambda p: Path(p).write_text(json.dumps(ident)))
        atomic_write(out, lambda p: pd.DataFrame(rows, columns=TIE_COLUMNS).to_csv(p, index=False, float_format="%.8g"))
        log.info("chunk %s: %d tie bins over %d slice pairs (%d across a layout change) in %.0f s", name, len(rows),
                 len(pairs), sum(c for _, _, c in pairs), time.monotonic() - t0)
    return 0


def read_ties(cfg, slices=None):
    """The ties of every chunk (DataFrame, TIE_COLUMNS); raises when a chunk is missing or was measured from other
    inputs than this config gives now."""
    from .zrelations import Thumbs
    s = settings_of(cfg)
    slices = load_slices(cfg) if slices is None else slices
    _, plan = geometry(cfg)
    thumbs = Thumbs(cfg)
    parts, bad = [], []
    for zs, pairs in _chunks(slices, s):
        name = chunk_name(zs)
        path = ties_path(cfg, "chunks", f"chunk_{name}.csv")
        meta = path.with_suffix(".json")
        if (not path.exists() or not meta.exists()
                or json.loads(meta.read_text()) != _chunk_identity(cfg, zs, pairs, plan, thumbs)):
            bad.append(name)
            continue
        parts.append(pd.read_csv(path, dtype={"tile1": str, "tile2": str}))
    if bad:
        raise RuntimeError(f"{len(bad)} patchsolve tie chunks missing or measured from other inputs (first: {bad[0]}): "
                           "run 'patchsolve run'")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=TIE_COLUMNS)


# ----- the block-tridiagonal solve -------------------------------------------------------------------------------

def normal_terms(n, ia, ib, w, r):
    """(rows, cols, values, rhs) of the normal equations of residuals w (x[ia] - x[ib] - r)."""
    w2 = np.asarray(w, float) ** 2
    rows = np.r_[ia, ib, ia, ib]
    cols = np.r_[ia, ib, ib, ia]
    vals = np.r_[w2, w2, -w2, -w2]
    rhs = np.bincount(ia, w2 * r, minlength=n) - np.bincount(ib, w2 * r, minlength=n)
    return rows, cols, vals, rhs


def block_solve(N, rhs, bounds, groups=None, group_weight=0.0):
    """x with N x = rhs, N symmetric positive definite (CSR, no duplicate entries) whose nonzeros link only indices
    within one block [bounds[i], bounds[i + 1]) or in neighbouring blocks.

    groups: per block the list of (start, stop) local index ranges whose rows get ``group_weight`` / (stop - start)
    added to every entry of their dense square (a pull on the group's mean, which the sparse matrix does not hold).
    Block elimination along the blocks (block Thomas algorithm), one dense Cholesky factor per block."""
    N = N.tocsr()
    N.sum_duplicates()
    nb = len(bounds) - 1
    indptr, indices, data = N.indptr, N.indices, N.data
    factors, uppers = [], []
    y = np.array(rhs, float)
    prev = None
    for i in range(nb):
        r0, r1 = int(bounds[i]), int(bounds[i + 1])
        k = r1 - r0
        lo, hi = indptr[r0], indptr[r1]
        rr = np.repeat(np.arange(k), np.diff(indptr[r0:r1 + 1]))
        cc, vv = indices[lo:hi], data[lo:hi]
        D = np.zeros((k, k))
        inside = (cc >= r0) & (cc < r1)
        D[rr[inside], cc[inside] - r0] = vv[inside]
        r2 = int(bounds[i + 2]) if i + 1 < nb else r1
        rm = int(bounds[i - 1]) if i > 0 else r0
        up = (cc >= r1) & (cc < r2)
        if not np.all(inside | up | ((cc >= rm) & (cc < r0))):
            raise ValueError(f"block_solve: rows of block {i} link blocks other than its neighbours")
        if i + 1 < nb:
            uppers.append(coo_matrix((vv[up], (rr[up], cc[up] - r1)), shape=(k, r2 - r1)).tocsr())
        if groups is not None and group_weight:
            for g0, g1 in groups[i]:
                D[g0:g1, g0:g1] += group_weight / (g1 - g0)
        if prev is not None:
            F, E, y_prev = prev
            Z = scipy.linalg.cho_solve(F, E.toarray(), check_finite=False)
            D -= E.T @ Z
            y[r0:r1] -= E.T @ scipy.linalg.cho_solve(F, y_prev, check_finite=False)
        F = scipy.linalg.cho_factor(D, lower=True, overwrite_a=True, check_finite=False)
        factors.append(F)
        prev = (F, uppers[i], y[r0:r1]) if i + 1 < nb else None
    x = np.empty_like(y)
    r0, r1 = int(bounds[nb - 1]), int(bounds[nb])
    x[r0:r1] = scipy.linalg.cho_solve(factors[-1], y[r0:r1], check_finite=False)
    for i in range(nb - 2, -1, -1):
        r0, r1, r2 = int(bounds[i]), int(bounds[i + 1]), int(bounds[i + 2])
        x[r0:r1] = scipy.linalg.cho_solve(factors[i], y[r0:r1] - uppers[i] @ x[r1:r2], check_finite=False)
    return x


def neighbour_pairs(n_tiles, grid):
    """(p, q) node pairs of 4-neighbour patches within each of n_tiles consecutive tile slices."""
    P = grid * grid
    nb = patchgrid._neighbours(grid)
    pairs = (np.arange(n_tiles)[:, None, None] * P + nb[None]).reshape(-1, 2)
    return pairs[:, 0], pairs[:, 1]


def solve_patches(n_nodes, P, bounds, rel, smooth_w, lam_level, lam_shape, R):
    """(G, C) per node from relations ``rel`` (dict of arrays a, b, gain, offset, centre, w, wg), smoothness weight
    smooth_w between 4-neighbour patches, and pulls lam_level (each tile slice's mean, P consecutive nodes) and
    lam_shape (each node's deviation from it) towards G = 1, C = 0. bounds: node index where each slice starts."""
    grid = int(round(math.sqrt(P)))
    n_tiles = n_nodes // P
    sp, sq = neighbour_pairs(n_tiles, grid)
    a, b = rel["a"], rel["b"]
    gain, off, m = rel["gain"], rel["offset"], rel["centre"]
    groups = [[(j * P, (j + 1) * P) for j in range((bounds[i + 1] - bounds[i]) // P)] for i in range(len(bounds) - 1)]
    # lam_shape^2 sum (x - t)^2 + (lam_level^2 - lam_shape^2) P (mean x - mean t)^2: the per-node pull, and for the
    # mean the rest of its own pull (a dense P x P term per tile slice, added in block_solve)
    extra = lam_level ** 2 - lam_shape ** 2

    def stage(w, r, s_rhs, target):
        n = n_nodes
        r1 = normal_terms(n, a, b, w, r)
        r2 = normal_terms(n, sp, sq, np.full(len(sp), smooth_w), s_rhs)
        diag = np.arange(n)
        rows = np.r_[r1[0], r2[0], diag]
        cols = np.r_[r1[1], r2[1], diag]
        vals = np.r_[r1[2], r2[2], np.full(n, lam_shape ** 2)]
        N = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        tsum = target.reshape(-1, P).sum(axis=1)
        prior_rhs = lam_shape ** 2 * target + np.repeat(extra / P * tsum, P)
        return block_solve(N, r1[3] + r2[3] + prior_rhs, bounds, groups, extra)

    lg = stage(rel["wg"], -np.log(gain), np.zeros(len(sp)), np.zeros(n_nodes))
    G = np.exp(lg)
    r_off = G[b] * m - G[a] * (gain * m + off)
    O = stage(rel["w"], r_off, -R * (G[sp] - G[sq]), R * (1.0 - G))
    return G, O - R + R * G


def check_solution(G, C, R, max_log_gain=1.0):
    """Raise when the solve came out non-finite or far off any plausible map (a gain off by more than e^1, or a
    change at R larger than R): with pulls towards no change that are too weak the overall level of a long run is
    left to rounding (35h, prior and shape_prior 1e-4: mismatches of 1e16)."""
    lg = np.log(np.where(G > 0, G, np.nan))
    if not (np.isfinite(lg).all() and np.isfinite(C).all()) or np.abs(lg).max() > max_log_gain \
            or np.abs(C).max() > abs(R):
        raise RuntimeError("patchsolve: the solve is numerically unstable (gains or offsets non-finite or far off): "
                           "patchsolve.prior and shape_prior are too small for a run this long (35h: 1e-3 works, "
                           "1e-4 does not)")


def mismatch(rel, G, C, R):
    """Common-scale mismatch of every relation at its centre, c_a - c_b (raw units)."""
    a, b, gain, off, m = rel["a"], rel["b"], rel["gain"], rel["offset"], rel["centre"]
    ua = gain * m + off
    return G[a] * (ua - R) + C[a] - (G[b] * (m - R) + C[b])


# ----- solve ------------------------------------------------------------------------------------------------------

def _gain_weight(cnr, cfg):
    p = deep_merge(patchgrid.DEFAULTS, {"patchgrid": cfg.get("patchgrid") or {}})["patchgrid"]
    cnr = np.asarray(cnr, float)
    gw = np.minimum(1.0, cnr / patchgrid.GAIN_CNR) ** float(p["gain_power"])
    gw[~(cnr >= float(p["gain_cnr_min"]))] = 0.0
    return gw


def build(cfg, slices=None, ties=None):
    """(nodes, bounds, rel, info): the nodes (DataFrame z, tile, segment, one row per tile slice; node = row x P + p),
    the node index where each slice starts, the relations (dict of arrays, kinds 0 in-slice, 1 along z, 2 across a
    layout change) on u with their weights, and R."""
    s = settings_of(cfg)
    grid = int(cfg["overlaps"]["patch_grid"])
    P = grid * grid
    slices = load_slices(cfg) if slices is None else slices
    nodes = slices[["z", "tile", "segment", "height", "width"]].sort_values(["z", "tile"]).reset_index(drop=True)
    index = pd.Series(np.arange(len(nodes)), index=pd.MultiIndex.from_frame(nodes[["z", "tile"]]))
    starts = np.flatnonzero(np.r_[True, nodes["z"].to_numpy()[1:] != nodes["z"].to_numpy()[:-1]])
    bounds = np.r_[starts, len(nodes)] * P

    def node(z, t, p):
        i = index.reindex(pd.MultiIndex.from_arrays([np.asarray(z, int), np.asarray(t, str)])).to_numpy()
        return np.where(np.isfinite(i), np.nan_to_num(i) * P + np.asarray(p, int), np.nan)

    bins = patchgrid.read_bins(cfg, slices)
    shapes, R = patchgrid.load(cfg)
    if R is not None:
        bins = patchgrid.shape_corrected(bins, shapes, R)
    else:
        R = float(np.median(bins["centre"]))
    ties = read_ties(cfg, slices) if ties is None else ties
    parts = [pd.DataFrame({"a": node(bins["z"], bins["a"], bins["pa"]), "b": node(bins["z"], bins["b"], bins["pb"]),
                           "gain": bins["gain"], "offset": bins["offset"], "centre": bins["centre"], "n": bins["n"],
                           "cnr": bins["cnr"], "tissue": 1.0, "kind": 0})]
    if len(ties):
        parts.append(pd.DataFrame({"a": node(ties["z2"], ties["tile2"], ties["p2"]),
                                   "b": node(ties["z1"], ties["tile1"], ties["p1"]), "gain": ties["gain"],
                                   "offset": ties["offset"], "centre": ties["centre"], "n": ties["n"], "cnr": ties["cnr"],
                                   "tissue": ties["tissue"], "kind": np.where(ties["cross"].astype(bool), 2, 1)}))
    r = pd.concat(parts, ignore_index=True)
    ok = (r[["a", "b"]].notna().all(axis=1) & np.isfinite(r[["gain", "offset", "centre", "n"]].to_numpy(float)).all(axis=1)
          & (r["gain"] > 0) & (r["n"] > 0))
    r = r[ok].reset_index(drop=True)
    w = np.sqrt(r["n"].to_numpy(float))
    kind = r["kind"].to_numpy()
    zt = kind > 0
    w_ref = float(np.median(w[~zt])) if (~zt).any() else 1.0
    if zt.any():
        nz = r["n"].to_numpy(float)
        share = r["tissue"].to_numpy(float) + float(s["resin_weight"]) * (1.0 - r["tissue"].to_numpy(float))
        w[zt] = (float(s["z_weight"]) * w_ref * np.sqrt(nz[zt] / np.median(nz[zt])) * share[zt]
                 * np.where(kind[zt] == 2, float(s["cross_weight"]), 1.0))
    rel = {"a": r["a"].to_numpy(int), "b": r["b"].to_numpy(int), "gain": r["gain"].to_numpy(float),
           "offset": r["offset"].to_numpy(float), "centre": r["centre"].to_numpy(float), "w": w,
           "wg": w * _gain_weight(r["cnr"], cfg), "kind": kind}
    info = {"R": float(R), "w_ref": w_ref, "grid": grid, "relations": {k: int((kind == i).sum()) for i, k in
                                                                       enumerate(("in_slice", "along_z", "cross_layout"))}}
    return nodes, bounds, rel, info


def solve(cfg):
    """Solve and write the maps; returns the tile levels (DataFrame z, tile, g, o)."""
    check_settings(cfg)
    s = settings_of(cfg)
    t0 = time.monotonic()
    nodes, bounds, rel, info = build(cfg)
    grid, R, w_ref = info["grid"], info["R"], info["w_ref"]
    P = grid * grid
    n = len(nodes) * P
    wz = float(s["z_weight"]) * w_ref
    log.info("%d tile slices x %d patches over %d slices; relations: %s; R %.0f", len(nodes), P, len(bounds) - 1,
             info["relations"], R)
    t1 = time.monotonic()
    G, C = solve_patches(n, P, bounds, rel, float(s["smooth"]) * w_ref, float(s["prior"]) * wz,
                         float(s["shape_prior"]) * wz, R)
    t_solve = time.monotonic() - t1
    check_solution(G, C, R)
    before = mismatch(rel, np.ones(n), np.zeros(n), R)
    after = mismatch(rel, G, C, R)
    closure = {k: {"before": round(float(robust_sd(before[rel["kind"] == i])), 2) if (rel["kind"] == i).any() else None,
                   "after": round(float(robust_sd(after[rel["kind"] == i])), 2) if (rel["kind"] == i).any() else None}
               for i, k in enumerate(("in_slice", "along_z", "cross_layout"))}
    log.info("solved in %.0f s; mismatch at the relations' centres (robust SD, raw units) %s", t_solve, closure)
    maps = compose(cfg, nodes, G.reshape(-1, grid, grid), C.reshape(-1, grid, grid), R)
    out = out_path(cfg, "maps.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out, lambda f: np.savez(f, z=nodes["z"].to_numpy(int), tile=nodes["tile"].to_numpy(str),
                                         sg=maps["sg"], sc=maps["sc"], g=maps["g"], o=maps["o"], R=np.float64(R),
                                         grid=np.int64(grid)))
    import resource
    meta = {"settings": s, **info, "slices": int(len(bounds) - 1), "tile_slices": int(len(nodes)),
            "shading": shading.digest(cfg), "patchgrid": patchgrid.digest(cfg),
            "patches": patchgrid._file_digest(step_path(cfg, "overlaps", "patches.csv")),
            "closure_robust_sd_raw": closure, "solve_seconds": round(t_solve, 1),
            "total_seconds": round(time.monotonic() - t0, 1),
            "max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30 if sys.platform == "darwin"
                                                                                       else 1 << 20), 2)}
    atomic_write(out.with_name("solve.json"), lambda f: Path(f).write_text(json.dumps(meta, indent=1)))
    levels = nodes[["z", "tile"]].assign(g=maps["g"], o=maps["o"])
    plot(nodes, maps, R, qc_path(cfg, _qc_name(cfg)))
    log.info("maps of %d tile slices written to %s (%.0f s in all, max RSS %.1f GB)", len(nodes), out,
             meta["total_seconds"], meta["max_rss_gb"])
    return levels


def compose(cfg, nodes, G, C, R):
    """The solved maps (G, C per node on u) composed with the patchgrid shapes into shapes on the flat-fielded raw
    and tile levels: {sg, sc (N, grid, grid), g, o (N)} with c = g u' + o, u' = sg (v - R) + R + sc."""
    shapes, R0 = patchgrid.load(cfg)
    grid = G.shape[1]
    if R0 is not None and abs(R0 - R) > 1e-6:
        raise ValueError(f"patchgrid's R {R0} differs from the solve's {R}")
    sg0, sc0 = np.ones_like(G), np.zeros_like(C)
    for i, (seg, tile) in enumerate(zip(nodes["segment"], nodes["tile"])):
        sh = shapes.get((int(seg), tile))
        if sh is not None:
            sg0[i], sc0[i] = sh
    Gt, Ct = G * sg0, G * sc0 + C                     # c = Gt (v - R) + R + Ct on the flat-fielded raw v
    gbar = Gt.mean(axis=(1, 2))
    cbar = Ct.mean(axis=(1, 2))
    return {"sg": Gt / gbar[:, None, None], "sc": (Ct - cbar[:, None, None]) / gbar[:, None, None],
            "g": gbar, "o": R * (1.0 - gbar) + cbar}


# ----- reading the solution ------------------------------------------------------------------------------------

class Maps:
    """The per-(z, tile) shapes of a solution, looked up like patchgrid's {(segment, tile): (sg, sc)}."""

    def __init__(self, path):
        with np.load(path) as f:
            self.z, self.tile = f["z"].astype(int), f["tile"].astype(str)
            self.sg, self.sc, self.g, self.o = f["sg"], f["sc"], f["g"], f["o"]
            self.R, self.grid = float(f["R"]), int(f["grid"])
        self.index = {(int(z), str(t)): i for i, (z, t) in enumerate(zip(self.z, self.tile))}

    def get(self, key, default=None):
        i = self.index.get((int(key[0]), str(key[1])))
        return default if i is None else (self.sg[i], self.sc[i])

    def __contains__(self, key):
        return (int(key[0]), str(key[1])) in self.index

    def __len__(self):
        return len(self.index)

    def levels(self):
        return pd.DataFrame({"z": self.z, "tile": self.tile, "g": self.g, "o": self.o})


def _maps_file(cfg):
    path = out_path(cfg, "maps.npz")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: patchsolve.enabled needs the patchsolve step (run, solve)")
    return path


def load(cfg):
    """(Maps, R) of this config's solution, or ({}, None) when patchsolve is off."""
    if not enabled(cfg):
        return {}, None
    m = Maps(_maps_file(cfg))
    return m, m.R


def tile_levels(cfg):
    """(z, tile, g, o) of every tile slice: its gain and offset onto the common scale."""
    return Maps(_maps_file(cfg)).levels()


def digest(cfg):
    """Identifies the solution in use (render's plan, refstats' chunks); None when patchsolve is off."""
    if not enabled(cfg):
        return None
    path = out_path(cfg, "maps.npz")
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"


def inslice_relations(cfg):
    """The overlaps' patch bins carried to the values the solution's shapes give (as intensity.inslice_relations):
    z, a, b, gain, offset, n, gw, centre."""
    maps, R = load(cfg)
    bins = patchgrid.read_bins(cfg)
    bins = patchgrid.shape_corrected(bins, maps, R, key="z")
    bins["gw"] = _gain_weight(bins["cnr"], cfg)
    return bins[["z", "a", "b", "gain", "offset", "n", "gw", "centre"]].reset_index(drop=True)


# ----- QC -------------------------------------------------------------------------------------------------------

def plot(nodes, maps, R, path, every=5):
    """The slice-wide change at R (median over a slice's tiles of g R + o - R) and, per tile, the spread of its
    within-tile map at R (max - min of sc, raw units) along z."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .preview import TILE_COLORS
    d = nodes[["z", "tile", "segment"]].assign(at_r=maps["g"] * R + maps["o"] - R,
                                              spread=np.ptp(maps["sc"].reshape(len(nodes), -1), axis=1))
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 7), layout="constrained")
    level = d.groupby("z")["at_r"].median()
    axes[0].plot(level.index, level.to_numpy(), lw=0.6, color="black")
    axes[0].set_ylabel("slice-wide change at R (raw)")
    zs = np.unique(d["z"])[::max(1, int(every))]
    sub = d[d["z"].isin(zs)]
    for i, (tile, g) in enumerate(sub.groupby("tile")):
        axes[1].plot(g["z"], g["spread"], lw=0.5, color=TILE_COLORS[i % 8], label=tile)
    axes[1].set_ylabel("within-tile map at R: max - min (raw)")
    axes[1].set_xlabel("z")
    axes[1].legend(fontsize=7, ncol=3, loc="upper left")
    for z in d.loc[d["segment"].ne(d["segment"].shift()) & (d.index > 0), "z"]:
        for ax in axes:
            ax.axvline(z, color="0.7", lw=0.6)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(f"Patch solve: tile levels and within-tile maps per slice (R = {R:.0f}; grey lines: layout changes)")
    atomic_write(path, lambda p: fig.savefig(p, dpi=90))
    plt.close(fig)


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("command", choices=["run", "solve"])
    args = p.parse_args(argv)
    cfg = setup(args, DEFAULTS)
    if not enabled(cfg):
        log.error("patchsolve.enabled is false: nothing to do")
        return 1
    if args.command == "run":
        return run(cfg, args)
    solve(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
