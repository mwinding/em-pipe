"""Layout relation: at every tile layout change, an 8 x 8 brightness map per tile of the new layout that brings it
onto the old layout's values, measured between the last slice before the change and the first after it and applied
to every slice of the new layout, chained through the changes.

After render's ``OcellarCrossZIntensityCorrection`` (saalfeldlab/render, ``newsolver`` branch,
render-ws-java-client .../intensityadjust/OcellarCrossZIntensityCorrection.java, Feb 2023, with the matcher it calls,
.../intensityadjust/intensity/IntensityMatcher.java and RansacRegressionReduceFilter.java of the same commit; read
4 Dec 2026, no code taken: render is GPL-2.0). Written there for one FIB-SEM volume whose layout changed from four
tiles to one at one z: the overlap of the last four-tile layer (pz) and the first one-tile layer (qz = pz + 1) is
rendered from the already intensity-corrected stack, the two renderings are treated as two tiles of render's
in-layer intensity matcher (8 x 8 cells each, an affine map per cell; pixel pairs at the same place, a RANSAC line
per pair of cells reduced to two matches at the ends of its inliers; neighbouring cells of a tile tied as strongly
as a cell pair; each map pulled 1 % towards a translation and 1 % towards no change, ``lambda1`` and ``lambda2``),
q's maps relative to p's (p^-1 q per cell) taken as one filter, and that filter set on every tile of every layer
from qz to the stack's end. The call that writes it to the tiles is commented out in the committed ``main``
("uncomment to actually apply"), which reads as: run once, then left so it would not run again.

Here (35h: the layout changes at 828, 3279, 12529, 13771, 15378; each a new segment with its own flat-field and
within-tile shapes, which leave brightness steps of 9-12 greys median over 64 nm boxes at 3279 and 12529):
- the two slices are the last selected slice of a segment and the first of the next (``pairs``: 1, render's single
  pair; k: also the k - 1 pairs further out on both sides, pooled), each on the values render corrects a tile to
  (flat-field and within-tile shape; for the earlier slice its own segment's relation too, so the relations chain),
  with each slice's tiles balanced within the slice from their overlaps (intensity's per-slice solve, as render's
  stack was corrected layer by layer): the "already corrected" layers;
- pixel pairs at the same place of the aligned volume from the preview thumbnails (128 nm), every tile of the new
  layout against every tile of the old one it overlaps, binned by the patch (patchgrid's 8 x 8) they fall in on each
  side, a robust line per bin: the cross-layout ties of ``patchsolve`` (``patchsolve.measure_pair``);
- the old slice is held fixed (render solves both and keeps p^-1 q; the old side here is several tiles whose patches
  do not line up with the new ones, so there is no single p per new patch). With p and q free and the same
  smoothness and pulls on both, p^-1 q is exactly the map fitted to q alone with half the smoothness and half the
  pulls (in the least-squares limit), so those are halved: ``smooth`` 0.5 of a patch's data, ``pull`` 0.01 of a
  patch's relations (gain: twice, render's lambda1 and lambda2);
- each patch's data weigh as one render cell pair in all (its bins' weights are their shares of its pixel pairs);
  gains first (as logs, a bin's gain weighted by its contrast to noise as in patchgrid, so plain resin pins the
  brightness and not the gain, as render's two matches at the ends of a narrow resin range do), then the change at
  R given the gains, each bin matched at its own centre;
- the map on the new tile is composed with the tile position's patchgrid shape and scaled to mean gain 1 and mean
  change 0 per tile, as patchgrid's shapes are: render has no window after the relation, em-pipe sets every slice's
  window from its neuropil (the lab standard: its median and width). A level the relation set for a whole slice
  would come from one slice pair, with that pair's own slice-to-slice jump in it, and the windows would set it again
  from hundreds of slices; the tiles' levels relative to each other are set again by intensity's balance from the
  overlaps, which see what the relation changed between the tiles. What the relation adds is the brightness pattern
  within and across the new tiles, matched to the old layout at the change.

``grid``: the above is ``tile`` (the cells are each new tile's patches). On 35h's 2x2 layouts the maps fitted per tile
did not agree where the tiles overlap, which doubled the seams (dev/2026-12_layout_relation). ``field`` is render's
geometry: the cells lie on the intersection of the two slices' bounds (each slice's tiles' footprints together,
clipped by ``margin_px`` at the left and top as render clips it), 8 x 8 of them, and each slice is made into one
image there at the thumbnails' scale (every place from the tile whose edges are farthest, as em-pipe's render cuts
between tiles), on its corrected values as above. Then as render's matcher: per cell a RANSAC line through the pixel
pairs (render's RansacRegressionReduceFilter: 1000 tries, inliers within 0.1 of the 0-1 range, at least 10 and 10 %,
refitted dropping pairs beyond 3 x the median error) reduced to two matches at its lowest and highest inlier; both
images' maps free and solved together (``solve_field``), neighbours tied by two matches at 0 and 1 as strongly as a
cell pair (``neighbour`` 1), each map pulled 1 % towards a translation and 1 % towards no change (``lambda1``,
``lambda2``); the relation q then the inverse of p per cell, a map on the field. render works on 8-bit images (0-1):
here the old image's p0.5-p99.5 is taken as 0-1. Every new tile takes its part of that one map: the map at its patch
centres (bilinear between the cell centres, held beyond them), so two tiles get the same values where they overlap;
then composed and scaled as above. ``pairs`` must be 1.

Use (with ``enabled``): ``patchgrid.load`` returns the composed shapes (and ``patchgrid.digest`` identifies them),
so zrelations, intensity, refstats and render apply them as they apply the per-segment shapes. zrelations and
refstats must be measured anew (their digests include the relations; give them their own ``output``). Off by
default: with ``enabled: false`` nothing changes in any digest.

A step of its own after patchgrid (``python -m pipeline.layoutrel --config C``; run_pipeline.sh runs it when
``enabled``). Writes work/layoutrel[/<output>]/relations.npz (per tile of every later segment: segment, tile, G, C on
the tile's patchgrid-corrected values, c = G (u - R) + R + C; R; grid), bins.csv (the measured bins, carried; with
grid field the cells' lines), relations.json (settings, inputs, per change the bins and how well the map matches
them), with grid field fields.npz (per change the box and the field map's G, C) and qc/layoutrel[_<output>].png.
"""

import copy
import hashlib
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import patchgrid, patchsolve, shading, transforms
from .cli import atomic_write, base_parser, setup
from .config import deep_merge, get, qc_path, step_path
from .preview import thumb_to_tile
from .slices import load_slices
from .stats import robust_sd

log = logging.getLogger(__name__)

DEFAULTS = {
    "layoutrel": {
        # true: an 8 x 8 map per tile of every later tile layout, from the slices either side of each layout change,
        # composed with the patchgrid shapes (this step); zrelations, intensity, refstats and render apply them
        "enabled": False,
        "output": None,           # a variant's name: work/layoutrel/<output>/
        # slice pairs per layout change: 1, render's (the last slice before it with the first after) | k: also the
        # pairs k - 1 slices further out on both sides (the last but i with the first but i), pooled
        "pairs": 1,
        "min_pairs": 500,         # thumbnail pixel pairs a bin (patch of the old tile, patch of the new) needs
        "reject": 3.0,            # pairs further than this many robust sigmas off a bin's line are dropped
        # neighbouring patches of a new tile equal, relative to one patch's data: render ties neighbouring cells as
        # strongly as a cell pair, on both sides; with the old side fixed that is half on the relation
        "smooth": 0.5,
        # pull of every patch towards no change, relative to all its relations (render's lambda 0.01, halved as
        # smooth; the gain is pulled twice as hard, towards a translation and towards no change)
        "pull": 0.005,
        # where the 8 x 8 cells lie: tile, on each new tile (its patchgrid patches, each map fitted on its own: the
        # maps of two new tiles can differ where they overlap) | field, render's: on the intersection of the two
        # slices' bounds, one map for the whole field that every new tile takes its part of (pairs must be 1;
        # smooth and pull are not used, render's own weights below are)
        "grid": "tile",
        # grid field, as render: the intersection clipped by this many aligned px at its left and top
        # (overlapClipMarginPixels 200), neighbouring cells tied as strongly as a cell pair, each cell's map pulled
        # lambda1 towards a translation and lambda2 towards no change (AffineIntensityCorrectionStrategy, 0.01 each)
        "margin_px": 200,
        "neighbour": 1.0,
        "lambda1": 0.01,
        "lambda2": 0.01,
        # grid field: the line through a cell's RANSAC inliers: ols, render's (least squares of the new slice on the
        # old) | rma, the reduced major axis. Two slices 8 nm apart differ by more than noise, which biases least
        # squares' gain low (35h, 128 nm thumbnails: relation gains 1.2-1.7 at 3279 and 12529 where ~1 is right)
        "line": "ols",
    },
}

MEASURE_KEYS = ("pairs", "min_pairs", "reject")
GRIDS = ("tile", "field")


def settings_of(cfg):
    return {**DEFAULTS["layoutrel"], **(cfg.get("layoutrel") or {})}


def enabled(cfg):
    return bool(get(cfg, "layoutrel.enabled", False))


def check_settings(cfg):
    """Raise ValueError when layoutrel is on with settings it does not work with."""
    if not enabled(cfg):
        return
    if not get(cfg, "patchgrid.enabled", False):
        raise ValueError("layoutrel.enabled needs patchgrid.enabled: the relations are composed with its shapes (and "
                         "its R)")
    if not int(get(cfg, "overlaps.patch_grid", 0) or 0) > 0:
        raise ValueError("layoutrel.enabled needs overlaps.patch_grid > 0 (the patch grid of the maps and the "
                         "in-slice patch bins)")
    for other in ("patchsolve", "kfshading"):
        if get(cfg, f"{other}.enabled", False):
            raise ValueError(f"layoutrel.enabled and {other}.enabled cannot both be on (both change the per-segment "
                             "shapes)")
    s = settings_of(cfg)
    if not int(s["pairs"]) >= 1:
        raise ValueError("layoutrel.pairs must be at least 1")
    for key in ("min_pairs", "reject", "smooth", "neighbour"):
        if not float(s[key]) > 0:
            raise ValueError(f"layoutrel.{key} must be positive")
    for key in ("pull", "margin_px"):
        if not float(s[key]) >= 0:
            raise ValueError(f"layoutrel.{key} must be 0 or more")
    if s["line"] not in ("ols", "rma"):
        raise ValueError(f"layoutrel.line must be ols or rma, not {s['line']!r}")
    for key in ("lambda1", "lambda2"):
        if not 0 <= float(s[key]) < 1:
            raise ValueError(f"layoutrel.{key} must be at least 0 and below 1")
    if s["grid"] not in GRIDS:
        raise ValueError(f"layoutrel.grid must be one of {GRIDS}, not {s['grid']!r}")
    if s["grid"] == "field" and int(s["pairs"]) != 1:
        raise ValueError("layoutrel.grid: field takes one slice pair per change (render's): set layoutrel.pairs: 1")


def out_path(cfg, *parts):
    """work/layoutrel[/<output>]/<parts>: this config's relations."""
    out = settings_of(cfg)["output"]
    return step_path(cfg, "layoutrel", *([str(out)] if out else []), *parts)


def _qc_name(cfg):
    out = settings_of(cfg)["output"]
    return f"layoutrel_{out}.png" if out else "layoutrel.png"


def base_cfg(cfg):
    """The config with layoutrel off: the values before any relation (what the step measures on)."""
    c = copy.deepcopy(cfg)
    c.setdefault("layoutrel", {})["enabled"] = False
    return c


# ----- the layout changes and their slice pairs --------------------------------------------------------------

def changes(slices):
    """[(z1, z2, seg1, seg2)]: every segment change, the last selected slice before it and the first after."""
    per_z = slices.drop_duplicates("z").sort_values("z")
    zs, seg = per_z["z"].to_numpy(), per_z["segment"].to_numpy()
    return [(int(zs[i]), int(zs[i + 1]), int(seg[i]), int(seg[i + 1])) for i in range(len(zs) - 1)
            if seg[i] != seg[i + 1]]


def pair_list(slices, change, pairs):
    """[(z1, z2)] for a change: (last, first), then (last but i, first but i) for i < pairs, within the two
    segments' selected slices."""
    z1, z2, s1, s2 = change
    per_z = slices.drop_duplicates("z")
    before = sorted(int(z) for z in per_z.loc[per_z["segment"] == s1, "z"] if z <= z1)
    after = sorted(int(z) for z in per_z.loc[per_z["segment"] == s2, "z"] if z >= z2)
    return [(before[-1 - i], after[i]) for i in range(min(int(pairs), len(before), len(after)))]


# ----- the corrected values: shapes in use, in-slice levels, carrying the bins ---------------------------------

def compose(base, G, C):
    """(sg, sc): the shape (sg0, sc0) on the flat-fielded raw followed by the map c = G (u - R) + R + C on its
    values, as one shape scaled to mean 1 and 0 (patchgrid's convention: the tile's mean level is left to the
    tile balance)."""
    sg0, sc0 = base
    Gt, Ct = G * sg0, G * sc0 + C
    g = Gt.mean()
    return Gt / g, (Ct - Ct.mean()) / g


def to_base(bins, side, base, used, R):
    """(A, B) per bin: the values in use on a side (``used`` shapes) from its base values (``base`` shapes), u_used
    = A u_base + B, at each bin's mean position on that side (columns tile<side>, x<side>, y<side>, h<side>,
    w<side>, seg<side>)."""
    A, B = np.ones(len(bins)), np.zeros(len(bins))
    if not len(bins):
        return A, B
    for (seg, tile), idx in bins.groupby([f"seg{side}", f"tile{side}"]).indices.items():
        u = used.get((int(seg), tile))
        if u is None:
            continue
        b = base.get((int(seg), tile)) or patchgrid.identity(u[0].shape[0])
        sub = bins.iloc[idx]
        x, y = sub[f"x{side}"].to_numpy(float), sub[f"y{side}"].to_numpy(float)
        h, w = sub[f"h{side}"].to_numpy(float), sub[f"w{side}"].to_numpy(float)
        sg0, sc0 = patchgrid.at_points(b[0], x, y, h, w), patchgrid.at_points(b[1], x, y, h, w)
        sg1, sc1 = patchgrid.at_points(u[0], x, y, h, w), patchgrid.at_points(u[1], x, y, h, w)
        A[idx] = sg1 / sg0
        B[idx] = R + sc1 - A[idx] * (R + sc0)
    return A, B


def inslice_levels(bins_z, shapes, R, cfg):
    """{tile: (g, o)}: one slice's tiles balanced within the slice from the overlaps' patch bins (patchgrid's
    read_bins rows of that slice, carried to the values the ``shapes`` give), intensity's per-slice solve (mean
    gain 1, mean offset 0); tiles outside the largest linked set are left out."""
    from . import intensity
    if bins_z is None or not len(bins_z):
        return {}
    p = deep_merge(patchgrid.DEFAULTS, {"patchgrid": cfg.get("patchgrid") or {}})["patchgrid"]
    b = patchgrid.shape_corrected(bins_z, shapes, R)
    b["gw"] = patchgrid.bin_weights(b, p["gain_power"], p["gain_cnr_min"])[1]
    rels = [(r.a, r.b, r.gain, r.offset, r.n, r.gw, r.centre) for r in b.itertuples()]
    return intensity.solve(intensity.connected(rels)) if rels else {}


def carry(bins, a1, b1, a2, b2):
    """The bins' relations u2 ~ gain u1 + offset (centre: the median u1) carried to c1 = a1 u1 + b1 and c2 = a2 u2 +
    b2 (arrays per bin): a copy with gain, offset and centre on c."""
    out = bins.copy()
    g, o, m = (bins[k].to_numpy(float) for k in ("gain", "offset", "centre"))
    g2 = a2 * g / a1
    out["gain"] = g2
    out["offset"] = a2 * o + b2 - g2 * b1
    out["centre"] = a1 * m + b1
    return out


# ----- the map of the new tiles ----------------------------------------------------------------------------------

def _gain_weight(cnr, cfg):
    return patchsolve._gain_weight(cnr, cfg)


def solve_maps(bins, tiles, grid, R, smooth, pull, gw, group=None):
    """{tile: (G, C)} ((grid, grid) arrays) with c1 = G (c2 - R) + R + C on every new tile, from bins (columns
    tile2, p2, gain, offset, centre, n: c2 ~ gain c1 + offset, matched at centre in c1) and their gain weights gw.

    Least squares, gains first (log G + log gain = 0 per bin), then C given G (G (gain m + offset - R) + R + C = m at
    the bin's centre m): every patch's bins weigh 1 in all (each by its share of the patch's pixel pairs), the gain's
    rows also by gw; 4-neighbour patches of a tile equal with weight ``smooth``; every patch pulled towards no change
    (log G = 0, C = 0) with ``pull`` x (1 + its number of neighbours) x (2 for the gain, 1 for C), i.e. relative to
    everything that holds it. Weights as in a weighted least squares (rows scaled by their square roots).
    group: per bin the slice pair it was measured on (0, 1, ...; None: one pair); pairs after the first get a gain
    and change of their own for the whole slice, so pooled pairs agree on the pattern, not on the slices' levels."""
    import scipy.linalg
    P = grid * grid
    k = {t: i for i, t in enumerate(tiles)}
    nb = patchgrid._neighbours(grid)
    n_nodes = len(tiles) * P
    keep = bins["tile2"].isin(k)
    bins = bins[keep]
    node = bins["tile2"].map(k).to_numpy() * P + bins["p2"].to_numpy(int)
    n = bins["n"].to_numpy(float)
    share = n / np.bincount(node, n, minlength=n_nodes)[node]
    gain, off, m = (bins[c].to_numpy(float) for c in ("gain", "offset", "centre"))
    gw = np.asarray(gw, float)[keep.to_numpy()]
    pairs = (np.arange(len(tiles))[:, None, None] * P + nb[None]).reshape(-1, 2)
    degree = np.bincount(pairs.ravel(), minlength=n_nodes)
    # pooled slice pairs: every pair after the first gets a gain and a change of its own, shared by all its bins
    # (each slice's tiles are balanced to their own mean, so two pairs differ by a level for the whole slice)
    grp = np.zeros(len(node), int) if group is None else np.asarray(group, int)[keep.to_numpy()]
    extra = int(grp.max()) if len(grp) else 0

    def stage(w_data, rhs_data, w_pull):
        rows = len(node) + len(pairs) + n_nodes
        A = np.zeros((rows, n_nodes + extra))
        b = np.zeros(rows)
        sw = np.sqrt(w_data)
        A[np.arange(len(node)), node] = sw
        own = grp > 0
        A[np.flatnonzero(own), n_nodes + grp[own] - 1] = sw[own]
        b[:len(node)] = sw * rhs_data
        r = len(node) + np.arange(len(pairs))
        A[r, pairs[:, 0]] = math.sqrt(smooth)
        A[r, pairs[:, 1]] = -math.sqrt(smooth)
        r0 = len(node) + len(pairs)
        A[r0 + np.arange(n_nodes), np.arange(n_nodes)] = np.sqrt(w_pull)
        x = scipy.linalg.lstsq(A, b, lapack_driver="gelsy", check_finite=False)[0]
        return x[:n_nodes], np.r_[0.0, x[n_nodes:]][grp]

    lg, lg_pair = stage(share * gw, -np.log(gain), 2.0 * pull * (1 + degree))
    G = np.exp(lg)
    # given the gains (each bin's with its pair's): c1 = G g_i (c2 - R) + R + C + C_i
    Gb = G[node] * np.exp(lg_pair)
    C, _ = stage(share, m - R - Gb * (gain * m + off - R), pull * (1 + degree))
    return {t: (G[i * P:(i + 1) * P].reshape(grid, grid), C[i * P:(i + 1) * P].reshape(grid, grid))
            for t, i in k.items()}


def mismatch(bins, maps, R, grid):
    """Per bin: the map's c1 at the bin's data minus its centre, G (gain m + offset - R) + R + C - m (raw units);
    with maps None, before any map (identity)."""
    gain, off, m = (bins[c].to_numpy(float) for c in ("gain", "offset", "centre"))
    if maps is None:
        return gain * m + off - m
    G = np.array([maps[t][0].ravel()[p] if t in maps else 1.0 for t, p in zip(bins["tile2"], bins["p2"])])
    C = np.array([maps[t][1].ravel()[p] if t in maps else 0.0 for t, p in zip(bins["tile2"], bins["p2"])])
    return G * (gain * m + off - R) + R + C - m


# ----- the step ----------------------------------------------------------------------------------------------------

def measure(cfg, slices, pairs_by_change):
    """The bins (DataFrame) of every slice pair: patchsolve's cross-layout ties (every new tile against every old
    tile it overlaps, by aligned position, on the base values), with the change (its first slice after), each bin's
    mean positions and the tile sizes and segments of both sides."""
    s = settings_of(cfg)
    base = base_cfg(cfg)
    grid = int(cfg["overlaps"]["patch_grid"])
    geo, _ = patchsolve.geometry(base)
    values = patchsolve.Values(base, slices)
    recs = {(int(r["z"]), r["tile"]): r for r in slices.to_dict("records")}
    rows = []
    for change, plist in pairs_by_change.items():
        for z1, z2 in plist:
            got = patchsolve.measure_pair(values, geo, z1, z2, True, grid, {"min_pairs": s["min_pairs"],
                                                                         "reject": s["reject"]})
            rows += [{"change": change, **r} for r in got]
            values.cache.clear()
            log.info("change at z %d: slices %d / %d, %d bins", change, z1, z2, len(got))
    bins = pd.DataFrame(rows)
    if bins.empty:
        return bins
    for side, (zc, tc) in (("1", ("z1", "tile1")), ("2", ("z2", "tile2"))):
        info = [recs[(int(z), t)] for z, t in zip(bins[zc], bins[tc])]
        bins[f"seg{side}"] = [int(r["segment"]) for r in info]
        bins[f"h{side}"] = [int(r["height"]) for r in info]
        bins[f"w{side}"] = [int(r["width"]) for r in info]
    return bins


def inputs(cfg, slices, pairs_by_change):
    """What the relations depend on (recorded; ``digest`` hashes the result instead)."""
    base = base_cfg(cfg)
    s = settings_of(cfg)
    return {"settings": s, "grid": int(cfg["overlaps"]["patch_grid"]), "shading": shading.digest(base),
            "patchgrid": patchgrid.digest(base),
            "patches": patchgrid._file_digest(step_path(cfg, "overlaps", "patches.csv")),
            "pairs": {str(c): [list(p) for p in pl] for c, pl in pairs_by_change.items()}}


def relate(cfg, bins, pairs, tiles2, seg2, used, base_shapes, R, in_slice):
    """One layout change's relation: ({tile: (G, C)} on each new tile's base values u, c1 = G (u - R) + R + C; the
    bins carried to c1 and c2 with the mismatch before and after; a record for relations.json), or None without
    bins. bins: ``measure``'s rows of the change's slice ``pairs`` [(z1, z2), ...]; used / base_shapes: the shapes
    in use (the earlier segment's with its own relation composed in) and patchgrid's; in_slice: {z: the overlaps'
    patch bins of that slice} (patchgrid.read_bins rows)."""
    s = settings_of(cfg)
    grid = int(cfg["overlaps"]["patch_grid"])
    parts = []
    for i, (z1, z2) in enumerate(pairs):
        b = bins[(bins["z1"] == z1) & (bins["z2"] == z2)] if len(bins) else bins
        if b.empty:
            continue
        lv1 = inslice_levels(in_slice.get(z1), used, R, cfg)
        lv2 = inslice_levels(in_slice.get(z2), base_shapes, R, cfg)
        A1, B1 = to_base(b, "1", base_shapes, used, R)
        g1 = np.array([lv1.get(t, (1.0, 0.0))[0] for t in b["tile1"]])
        o1 = np.array([lv1.get(t, (1.0, 0.0))[1] for t in b["tile1"]])
        g2 = np.array([lv2.get(t, (1.0, 0.0))[0] for t in b["tile2"]])
        o2 = np.array([lv2.get(t, (1.0, 0.0))[1] for t in b["tile2"]])
        missing = sorted({t for t in b["tile1"] if t not in lv1} | {t for t in b["tile2"] if t not in lv2})
        if missing:
            log.warning("slices %d / %d: no in-slice level for tiles %s (left as they are)", z1, z2, missing)
        c = carry(b, g1 * A1, g1 * B1 + o1, g2, o2)
        c["lv2_g"], c["lv2_o"], c["pair"] = g2, o2, i
        parts.append(c)
    if not parts:
        return None
    cb = pd.concat(parts, ignore_index=True)
    gw = _gain_weight(cb["cnr"], cfg)
    # pairs numbered by the ones that gave bins (the first of them is the reference)
    cb["pair"] = pd.factorize(cb["pair"], sort=True)[0]
    maps = solve_maps(cb, tiles2, grid, R, float(s["smooth"]), float(s["pull"]), gw, group=cb["pair"])
    cb["before"], cb["after"] = mismatch(cb, None, R, grid), mismatch(cb, maps, R, grid)
    # on the new tile's base values u: c1 = G (g u + o - R) + R + C (its in-slice level at the first slice after the
    # change; scaled out again in the composed shape, as every tile level is)
    z2 = pairs[0][1]
    lv2 = inslice_levels(in_slice.get(z2), base_shapes, R, cfg)
    rel = {}
    for t, (G, C) in maps.items():
        g, o = lv2.get(t, (1.0, 0.0))
        rel[t] = (G * g, G * (g * R + o - R) + C)
    applied = {t: compose(base_shapes.get((seg2, t)) or patchgrid.identity(grid), *rel[t])[1]
               - (base_shapes.get((seg2, t)) or patchgrid.identity(grid))[1] for t in rel}
    rec = {"pairs": [list(p) for p in pairs], "bins": int(len(cb)), "tiles": list(tiles2),
           "patches_with_data": int(len(set(zip(cb["tile2"], cb["p2"])))),
           "mismatch_robust_sd_raw": {"before": round(float(robust_sd(cb["before"])), 1),
                                      "after": round(float(robust_sd(cb["after"])), 1)},
           "mismatch_median_raw": {"before": round(float(np.median(cb["before"])), 1),
                                   "after": round(float(np.median(cb["after"])), 1)},
           "change_at_R_raw": {t: [round(float(np.min(C)), 1), round(float(np.max(C)), 1)]
                               for t, (G, C) in maps.items()},
           "gain": {t: [round(float(np.min(G)), 4), round(float(np.max(G)), 4)] for t, (G, C) in maps.items()},
           "applied_shape_change_raw": {t: [round(float(v.min()), 1), round(float(v.max()), 1)]
                                        for t, v in applied.items()}}
    return rel, cb, rec


def in_slice_bins(cfg, slices, zs):
    """{z: the overlaps' patch bins of slice z} for the slices zs (patchgrid.read_bins rows)."""
    b = patchgrid.read_bins(cfg, slices)
    return {int(z): g for z, g in b[b["z"].isin(set(zs))].groupby("z")}


# ----- grid field: render's cells on the intersection of the two slices' bounds ------------------------------------

FIELD_CELLS = 8          # render's AdjustBlock.DEFAULT_NUM_COEFFICIENTS


class Field:
    """What the field grid reads once: the thumbnails (on the base values), the tile transforms and the slice rows."""

    def __init__(self, cfg, slices):
        from .zrelations import Thumbs
        base = base_cfg(cfg)
        self.thumbs = Thumbs(base)
        self.geo, _ = patchsolve.geometry(base)
        self.recs = {(int(r["z"]), r["tile"]): r for r in slices.to_dict("records")}
        self.tiles_of = {int(z): sorted(g["tile"]) for z, g in slices.groupby("z")}

    def tiles(self, z):
        return [t for t in self.tiles_of.get(int(z), []) if self.thumbs.has(z, t) and (z, t) in self.geo]

    def corrected(self, z, tile, shapes, R, level):
        """(c, valid): the tile slice's thumbnail on the values the ``shapes`` give, times its in-slice level
        (g, o), and where its 8-bit thumbnail is not clipped."""
        from .zrelations import _seed, dithered, u_fields
        r = self.recs[(z, tile)]
        t8 = self.thumbs.raw8(z, tile)
        row = self.thumbs.rows.loc[(z, tile)]
        v = dithered(t8, float(row["p0_5"]), float(row["p99_5"]), _seed(z, tile))
        f = u_fields((int(r["segment"]), tile), (int(r["height"]), int(r["width"])), t8.shape, self.thumbs.fields,
                     shapes, R)
        u = v if f is None else f[0] * v + f[1]
        g, o = level
        return (g * u + o).astype(np.float32), (t8 >= patchsolve.VALID[0]) & (t8 <= patchsolve.VALID[1])

    def footprint(self, z, tile):
        r = self.recs[(z, tile)]
        return transforms.bbox(self.geo[(z, tile)], int(r["width"]), int(r["height"]))

    def thumb_to_aligned(self, z, tile):
        r = self.recs[(z, tile)]
        t8 = self.thumbs.raw8(z, tile)
        T = transforms.compose(self.geo[(z, tile)], thumb_to_tile(t8.shape, (int(r["height"]), int(r["width"]))))
        return T, t8.shape


def layer_bounds(field, z):
    """(x0, y0, x1, y1) of a slice: the union of its tiles' footprints in the aligned volume (render's layer
    bounds)."""
    boxes = np.array([field.footprint(z, t) for t in field.tiles(z)])
    return boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()


def overlap_box(b1, b2, margin):
    """(x0, y0, w, h): the intersection of two bounds, clipped by ``margin`` at its left and top edge when it is
    wider and taller than twice the margin (as render clips it: the origin moves by the margin, the size shrinks by
    it once); None when they do not intersect."""
    x0, y0 = max(b1[0], b2[0]), max(b1[1], b2[1])
    w, h = min(b1[2], b2[2]) - x0, min(b1[3], b2[3]) - y0
    if w <= 0 or h <= 0:
        return None
    if w > 2 * margin:
        x0, w = x0 + margin, w - margin
    if h > 2 * margin:
        y0, h = y0 + margin, h - margin
    return float(x0), float(y0), float(w), float(h)


def composite(field, z, shapes, R, levels, origin, scale, size):
    """(values, valid): the slice as one image on a canvas (aligned px = origin + scale x canvas px), every
    canvas pixel from the tile whose edges are farthest (as render cuts between tiles), on the values the shapes and
    the tiles' in-slice levels give; nearest pixel."""
    import cv2
    H, W = size
    best = np.full((H, W), -np.inf, np.float32)
    val = np.full((H, W), np.nan, np.float32)
    ok = np.zeros((H, W), bool)
    for t in field.tiles(z):
        c, valid = field.corrected(z, t, shapes, R, levels.get(t, (1.0, 0.0)))
        r = field.recs[(z, t)]
        h, w = int(r["height"]), int(r["width"])
        A, tshape = field.thumb_to_aligned(z, t)
        Tt = thumb_to_tile(tshape, (h, w))
        xt = Tt[0, 0] * np.arange(tshape[1]) + Tt[0, 2]
        yt = Tt[1, 1] * np.arange(tshape[0]) + Tt[1, 2]
        score = (np.minimum(yt + 0.5, h - 0.5 - yt)[:, None] + np.minimum(xt + 0.5, w - 0.5 - xt)[None, :])
        M = A.copy()
        M[:, 2] -= origin
        M /= scale
        warp = lambda a: cv2.warpAffine(np.ascontiguousarray(a), M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
        cov = warp(np.ones(tshape, np.float32)) > 0.5
        sw = warp(score.astype(np.float32))
        better = cov & (sw > best)
        best[better] = sw[better]
        val[better] = warp(c)[better]
        ok[better] = warp(valid.astype(np.float32))[better] > 0.5
    return val, ok


RANSAC = {"iterations": 1000, "epsilon": 0.1, "min_ratio": 0.1, "min_inliers": 10}   # render's filter's settings


def _ols(x, y):
    """(gain, offset): least squares of y on x (render's AffineModel1D fit)."""
    g, o = np.polyfit(x, y, 1)
    return float(g), float(o)


def ransac_line(x, y, span, rng, iterations=1000, epsilon=0.1, min_ratio=0.1, min_inliers=10, line="ols"):
    """render's RansacRegressionReduceFilter on one cell's pixel pairs (x old, y new): lines through two random
    pairs, the one with most pairs within epsilon x span of it, then (``line`` ols, render's) least squares of y on x
    through those inliers, refitted as mpicbg's filter drops pairs beyond 3 x the median error; or (``line`` rma) the
    robust reduced major axis through every pair not far off RANSAC's line. (gain, offset, inlier mask) or None when
    fewer than min_inliers or min_ratio of the pairs agree. (render's values are 8-bit, 0-1; span is the c-scale
    range taken as 0-1.) Least squares of y on x is biased low when x has differences of its own: between two
    different slices the pixels differ by more than noise (the tissue moved on by 8 nm)."""
    n = len(x)
    if n < max(2, min_inliers):
        return None
    tol = epsilon * span
    i = rng.integers(0, n, size=(iterations, 2))
    dx = x[i[:, 1]] - x[i[:, 0]]
    ok = np.abs(dx) > 1e-9
    i, dx = i[ok], dx[ok]
    if not len(i):
        return None
    a = (y[i[:, 1]] - y[i[:, 0]]) / dx
    b = y[i[:, 0]] - a * x[i[:, 0]]
    best, best_n = None, -1
    sub = rng.choice(n, size=min(n, 4000), replace=False)        # count on a sample, the winner on all
    for k in np.argsort(-np.array([np.count_nonzero(np.abs(y[sub] - (aa * x[sub] + bb)) <= tol)
                                   for aa, bb in zip(a, b)]))[:20]:
        m = np.count_nonzero(np.abs(y - (a[k] * x + b[k])) <= tol)
        if m > best_n:
            best, best_n = k, m
    inl = np.abs(y - (a[best] * x + b[best])) <= tol
    if inl.sum() < min_inliers or inl.mean() < min_ratio:
        return None
    if line == "rma":
        # RANSAC's band (0.1 of the range) cuts into the spread of pairs that differ on both sides, which would bias
        # any line through it; so only what lies far off RANSAC's line (beyond 3 robust sigmas of all residuals) is
        # dropped, then em-pipe's robust reduced major axis (overlaps.fit_relation, 3 robust sigmas)
        from . import overlaps
        r = y - (a[best] * x + b[best])
        keep = np.abs(r - np.median(r)) <= 3.0 * max(float(robust_sd(r)), 1e-6)
        rel = overlaps.fit_relation(y[keep], x[keep], 3.0, min_pixels=max(2, min_inliers))
        if rel is None:
            return None
        gain, offset = rel[0], rel[1]
        r2 = y - (gain * x + offset)
        inl = keep & (np.abs(r2 - np.median(r2[keep])) <= 3.0 * max(float(robust_sd(r2[keep])), 1e-6))
        return float(gain), float(offset), inl
    # then as mpicbg's filter (maxTrust 3): refit and drop pairs further than 3 x the median error, until none goes
    for _ in range(20):
        gain, offset = _ols(x[inl], y[inl])
        err = np.abs(y - (gain * x + offset))
        keep = inl & (err <= 3.0 * np.median(err[inl]))
        if keep.sum() == inl.sum() or keep.sum() < min_inliers:
            break
        inl = keep
    gain, offset = _ols(x[inl], y[inl])
    return float(gain), float(offset), inl


def field_bins(field, z1, z2, used, base_shapes, R, lv1, lv2, margin, min_pairs, line="ols"):
    """The two slices as one image each on their bounds' intersection, cut into FIELD_CELLS x FIELD_CELLS cells, a
    line per cell as render's filter fits it (``ransac_line``): (cells DataFrame: cell, gain, offset (c2 ~ gain c1 +
    offset), centre (the inliers' median c1), lo, hi (their lowest and highest c1: render's two matches), n
    (inliers), n_total, rms; box (x0, y0, w, h, aligned px); the old image's p0.5 and p99.5 inside the box, taken as
    render's 0-1). Cells with fewer than min_pairs pixel pairs are left out."""
    b1, b2 = layer_bounds(field, z1), layer_bounds(field, z2)
    box = overlap_box(b1, b2, margin)
    if box is None:
        return None, None, None
    scale = float(np.median([field.recs[(z, t)]["width"] / field.thumbs.raw8(z, t).shape[1]
                             for z in (z1, z2) for t in field.tiles(z)]))
    origin = np.array([min(b1[0], b2[0]), min(b1[1], b2[1])])
    size = (int(np.ceil((max(b1[3], b2[3]) - origin[1]) / scale)) + 1,
            int(np.ceil((max(b1[2], b2[2]) - origin[0]) / scale)) + 1)
    c1, ok1 = composite(field, z1, used, R, lv1, origin, scale, size)
    c2, ok2 = composite(field, z2, base_shapes, R, lv2, origin, scale, size)
    jj, ii = np.meshgrid(np.arange(size[1]), np.arange(size[0]))
    xa, ya = origin[0] + scale * jj, origin[1] + scale * ii           # aligned position of each canvas pixel
    x0, y0, w, h = box
    inside = (xa >= x0) & (xa < x0 + w) & (ya >= y0) & (ya < y0 + h) & ok1 & ok2
    cx = np.clip(np.floor((xa[inside] - x0) / w * FIELD_CELLS), 0, FIELD_CELLS - 1).astype(int)
    cy = np.clip(np.floor((ya[inside] - y0) / h * FIELD_CELLS), 0, FIELD_CELLS - 1).astype(int)
    cell = cy * FIELD_CELLS + cx
    v1, v2 = c1[inside].astype(np.float64), c2[inside].astype(np.float64)
    if not v1.size:
        return None, None, None
    scale01 = tuple(float(q) for q in np.percentile(v1, [0.5, 99.5]))
    rng = np.random.default_rng(int(z2))
    rows = []
    for k in range(FIELD_CELLS * FIELD_CELLS):
        sel = cell == k
        if sel.sum() < min_pairs:
            continue
        x, y = v1[sel], v2[sel]
        got = ransac_line(x, y, scale01[1] - scale01[0], rng, line=line, **RANSAC)
        if got is None:
            continue
        gain, offset, inl = got
        rms = float(np.sqrt(np.mean((y[inl] - gain * x[inl] - offset) ** 2)))
        rows.append({"cell": k, "gain": gain, "offset": offset, "centre": float(np.median(x[inl])),
                     "lo": float(x[inl].min()), "hi": float(x[inl].max()), "n": int(inl.sum()),
                     "n_total": int(sel.sum()), "rms": rms})
    return pd.DataFrame(rows), box, scale01


def solve_field(cells, neighbour, lambda1, lambda2, s0, s1):
    """(a, b, has) (FIELD_CELLS^2 arrays): the relation per cell, x1 = a x2 + b on [0, 1] values x = (c - s0) /
    (s1 - s0) (render works on 8-bit images, 0-255 as 0-1; here the old image's p0.5-p99.5), and which cells had
    data. ``field_to_c`` turns it into G, C on the c scale.

    render's matcher on two coinciding images: an affine map (a x + b) per cell of each image, p (old) and q (new);
    per cell with data two matches, p(x) = q(f(x)) at the low and the high end of the cell's range (f: the cell's
    line, weight 1 each); 4-neighbour cells of each image tied by two matches at 0 and 1 (weight ``neighbour``
    each); each map pulled towards a translation (its a to 1, lambda1) and towards no change (a to 1, b to 0,
    lambda2), each pull lambda / (1 - lambda) of the cell's total match weight (the fixed point of render's
    interpolated models: (1 - lambda) fit + lambda regulariser). All solved at once (least squares); the relation
    is q followed by the inverse of p, per cell."""
    import scipy.linalg
    n = FIELD_CELLS * FIELD_CELLS
    nb = patchgrid._neighbours(FIELD_CELLS)
    span = max(float(s1 - s0), 1e-6)
    has = np.zeros(n, bool)
    A, b, w = [], [], []
    idx = {"aP": 0, "bP": n, "aQ": 2 * n, "bQ": 3 * n}

    def row(coefs, rhs, weight):
        r = np.zeros(4 * n)
        for k, v in coefs:
            r[k] += v
        A.append(r)
        b.append(rhs)
        w.append(weight)

    for c in cells.itertuples():
        i = int(c.cell)
        has[i] = True
        for c1 in (c.lo, c.hi):
            x = (c1 - s0) / span
            y = (c.gain * c1 + c.offset - s0) / span
            row([(idx["aP"] + i, x), (idx["bP"] + i, 1.0), (idx["aQ"] + i, -y), (idx["bQ"] + i, -1.0)], 0.0, 1.0)
    for side in ("P", "Q"):
        a0, b0 = idx["a" + side], idx["b" + side]
        for i, j in nb:
            row([(b0 + i, 1.0), (b0 + j, -1.0)], 0.0, neighbour)                                      # at 0
            row([(a0 + i, 1.0), (b0 + i, 1.0), (a0 + j, -1.0), (b0 + j, -1.0)], 0.0, neighbour)      # at 1
    degree = np.bincount(nb.ravel(), minlength=n)
    total = 2.0 * has + 2.0 * neighbour * degree
    for side in ("P", "Q"):
        a0, b0 = idx["a" + side], idx["b" + side]
        for i in range(n):
            w2 = lambda2 / (1.0 - lambda2) * total[i]
            w1 = lambda1 / (1.0 - lambda1) * total[i]
            row([(a0 + i, 1.0)], 1.0, w1 + w2)
            row([(b0 + i, 1.0)], 0.0, w2)
    sw = np.sqrt(np.asarray(w, float))
    x = scipy.linalg.lstsq(np.asarray(A) * sw[:, None], np.asarray(b) * sw, lapack_driver="gelsy",
                           check_finite=False)[0]
    aP, bP, aQ, bQ = (x[k * n:(k + 1) * n] for k in range(4))
    return aQ / aP, (bQ - bP) / aP, has


def field_to_c(a, b0, s0, s1, R):
    """(G, C): the relation x1 = a x2 + b0 on [0, 1] values as c1 = G (c2 - R) + R + C on the c scale."""
    span = float(s1 - s0)
    G = np.asarray(a, float)
    C = G * (R - s0) + s0 + span * np.asarray(b0, float) - R
    return G, C


def field_on_tile(G, C, box, T, tile_shape, grid):
    """The field map (FIELD_CELLS^2, bilinear between cell centres over the box, held beyond them) at the patch
    centres of a tile (grid x grid) placed by T (tile px -> aligned): ((grid, grid) G, C)."""
    h, w = tile_shape
    xs = (np.arange(grid) + 0.5) * w / grid - 0.5
    ys = (np.arange(grid) + 0.5) * h / grid - 0.5
    X, Y = np.meshgrid(xs, ys)
    p = transforms.apply(T, np.c_[X.ravel(), Y.ravel()])
    x0, y0, bw, bh = box
    Gf, Cf = G.reshape(FIELD_CELLS, FIELD_CELLS), C.reshape(FIELD_CELLS, FIELD_CELLS)
    gx, gy = p[:, 0] - x0, p[:, 1] - y0
    return (patchgrid.at_points(Gf, gx, gy, bh, bw).reshape(grid, grid),
            patchgrid.at_points(Cf, gx, gy, bh, bw).reshape(grid, grid))


def relate_field(cfg, field, z1, z2, seg2, used, base_shapes, R, in_slice):
    """One layout change's relation on render's grid: ({tile: (G, C)} on each new tile's base values, the field
    record (box, cells, maps), a record for relations.json), or None when the slices do not overlap."""
    s = settings_of(cfg)
    grid = int(cfg["overlaps"]["patch_grid"])
    lv1 = inslice_levels(in_slice.get(z1), used, R, cfg)
    lv2 = inslice_levels(in_slice.get(z2), base_shapes, R, cfg)
    cells, box, scale01 = field_bins(field, z1, z2, used, base_shapes, R, lv1, lv2, float(s["margin_px"]),
                                     int(s["min_pairs"]), str(s["line"]))
    if cells is None or cells.empty:
        return None
    s0, s1 = scale01
    a, b0, has = solve_field(cells, float(s["neighbour"]), float(s["lambda1"]), float(s["lambda2"]), s0, s1)
    G, C = field_to_c(a, b0, s0, s1, R)
    m = cells["centre"].to_numpy(float)
    f = cells["gain"].to_numpy(float) * m + cells["offset"].to_numpy(float)
    k = cells["cell"].to_numpy(int)
    cells = cells.assign(before=f - m, after=G[k] * (f - R) + R + C[k] - m)
    rel = {}
    for t in field.tiles(z2):
        r = field.recs[(z2, t)]
        Gt, Ct = field_on_tile(G, C, box, field.geo[(z2, t)], (int(r["height"]), int(r["width"])), grid)
        g, o = lv2.get(t, (1.0, 0.0))
        rel[t] = (Gt * g, Gt * (g * R + o - R) + Ct)
    applied = {t: compose(base_shapes.get((seg2, t)) or patchgrid.identity(grid), *rel[t])[1]
               - (base_shapes.get((seg2, t)) or patchgrid.identity(grid))[1] for t in rel}
    rec = {"pairs": [[int(z1), int(z2)]], "grid": "field", "box_aligned_px": [round(v, 1) for v in box],
           "scale_0_1": [round(s0, 1), round(s1, 1)], "cells_with_data": int(has.sum()), "bins": int(len(cells)),
           "tiles": list(rel), "patches_with_data": int(has.sum()),
           "mismatch_robust_sd_raw": {"before": round(float(robust_sd(cells["before"])), 1),
                                      "after": round(float(robust_sd(cells["after"])), 1)},
           "mismatch_median_raw": {"before": round(float(np.median(cells["before"])), 1),
                                   "after": round(float(np.median(cells["after"])), 1)},
           "field_change_at_R_raw": [round(float(C.min()), 1), round(float(C.max()), 1)],
           "field_gain": [round(float(G.min()), 4), round(float(G.max()), 4)],
           "applied_shape_change_raw": {t: [round(float(v.min()), 1), round(float(v.max()), 1)]
                                        for t, v in applied.items()}}
    return rel, {"box": box, "G": G, "C": C, "has": has, "cells": cells}, rec


def run(cfg):
    """Measure, solve and write the relations; returns {(segment, tile): (G, C)}."""
    check_settings(cfg)
    s = settings_of(cfg)
    grid = int(cfg["overlaps"]["patch_grid"])
    slices = load_slices(cfg)
    base_shapes, R = patchgrid.load(base_cfg(cfg))
    if R is None:
        raise ValueError("layoutrel needs patchgrid's shapes (work/patchgrid/shapes.npz)")
    chs = changes(slices)
    if not chs:
        log.warning("no layout change in the selected slices: nothing to relate")
    pairs_by_change = {c[1]: pair_list(slices, c, s["pairs"]) for c in chs}
    field = s["grid"] == "field"
    bins = None if field else measure(cfg, slices, pairs_by_change)
    fld = Field(cfg, slices) if field else None
    in_slice = in_slice_bins(cfg, slices, {z for pl in pairs_by_change.values() for p in pl for z in p})
    tiles_of = {int(z): sorted(g["tile"]) for z, g in slices.groupby("z")}
    used = dict(base_shapes)            # the shapes in use so far: each later segment's composed once solved
    relations, report, carried_all, fields = {}, [], [], {}
    for z1c, z2c, seg1, seg2 in chs:
        if field:
            got = relate_field(cfg, fld, z1c, z2c, seg2, used, base_shapes, R, in_slice)
            if got is not None:
                rel, fd, rec = got
                fields[z2c] = fd
                got = (rel, fd["cells"].assign(change=z2c), rec)
        else:
            sub = bins[bins["change"] == z2c] if len(bins) else bins
            got = relate(cfg, sub, pairs_by_change[z2c], tiles_of.get(z2c, []), seg2, used, base_shapes, R, in_slice)
        if got is None:
            log.warning("change at z %d: no bins: the tiles of segment %d keep their shapes", z2c, seg2)
            continue
        rel, cb, rec = got
        for t, (Gu, Cu) in rel.items():
            relations[(seg2, t)] = (Gu, Cu)
            used[(seg2, t)] = compose(base_shapes.get((seg2, t)) or patchgrid.identity(grid), Gu, Cu)
        rec = {"change": z2c, "segments": [seg1, seg2], **rec}
        report.append(rec)
        carried_all.append(cb)
        log.info("change at z %d (segment %d -> %d): %d bins on %d of %d %s; mismatch at the centres (robust SD, "
                 "raw) %.0f -> %.0f, median %.0f -> %.0f", z2c, seg1, seg2, len(cb), rec["patches_with_data"],
                 FIELD_CELLS ** 2 if field else len(rec["tiles"]) * grid * grid,
                 "field cells" if field else "patches", *rec["mismatch_robust_sd_raw"].values(),
                 *rec["mismatch_median_raw"].values())
    write(cfg, relations, R, grid)
    out = out_path(cfg)
    out.mkdir(parents=True, exist_ok=True)
    if fields:
        keys = sorted(fields)
        atomic_write(out / "fields.npz", lambda f: np.savez(
            f, change=np.array(keys, int), box=np.array([fields[k]["box"] for k in keys], float),
            G=np.array([fields[k]["G"].reshape(FIELD_CELLS, FIELD_CELLS) for k in keys]),
            C=np.array([fields[k]["C"].reshape(FIELD_CELLS, FIELD_CELLS) for k in keys]),
            has=np.array([fields[k]["has"].reshape(FIELD_CELLS, FIELD_CELLS) for k in keys]), R=np.float64(R)))
    if carried_all:
        atomic_write(out / "bins.csv", lambda p: pd.concat(carried_all, ignore_index=True).to_csv(
            p, index=False, float_format="%.8g"))
    meta = {**inputs(cfg, slices, pairs_by_change), "R": R, "changes": report}
    atomic_write(out / "relations.json", lambda p: Path(p).write_text(json.dumps(meta, indent=1)))
    plot(relations, base_shapes, used, slices, report, R, qc_path(cfg, _qc_name(cfg)))
    return relations


def write(cfg, relations, R, grid):
    keys = sorted(relations)
    path = out_path(cfg, "relations.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    G = np.array([relations[k][0] for k in keys], float).reshape(-1, grid, grid)
    C = np.array([relations[k][1] for k in keys], float).reshape(-1, grid, grid)
    atomic_write(path, lambda f: np.savez(f, segment=np.array([k[0] for k in keys], int),
                                          tile=np.array([k[1] for k in keys], str), G=G, C=C, R=np.float64(R),
                                          grid=np.int64(grid)))


# ----- reading the relations -------------------------------------------------------------------------------------

def _file(cfg):
    path = out_path(cfg, "relations.npz")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: layoutrel.enabled needs the layoutrel step run first")
    return path


def load(cfg):
    """({(segment, tile): (G, C)}, R) of this config's relations, or ({}, None) when layoutrel is off."""
    if not enabled(cfg):
        return {}, None
    with np.load(_file(cfg)) as f:
        rel = {(int(s), str(t)): (G, C) for s, t, G, C in zip(f["segment"], f["tile"], f["G"], f["C"])}
        return rel, float(f["R"])


def compose_shapes(cfg, shapes, R):
    """patchgrid's {(segment, tile): (sg, sc)} with every later segment's relation composed in (``compose``)."""
    rel, R_rel = load(cfg)
    if not rel:
        return shapes
    if R is None or abs(R_rel - R) > 1e-6:
        raise ValueError(f"the layout relations were solved at R {R_rel}, patchgrid's R is {R}: re-run layoutrel")
    out = dict(shapes)
    for key, (G, C) in rel.items():
        out[key] = compose(shapes.get(key) or patchgrid.identity(G.shape[0]), G, C)
    return out


def digest(cfg):
    """Identifies the relations in use; None when layoutrel is off."""
    if not enabled(cfg):
        return None
    path = out_path(cfg, "relations.npz")
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"


# ----- QC ----------------------------------------------------------------------------------------------------------

def plot(relations, base, used, slices, report, R, path, samples=40):
    """Per layout change: the relation's change at R as solved on the new tiles (raw units), and the change of the
    shape in use at R (the relation composed and scaled to mean 0 per tile), tiles laid out as in the slice."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not report:
        return
    size = slices.groupby(["segment", "tile"])[["height", "width"]].first()
    fig, axes = plt.subplots(len(report), 2, figsize=(8, 3.3 * len(report) + 0.6), squeeze=False, layout="constrained")
    cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="0.85")
    im = None
    for row, rec in zip(axes, report):
        seg = rec["segments"][1]
        tiles = [t for t in rec["tiles"] if (seg, t) in relations]
        if not tiles:
            continue
        rc = {t: tuple(int(v) for v in t.split("-")) for t in tiles}
        nr, nc = max(r for r, _ in rc.values()) + 1, max(c for _, c in rc.values()) + 1
        gap = 2
        mos = [np.full((nr * (samples + gap), nc * (samples + gap)), np.nan) for _ in range(2)]
        for t in tiles:
            h, w = size.loc[(seg, t)] if (seg, t) in size.index else (1000, 1000)
            ys, xs = (np.linspace(0, n - 1, samples) for n in (h, w))
            r, c = rc[t]
            win = (slice(r * (samples + gap), r * (samples + gap) + samples),
                   slice(c * (samples + gap), c * (samples + gap) + samples))
            mos[0][win] = patchgrid.on_grid(relations[(seg, t)][1], ys, xs, h, w)
            b = base.get((seg, t)) or patchgrid.identity(relations[(seg, t)][1].shape[0])
            mos[1][win] = patchgrid.on_grid(used[(seg, t)][1] - b[1], ys, xs, h, w)
        lim = max(300.0, float(np.nanmax(np.abs(mos[1]))))
        for ax, m, title in zip(row, mos, ("relation: change at R (raw)", "applied: shape change at R (raw)")):
            im = ax.imshow(m, cmap=cmap, vmin=-lim, vmax=lim)
            ax.set_title(f"z {rec['change']} (segment {rec['segments'][0]} -> {seg}): {title}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(im, ax=row.tolist(), shrink=0.8, label="raw")
    fig.suptitle(f"Layout relations per change (R = {R:.0f}; tiles as in the slice, unrotated)", fontsize=10)
    atomic_write(path, lambda f: fig.savefig(f, dpi=80))
    plt.close(fig)


def main(argv=None):
    from . import intensity, overlaps
    p = base_parser(__doc__.splitlines()[0])
    args = p.parse_args(argv)
    defaults = DEFAULTS
    for d in (patchgrid.DEFAULTS, overlaps.DEFAULTS, intensity.DEFAULTS, shading.DEFAULTS, patchsolve.DEFAULTS):
        defaults = deep_merge(defaults, d)
    cfg = setup(args, defaults)
    if not enabled(cfg):
        log.error("layoutrel.enabled is false: nothing to do")
        return 1
    rel = run(cfg)
    log.info("relations of %d tiles written to %s", len(rel), out_path(cfg, "relations.npz"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
