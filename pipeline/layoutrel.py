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

Use (with ``enabled``): ``patchgrid.load`` returns the composed shapes (and ``patchgrid.digest`` identifies them),
so zrelations, intensity, refstats and render apply them as they apply the per-segment shapes. zrelations and
refstats must be measured anew (their digests include the relations; give them their own ``output``). Off by
default: with ``enabled: false`` nothing changes in any digest.

A step of its own after patchgrid (``python -m pipeline.layoutrel --config C``; run_pipeline.sh runs it when
``enabled``). Writes work/layoutrel[/<output>]/relations.npz (per tile of every later segment: segment, tile, G, C on
the tile's patchgrid-corrected values, c = G (u - R) + R + C; R; grid), bins.csv (the measured bins, carried),
relations.json (settings, inputs, per change the bins and how well the map matches them) and
qc/layoutrel[_<output>].png.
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

from . import patchgrid, patchsolve, shading
from .cli import atomic_write, base_parser, setup
from .config import deep_merge, get, qc_path, step_path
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
    },
}

MEASURE_KEYS = ("pairs", "min_pairs", "reject")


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
    for key in ("min_pairs", "reject", "smooth"):
        if not float(s[key]) > 0:
            raise ValueError(f"layoutrel.{key} must be positive")
    if not float(s["pull"]) >= 0:
        raise ValueError("layoutrel.pull must be 0 or more")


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
    bins = measure(cfg, slices, pairs_by_change)
    in_slice = in_slice_bins(cfg, slices, {z for pl in pairs_by_change.values() for p in pl for z in p})
    tiles_of = {int(z): sorted(g["tile"]) for z, g in slices.groupby("z")}
    used = dict(base_shapes)            # the shapes in use so far: each later segment's composed once solved
    relations, report, carried_all = {}, [], []
    for z1c, z2c, seg1, seg2 in chs:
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
        log.info("change at z %d (segment %d -> %d): %d bins on %d of %d patches; mismatch at the centres (robust "
                 "SD, raw) %.0f -> %.0f, median %.0f -> %.0f", z2c, seg1, seg2, len(cb), rec["patches_with_data"],
                 len(rec["tiles"]) * grid * grid, *rec["mismatch_robust_sd_raw"].values(),
                 *rec["mismatch_median_raw"].values())
    write(cfg, relations, R, grid)
    out = out_path(cfg)
    out.mkdir(parents=True, exist_ok=True)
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
