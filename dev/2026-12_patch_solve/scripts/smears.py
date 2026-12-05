"""Smears: slow brightness and contrast unevenness of a patch-solve volume against the final volume, away from the
tile seams, in plain resin and in tissue, read from both stored volumes at one pyramid scale on the same canvas.
Read-only.

  python smears.py --config FINAL_CONFIG --final NAME --patch PATH --patch-z0 Z0 --boundary Z [--boundary Z ...]
                   [--scale 4] [--xy-z Z,Z,...] --out DIR

NAME: the final volume's folder in the config's output_dir (its render.json gives the canvas, the config's render
plan the tile footprints). PATH: the patch-solve OME-Zarr on the same canvas, its slice 0 the final's slice Z0.
Z: the first slice of a tile layout change.

Planes: the patch volume's plane p at scale k (f = 2^k slices) holds slices Z0 + f p .. Z0 + f p + f - 1; the final
is interpolated linearly along z between its two planes nearest to that plane's centre (exact when Z0 is a multiple
of f). Only planes holding f slices are used. d = patch - final.

Classes per plane, from the mean of both volumes smoothed 2 px: resin greys RESIN_LO-RESIN_HI, tissue
TISSUE_LO-TISSUE_HI. Resin for the measures: eroded --erode-um from everything else and from no data; tissue eroded
1 um; both kept clear of tile overlaps (where two or more tile footprints of the render plan cover the canvas, grown
by --seam-um). The footprints leave out elastic warps (a few px).

Measures, on a CELL_NM grid (masks and masked greys box-averaged; a cell counts when it lies wholly in the class):
- within slices: the class's greys smoothed by a masked Gaussian of --sigma-um, minus the plane's median, for each
  volume in resin and for d in resin and in tissue: p5, p95 and the spread p95 - p5; "band": the same after taking
  off the broad level (smoothed BROAD_UM), i.e. the part between --sigma-um and BROAD_UM. Contrast: the local gain of
  the patch volume against the final, cov(final, patch) / var(final) in the same Gaussian window, in percent off 1.
- along z: at fixed places (every PLACE_CELLS cells) the within-slice deviation (as above, the plane's median taken
  off) band-passed along z: minus its Gaussian smoothing of --z-sigma slices (the low end is the scale's plane, f
  slices); per place the SD over the planes of a zone: near a layout change (plane centre within --near slices of
  it) or away from them; median and p95 over places.
- maps: per place the mean |within-slice deviation| and the z band's SD over the away planes, with the tile
  footprints and 8 x 8 patch grids of the middle plane; the deviation against the distance from the data's edge;
  the radial autocorrelation of d within slices (smoothed --view-sigma-um), to compare its width with the patches.
- views: x-z sections at --xz-y and y-z at --yz-x (fractions of the data's extent in the middle plane), x-y at
  --xy-z; each the final and the patch volume with resin STRETCH stretched over 0-255 and d smoothed --view-sigma-um
  in the section's plane on a diverging scale of +-VIEW_RANGE greys (red: patch brighter); x-y views with the tile
  footprints and patch grids, x-z and y-z with the layout changes marked at the sides.

Writes DIR/planes.csv (per plane), DIR/zones.csv (per zone and measure), DIR/edge.csv, DIR/autocorr.csv,
DIR/profiles.png, DIR/maps.png, DIR/edge_autocorr.png and DIR/views/*.png.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

RESIN_LO, RESIN_HI = 200, 254
TISSUE_LO, TISSUE_HI = 60, 195
CELL_NM = 512           # grid of the measures
PLACE_CELLS = 4         # z series at every 4th cell (2 um)
BROAD_UM = 40
VIEW_RANGE = 10.0
STRETCH = (190, 250)
EDGE_BIN_UM = 5
AC_MAX_UM = 60
BAR, GAP = 40, 6
CENTRE = 128.0          # greys are centred before the moments (float precision)
NO_DATA_RGB = (0, 0, 0)


def z_weights(z0, f):
    """(q0, w): the patch plane p matches (1 - w) final[q0 + p] + w final[q0 + p + 1] (plane centres)."""
    pos = z0 / f
    q0 = math.floor(pos)
    return q0, pos - q0


def disk(r):
    r = max(int(round(r)), 0)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def erode(m, r):
    return cv2.erode(m.astype(np.uint8), disk(r), borderValue=0) > 0 if r >= 0.5 else m


def dilate(m, r):
    return cv2.dilate(m.astype(np.uint8), disk(r)) > 0 if r >= 0.5 else m


def gs(x, sigma):
    return cv2.GaussianBlur(np.asarray(x, np.float64), (0, 0), sigma)


def ratio(num, den, eps=1e-3):
    out = np.full(np.shape(num), np.nan)
    ok = den > eps
    out[ok] = num[ok] / den[ok]
    return out


def msmooth(v, m, sigma):
    """Gaussian smoothing of v over the weights m (masked): G*(v m) / G*m, NaN where G*m < 1e-3."""
    m = np.asarray(m, np.float64)
    return ratio(gs(np.where(m > 0, v, 0) * m, sigma), gs(m, sigma))


def box_mean(img, g):
    """Mean over g x g boxes (the trailing rows and columns that make no whole box left out)."""
    if g == 1:
        return np.asarray(img, np.float64)
    h, w = (img.shape[0] // g) * g, (img.shape[1] // g) * g
    return np.asarray(img[:h, :w], np.float64).reshape(h // g, g, w // g, g).mean(axis=(1, 3))


def z_band(s, sigma):
    """s minus its Gaussian smoothing along axis 0 (sigma in planes) over the finite values; NaN stays NaN."""
    ok = np.isfinite(s)
    num = ndimage.gaussian_filter1d(np.where(ok, s, 0.0), sigma, axis=0, mode="constant")
    den = ndimage.gaussian_filter1d(ok.astype(np.float64), sigma, axis=0, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok & (den > 1e-3), s - num / den, np.nan)


class Moments:
    """Box means of m, a m, b m, a^2 m, a b m on the cell grid (a, b centred), for masked Gaussian statistics."""

    def __init__(self, a, b, m, g):
        mf = m.astype(np.float64)
        ac, bc = a - CENTRE, b - CENTRE
        self.m = box_mean(mf, g)
        self.a = box_mean(ac * mf, g)
        self.b = box_mean(bc * mf, g)
        self.aa = box_mean(ac * ac * mf, g)
        self.ab = box_mean(ac * bc * mf, g)

    def cells(self):
        return self.m >= 0.999

    def smooth(self, sigma):
        """(final, patch) greys smoothed over the class with a Gaussian of sigma cells."""
        w = gs(self.m, sigma)
        return ratio(gs(self.a, sigma), w) + CENTRE, ratio(gs(self.b, sigma), w) + CENTRE

    def gain(self, sigma, min_var=1.0):
        """cov(a, b) / var(a) in a Gaussian window of sigma cells over the class; NaN where var(a) < min_var."""
        w = gs(self.m, sigma)
        ea, eb = ratio(gs(self.a, sigma), w), ratio(gs(self.b, sigma), w)
        var = ratio(gs(self.aa, sigma), w) - ea * ea
        cov = ratio(gs(self.ab, sigma), w) - ea * eb
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(var >= min_var, cov / var, np.nan)


def deviation(v, cells, min_n=50):
    """(v minus its median over cells, NaN off cells; the median), or (all NaN, NaN) with fewer than min_n cells."""
    x = v[cells & np.isfinite(v)]
    if x.size < min_n:
        return np.full(v.shape, np.nan), np.nan
    med = float(np.median(x))
    return np.where(cells, v - med, np.nan), med


def spread(dev):
    x = dev[np.isfinite(dev)]
    if not x.size:
        return np.nan, np.nan, np.nan
    p5, p95 = np.percentile(x, [5, 95])
    return float(p5), float(p95), float(p95 - p5)


def to_stored(XY, frame, f):
    """Aligned points (x, y) -> (row, col) at downsample f of the stored volume."""
    W, H, ox, oy, rot = frame
    j, i = XY[:, 0] - ox, XY[:, 1] - oy
    if rot:
        j, i = W - 1 - j, H - 1 - i
    return np.c_[(i - (f - 1) / 2) / f, (j - (f - 1) / 2) / f]


def tile_shapes(rows, frame, f, grid=8):
    """Per tile: (footprint polygon, patch-grid line segments), as (row, col) at downsample f."""
    from pipeline import transforms
    out = []
    for _, r in rows.iterrows():
        T = transforms.from_row(r)
        w, h = float(r["width"]), float(r["height"])
        corners = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])
        poly = to_stored(transforms.apply(T, corners), frame, f)
        lines = []
        for k in range(1, grid):
            x, y = k * w / grid - 0.5, k * h / grid - 0.5
            lines.append(to_stored(transforms.apply(T, [[x, -0.5], [x, h - 0.5]]), frame, f))
            lines.append(to_stored(transforms.apply(T, [[-0.5, y], [w - 0.5, y]]), frame, f))
        out.append((poly, lines))
    return out


def coverage(shapes, shape):
    """Number of tile footprints covering each pixel."""
    n = np.zeros(shape, np.uint8)
    for poly, _ in shapes:
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [np.round(poly[:, ::-1]).astype(np.int32)], 1)
        n += m
    return n


def radial(img, max_r):
    """Sum of img per integer radius from the (0, 0) lag of an FFT-ordered autocorrelation, radii 0..max_r."""
    h, w = img.shape
    yy = np.minimum(np.arange(h), h - np.arange(h))[:, None]
    xx = np.minimum(np.arange(w), w - np.arange(w))[None, :]
    r = np.rint(np.hypot(yy, xx)).astype(int)
    keep = r <= max_r
    return np.bincount(r[keep], img[keep], minlength=max_r + 1)


def autocorr_sums(x, m, max_r):
    """Radial sums of the masked autocorrelation of x (num) and of the mask (den): their ratio is the covariance."""
    h, w = x.shape
    P = (2 * h, 2 * w)
    fx = np.fft.rfft2(np.where(m, x, 0.0), P)
    fm = np.fft.rfft2(m.astype(np.float64), P)
    num = np.fft.irfft2(fx * np.conj(fx), P)
    den = np.fft.irfft2(fm * np.conj(fm), P)
    return radial(num, max_r), radial(np.rint(den), max_r)


# ---- views -------------------------------------------------------------------------------------------------------

def lut(name="RdBu_r"):
    import matplotlib
    return (matplotlib.colormaps[name](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def grey_rgb(img, valid):
    lo, hi = STRETCH
    g = np.clip((img - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    rgb = np.repeat(g[..., None], 3, axis=2)
    rgb[~valid] = NO_DATA_RGB
    return rgb


def diff_rgb(d, valid, colours):
    idx = np.clip(np.rint((np.nan_to_num(d) + VIEW_RANGE) / (2 * VIEW_RANGE) * 255), 0, 255).astype(np.int32)
    rgb = colours[idx]
    rgb[~valid | ~np.isfinite(d)] = NO_DATA_RGB
    return rgb


def stack_rgb(panels, labels):
    w = max(p.shape[1] for p in panels)
    rows = []
    for p, label in zip(panels, labels):
        bar = np.full((BAR, w, 3), 255, np.uint8)
        cv2.putText(bar, label, (8, BAR - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        img = np.full((p.shape[0], w, 3), 255, np.uint8)
        img[:, :p.shape[1]] = p
        rows += [bar, img, np.full((GAP, w, 3), 255, np.uint8)]
    return np.vstack(rows[:-1])


def mark_rows(rgb, rows, colour=(0, 170, 0), length=40):
    for r in rows:
        if 0 <= r < rgb.shape[0]:
            rgb[max(0, r - 1):r + 2, :length] = colour
            rgb[max(0, r - 1):r + 2, -length:] = colour


def draw_tiles(rgb, shapes, scale=1.0):
    for poly, lines in shapes:
        for a, b in lines:
            cv2.line(rgb, tuple(np.round(a[::-1] * scale).astype(int)), tuple(np.round(b[::-1] * scale).astype(int)),
                     (90, 90, 90), 1, cv2.LINE_AA)
        cv2.polylines(rgb, [np.round(poly[:, ::-1] * scale).astype(np.int32)], True, (0, 0, 0), 2, cv2.LINE_AA)


def section_views(a, b, valid, sigma_px, colours, labels, where):
    d = msmooth(b - a, valid, sigma_px)
    panels = [grey_rgb(a, valid), grey_rgb(b, valid), diff_rgb(d, valid, colours)]
    texts = [f"final, greys {STRETCH[0]}-{STRETCH[1]} stretched   ({where})",
             f"patch solve, greys {STRETCH[0]}-{STRETCH[1]} stretched",
             f"patch solve - final, smoothed {labels['sigma']:g} um: blue -{VIEW_RANGE:g}, white 0, red "
             f"+{VIEW_RANGE:g} greys"]
    return panels, texts, d


# ---- main ----------------------------------------------------------------------------------------------------------

def zone_of(zc, boundaries, near):
    for b in boundaries:
        if abs(zc - b) <= near:
            return f"near_{b}"
    return "away"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="the final volume's config")
    p.add_argument("--final", required=True, help="the final volume's folder name in the config's output_dir")
    p.add_argument("--patch", required=True, help="the patch-solve volume (OME-Zarr path)")
    p.add_argument("--patch-z0", type=int, required=True, help="the final's slice that is the patch volume's slice 0")
    p.add_argument("--boundary", type=int, action="append", default=[], help="first slice of a layout change")
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--sigma-um", type=float, default=5.0)
    p.add_argument("--erode-um", type=float, default=2.0)
    p.add_argument("--seam-um", type=float, default=2.0)
    p.add_argument("--z-sigma", type=float, default=150.0, help="slices")
    p.add_argument("--near", type=float, default=300.0, help="slices")
    p.add_argument("--view-sigma-um", type=float, default=1.0)
    p.add_argument("--xz-y", default="0.03,0.25,0.5,0.75,0.97")
    p.add_argument("--yz-x", default="0.03,0.25,0.5,0.75,0.97")
    p.add_argument("--xy-z", default="")
    p.add_argument("--ac-every", type=int, default=10, help="every n-th away plane for the autocorrelation")
    p.add_argument("--max-planes", type=int, default=0, help="only the first n planes (a quick try)")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # empty places and cells (nan statistics)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pipeline import render, shading
    from pipeline.config import deep_merge, load_config
    from volume_compare import Volume

    cfg = load_config(args.config, step_defaults=deep_merge(render.DEFAULTS, shading.DEFAULTS))
    root = Path(cfg["output_dir"])
    meta = json.loads((root / "work" / "render" / args.final.removesuffix(".zarr").removesuffix(".ome")
                       / "render.json").read_text())
    W, H = meta["canvas_size_xy"]
    ox, oy = meta["origin_xy"]
    frame = (W, H, ox, oy, meta["settings"].get("rotate_deg", 0) == 180)
    fin, pat = Volume(root / args.final), Volume(args.patch)
    if fin.shape(0)[1:] != pat.shape(0)[1:] or fin.shape(0)[1:] != (H, W):
        raise SystemExit(f"canvases differ: final {fin.shape(0)}, patch {pat.shape(0)}, plan {H} x {W}")
    k, z0 = args.scale, args.patch_z0
    f = 2 ** k
    px_um = 8 * f / 1000.0
    P = pat.shape(0)[0] // f
    if args.max_planes:
        P = min(P, args.max_planes)
    q0, w = z_weights(z0, f)
    print(f"scale {k} ({px_um * 1000:g} nm), {P} planes; final planes {q0}.. weighted {1 - w:g} / {w:g}", flush=True)
    B = np.asarray(pat.scale(k)[:P].read().result())
    F = np.asarray(fin.scale(k)[q0:q0 + P + (1 if w > 0 else 0)].read().result())
    print(f"read patch {B.shape}, final {F.shape}", flush=True)
    ny, nx = B.shape[1:]

    def plane(pp):
        a = F[pp].astype(np.float32) if w == 0 else (1 - w) * F[pp].astype(np.float32) + w * F[pp + 1]
        valid = (F[pp] > 0) & (B[pp] > 0)
        if w > 0:
            valid &= F[pp + 1] > 0
        return a, B[pp].astype(np.float32), valid

    plan = render.plan_geometry(cfg)
    plan_z = np.array(sorted(plan["z"].unique()))
    by_z = dict(tuple(plan.groupby("z")))

    def shapes_at(zc):
        i = int(np.clip(np.searchsorted(plan_z, zc), 1, len(plan_z) - 1))
        zz = plan_z[i] if abs(plan_z[i] - zc) < abs(plan_z[i - 1] - zc) else plan_z[i - 1]
        return tile_shapes(by_z[zz], frame, f), int(zz)

    g = max(1, int(round(CELL_NM / (8 * f))))
    cell_um = 8 * f * g / 1000.0
    s5, s40, s1 = args.sigma_um / cell_um, BROAD_UM / cell_um, args.view_sigma_um / cell_um
    r_res, r_seam, r_tis = args.erode_um / px_um, args.seam_um / px_um, 1.0 / px_um
    zc_all = z0 + f * np.arange(P) + (f - 1) / 2
    zones = np.array([zone_of(z, args.boundary, args.near) for z in zc_all])

    gh, gw = ny // g, nx // g
    sub = (slice(0, None, PLACE_CELLS), slice(0, None, PLACE_CELLS))
    sh = (P, len(range(0, gh, PLACE_CELLS)), len(range(0, gw, PLACE_CELLS)))
    series = {n: np.full(sh, np.nan, np.float32) for n in ("res_final", "res_patch", "res_diff", "tis_diff",
                                                           "tis_gain")}
    acc = {n: [np.zeros((gh, gw)), np.zeros((gh, gw))] for n in series}
    edge_bins = int(math.ceil(100 / EDGE_BIN_UM)) + 1
    edge = {n: [np.zeros(edge_bins), np.zeros(edge_bins)] for n in series}
    ac_r = int(AC_MAX_UM / cell_um)
    ac = {n: [np.zeros(ac_r + 1), np.zeros(ac_r + 1)] for n in ("res_diff", "tis_diff")}
    rows = []
    for pp in range(P):
        a, b, valid = plane(pp)
        valid = erode(valid, 2)
        m = cv2.GaussianBlur((a + b) / 2, (0, 0), 2)
        shapes, zz = shapes_at(zc_all[pp])
        seam = dilate(coverage(shapes, (ny, nx)) >= 2, r_seam)
        resin = erode((m >= RESIN_LO) & (m <= RESIN_HI) & valid, r_res) & ~seam
        tissue = erode((m >= TISSUE_LO) & (m <= TISSUE_HI) & valid, r_tis) & ~seam
        R, T = Moments(a, b, resin, g), Moments(a, b, tissue, g)
        cr, ct = R.cells(), T.cells()
        ra5, rb5 = R.smooth(s5)
        ra40, rb40 = R.smooth(s40)
        ta5, tb5 = T.smooth(s5)
        ta40, tb40 = T.smooth(s40)
        gain = (T.gain(s5) - 1) * 100      # tissue only: in plain resin var(final) is mostly rounding noise
        vals = {"res_final": (ra5, cr), "res_patch": (rb5, cr), "res_diff": (rb5 - ra5, cr),
                "tis_diff": (tb5 - ta5, ct), "tis_gain": (gain, ct),
                "res_final_band": (ra5 - ra40, cr), "res_patch_band": (rb5 - rb40, cr),
                "res_diff_band": ((rb5 - ra5) - (rb40 - ra40), cr), "tis_diff_band": ((tb5 - ta5) - (tb40 - ta40), ct)}
        row = {"plane": pp, "z": float(zc_all[pp]), "plan_z": zz, "zone": zones[pp], "tiles": len(shapes),
               "resin_cells": int(cr.sum()), "tissue_cells": int(ct.sum())}
        devs = {}
        for name, (v, cells) in vals.items():
            dv, med = deviation(v, cells)
            devs[name] = dv
            p5, p95, sp = spread(dv)
            row.update({f"{name}_median": med, f"{name}_p5": p5, f"{name}_p95": p95, f"{name}_spread": sp})
        rows.append(row)
        vg = box_mean(valid.astype(np.float64), g) >= 0.999
        dist = cv2.distanceTransform(vg.astype(np.uint8), cv2.DIST_L2, 5) * cell_um
        eb = np.minimum((dist / EDGE_BIN_UM).astype(int), edge_bins - 1)
        for name in series:
            dv = devs[name]
            series[name][pp] = dv[sub]
            ok = np.isfinite(dv)
            edge[name][0] += np.bincount(eb[ok], np.abs(dv[ok]), minlength=edge_bins)
            edge[name][1] += np.bincount(eb[ok], minlength=edge_bins)
            if zones[pp] == "away":
                acc[name][0][ok] += np.abs(dv[ok])
                acc[name][1][ok] += 1
        if zones[pp] == "away" and pp % args.ac_every == 0:
            for name, M in (("res_diff", R), ("tis_diff", T)):
                a1, b1 = M.smooth(s1)
                dv, _ = deviation(b1 - a1, M.cells())
                ok = np.isfinite(dv)
                n_, d_ = autocorr_sums(np.nan_to_num(dv), ok, ac_r)
                ac[name][0] += n_
                ac[name][1] += d_
        if pp % 25 == 0:
            print(f"plane {pp}/{P} (z {zc_all[pp]:.0f}, plan z {zz}, {len(shapes)} tiles): resin cells {cr.sum()}, "
                  f"tissue {ct.sum()}; spread resin final / patch / diff {row['res_final_spread']:.2f} / "
                  f"{row['res_patch_spread']:.2f} / {row['res_diff_spread']:.2f}, tissue diff "
                  f"{row['tis_diff_spread']:.2f}, gain {row['tis_gain_spread']:.2f} %", flush=True)
    out = Path(args.out)
    (out / "views").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "planes.csv", index=False)

    # zones: within-slice spread over planes, z band SD over places
    bands = {n: z_band(s.astype(np.float64), args.z_sigma / f) for n, s in series.items()}
    zrows = []
    zone_names = ["away"] + [f"near_{b}" for b in args.boundary]
    band_sd = {}
    for zn in zone_names:
        sel = zones == zn
        if not sel.any():
            continue
        r = {"zone": zn, "planes": int(sel.sum())}
        for name in ["res_final", "res_patch", "res_diff", "tis_diff", "tis_gain", "res_final_band",
                     "res_patch_band", "res_diff_band", "tis_diff_band"]:
            v = df.loc[sel, f"{name}_spread"].dropna()
            r[f"{name}_spread_median"] = float(v.median()) if len(v) else np.nan
            r[f"{name}_spread_p95"] = float(v.quantile(0.95)) if len(v) else np.nan
        for suffix in ("", "_band"):        # the same plane: is the patch volume's resin more uneven than the final's?
            dd = (df.loc[sel, f"res_patch{suffix}_spread"] - df.loc[sel, f"res_final{suffix}_spread"]).dropna()
            r[f"res{suffix}_patch_minus_final_spread_median"] = float(dd.median()) if len(dd) else np.nan
            r[f"res{suffix}_patch_minus_final_spread_p95"] = float(dd.quantile(0.95)) if len(dd) else np.nan
            r[f"res{suffix}_patch_more_uneven_share"] = float((dd > 0).mean()) if len(dd) else np.nan
        sds = {}
        for name, bd in bands.items():
            x = bd[sel]
            n_ok = np.isfinite(x).sum(axis=0)
            with np.errstate(invalid="ignore"):
                sd = np.nanstd(np.where(np.isfinite(x), x, np.nan), axis=0)
            sd = np.where(n_ok >= min(10, max(3, sel.sum() // 2)), sd, np.nan)
            if zn == "away":
                band_sd[name] = sd
            sds[name] = sd
            v = sd[np.isfinite(sd)]
            r[f"{name}_zband_sd_median"] = float(np.median(v)) if v.size else np.nan
            r[f"{name}_zband_sd_p95"] = float(np.percentile(v, 95)) if v.size else np.nan
            r[f"{name}_zband_places"] = int(v.size)
        dd = (sds["res_patch"] - sds["res_final"]).ravel()       # the same places
        dd = dd[np.isfinite(dd)]
        r["res_zband_patch_minus_final_sd_median"] = float(np.median(dd)) if dd.size else np.nan
        r["res_zband_patch_minus_final_sd_p95"] = float(np.percentile(dd, 95)) if dd.size else np.nan
        r["res_zband_patch_more_uneven_share"] = float((dd > 0).mean()) if dd.size else np.nan
        zrows.append(r)
    zdf = pd.DataFrame(zrows)
    zdf.to_csv(out / "zones.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 200):
        print(zdf.T.to_string(), flush=True)

    edf = pd.DataFrame({"distance_um_from": np.arange(edge_bins) * EDGE_BIN_UM,
                        **{f"{n}_mean_abs": ratio(edge[n][0], edge[n][1].astype(float), 0.5) for n in edge},
                        **{f"{n}_cells": edge[n][1] for n in edge}})
    edf.to_csv(out / "edge.csv", index=False)
    acdf = pd.DataFrame({"lag_um": np.arange(ac_r + 1) * cell_um,
                         **{n: ratio(ac[n][0], ac[n][1], 0.5) for n in ac}})
    for n in ac:
        acdf[f"{n}_norm"] = acdf[n] / acdf[n].iloc[0]
    acdf.to_csv(out / "autocorr.csv", index=False)

    # the middle plane's tiles (for the maps) and the patch spacing
    mid = P // 2
    shapes_mid, zz_mid = shapes_at(zc_all[mid])
    rr = by_z[zz_mid]
    # tile px of 8 nm over 8 patches, in um
    spacing = sorted({round(float(v) * 8 / 8 / 1000, 1) for v in np.r_[rr["width"].to_numpy(),
                                                                         rr["height"].to_numpy()]})
    print(f"middle plane: plan z {zz_mid}, {len(shapes_mid)} tiles, patch spacing (um) {spacing}", flush=True)
    for n in ac:
        nn = acdf[f"{n}_norm"].to_numpy()
        half = acdf["lag_um"][np.argmax(nn < 0.5)] if (nn < 0.5).any() else np.nan
        zero = acdf["lag_um"][np.argmax(nn < 0)] if (nn < 0).any() else np.nan
        print(f"autocorrelation {n}: half at {half} um, first below 0 at {zero} um", flush=True)

    # figures: profiles
    fig, ax = plt.subplots(5, 1, figsize=(14, 16), sharex=True)
    z = df["z"]
    for name, c in (("res_final", "k"), ("res_patch", "tab:red")):
        ax[0].plot(z, df[f"{name}_spread"], c, lw=0.8, label=name.replace("res_", "resin, "))
        ax[1].plot(z, df[f"{name}_band_spread"], c, lw=0.8, label=name.replace("res_", "resin, "))
    ax[0].set_ylabel(f"resin p5-p95, {args.sigma_um:g} um smooth")
    ax[1].set_ylabel(f"resin p5-p95, {args.sigma_um:g}-{BROAD_UM} um band")
    ax[2].plot(z, df["res_diff_spread"], "tab:blue", lw=0.8, label="patch - final, resin")
    ax[2].plot(z, df["tis_diff_spread"], "tab:orange", lw=0.8, label="patch - final, tissue")
    ax[2].set_ylabel("d p5-p95 (greys)")
    ax[3].plot(z, df["tis_gain_spread"], "tab:green", lw=0.8, label="local gain patch / final, tissue")
    ax[3].set_ylabel("gain p5-p95 (%)")
    ax[4].plot(z, df["res_final_median"], "k", lw=0.8, label="resin level, final")
    ax[4].plot(z, df["res_patch_median"], "tab:red", lw=0.8, label="resin level, patch")
    ax4b = ax[4].twinx()
    ax4b.plot(z, df["res_diff_median"], "tab:blue", lw=0.8, label="d resin median")
    ax4b.plot(z, df["tis_diff_median"], "tab:orange", lw=0.8, label="d tissue median")
    ax4b.set_ylabel("d median (greys)")
    ax4b.legend(loc="lower right", fontsize=8)
    ax[4].set_ylabel("resin median (greys)")
    ax[4].set_xlabel("z (final's slices)")
    for a_ in ax:
        for bnd in args.boundary:
            a_.axvline(bnd, color="0.5", lw=0.8, ls="--")
        a_.legend(loc="upper right", fontsize=8)
        a_.grid(alpha=0.3)
    fig.suptitle(f"Within-slice unevenness per plane ({px_um * 1000:g} nm planes, resin clear of tile overlaps)")
    fig.tight_layout()
    fig.savefig(out / "profiles.png", dpi=110)
    plt.close(fig)

    # figures: maps
    names = [("res_final", "resin, final", "greys"), ("res_patch", "resin, patch solve", "greys"),
             ("res_diff", "patch - final, resin", "greys"), ("tis_diff", "patch - final, tissue", "greys"),
             ("tis_gain", "local gain patch / final, tissue", "%")]
    fig, ax = plt.subplots(2, 5, figsize=(30, 12.5))
    vmax0 = np.nanpercentile(np.r_[ratio(*acc["res_final"]).ravel(), ratio(*acc["res_patch"]).ravel()], 99)
    vmax1 = np.nanpercentile(np.r_[band_sd["res_final"].ravel(), band_sd["res_patch"].ravel()], 99)
    for j, (n, title, unit) in enumerate(names):
        mean_abs = ratio(acc[n][0], acc[n][1], 0.5)
        mean_abs[acc[n][1] < min(20, max(1, (zones == "away").sum() // 2))] = np.nan
        for i, (img, what, vm) in enumerate(((mean_abs, "mean |within-slice deviation|", vmax0),
                                             (band_sd[n], f"SD of z band (<{args.z_sigma:g} slices)", vmax1))):
            if n.startswith("tis") or n == "res_diff":
                vm = np.nanpercentile(img, 99)
            ext = None
            if i == 1:
                ext = (-0.5 * PLACE_CELLS, (sh[2] - 0.5) * PLACE_CELLS, (sh[1] - 0.5) * PLACE_CELLS,
                       -0.5 * PLACE_CELLS)
            im = ax[i, j].imshow(img, vmin=0, vmax=vm, cmap="magma", extent=ext, interpolation="nearest")
            for poly, lines in shapes_mid:
                for l0, l1 in lines:
                    ax[i, j].plot([l0[1] / g, l1[1] / g], [l0[0] / g, l1[0] / g], color="c", lw=0.4, alpha=0.6)
                pc = np.vstack([poly, poly[:1]]) / g
                ax[i, j].plot(pc[:, 1], pc[:, 0], color="0.35", lw=1)
            ax[i, j].set_xlim(-0.5, gw - 0.5)
            ax[i, j].set_ylim(gh - 0.5, -0.5)
            ax[i, j].set_title(f"{title}: {what} ({unit})", fontsize=10)
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            fig.colorbar(im, ax=ax[i, j], fraction=0.04)
    fig.suptitle(f"Where the unevenness is: away from layout changes (> {args.near:g} slices), "
                 f"{args.sigma_um:g} um smoothing; tile footprints (grey) and 8 x 8 patch grids (cyan) of z {zz_mid}")
    fig.tight_layout()
    fig.savefig(out / "maps.png", dpi=80)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for n, c in (("res_final", "k"), ("res_patch", "tab:red"), ("res_diff", "tab:blue"), ("tis_diff", "tab:orange")):
        ok = edf[f"{n}_cells"] > 100
        ax[0].plot(edf["distance_um_from"][ok] + EDGE_BIN_UM / 2, edf[f"{n}_mean_abs"][ok], c, marker="o", ms=3,
                   label=n)
    ax[0].set_xlabel("distance from the data's edge (um)")
    ax[0].set_ylabel("mean |within-slice deviation| (greys)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    for n, c in (("res_diff", "tab:blue"), ("tis_diff", "tab:orange")):
        ax[1].plot(acdf["lag_um"], acdf[f"{n}_norm"], c, label=n)
    for s_ in spacing:
        ax[1].axvline(s_, color="0.5", ls="--", lw=0.8)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_xlabel("lag (um); dashed: patch spacing of the middle plane's tiles")
    ax[1].set_ylabel("autocorrelation of d within slices")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "edge_autocorr.png", dpi=100)
    plt.close(fig)

    # views
    colours = lut()
    sig_px = args.view_sigma_um / px_um
    mid_valid = plane(mid)[2]
    rows_ok, cols_ok = np.flatnonzero(mid_valid.mean(axis=1) > 0.2), np.flatnonzero(mid_valid.mean(axis=0) > 0.2)
    marks = [int(round((bnd - z0) / f)) for bnd in args.boundary]

    def sect(index):
        a = F[:P][index].astype(np.float32) if w == 0 else (1 - w) * F[:P][index].astype(np.float32) + w * F[1:P + 1][index]
        valid = (F[:P][index] > 0) & (B[index] > 0)
        if w > 0:
            valid &= F[1:P + 1][index] > 0
        return a, B[index].astype(np.float32), erode(valid, 2)

    def save(panels, texts, name):
        path = out / "views" / name
        cv2.imwrite(str(path), cv2.cvtColor(stack_rgb(panels, texts), cv2.COLOR_RGB2BGR))
        print(f"wrote {path}", flush=True)

    for fr in [float(v) for v in args.xz_y.split(",") if v]:
        y = int(rows_ok[0] + fr * (rows_ok[-1] - rows_ok[0]))
        a, b, valid = sect((slice(None), y, slice(None)))
        panels, texts, _ = section_views(a, b, valid, sig_px, colours, {"sigma": args.view_sigma_um},
                                         f"x-z at y {y * f} (scale-0 px), z down from {z0}, {px_um * 1000:g} nm px")
        for pnl in panels:
            mark_rows(pnl, marks)
        save(panels, texts, f"xz_y{y * f}.png")
    for fr in [float(v) for v in args.yz_x.split(",") if v]:
        x = int(cols_ok[0] + fr * (cols_ok[-1] - cols_ok[0]))
        a, b, valid = sect((slice(None), slice(None), x))
        panels, texts, _ = section_views(a, b, valid, sig_px, colours, {"sigma": args.view_sigma_um},
                                         f"y-z at x {x * f} (scale-0 px), z down from {z0}, {px_um * 1000:g} nm px")
        for pnl in panels:
            mark_rows(pnl, marks)
        save(panels, texts, f"yz_x{x * f}.png")
    for zv in [int(v) for v in args.xy_z.split(",") if v]:
        pp = (zv - z0) // f
        if not 0 <= pp < P:
            print(f"z {zv} is outside the planes read", flush=True)
            continue
        a, b, valid = plane(pp)
        valid = erode(valid, 2)
        panels, texts, _ = section_views(a, b, valid, sig_px, colours, {"sigma": args.view_sigma_um},
                                         f"x-y at z {z0 + f * pp}-{z0 + f * pp + f - 1}, {px_um * 1000:g} nm px")
        shapes, zz = shapes_at(zc_all[pp])
        draw_tiles(panels[2], shapes)
        texts[2] += f"; tile footprints (black), 8 x 8 patch grids (grey) of z {zz}"
        save(panels, texts, f"xy_z{zv}.png")
    print(f"wrote {out}: planes.csv, zones.csv, edge.csv, autocorr.csv, profiles.png, maps.png, edge_autocorr.png, "
          f"views/", flush=True)


if __name__ == "__main__":
    main()
