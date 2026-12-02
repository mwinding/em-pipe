"""Brightness steps in plain resin and tissue: an earlier render of a volume (e.g. the first delivery: per-slice
overlap balance, flat-field and patch shapes per tile layout, tissue 1-99 % display windows, not decurtained, no
z-balance) against the final one, at the same places. The other volume can be any render of the same slices, e.g.
a test slab of a few hundred slices (--z-guess: its z minus the final's; --old-label: its name in the views).

The two volumes need not share z numbering or the x-y canvas. ``align`` finds, near each boundary (a slice z in
the final's numbering, the first slice after the boundary), the offset (dz, dy, dx) in scale-0 voxels with
old[z + dz, y + dy, x + dx] = final[z, y, x], on each side of the boundary, by image correlation of high-passed
planes: x-y by phase correlation of whole planes at --coarse-scale, z by the old plane at --scale that best matches
a tissue crop of the final, then slice and pixel by a crop at scale 0. It also checks the x-y offset in the four
quadrants of the plane (a residual there would mean the alignments differ by more than a shift).

``measure`` reads DIR/align.json and, per boundary, at --scale:
- resin and tissue pixels defined from the final volume only: pixels whose median grey over the 2 x --half planes
  around the boundary lies in the resin (200-254) or tissue (60-195) range, with data in both volumes; the same
  pixels are read in the old volume (shifted by the offset), so both are measured on the same places;
- per --grid x --grid box of the final's plane (boxes with at least --min-frac of their pixels in the mask), the
  step: mean of the --half planes after the boundary minus the --half before (a plane holding slices of both sides
  left out), in both volumes; also with each volume's own grey ranges per plane, as tools/zflicker.py measures;
- the greys of those resin pixels in both volumes (median, share >= 250, share at 255), at --scale and at scale 0
  in crops in the boxes with the most resin (a pixel at 255 at --scale needs every voxel under it at 255);
- x-z and y-z views through the box with the largest final resin step, old and final, as read and with greys
  190-250 stretched (a tick on the left marks the boundary);
and with --drift Z0:Z1 (a segment, final's slices, inclusive) the drift over it: per box, the mean of its last
--drift-planes planes minus its first, on masks defined from the final over each window, in both volumes.

  python old_vs_final.py info    --final ZARR --old SOURCE [--credentials KEY]
  python old_vs_final.py align   --final ZARR --old SOURCE [--credentials KEY] --boundary Z [...] --out DIR
  python old_vs_final.py measure --final ZARR --old SOURCE [--credentials KEY] --boundary Z [...]
                                 [--drift Z0:Z1 ...] --out DIR

SOURCE: a Neuroglancer precomputed volume (gs://bucket/prefix or a folder) or an OME-Zarr. KEY: a service-account
key file, handed to tensorstore as GOOGLE_APPLICATION_CREDENTIALS (its path only; the file is never read, copied or
printed here). Read-only: nothing is written to either volume.
"""
import argparse
import json
import os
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
from volume_compare import Volume  # noqa: E402
from resin_steps import steps_at  # noqa: E402

RANGES = {"resin": (200, 254), "tissue": (60, 195)}


# ---------------------------------------------------------------- reading
def read_box(vol, k, z0, z1, y0, y1, x0, x1):
    """(z, y, x) uint8 block of scale k, zeros where it lies outside the volume."""
    out = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8)
    nz, ny, nx = vol.shape(k)
    a0, a1, b0, b1, c0, c1 = max(z0, 0), min(z1, nz), max(y0, 0), min(y1, ny), max(x0, 0), min(x1, nx)
    if a1 <= a0 or b1 <= b0 or c1 <= c0:
        return out
    arr = vol.scale(k)
    if vol.zarr:
        d = np.asarray(arr[a0:a1, b0:b1, c0:c1].read().result())
    else:
        d = np.transpose(np.asarray(arr[c0:c1, b0:b1, a0:a1, 0].read().result()), (2, 1, 0))
    out[a0 - z0:a1 - z0, b0 - y0:b1 - y0, c0 - x0:c1 - x0] = d
    return out


def open_volumes(args):
    if args.credentials and str(args.old).startswith("gs://") and not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        from pipeline.cli import key_file
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(key_file(args.credentials, "--credentials"))
    return Volume(args.final), Volume(args.old)


# ---------------------------------------------------------------- registration
def highpass(img, sigma):
    """(img minus its blur over the data only, data mask): texture and edges, not brightness."""
    m = img > 0
    f = img.astype(np.float32)
    w = ndimage.gaussian_filter(m.astype(np.float32), sigma)
    b = ndimage.gaussian_filter(np.where(m, f, 0), sigma) / np.maximum(w, 1e-3)
    return np.where(m, f - b, 0).astype(np.float32), m


def phase_offset(a, b, pad=1.0, hann=False):
    """(dy, dx, peak) with b[y + dy, x + dx] ~ a[y, x], whole pixels, from the phase correlation of a and b
    (zero-padded to pad x the larger size, so shifts up to that size do not wrap)."""
    if hann:
        a = a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
        b = b * np.outer(np.hanning(b.shape[0]), np.hanning(b.shape[1]))
    H = int(pad * max(a.shape[0], b.shape[0]))
    W = int(pad * max(a.shape[1], b.shape[1]))
    R = np.conj(np.fft.rfft2(a, s=(H, W))) * np.fft.rfft2(b, s=(H, W))
    R /= np.maximum(np.abs(R), 1e-9)
    c = np.fft.irfft2(R, s=(H, W))
    i = np.unravel_index(int(np.argmax(c)), c.shape)
    dy, dx = (int(v) if v <= n // 2 else int(v) - n for v, n in zip(i, (H, W)))
    return dy, dx, float(c[i])


def ncc(a, b, m):
    if m.sum() < 100:
        return float("nan")
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def best_window(mask, w):
    """(y, x) centre of the w x w window holding most of mask (kept inside the image)."""
    frac = ndimage.uniform_filter(mask.astype(np.float32), w, mode="constant")
    h = w // 2
    frac[:h], frac[-h:], frac[:, :h], frac[:, -h:] = -1, -1, -1, -1
    y, x = np.unravel_index(int(np.argmax(frac)), frac.shape)
    return int(y), int(x)


def align_one(fin, old, zr, guess_dz, args):
    """{dz, dy, dx (scale 0), scores}: old[z + dz, y + dy, x + dx] = final[z, y, x] near slice zr."""
    C, S = args.coarse_scale, args.scale
    fc, fs = 2 ** C, 2 ** S
    rec = {"z": int(zr)}
    # 1. x-y at the coarse scale, whole planes (also against the old plane turned 180 degrees, as a check)
    _, nyc, nxc = fin.shape(C)
    _, nyo, nxo = old.shape(C)
    a = read_box(fin, C, zr // fc, zr // fc + 1, 0, nyc, 0, nxc)[0]
    b = read_box(old, C, (zr + guess_dz) // fc, (zr + guess_dz) // fc + 1, 0, nyo, 0, nxo)[0]
    ha, hb = highpass(a, 4)[0], highpass(b, 4)[0]
    dyc, dxc, peak = phase_offset(ha, hb, pad=2)
    peak_rot = phase_offset(ha, hb[::-1, ::-1].copy(), pad=2)[2]
    rec["coarse"] = {"scale": C, "dy": dyc * fc, "dx": dxc * fc, "peak": round(peak, 4),
                     "peak_old_turned_180": round(peak_rot, 4)}
    # 2. z at scale S: a tissue crop of the final plane against old planes within +-z_search planes
    _, nys, nxs = fin.shape(S)
    p = zr // fs
    F = read_box(fin, S, p, p + 1, 0, nys, 0, nxs)[0]
    cs = args.crop
    cy, cx = best_window((F >= 60) & (F <= 195), cs)
    y0, x0 = cy - cs // 2, cx - cs // 2
    fa, ma = highpass(F[y0:y0 + cs, x0:x0 + cs], 3)
    oy, ox = round(dyc * fc / fs), round(dxc * fc / fs)
    pz, D = p + round(guess_dz / fs), args.z_search
    O = read_box(old, S, pz - D, pz + D + 1, y0 + oy, y0 + oy + cs, x0 + ox, x0 + ox + cs)
    sc = []
    for o in O:
        ho, mo = highpass(o, 3)
        sc.append(ncc(fa, ho, ma & mo))
    sc = np.array(sc)
    j = int(np.nanargmax(sc))
    if j in (0, len(sc) - 1):
        print(f"  z {zr}: best old plane at the edge of the search (+-{D} planes): widen --z-search", flush=True)
    ry, rx, _ = phase_offset(fa, highpass(O[j], 3)[0], hann=True)
    oy, ox = oy + ry, ox + rx
    dz_s = (pz - D + j - p) * fs
    rec["scale_s"] = {"scale": S, "crop_centre_yx": [cy * fs, cx * fs], "dz": dz_s, "dy": oy * fs, "dx": ox * fs,
                      "ncc_best": round(float(sc[j]), 4),
                      "ncc_by_plane_offset": {int(pz - D + i - p): round(float(v), 3) for i, v in enumerate(sc)
                                              if abs(i - j) <= 3}}
    # quadrant check at scale S: residual shift of crops at the quarter points of the final's data
    ys, xs = np.nonzero(F)
    qs = []
    for qy in (0.25, 0.75):
        for qx in (0.25, 0.75):
            yq = int(np.percentile(ys, 100 * qy)) if ys.size else nys // 2
            xq = int(np.percentile(xs, 100 * qx)) if xs.size else nxs // 2
            q = args.quad_crop
            fq = read_box(fin, S, p, p + 1, yq - q // 2, yq + q // 2, xq - q // 2, xq + q // 2)[0]
            oq = read_box(old, S, p + dz_s // fs, p + dz_s // fs + 1, yq - q // 2 + oy, yq + q // 2 + oy,
                          xq - q // 2 + ox, xq + q // 2 + ox)[0]
            if (fq > 0).mean() < 0.8 or (oq > 0).mean() < 0.8:
                continue
            hq, mq = highpass(fq, 3)
            ho, mo = highpass(oq, 3)
            qy_, qx_, _ = phase_offset(hq, ho, hann=True)
            qs.append({"y": yq * fs, "x": xq * fs, "residual_dy": qy_, "residual_dx": qx_,
                       "ncc": round(ncc(hq, ho, mq & mo), 3)})
    rec["quadrants_scale_s_px"] = qs
    # 3. scale 0: slice and pixel, a crop at the centre of the tissue crop. Each slice within +-Z is registered on
    # its own (by phase correlation, within +-mg px of the scale-S offset) before it is scored: at 8 nm neighbouring
    # slices hardly correlate, and an x-y offset taken from a wrong slice can be wrong by a few px, enough for the
    # right slice to score low as well.
    c0, Z = args.crop0, args.z_search0
    mg = max(2 * fs, 8)
    Y0, X0 = cy * fs - c0 // 2, cx * fs - c0 // 2
    A = read_box(fin, 0, zr, zr + 1, Y0, Y0 + c0, X0, X0 + c0)[0]
    hA, mA = highpass(A, 2)
    dy0, dx0 = oy * fs, ox * fs
    Bs = read_box(old, 0, zr + dz_s - Z, zr + dz_s + Z + 1, Y0 + dy0 - mg, Y0 + dy0 + c0 + mg,
                  X0 + dx0 - mg, X0 + dx0 + c0 + mg)
    s0, shifts = [], []
    for o in Bs:
        ho, mo = highpass(o, 2)
        ry, rx, _ = phase_offset(hA, ho[mg:mg + c0, mg:mg + c0], hann=True)
        ry, rx = int(np.clip(ry, -mg, mg)), int(np.clip(rx, -mg, mg))
        cut = (slice(mg + ry, mg + ry + c0), slice(mg + rx, mg + rx + c0))
        s0.append(ncc(hA, ho[cut], mA & mo[cut]))
        shifts.append((ry, rx))
    s0 = np.array(s0)
    j = int(np.nanargmax(s0))
    if j in (0, len(s0) - 1):
        print(f"  z {zr}: best old slice at the edge of the scale-0 search (+-{Z}): widen --z-search0", flush=True)
    dz0 = dz_s - Z + j
    dy0, dx0 = dy0 + shifts[j][0], dx0 + shifts[j][1]
    hb_, mb_ = highpass(read_box(old, 0, zr + dz0, zr + dz0 + 1, Y0 + dy0, Y0 + dy0 + c0,
                                 X0 + dx0, X0 + dx0 + c0)[0], 2)
    second = np.sort(s0[np.isfinite(s0)])[-2] if np.isfinite(s0).sum() > 1 else float("nan")
    rec.update({"dz": int(dz0), "dy": int(dy0), "dx": int(dx0), "ncc_scale0": round(ncc(hA, hb_, mA & mb_), 4),
                "ncc_scale0_second_best_slice": round(float(second), 4),
                "ncc_scale0_by_slice_offset": {int(dz_s - Z + i): round(float(v), 3) for i, v in enumerate(s0)
                                               if abs(i - j) <= 3}})
    return rec


def cmd_info(args):
    fin, old = open_volumes(args)
    for name, v in (("final", fin), ("old", old)):
        k = 0
        while True:
            try:
                shp = v.shape(k)
            except Exception:
                break
            units = v.scale(k).dimension_units
            print(f"{name} scale {k}: (z, y, x) {shp}, units {[str(u) for u in units]}", flush=True)
            k += 1


def cmd_align(args):
    fin, old = open_volumes(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res, guess = {}, args.z_guess
    nz = fin.shape(0)[0]
    edge = max(args.z_search0, 2 ** args.coarse_scale) + 1
    for zb in sorted(args.boundary):
        res[str(zb)] = {}
        for side, zr in (("before", zb - args.align_gap), ("after", zb + args.align_gap)):
            zr = min(max(zr, edge), nz - 1 - edge)          # near the volume's ends: as far as it goes
            if (zr < zb) != (side == "before"):
                print(f"boundary {zb}: no slices {side} it far enough from the end for the offset", flush=True)
            r = align_one(fin, old, zr, guess, args)
            guess = r["dz"]
            res[str(zb)][side] = r
            print(f"boundary {zb} {side} (z {zr}): dz {r['dz']}, dy {r['dy']}, dx {r['dx']}, "
                  f"ncc {r['ncc_scale0']} (second-best slice {r['ncc_scale0_second_best_slice']}); quadrant "
                  f"residuals {[(q['residual_dy'], q['residual_dx']) for q in r['quadrants_scale_s_px']]}", flush=True)
    (out / "align.json").write_text(json.dumps({"scale": args.scale, "coarse_scale": args.coarse_scale,
                                                "offsets": res}, indent=1))
    print(f"wrote {out / 'align.json'}")


# ---------------------------------------------------------------- measuring
def plane_range(zb, dz_before, dz_after, f, half):
    """(before planes, after planes) at downsample f around the boundary zb (final's first slice after it) in a
    volume where the final's slice z is z + dz (dz_before before the boundary, dz_after after): planes holding
    slices of both sides left out."""
    last_before = (zb + dz_before) // f - 1
    first_after = -(-(zb + dz_after) // f)
    return (list(range(last_before - half + 1, last_before + 1)),
            list(range(first_after, first_after + half)))


def box_sums(V, mask, grid):
    """(sum, count) per box (row-major gy, gx) of V's pixels in mask; V and mask (grid*by, grid*bx)."""
    Y, X = mask.shape
    by, bx = Y // grid, X // grid
    m = mask.reshape(grid, by, grid, bx)
    s = np.where(m, V.reshape(grid, by, grid, bx), 0).sum(axis=(1, 3), dtype=np.float64)
    return s.ravel(), m.sum(axis=(1, 3)).ravel()


def grey_stats(g):
    g = np.asarray(g).ravel()
    if g.size == 0:
        return {"n": 0}
    return {"n": int(g.size), "median": float(np.median(g)), "p5": float(np.percentile(g, 5)),
            "p95": float(np.percentile(g, 95)), "pct_ge_250": round(100 * float(np.mean(g >= 250)), 2),
            "pct_255": round(100 * float(np.mean(g == 255)), 2)}


def read_planes(vol, k, planes, y0, x0, Y, X):
    return read_box(vol, k, planes[0], planes[-1] + 1, y0, y0 + Y, x0, x0 + X)


def ortho_panel(fin, old, S, zb, off, y, x, axis, Y, X, n):
    """(final, old) x-z (axis 'xz', along final row y) or y-z ('yz', along final column x) panels at scale S,
    n planes either side of the boundary, old shifted by off (scale-0 dz, dy, dx); and the boundary's row."""
    f = 2 ** S
    p = zb // f
    z0, z1 = p - n, p + n
    oz, oy, ox = round(off[0] / f), round(off[1] / f), round(off[2] / f)
    if axis == "xz":
        a = read_box(fin, S, z0, z1, y, y + 1, 0, X)[:, 0, :]
        b = read_box(old, S, z0 + oz, z1 + oz, y + oy, y + oy + 1, ox, ox + X)[:, 0, :]
    else:
        a = read_box(fin, S, z0, z1, 0, Y, x, x + 1)[:, :, 0]
        b = read_box(old, S, z0 + oz, z1 + oz, oy, oy + Y, x + ox, x + ox + 1)[:, :, 0]
    return a, b, n          # row n: the plane holding the boundary (or starting at it)


def tick(img, row):
    """img with a 16 px margin on the left, a black tick in it at the given row."""
    out = np.full((img.shape[0], img.shape[1] + 16), 255, np.uint8)
    out[:, 16:] = img
    out[max(0, row - 1):row + 2, 2:14] = 0
    return out


def measure_boundary(fin, old, zb, offs, args, out):
    from ortho_views import stack, stretch
    import cv2
    S, grid, h = args.scale, args.grid, args.half
    f = 2 ** S
    _, ny, nx = fin.shape(S)
    by, bx = ny // grid, nx // grid
    Y, X = by * grid, bx * grid
    ob_, oa_ = offs["before"], offs["after"]
    fb, fa = plane_range(zb, 0, 0, f, h)
    qb, qa = plane_range(zb, ob_["dz"], oa_["dz"], f, h)
    # near the volume's ends: only planes both volumes have, the same number in both, nearest the boundary
    nzf, nzo = fin.shape(S)[0], old.shape(S)[0]
    fb, fa = [q for q in fb if 0 <= q < nzf], [q for q in fa if 0 <= q < nzf]
    qb, qa = [q for q in qb if 0 <= q < nzo], [q for q in qa if 0 <= q < nzo]
    nb, na = min(len(fb), len(qb)), min(len(fa), len(qa))
    fb, qb, fa, qa = fb[len(fb) - nb:], qb[len(qb) - nb:], fa[:na], qa[:na]
    if nb < max(1, h // 2) or na < max(1, h // 2):
        raise SystemExit(f"boundary {zb}: too few planes on one side ({nb} before, {na} after)")
    sh = {s: (round(o["dy"] / f), round(o["dx"] / f)) for s, o in (("before", ob_), ("after", oa_))}
    F = np.concatenate([read_planes(fin, S, fb, 0, 0, Y, X), read_planes(fin, S, fa, 0, 0, Y, X)])
    O = np.concatenate([read_planes(old, S, qb, *sh["before"], Y, X), read_planes(old, S, qa, *sh["after"], Y, X)])
    med = np.median(F, axis=0)
    data = (F > 0).all(axis=0) & (O > 0).all(axis=0)
    masks = {k: data & (med >= lo) & (med <= hi) for k, (lo, hi) in RANGES.items()}
    boxes = [f"{gy}-{gx}" for gy in range(grid) for gx in range(grid)]
    tab = pd.DataFrame({"boundary": zb, "box": boxes,
                        "y": [int((gy + 0.5) * by * f) for gy in range(grid) for _ in range(grid)],
                        "x": [int((gx + 0.5) * bx * f) for _ in range(grid) for gx in range(grid)]})
    for k, m in masks.items():
        n = box_sums(F[0], m, grid)[1]
        ok = n >= args.min_frac * by * bx
        tab[f"n_{k}"] = n
        for name, V in (("final", F), ("old", O)):
            means = np.array([box_sums(V[i], m, grid)[0] for i in range(nb + na)]) / np.maximum(n, 1)
            tab[f"{name}_{k}_step"] = np.where(ok, means[nb:].mean(axis=0) - means[:nb].mean(axis=0), np.nan)
            tab[f"{name}_{k}_level"] = np.where(ok, means.mean(axis=0), np.nan)
            # each volume's own grey range, plane by plane (as tools/zflicker.py --grey-range)
            lo, hi = RANGES[k]
            M = np.full((nb + na, grid * grid), np.nan)
            for i in range(nb + na):
                mm = (V[i] >= lo) & (V[i] <= hi)
                s, c = box_sums(V[i], mm, grid)
                M[i] = np.where(c >= args.min_frac * by * bx, s / np.maximum(c, 1), np.nan)
            tab[f"{name}_{k}_step_own_range"] = steps_at(M, nb, h)
    tab["planes_before_after"] = f"{nb}/{na}"
    tab["final_planes"] = f"{fb[0]}-{fb[-1]}|{fa[0]}-{fa[-1]}"
    tab["old_planes"] = f"{qb[0]}-{qb[-1]}|{qa[0]}-{qa[-1]}"
    # resin greys at scale S, both volumes, on the final's resin pixels
    rm = masks["resin"]
    greys = {"scale_s": {name: grey_stats(V[:, rm]) for name, V in (("final", F), ("old", O))},
             "tissue_scale_s": {name: grey_stats(V[:, masks["tissue"]]) for name, V in (("final", F), ("old", O))}}
    # and at scale 0, in crops (64 x 64 px at scale S) in the boxes with the most resin
    top = tab.sort_values("n_resin", ascending=False).head(args.crops0)
    pooled = {"final": [], "old": []}
    per_crop = []
    c0 = args.crop0
    w = c0 // f
    for row in top.itertuples():
        gy, gx = (int(v) for v in row.box.split("-"))
        sub = np.zeros_like(rm)
        sub[gy * by:(gy + 1) * by, gx * bx:(gx + 1) * bx] = rm[gy * by:(gy + 1) * by, gx * bx:(gx + 1) * bx]
        cy, cx = best_window(sub, w)
        m0 = np.kron(rm[cy - w // 2:cy + w // 2, cx - w // 2:cx + w // 2], np.ones((f, f), bool))
        Y0, X0 = (cy - w // 2) * f, (cx - w // 2) * f
        crop = {"box": row.box, "y": Y0 + c0 // 2, "x": X0 + c0 // 2}
        for name, vol, planes_, o in (("final", fin, (fb, fa), (ob_, oa_)), ("old", old, (qb, qa), (ob_, oa_))):
            gs = []
            for side, pl, oo in zip(("before", "after"), planes_, o):
                dy, dx = (oo["dy"], oo["dx"]) if name == "old" else (0, 0)
                A = read_box(vol, 0, pl[0] * f, (pl[-1] + 1) * f, Y0 + dy, Y0 + dy + c0, X0 + dx, X0 + dx + c0)
                gs.append(A[:, m0 & (A > 0).all(axis=0)])
            g = np.concatenate([x.ravel() for x in gs])
            pooled[name].append(g)
            st = grey_stats(g)
            crop[f"{name}_median"], crop[f"{name}_pct_ge_250"], crop[f"{name}_pct_255"] = (
                st.get("median"), st.get("pct_ge_250"), st.get("pct_255"))
        per_crop.append(crop)
    greys["scale0_crops"] = {name: grey_stats(np.concatenate(v)) if v else {"n": 0} for name, v in pooled.items()}
    greys["scale0_per_crop"] = per_crop
    # views through the box with the largest final resin step
    j = tab["final_resin_step"].abs().idxmax() if tab["final_resin_step"].notna().any() else None
    views = []
    if j is not None:
        gy, gx = (int(v) for v in tab.at[j, "box"].split("-"))
        sub = np.zeros_like(rm)
        sub[gy * by:(gy + 1) * by, gx * bx:(gx + 1) * bx] = rm[gy * by:(gy + 1) * by, gx * bx:(gx + 1) * bx]
        cy, cx = best_window(sub, min(by, bx) // 2)
        for axis in ("xz", "yz"):
            a, b, row_ = ortho_panel(fin, old, S, zb, (oa_["dz"], oa_["dy"], oa_["dx"]), cy, cx, axis, Y, X,
                                     args.view_planes)
            where = f"y {cy * f}" if axis == "xz" else f"x {cx * f}"
            panels = [tick(a, row_), tick(b, row_)]
            labels = [f"final, as stored ({axis} at {where}; z {(zb // f - args.view_planes) * f} down, scale {S})",
                      f"{args.old_label}, as stored, same place"]
            for lo, hi in ((190, 250),):
                panels += [tick(stretch(a, lo, hi), row_), tick(stretch(b, lo, hi), row_)]
                labels += [f"final, greys {lo}-{hi} stretched", f"{args.old_label}, greys {lo}-{hi} stretched"]
            p = out / f"z{zb}_{axis}_{where.replace(' ', '')}.png"
            cv2.imwrite(str(p), stack(panels, labels))
            views.append(str(p.name))
    return tab, greys, views


def summarise(tab):
    rows = []
    for k in RANGES:
        for name in ("final", "old"):
            for kind in ("step", "step_own_range"):
                s = tab[f"{name}_{k}_{kind}"].dropna()
                rows.append({"series": k, "volume": name, "measure": kind, "boxes": int(s.size),
                             "median": round(float(s.median()), 2) if s.size else np.nan,
                             "median_abs": round(float(s.abs().median()), 2) if s.size else np.nan,
                             "p95_abs": round(float(s.abs().quantile(0.95)), 2) if s.size else np.nan,
                             "max_abs": round(float(s.abs().max()), 2) if s.size else np.nan})
        both = tab[[f"final_{k}_step", f"old_{k}_step"]].dropna()
        if len(both) > 3:
            a, b = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
            rows.append({"series": k, "volume": "old vs final", "measure": "per-box steps", "boxes": len(both),
                         "corr": round(float(np.corrcoef(a, b)[0, 1]), 3),
                         "slope_old_on_final": round(float(np.polyfit(a, b, 1)[0]), 3),
                         "median_abs_difference": round(float(np.median(np.abs(b - a))), 2)})
    return rows


def drift(fin, old, z0, z1, off0, off1, args):
    """Per box: mean of the last --drift-planes planes of the segment z0-z1 minus the first, in both volumes, on
    masks from the final's median over each window (every 5th plane)."""
    S, grid, P = args.scale, args.grid, args.drift_planes
    f = 2 ** S
    _, ny, nx = fin.shape(S)
    by, bx = ny // grid, nx // grid
    Y, X = by * grid, bx * grid
    p0, p1 = -(-z0 // f), (z1 + 1) // f - 1
    wins = {"start": (list(range(p0 + 1, p0 + 1 + P)), off0), "end": (list(range(p1 - P, p1)), off1)}
    means, info = {}, {}
    for wname, (planes, o) in wins.items():
        oz, oy, ox = round(o["dz"] / f), round(o["dy"] / f), round(o["dx"] / f)
        F = read_planes(fin, S, planes, 0, 0, Y, X)
        O = read_planes(old, S, [p + oz for p in planes], oy, ox, Y, X)
        med = np.median(F[::5], axis=0)
        info[wname] = {"final_planes": [planes[0], planes[-1]], "old_planes": [planes[0] + oz, planes[-1] + oz]}
        for k, (lo, hi) in RANGES.items():
            m = (med >= lo) & (med <= hi)
            acc = {"final": np.zeros(grid * grid), "old": np.zeros(grid * grid)}
            cnt = np.zeros(grid * grid)
            for i in range(len(planes)):
                v = m & (F[i] > 0) & (O[i] > 0)
                cnt += box_sums(F[i], v, grid)[1]
                acc["final"] += box_sums(F[i], v, grid)[0]
                acc["old"] += box_sums(O[i], v, grid)[0]
            ok = cnt >= args.min_frac * by * bx * len(planes)
            for name in acc:
                means[(wname, k, name)] = np.where(ok, acc[name] / np.maximum(cnt, 1), np.nan)
        del F, O
    boxes = [f"{gy}-{gx}" for gy in range(grid) for gx in range(grid)]
    tab = pd.DataFrame({"segment": f"{z0}-{z1}", "box": boxes})
    for k in RANGES:
        for name in ("final", "old"):
            tab[f"{name}_{k}_drift"] = means[("end", k, name)] - means[("start", k, name)]
    return tab, info


def cmd_measure(args):
    fin, old = open_volumes(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    al = json.loads((out / "align.json").read_text())["offsets"]
    tabs, summ, greys_all, views_all = [], [], {}, {}
    for zb in sorted(args.boundary):
        offs = al[str(zb)]
        tab, greys, views = measure_boundary(fin, old, zb, offs, args, out)
        tabs.append(tab)
        greys_all[str(zb)] = greys
        views_all[str(zb)] = views
        for r in summarise(tab):
            summ.append({"boundary": zb, **r})
        print(pd.DataFrame([r for r in summ if r["boundary"] == zb]).to_string(index=False), flush=True)
        print(json.dumps({k: v for k, v in greys.items() if k != "scale0_per_crop"}), flush=True)
    pd.concat(tabs).to_csv(out / "boundary_boxes.csv", index=False, float_format="%.2f")
    pd.DataFrame(summ).to_csv(out / "boundary_summary.csv", index=False)
    res = {"greys": greys_all, "views": views_all, "scale": args.scale, "grid": args.grid, "half": args.half,
           "min_frac": args.min_frac, "ranges": RANGES}
    # drift over segments
    dsum = []
    for spec in args.drift or []:
        z0, z1 = (int(v) for v in spec.split(":"))
        o0 = al[str(z0)]["after"] if str(z0) in al else None
        o1 = al[str(z1 + 1)]["before"] if str(z1 + 1) in al else None
        if o0 is None or o1 is None:
            print(f"drift {spec}: align.json needs boundaries {z0} and {z1 + 1}", flush=True)
            continue
        dt, dinfo = drift(fin, old, z0, z1, o0, o1, args)
        dt.to_csv(out / f"drift_{z0}-{z1}.csv", index=False, float_format="%.2f")
        for k in RANGES:
            for name in ("final", "old"):
                s = dt[f"{name}_{k}_drift"].dropna()
                dsum.append({"segment": spec, "series": k, "volume": name, "boxes": int(s.size),
                             "median": round(float(s.median()), 2), "p10": round(float(s.quantile(0.1)), 2),
                             "p90": round(float(s.quantile(0.9)), 2), "min": round(float(s.min()), 2),
                             "max": round(float(s.max()), 2)})
            both = dt[[f"final_{k}_drift", f"old_{k}_drift"]].dropna()
            if len(both) > 3:
                d = both.iloc[:, 1] - both.iloc[:, 0]
                dsum.append({"segment": spec, "series": k, "volume": "old minus final", "boxes": len(both),
                             "median": round(float(d.median()), 2), "p10": round(float(d.quantile(0.1)), 2),
                             "p90": round(float(d.quantile(0.9)), 2),
                             "corr": round(float(np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1]), 3)})
        res.setdefault("drift_windows", {})[spec] = dinfo
    if dsum:
        pd.DataFrame(dsum).to_csv(out / "drift_summary.csv", index=False)
        print(pd.DataFrame(dsum).to_string(index=False), flush=True)
    (out / "old_vs_final.json").write_text(json.dumps(res, indent=1, default=float))
    maps(pd.concat(tabs), args.grid, out / "maps.png")
    print(f"wrote {out}: boundary_boxes.csv, boundary_summary.csv, old_vs_final.json, maps.png, views "
          f"{sum(len(v) for v in views_all.values())}" + (", drift_*.csv, drift_summary.csv" if dsum else ""))


def maps(tab, grid, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zs = sorted(tab["boundary"].unique())
    cols = [("final", "resin"), ("old", "resin"), ("final", "tissue"), ("old", "tissue")]
    fig, axes = plt.subplots(len(zs), 4, figsize=(12, 3 * len(zs) + 0.6), layout="constrained", squeeze=False)
    for axr, zb in zip(axes, zs):
        t = tab[tab["boundary"] == zb]
        for ax, (name, k) in zip(axr, cols):
            m = np.full((grid, grid), np.nan)
            for r in t.itertuples():
                gy, gx = (int(v) for v in r.box.split("-"))
                m[gy, gx] = getattr(r, f"{name}_{k}_step")
            im = ax.imshow(m, cmap="RdBu_r", vmin=-20, vmax=20, interpolation="nearest")
            ax.set_title(f"z {zb}: {name}, {k}", fontsize=9, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.4, label="step, greys (after minus before)")
    fig.suptitle(f"Step per box ({grid} x {grid} grid of the final's stored plane), on pixels defined from the final",
                 fontsize=10)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["info", "align", "measure"])
    p.add_argument("--final", required=True, help="the final volume (OME-Zarr)")
    p.add_argument("--old", required=True, help="the earlier volume (precomputed: gs://bucket/prefix or a folder)")
    p.add_argument("--credentials", help="service-account key file for a gs:// source (its path is handed on only)")
    p.add_argument("--boundary", type=int, action="append", default=[], help="final's first slice after a boundary")
    p.add_argument("--drift", action="append", help="Z0:Z1, a segment in the final's slices (inclusive); its ends "
                   "must be boundaries Z0 and Z1+1 in align.json")
    p.add_argument("--out", help="output folder (align.json is read from and written to it)")
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--coarse-scale", type=int, default=4)
    p.add_argument("--grid", type=int, default=16)
    p.add_argument("--half", type=int, default=4)
    p.add_argument("--min-frac", type=float, default=0.25)
    p.add_argument("--drift-planes", type=int, default=50)
    p.add_argument("--align-gap", type=int, default=64, help="slices from the boundary where the offset is measured")
    p.add_argument("--z-guess", type=int, default=0, help="old z minus final z, first guess")
    p.add_argument("--z-search", type=int, default=40, help="planes at --scale searched either side of the guess")
    p.add_argument("--z-search0", type=int, default=16, help="slices searched either side at scale 0")
    p.add_argument("--crop", type=int, default=768, help="tissue crop at --scale for the z search, px")
    p.add_argument("--quad-crop", type=int, default=384)
    p.add_argument("--crop0", type=int, default=512, help="crop at scale 0, px")
    p.add_argument("--crops0", type=int, default=4, help="scale-0 grey crops per boundary")
    p.add_argument("--view-planes", type=int, default=100, help="planes at --scale either side in the views")
    p.add_argument("--old-label", default="old (first delivery)", help="the earlier volume's name in the views")
    args = p.parse_args(argv)
    if args.command != "info" and not args.out:
        p.error("--out is needed")
    {"info": cmd_info, "align": cmd_align, "measure": cmd_measure}[args.command](args)


if __name__ == "__main__":
    main()
