"""Tile-seam steps in a test slab against the final volume, read from the stored volumes (nothing rendered but the
tile codes that place the seams).

Where the seams are: tools/seam_steps.py's ownership render of the final's render plan (each tile replaced by a
constant code, blend cut, at 32 nm), turned to the stored volumes' frame (render.rotate_deg 180). The greys: both
stored volumes at scale 2 (32 nm; each plane the mean of 4 slices). The steps: seam_steps.steps on the same pixels
and stretches in both (pixels 8-30 px either side of each seam, 150 px stretches, the median over stretches of
median(B side) - median(A side), tissue and bright resin apart, the classes from the final's plane).

  python slab_seams.py --config FINAL_CONFIG --final NAME --slab PATH --slab-z0 Z0 --boundary Z
                       --planes P[,P...] --out DIR

NAME: the final volume's folder in the config's output_dir (its plan is work/render/<stem>). PATH: the slab (an
OME-Zarr on the final's canvas whose slice 0 is the final's slice Z0). P: slab planes at scale 2 (slab slices
4P..4P+3); each is compared with the final's plane holding most of the same slices ((Z0 + 4P + 2) // 4: 3 of the 4
slices when Z0 is not a multiple of 4), the seams placed for a slice both hold. Z: the first slice after the
boundary, for the before / after columns.

Writes DIR/seams.csv (one row per plane, seam and class: stretches, the final's and the slab's step),
DIR/summary.csv (per side and class: seams, median, p95 and largest |step| in each, the median change) and
DIR/corners.json (per slice, the places where three or more tiles meet, in stored scale-0 voxels (z, y, x), for
x-y views at tile corners). Read-only.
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
sys.path.insert(0, str(REPO / "dev" / "2026-12_resin_lines" / "scripts"))     # old_vs_final.read_box

F = 4         # the ownership render's downsample, = scale 2 of the stored pyramid


def to_canvas(plane, canvas_hw, f, rotated):
    """A stored plane at downsample f in the ownership render's grid (the canvas at downsample f, not turned): row k
    is the stored row covering canvas rows f k .. f k + f - 1, or the nearest (within f / 2 canvas px)."""
    if not rotated:
        return plane
    H, W = canvas_hw
    r0, c0 = int(round(H / f - 1)), int(round(W / f - 1))     # stored px i covers canvas rows H - f (i + 1) ..
    return plane[r0::-1, c0::-1]


def from_canvas(k, l, canvas_hw, f, rotated):
    """Stored scale-0 voxel (y, x) at the centre of grid px (k, l) of the canvas at downsample f."""
    H, W = canvas_hw
    y, x = f * k + (f - 1) / 2, f * l + (f - 1) / 2
    return (H - 1 - y, W - 1 - x) if rotated else (y, x)


def corners(lab, reach=3):
    """Grid px (k, l) where three or more tile labels (1..) meet: centres of the places within reach px of 3+."""
    n = np.zeros(lab.shape, np.uint8)
    for k in np.unique(lab[lab > 0]):
        n += ndimage.binary_dilation(lab == k, iterations=reach)
    blobs, m = ndimage.label(n >= 3)
    return [tuple(float(v) for v in c) for c in ndimage.center_of_mass(n >= 3, blobs, range(1, m + 1))]


def planes_pair(z0, p):
    """(final plane, a slice both hold) for slab plane p at scale 2 of a slab starting at final slice z0."""
    q = (z0 + F * p + 2) // F
    lo, hi = max(z0 + F * p, F * q), min(z0 + F * p + F - 1, F * q + F - 1)
    return q, (lo + hi) // 2


def summarise(df):
    rows = []
    for (side, cls), d in df.groupby(["side", "class"], sort=True):
        a, b = d["final"].to_numpy(float), d["slab"].to_numpy(float)
        rows.append({"side": side, "class": cls, "seams": len(d), "stretches": int(d["stretches"].sum()),
                     "final_median_abs": round(float(np.median(np.abs(a))), 2),
                     "slab_median_abs": round(float(np.median(np.abs(b))), 2),
                     "final_p95_abs": round(float(np.percentile(np.abs(a), 95)), 2),
                     "slab_p95_abs": round(float(np.percentile(np.abs(b), 95)), 2),
                     "final_max_abs": round(float(np.abs(a).max()), 2),
                     "slab_max_abs": round(float(np.abs(b).max()), 2),
                     "median_change_abs": round(float(np.median(np.abs(b) - np.abs(a))), 2)})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="the final volume's config")
    p.add_argument("--final", required=True, help="the final volume's folder name in the config's output_dir")
    p.add_argument("--slab", required=True, help="the slab volume (OME-Zarr path)")
    p.add_argument("--slab-z0", type=int, required=True, help="the final's slice that is the slab's slice 0")
    p.add_argument("--boundary", type=int, required=True, help="first slice after the boundary (final's numbering)")
    p.add_argument("--planes", required=True, help="slab planes at scale 2, comma-separated")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    import seam_steps
    from pipeline import render, shading
    from pipeline.config import deep_merge, load_config
    from old_vs_final import read_box
    from volume_compare import Volume
    cfg = load_config(args.config, step_defaults=deep_merge(render.DEFAULTS, shading.DEFAULTS))
    meta = json.loads((Path(cfg["output_dir"]) / "work" / "render" / args.final.removesuffix(".zarr")
                       .removesuffix(".ome") / "render.json").read_text())
    W, H = meta["canvas_size_xy"]
    rotated = meta["settings"].get("rotate_deg", 0) == 180
    fin, slab = Volume(Path(cfg["output_dir"]) / args.final), Volume(args.slab)
    if fin.shape(0)[1:] != slab.shape(0)[1:] or fin.shape(0)[1:] != (H, W):
        raise SystemExit(f"canvases differ: final {fin.shape(0)}, slab {slab.shape(0)}, plan {H} x {W}")
    ps = sorted({int(v) for v in args.planes.split(",")})
    pairs = {pp: planes_pair(args.slab_z0, pp) for pp in ps}
    _, ny, nx = slab.shape(2)
    S = read_box(slab, 2, ps[0], ps[-1] + 1, 0, ny, 0, nx)            # one read: whole chunks along z anyway
    qs = [q for q, _ in pairs.values()]
    Fq = read_box(fin, 2, min(qs), max(qs) + 1, 0, ny, 0, nx)
    plan = render._tile_plan(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, corner_list = [], []
    for pp in ps:
        q, z = pairs[pp]
        lab, tiles = seam_steps.ownership(cfg, args.final, z, plan)
        tidy = seam_steps.clean(lab)
        a = to_canvas(Fq[q - min(qs)], (H, W), F, rotated)
        b = to_canvas(S[pp - ps[0]], (H, W), F, rotated)
        h, w = min(tidy.shape[0], a.shape[0]), min(tidy.shape[1], a.shape[1])
        tidy, a, b = tidy[:h, :w], np.ascontiguousarray(a[:h, :w]), np.ascontiguousarray(b[:h, :w])
        tissue, resin = seam_steps.classes(a)
        both = b > 0
        r = seam_steps.steps(tidy, tiles, {"final": a, "slab": b}, tissue & both, resin & both, z)
        side = "before" if z < args.boundary else "after"
        rows += [{**x, "slab_plane": pp, "final_plane": q, "side": side} for x in r]
        cs = [from_canvas(k, l, (H, W), F, rotated) for k, l in corners(tidy)]
        corner_list.append({"z": z, "side": side, "tiles": len(tiles),
                            "corners_zyx": [[z, int(round(y)), int(round(x))] for y, x in cs]})
        print(f"slab plane {pp} (final plane {q}, slice {z}, {side}): {len(tiles)} tiles, {len(r)} seam rows, "
              f"{len(cs)} corners; {int(np.count_nonzero(tidy != lab[:h, :w]))} stray ownership px dropped",
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "seams.csv", index=False)
    summ = summarise(df)
    summ.to_csv(out / "summary.csv", index=False)
    (out / "corners.json").write_text(json.dumps(corner_list, indent=1))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summ.to_string(index=False), flush=True)
    print(f"wrote {out}: seams.csv, summary.csv, corners.json", flush=True)


if __name__ == "__main__":
    main()
