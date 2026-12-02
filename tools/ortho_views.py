"""x-y, x-z and y-z views through the same point of two or more rendered volumes: e.g. slice-to-slice flicker,
which shows as horizontal stripes in x-z and y-z.

For every point (z, y, x), in voxels of scale 0: a ``size`` px square x-y view at z centred on (y, x); an x-z
view along the line y (x across, z down, every plane of the volume or ``z_range``); a y-z view along x (y
across, z down). One PNG per view and point, the volumes stacked, each under a label bar; 1 px per voxel of
the scale read (``scale``, default 0: full resolution) and no interpolation.

Greys are the volumes' own unless a volume has a ``stretch`` [lo, hi]: then lo-hi is spread over 0-255
(clipped; no-data 0 stays 0), e.g. [200, 250] to see small brightness steps in plain resin. The same
volume can be listed twice, with and without a stretch, to show both. Each panel's grey percentiles
(no-data 0 left out) are printed.

A volume with ``z_offset`` d holds the slices of the points' numbering from d on: its plane z - d is read for z
(e.g. a test slab of a few hundred slices rendered from slice d of a full volume, on the same canvas), so the
views of every volume show the same place and their rows the same slices.

Spec (JSON): {"volumes": [{"label": "...", "source": "...", "stretch": [lo, hi], "z_offset": d}, ...],
              "points": [[z, y, x], ...], "size": 2048, "z_range": [z0, z1], "scale": 0}
``points``, ``z_range`` and ``z_offset`` are in voxels of scale 0, ``size`` in px of ``scale``.

  python tools/ortho_views.py SPEC.json OUT_DIR     # OUT_DIR/ortho_z<z>_y<y>_x<x>_{xy,xz,yz}.png
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from volume_compare import Volume  # noqa: E402

BAR = 44      # label bar height, px
GAP = 8       # white gap between panels, px
PCTS = (1, 5, 25, 50, 75, 95, 99)


def window(c, size, n):
    """(start, stop) of a ``size`` window centred on c, kept inside 0..n."""
    s = min(size, n)
    a = int(np.clip(c - s // 2, 0, n - s))
    return a, a + s


def views(vol, z, y, x, size, z_range=None, scale=0):
    """{'xy': (y, x) array, 'xz': (z, x), 'yz': (z, y)} at ``scale``; z, y, x and z_range in voxels of scale 0,
    size in px of ``scale``. Also (y0, x0, za): the views' first voxel, in voxels of ``scale``."""
    f = 2 ** int(scale)
    z, y, x = int(z) // f, int(y) // f, int(x) // f
    nz, ny, nx = vol.shape(scale)
    z, y, x = min(z, nz - 1), min(y, ny - 1), min(x, nx - 1)
    y0, y1 = window(y, size, ny)
    x0, x1 = window(x, size, nx)
    za, zb = (max(0, int(z_range[0]) // f), min(nz, -(-int(z_range[1]) // f))) if z_range else (0, nz)
    a = vol.scale(scale)
    if vol.zarr:
        xz = np.asarray(a[za:zb, y, x0:x1].read().result())
        yz = np.asarray(a[za:zb, y0:y1, x].read().result())
    else:
        xz = np.asarray(a[x0:x1, y, za:zb, 0].read().result()).T
        yz = np.asarray(a[x, y0:y1, za:zb, 0].read().result()).T
    return {"xy": vol.plane(scale, z, y0, y1, x0, x1), "xz": xz, "yz": yz}, (y0, x0, za)


def stretch(img, lo, hi):
    """Greys lo-hi spread over 1-255 (clipped), no-data 0 kept at 0."""
    out = np.clip((img.astype(np.float32) - lo) * 254.0 / (hi - lo) + 1.0, 1, 255).astype(np.uint8)
    out[img == 0] = 0
    return out


def percentiles(img):
    """Grey percentiles PCTS of the data (no-data 0 left out), or None for an empty panel."""
    g = img[img > 0]
    return [float(v) for v in np.percentile(g, PCTS)] if g.size else None


def stack(panels, labels):
    """Panels (uint8, same width) one under the other, each under a label bar."""
    w = max(p.shape[1] for p in panels)
    rows = []
    for p, label in zip(panels, labels):
        bar = np.full((BAR, w), 255, np.uint8)
        cv2.putText(bar, label, (8, BAR - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2, cv2.LINE_AA)
        img = np.full((p.shape[0], w), 255, np.uint8)
        img[:, :p.shape[1]] = p
        rows += [bar, img, np.full((GAP, w), 255, np.uint8)]
    return np.vstack(rows[:-1])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spec", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args(argv)
    spec = json.loads(args.spec.read_text())
    vols = [(v["label"], Volume(v["source"]), v.get("stretch"), int(v.get("z_offset", 0))) for v in spec["volumes"]]
    size = int(spec.get("size", 2048))
    k = int(spec.get("scale", 0))
    f = 2 ** k
    args.out.mkdir(parents=True, exist_ok=True)
    for z, y, x in spec["points"]:
        got = []
        for label, v, st, d in vols:
            zr = [int(a) - d for a in spec["z_range"]] if spec.get("z_range") else None
            if not 0 <= int(z) - d < v.shape(0)[0]:
                sys.exit(f"{label}: z {z} is outside its slices {d}-{d + v.shape(0)[0] - 1}")
            if d:
                label = f"{label} (its plane 0 = z {d})"
            got.append((label, *views(v, int(z) - d, int(y), int(x), size, zr, k), st))
        y0, x0, za = got[0][2]
        n = {view: got[0][1][view].shape[1] for view in ("xy", "xz", "yz")}
        unit = "" if k == 0 else f" (scale {k}: x{f})"
        where = {"xy": f"z {z}, y {y0 * f}-{(y0 + n['xy']) * f}, x {x0 * f}-{(x0 + n['xy']) * f}{unit}",
                 "xz": f"y {y}, x {x0 * f}-{(x0 + n['xz']) * f}, z down from {za * f}{unit}",
                 "yz": f"x {x}, y {y0 * f}-{(y0 + n['yz']) * f}, z down from {za * f}{unit}"}
        for view in ("xy", "xz", "yz"):
            panels, labels = [], []
            for label, v, _, st in got:
                img = np.asarray(v[view], np.uint8)
                print(f"  {label} {view}: grey percentiles {PCTS}: {percentiles(img)}", flush=True)
                if st:
                    img = stretch(img, float(st[0]), float(st[1]))
                    label = f"{label}, greys {st[0]:g}-{st[1]:g} stretched"
                panels.append(img)
                labels.append(f"{label}   ({view}: {where[view]})")
            out = args.out / f"ortho_z{z}_y{y}_x{x}_{view}.png"
            cv2.imwrite(str(out), stack(panels, labels))
            print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
