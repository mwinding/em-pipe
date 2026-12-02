"""A neuroglancer link to served volumes as toggle layers (only the first one visible), opening at a given place.

    python tools/view_link.py [--port 8000] [--voxel-m X Y Z] [--position X Y Z] [--layout 4panel]
                              [--cross-section-scale S] [--contrast NAME=LO,HI ...] [--offset NAME=X,Y,Z ...]
                              [--out FILE] NAME=VOLUME [NAME=VOLUME ...]

VOLUME is a volume's folder name as pipeline.serve serves it (``*.zarr`` or ``*.precomputed``), NAME the layer's
name. Sources are pipeline.serve's (``zarr3://http://localhost:PORT/VOLUME/``); the dimensions are declared in x, y, z
order (the volumes' axes are z, y, x: see pipeline.serve.neuroglancer_link) with --voxel-m the voxel size in metres,
as the volumes' OME metadata gives it; --position is in voxels (x y z); --cross-section-scale the 2D panels' zoom
(voxels per screen pixel).

--offset NAME=X,Y,Z (voxels) places layer NAME's volume shifted by that much, as its source's transform (a
translation in the source's own axes z, y, x at --voxel-m): e.g. a test slab whose plane 0 is slice Z of the full
volume, so that both show the same slice at the same place and can be toggled. The voxel size must be the volume's.

When the neuroglancer package is installed, the link is read back with ``neuroglancer.parse_url`` and checked:
the same layers (names, sources, visibility, offsets), dimensions, position, zoom and layout, else it exits with an
error. Prints the link, and writes it to --out.
"""
import argparse
import json
import sys
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.serve import source  # noqa: E402

PREFIX = "https://neuroglancer-demo.appspot.com/#!"


def shifted(url, voxel_m, offset):
    """A layer source: url placed shifted by offset (x, y, z voxels of voxel_m (x, y, z)), as a translation in
    the source's own axes (z, y, x)."""
    (vx, vy, vz), (ox, oy, oz) = voxel_m, offset
    return {"url": url,
            "transform": {"outputDimensions": {"z": [float(vz), "m"], "y": [float(vy), "m"], "x": [float(vx), "m"]},
                          "matrix": [[1, 0, 0, float(oz)], [0, 1, 0, float(oy)], [0, 0, 1, float(ox)]]}}


def state(layers, port=8000, voxel_m=(8e-9, 8e-9, 8e-9), position=None, layout="xy", cross_section_scale=None,
          contrast=None, offsets=None):
    """Neuroglancer state with one image layer per (name, volume), only the first visible. contrast: {name: (lo,
    hi)}, the greys the default shader spreads from black to white in that layer (its 'normalized' range).
    offsets: {name: (x, y, z)} voxels by which that layer's volume is shifted."""
    offsets = offsets or {}
    s = {"dimensions": {a: [float(v), "m"] for a, v in zip("xyz", voxel_m)},
         "displayDimensions": ["x", "y", "z"],
         "layers": [{"type": "image", "name": name, "visible": i == 0,
                     "source": shifted(source(port, volume), voxel_m, offsets[name]) if name in offsets
                     else source(port, volume)}
                    for i, (name, volume) in enumerate(layers)],
         "layout": layout}
    for lay in s["layers"]:
        if contrast and lay["name"] in contrast:
            lo, hi = contrast[lay["name"]]
            lay["shaderControls"] = {"normalized": {"range": [float(lo), float(hi)]}}
    if position is not None:
        s["position"] = [float(v) for v in position]
    if cross_section_scale is not None:
        s["crossSectionScale"] = float(cross_section_scale)
    return s


def link(s):
    return PREFIX + quote(json.dumps(s, separators=(",", ":")), safe=":/,")


def check(url, s):
    """Read ``url`` back with neuroglancer.parse_url and compare it with state ``s``: a list of differences
    (empty when it matches), or None when neuroglancer is not installed."""
    try:
        import neuroglancer
    except ImportError:
        return None
    v = neuroglancer.parse_url(url)
    diffs = []
    got = [(m.name, [d.url for d in m.layer.source], bool(m.visible)) for m in v.layers]
    want = [(lay["name"], [lay["source"]["url"] if isinstance(lay["source"], dict) else lay["source"]],
             lay["visible"]) for lay in s["layers"]]
    if got != want:
        diffs.append(f"layers {got} != {want}")
    for m, lay in zip(v.layers, s["layers"]):
        if "shaderControls" in lay and m.layer.shader_controls.to_json() != lay["shaderControls"]:
            diffs.append(f"layer {lay['name']}: shaderControls {m.layer.shader_controls.to_json()} != "
                         f"{lay['shaderControls']}")
        t = m.layer.source[0].transform if len(m.layer.source) else None
        tw = lay["source"].get("transform") if isinstance(lay["source"], dict) else None
        if (t is None) != (tw is None):
            diffs.append(f"layer {lay['name']}: transform {t} != {tw}")
        elif tw is not None:
            dims = t.output_dimensions.to_json() if t.output_dimensions is not None else {}
            same_dims = list(dims) == list(tw["outputDimensions"]) and all(
                dims[a][1] == u and abs(float(dims[a][0]) - size) <= 1e-6 * size
                for a, (size, u) in tw["outputDimensions"].items())
            if not same_dims or t.matrix is None or [list(map(float, r)) for r in t.matrix] != tw["matrix"]:
                diffs.append(f"layer {lay['name']}: transform {t.to_json()} != {tw}")
    dims = v.dimensions.to_json()
    for a, (size, unit) in s["dimensions"].items():
        if a not in dims or dims[a][1] != unit or abs(float(dims[a][0]) - size) > 1e-6 * size:
            diffs.append(f"dimension {a}: {dims.get(a)} != {[size, unit]}")
    if "position" in s and [float(p) for p in v.position] != s["position"]:
        diffs.append(f"position {list(v.position)} != {s['position']}")
    if "crossSectionScale" in s and float(v.cross_section_scale) != s["crossSectionScale"]:
        diffs.append(f"crossSectionScale {v.cross_section_scale} != {s['crossSectionScale']}")
    layout = v.layout.type if hasattr(v.layout, "type") else v.layout
    if layout != s["layout"]:
        diffs.append(f"layout {layout!r} != {s['layout']!r}")
    return diffs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("layers", nargs="+", help="NAME=VOLUME: layer name and served folder name")
    p.add_argument("--port", type=int, default=8000, help="the port pipeline.serve serves on")
    p.add_argument("--voxel-m", type=float, nargs=3, default=(8e-9, 8e-9, 8e-9), metavar=("X", "Y", "Z"),
                   help="voxel size in metres (x y z)")
    p.add_argument("--position", type=float, nargs=3, metavar=("X", "Y", "Z"), help="where the view opens (voxels)")
    p.add_argument("--layout", default="xy", help="xy, xz, yz, 3d, 4panel, ...")
    p.add_argument("--cross-section-scale", type=float, help="zoom of the 2D panels (voxels per screen pixel)")
    p.add_argument("--contrast", action="append", default=[], metavar="NAME=LO,HI",
                   help="greys LO-HI spread from black to white in layer NAME (repeatable; the same volume can be "
                   "listed twice under two names, e.g. as rendered and with plain resin stretched)")
    p.add_argument("--offset", action="append", default=[], metavar="NAME=X,Y,Z",
                   help="shift layer NAME's volume by X,Y,Z voxels (repeatable), e.g. a test slab to its slices in "
                   "the full volume")
    p.add_argument("--out", type=Path, help="also write the link to this file")
    args = p.parse_args(argv)
    layers = []
    for spec in args.layers:
        name, _, volume = spec.partition("=")
        if not name or not volume:
            p.error(f"expected NAME=VOLUME, got {spec!r}")
        layers.append((name, volume.strip("/")))
    contrast = {}
    for spec in args.contrast:
        name, _, rng = spec.rpartition("=")
        try:
            lo, hi = (float(v) for v in rng.split(","))
        except ValueError:
            p.error(f"expected NAME=LO,HI, got {spec!r}")
        if name not in [n for n, _ in layers] or not lo < hi:
            p.error(f"--contrast {spec!r}: no such layer, or LO not below HI")
        contrast[name] = (lo, hi)
    offsets = {}
    for spec in args.offset:
        name, _, xyz = spec.rpartition("=")
        try:
            x, y, z = (float(v) for v in xyz.split(","))
        except ValueError:
            p.error(f"expected NAME=X,Y,Z, got {spec!r}")
        if name not in [n for n, _ in layers]:
            p.error(f"--offset {spec!r}: no such layer")
        offsets[name] = (x, y, z)
    s = state(layers, args.port, args.voxel_m, args.position, args.layout, args.cross_section_scale, contrast,
              offsets)
    url = link(s)
    diffs = check(url, s)
    if diffs:
        sys.exit("neuroglancer reads the link differently: " + "; ".join(diffs))
    print("checked with neuroglancer.parse_url" if diffs is not None else
          "neuroglancer not installed: link not read back", file=sys.stderr)
    if args.out:
        args.out.write_text(url + "\n")
    print(url)


if __name__ == "__main__":
    main()
