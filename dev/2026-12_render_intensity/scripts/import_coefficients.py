"""Import Janelia render's intensity correction of a test slab into em-pipe as patch maps (the format
pipeline/patchsolve.py writes: work/patchsolve/<patchsolve.output>/maps.npz), so that refstats, intensity and render
apply render's correction exactly where they would apply the patch solve's: per tile slice a within-tile shape on
the flat-fielded raw and a gain and offset onto one common scale, in place of the patchgrid shapes and intensity's
tile balance. Nothing else of the config changes (decurtaining, flat-field, the neuropil standard, blending,
canvas).

render's result (resolved tiles of STACK_ic, written by render_ic.sbatch): per tile one LinearIntensityMap8BitFilter,
'rows,cols,2,a0,b0,a1,b1,...', cell i at row i // cols, column i % cols of equal parts of the tile; the filter maps
a value v of the 8-bit tile (0-255) to a v + 255 b and is bilinear between cell centres, held at the border
(render-app alignment/intensity/LinearIntensityMap). The tile render corrected was v = (u - lo) k, k = 255 / (hi -
lo) (export_tiles.py: u is the decurtained, flat-fielded raw; export.json holds lo and hi). On u's scale the
corrected value is c = (a v + 255 b) / k + lo = a u + (1 - a) lo + b (hi - lo); with patchsolve's form
c = Gt (u - R) + R + Ct per cell: Gt = a, Ct = (1 - a) (lo - R) + b (hi - lo), a change linear in (a, b), so
interpolating (Gt, Ct) between cell centres as em-pipe does is interpolating render's (a, b). Then as
patchsolve.compose (without a patchgrid shape: render's input had none): g = mean Gt, sg = Gt / g,
sc = (Ct - mean Ct) / g, o = R (1 - g) + mean Ct. Cell centres: em-pipe's at (i + 0.5) size / 8 - 0.5 px, render's
at (i + 0.5) floor(size / 8) (its integer division): up to 7 px apart on 35h's 8,600-13,900 px tiles.

  python import_coefficients.py --config C --export DIR --stack STACK [--setup RENDER_DIR/setup.json]

Writes maps.npz and solve.json (source: render, the coefficients' ranges, the window, what render ran with) to
the config's patchsolve output folder; refuses one that holds a solution em-pipe's patch solve wrote.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # the em-pipe clone
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_tiles import parse_tile_id  # noqa: E402
from pipeline import patchgrid, patchsolve, render, shading  # noqa: E402
from pipeline.cli import atomic_write, base_parser, setup  # noqa: E402
from pipeline.config import deep_merge  # noqa: E402

log = logging.getLogger("import_coefficients")

FILTER = "org.janelia.alignment.filter.LinearIntensityMap8BitFilter"


def filter_of(spec):
    """The tile spec's filter spec (top level, or its one channel's)."""
    f = spec.get("filterSpec")
    if f is None and spec.get("channels"):
        f = spec["channels"][0].get("filterSpec")
    return f


def parse_filter(fspec):
    """(a, b) arrays (rows, cols) of a LinearIntensityMap8BitFilter spec."""
    if fspec is None or fspec.get("className") != FILTER:
        raise ValueError(f"not a {FILTER}: {fspec and fspec.get('className')}")
    vals = [float(v) for v in fspec["parameters"]["dataString"].split(",")]
    rows, cols, per = int(vals[0]), int(vals[1]), int(vals[2])
    if per != 2 or len(vals) != 3 + rows * cols * 2:
        raise ValueError(f"filter data has {len(vals) - 3} coefficients for {rows} x {cols} cells of {per}")
    ab = np.asarray(vals[3:]).reshape(rows * cols, 2)
    return ab[:, 0].reshape(rows, cols), ab[:, 1].reshape(rows, cols)


def on_u(a, b, lo, hi, R):
    """render's per-cell (a, b) on the 8-bit tile -> (Gt, Ct) on u: c = Gt (u - R) + R + Ct."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a, (1.0 - a) * (lo - R) + b * (hi - lo)


def compose(Gt, Ct, R):
    """(sg, sc, g, o) as patchsolve.compose writes them, from (N, grid, grid) Gt and Ct."""
    gbar = Gt.mean(axis=(1, 2))
    cbar = Ct.mean(axis=(1, 2))
    return Gt / gbar[:, None, None], (Ct - cbar[:, None, None]) / gbar[:, None, None], gbar, R * (1.0 - gbar) + cbar


def read_resolved(path):
    """{(z, tile): (a, b)} from render's resolved tiles JSON (tileIdToSpecMap)."""
    data = json.loads(Path(path).read_text())
    specs = data.get("tileIdToSpecMap", data)
    out = {}
    for tid, spec in specs.items():
        out[parse_tile_id(tid)] = parse_filter(filter_of(spec))
    return out


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--export", required=True, help="the slab's export folder (export.json, resolved_<stack>_ic.json)")
    p.add_argument("--stack", required=True, help="the stack render corrected (its result is <stack>_ic)")
    p.add_argument("--setup", help="setup.json of the render folder (recorded in solve.json)")
    args = p.parse_args(argv)
    cfg = setup(args, deep_merge(deep_merge(render.DEFAULTS, shading.DEFAULTS), patchsolve.DEFAULTS))
    if not patchsolve.enabled(cfg) or not patchsolve.settings_of(cfg)["output"]:
        log.error("the config needs patchsolve.enabled and a patchsolve.output of its own")
        return 1
    out = patchsolve.out_path(cfg, "maps.npz")
    meta_path = out.with_name("solve.json")
    if out.exists() and not (meta_path.exists() and json.loads(meta_path.read_text()).get("source") == "render"):
        log.error("%s exists and was not imported from render: refusing to overwrite it", out)
        return 1
    export = Path(args.export)
    emeta = json.loads((export / "export.json").read_text())
    lo, hi = (float(v) for v in emeta["window"])
    _, R = patchgrid.load(cfg)
    if R is None:
        R = 0.5 * (lo + hi)
    coef = read_resolved(export / f"resolved_{args.stack}_ic.json")
    plan = render.plan_geometry(cfg).sort_values(["z", "tile"]).reset_index(drop=True)
    keys = list(zip(plan["z"].astype(int), plan["tile"].astype(str)))
    missing = [k for k in keys if k not in coef]
    if missing:
        log.error("render's result has no coefficients for %d of %d selected tile slices, e.g. %s", len(missing),
                  len(keys), missing[:3])
        return 1
    A = np.stack([coef[k][0] for k in keys])
    B = np.stack([coef[k][1] for k in keys])
    if A.shape[1] != A.shape[2]:
        log.error("render's cells are %d x %d: em-pipe's maps need a square grid", A.shape[1], A.shape[2])
        return 1
    if not np.all(A > 0):
        log.error("render's result has %d cells with gain <= 0", int(np.sum(A <= 0)))
        return 1
    Gt, Ct = on_u(A, B, lo, hi, R)
    sg, sc, g, o = compose(Gt, Ct, R)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out, lambda f: np.savez(f, z=plan["z"].to_numpy(int), tile=plan["tile"].to_numpy(str), sg=sg, sc=sc,
                                         g=g, o=o, R=np.float64(R), grid=np.int64(A.shape[1])))
    q = (1, 50, 99)
    meta = {"source": "render", "stack": args.stack, "export": str(export), "window": [lo, hi], "R": R,
            "tile_slices": len(keys), "slices": int(plan["z"].nunique()), "grid": int(A.shape[1]),
            "render_a_p1_p50_p99": np.percentile(A, q).round(4).tolist(),
            "render_b_p1_p50_p99": np.percentile(B, q).round(5).tolist(),
            "change_at_R_raw_p1_p50_p99": np.percentile(Ct, q).round(1).tolist(),
            "tile_gain_p1_p50_p99": np.percentile(g, q).round(4).tolist(),
            "shading": shading.digest(cfg), "export_meta": emeta,
            "render_solve": json.loads((export / f"solve_{args.stack}.json").read_text())
            if (export / f"solve_{args.stack}.json").exists() else None,
            "render_setup": json.loads(Path(args.setup).read_text()) if args.setup else None}
    atomic_write(meta_path, lambda f: Path(f).write_text(json.dumps(meta, indent=1)))
    nodes = plan[["z", "tile", "segment"]].reset_index(drop=True)
    patchsolve.plot(nodes, {"sg": sg, "sc": sc, "g": g, "o": o}, R,
                    out.parent / "maps.png")
    log.info("%d tile slices: render's gains a p1/p50/p99 %s, offsets b %s; written %s", len(keys),
             meta["render_a_p1_p50_p99"], meta["render_b_p1_p50_p99"], out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
