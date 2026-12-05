"""Export a test slab's tiles for Janelia render's intensity correction, with render tile specs that place them as
em-pipe's render does.

Each selected (z, tile) of the config gets exactly what em-pipe applies before the within-tile shape and the tile's
window: the raw slice, decurtained (destreak, when enabled, with the reference detector's same slice), divided by
the tile's flat-field (shading). render's intensity correction reads 8-bit images and takes their values as
0-255 -> 0-1 (newsolver.solvers.intensity.TileRenderer; the 8-bit intensity filter it writes maps into 0-255), so
these values u go through one fixed linear map for the whole slab, v = round((u - lo) / (hi - lo) * 255) clipped
to 0-255, and are written at full resolution as uncompressed 8-bit TIFF (render loads a tile's full-resolution
image and downsamples it itself). The window [lo, hi] is em-pipe's one fixed raw window (render.intensity false):
the 1st percentile of the tile slices' preview p0.5 and the 99th percentile of their p99.5, over the slab's
selected slices (``--window`` sets it instead).

Tile specs (OUT/tilespecs.json, a list as render's ImportJsonClient reads it): tileId '<z>_<tile>', z as em-pipe's
z, width and height of the tile, min/max intensity 0/255, the TIFF as mipmap level 0, and one
mpicbg.trakem2.transform.AffineModel2D: em-pipe's transform tile px -> aligned px (render.plan_geometry: align after
stitch, whole-px shifts as render rounds them). OUT/export.json: the window, the counts and the settings it was made
with; OUT/tiles/clip_<task>.csv: per tile the share of pixels at 0 and at 255.

  python export_tiles.py --config C --out DIR [--window LO HI] [--url-root PATH] [--z Z0 Z1]
  (array: every task writes its share of the tiles; task 0 also writes tilespecs.json and export.json)

--z: only the selected slices Z0-Z1 (e.g. a few slices to try render's job on); the window is still the slab's.

--url-root: the folder the render job sees DIR as (default DIR itself), for the imageUrl of every tile.
"""

import json
import logging
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # the em-pipe clone

from pipeline import render, shading, transforms  # noqa: E402
from pipeline.cli import atomic_write, base_parser, my_chunks, setup, task_info  # noqa: E402
from pipeline.config import deep_merge, step_path  # noqa: E402
from pipeline.slices import StackCache  # noqa: E402

log = logging.getLogger("export_tiles")

AFFINE = "mpicbg.trakem2.transform.AffineModel2D"


def tile_id(z, tile):
    return f"{int(z)}_{tile}"


def parse_tile_id(tid):
    """'<z>_<tile>' -> (z, tile)."""
    z, tile = str(tid).split("_", 1)
    return int(z), tile


def tile_name(z, tile):
    return f"z{int(z):06d}_{tile}.tif"


def window_from_stats(stats, plan):
    """em-pipe's fixed raw window: 1st percentile of p0.5 and 99th percentile of p99.5 over the plan's tile
    slices (preview/stats.csv rows)."""
    st = stats.merge(plan[["z", "tile"]], on=["z", "tile"])
    if st.empty:
        raise ValueError("preview stats hold none of the selected tile slices")
    lo, hi = float(np.percentile(st["p0_5"], 1)), float(np.percentile(st["p99_5"], 99))
    if not hi > lo:
        raise ValueError(f"window [{lo}, {hi}] is empty")
    return lo, hi


def to_8bit(u, lo, hi):
    """round((u - lo) / (hi - lo) * 255) clipped to 0-255, as uint8."""
    v = (np.asarray(u, np.float32) - np.float32(lo)) * np.float32(255.0 / (hi - lo))
    return np.clip(np.rint(v), 0, 255).astype(np.uint8)


def affine_data_string(T):
    """mpicbg AffineModel2D dataString 'm00 m10 m01 m11 m02 m12' of a 2x3 tile -> aligned transform."""
    T = np.asarray(T, float)
    return " ".join(repr(float(v)) for v in (T[0, 0], T[1, 0], T[0, 1], T[1, 1], T[0, 2], T[1, 2]))


def tile_spec(row, url):
    """render tile spec of one plan row (z, tile, height, width, a..ty) with its image at ``url``."""
    spec = {
        "tileId": tile_id(row["z"], row["tile"]),
        "layout": {"sectionId": f"{int(row['z'])}.0"},
        "z": float(row["z"]),
        "width": float(row["width"]),
        "height": float(row["height"]),
        "minIntensity": 0.0,
        "maxIntensity": 255.0,
        "mipmapLevels": {"0": {"imageUrl": url}},
        "transforms": {"type": "list", "specList": [
            {"type": "leaf", "className": AFFINE, "dataString": affine_data_string(transforms.from_row(row))}]},
    }
    m = re.fullmatch(r"(\d+)-(\d+)", str(row["tile"]))
    if m:
        spec["layout"].update(imageRow=int(m.group(1)), imageCol=int(m.group(2)))
    return spec


class Corrector:
    """Raw tile slice -> u, as em-pipe's render applies it before the within-tile shape and the window."""

    def __init__(self, cfg):
        self.cache = StackCache(cfg["raw_dir"])
        self.fields = shading.load(cfg)
        self.dsettings = render._destreak_settings(cfg)
        self.destreak = self.reference = None
        if self.dsettings:
            from pipeline import destreak
            dcfg = {**cfg, "destreak": render._recorded(self.dsettings)}
            if self.dsettings.get("reference_from"):
                self.reference = lambda file: destreak.reference_file(file, dcfg)
            self.destreak = lambda img, ref=None: destreak.destreak_from_cfg(img, dcfg, ref)

    def __call__(self, t):
        h, w = int(t["height"]), int(t["width"])
        rows, cols = slice(0, h), slice(0, w)
        img = self.cache.read(t, rows, cols)
        if self.destreak is not None:
            ref = None
            if self.reference is not None:
                ref = self.cache.read({"file": self.reference(t["file"]), "index": t["index"]}, rows, cols)
            img = self.destreak(img, ref)
        field = self.fields.get((int(t["segment"]), t["tile"]))
        if field is not None:
            return np.divide(img, shading.gain_window(field, (h, w), rows, cols), dtype=np.float32)
        return np.asarray(img, np.float32)


def write_tiff(path, v):
    import tifffile
    atomic_write(path, lambda p: tifffile.imwrite(p, v, photometric="minisblack"))


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--out", required=True, help="export folder (tiles/, tilespecs.json, export.json)")
    p.add_argument("--window", nargs=2, type=float, metavar=("LO", "HI"), help="raw window for the 8-bit map")
    p.add_argument("--url-root", help="the export folder as the render job sees it (default: --out)")
    p.add_argument("--z", nargs=2, type=int, metavar=("Z0", "Z1"), help="only these selected slices (inclusive)")
    args = p.parse_args(argv)
    cfg = setup(args, deep_merge(render.DEFAULTS, shading.DEFAULTS))
    task, ntasks = task_info(args)
    out = Path(args.out)
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    plan = render.plan_geometry(cfg).sort_values(["z", "tile"]).reset_index(drop=True)
    if args.window:
        lo, hi = args.window
    else:
        stats = pd.read_csv(step_path(cfg, "preview", "stats.csv"), dtype={"tile": str})
        lo, hi = window_from_stats(stats, plan)
    if args.z:
        plan = plan[plan["z"].between(*args.z)].reset_index(drop=True)
    root = Path(args.url_root or out.resolve())
    if task == 0:
        specs = [tile_spec(r, f"file:{root / 'tiles' / tile_name(r['z'], r['tile'])}") for r in plan.to_dict("records")]
        atomic_write(out / "tilespecs.json", lambda f: Path(f).write_text(json.dumps(specs, indent=1)))
        meta = {"config": str(args.config), "window": [lo, hi], "window_rule": "given" if args.window else
                "1st percentile of preview p0_5, 99th percentile of p99_5 over the selected tile slices",
                "z": [int(plan["z"].min()), int(plan["z"].max())], "slices": int(plan["z"].nunique()),
                "tile_slices": int(len(plan)), "destreak": render._destreak_settings(cfg),
                "shading": shading.digest(cfg), "url_root": str(root)}
        atomic_write(out / "export.json", lambda f: Path(f).write_text(json.dumps(meta, indent=1)))
        log.info("%d tile specs, window %.1f-%.1f, written to %s", len(specs), lo, hi, out)
    mine = my_chunks(plan.to_dict("records"), task, ntasks)
    corr = Corrector(cfg)
    clip = []
    for i, t in enumerate(mine):
        path = out / "tiles" / tile_name(t["z"], t["tile"])
        if path.exists() and not args.overwrite:
            continue
        t0 = time.monotonic()
        v = to_8bit(corr(t), lo, hi)
        write_tiff(path, v)
        clip.append({"z": int(t["z"]), "tile": t["tile"], "frac_0": float(np.mean(v == 0)),
                     "frac_255": float(np.mean(v == 255)), "mean": float(v.mean())})
        log.info("%d/%d %s in %.0f s (at 0: %.4f %%, at 255: %.4f %%)", i + 1, len(mine), path.name,
                 time.monotonic() - t0, 100 * clip[-1]["frac_0"], 100 * clip[-1]["frac_255"])
    if clip:
        pd.DataFrame(clip).to_csv(out / "tiles" / f"clip_{task:03d}_{os.getpid()}.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
