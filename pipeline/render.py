"""Render: apply every correction once and write the volume's scale 0 as OME-Zarr.

``init`` (single job) freezes the output: per selected (z, tile) the composite transform
tile pixel -> aligned (``align ∘ stitch``) and the intensity levels go to ``tiles.csv``
(columns z, tile, file, index, height, width, a, b, tx, c, d, ty, lo, hi); the canvas, voxel
size, source slices of every output plane and the pixel-affecting settings go to
``render.json``; and the empty multiscale volume is created. These files and the done markers
live in the volume's own work folder ``render/<name without .ome.zarr>/`` (``volume_paths``),
so several renders, e.g. a 32 nm overview and a full-resolution region, can share an output_dir. ``run`` (array over
z-slabs of ``render.slab`` planes = one shard) renders slabs from that frozen plan only, so a
config edit between init and run cannot mix geometries; re-running init detects changed
inputs or settings via the digest in render.json (refusing to re-create a volume that exists without
--overwrite; a deleted volume's leftover render.json doesn't count). A finished slab leaves
``<work folder>/done/slab_{k:06d}`` holding that digest; markers of any other plan do not count.

Grey levels of a tile slice: raw values (destreaked when enabled), divided by the tile's flat-field
(``shading``), with ``patchgrid`` mapped by the tile position's within-tile shape, then scaled by its
window lo-hi from intensity/levels.csv (with patchgrid all three as one gain and one offset field
per tile slice). With ``patchsolve`` the shape is the tile slice's own (patchsolve's maps, per (z, tile)) in
place of the tile position's; with ``layoutrel`` the tile position's shape has its layout's relation composed in
(``patchgrid.load``). ``run`` refuses when the flat-fields, shapes or patch maps on disk are not the ones
init planned with (re-solved, or switched off): re-run init with --overwrite.

Geometry: output pixel (row i, col j) at downsample f is the mean of the aligned pixels
``origin_xy + (f*j, f*i) + [0, f)``. Pixel centres sit at integer coordinates (as in OpenCV).
With ``render.rotate_deg: 180`` every plane is rotated 180 degrees in x-y about the canvas centre:
pixel (i, j) then holds what (H-1-i, W-1-j) holds without it (a rotation, not a mirror image).

``render.append`` (diagnostic volumes while an acquisition grows, never a final volume): when the
inputs changed, init adds to the existing volume instead of refusing. The planes up to the last full
slab keep their pixels, transforms and levels; their slices must be the same files and positions as
before, else init refuses (e.g. a re-export that renumbered z) and the volume needs --overwrite. The
later planes (the old partial slab and the new slices) come from the current plan, moved into the
volume's frame by an affine fitted between the old and current transforms of the last kept slices:
a new global align solve may move every slice. Kept as well: the canvas (slices beyond it are cut
off, with a warning; ``render.append_margin_px`` adds room when a volume is created) and the fixed
window of ``render.intensity: false``. Elastic fields that also warp kept planes are not applied to
the new ones. Every scale grows in z, the kept slabs' markers carry over, and render.json keeps its
``created`` stamp, so pyramid redoes only shards whose source shards were rewritten.
"""

import hashlib
import json
import logging
import math
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import elastic, layoutrel, omezarr, patchgrid, patchsolve, shading, tilesolve, transforms
from .cli import atomic_write, base_parser, my_chunks, setup, task_info
from .config import deep_merge, get, removed_note, step_path
from .slices import StackCache, load_slices, voxel_size_nm, z_values

log = logging.getLogger(__name__)

DEFAULTS = {
    "render": {
        "name": None,               # volume folder in output_dir; null: <config name>.ome.zarr
        "downsample": 1,            # integer binning factor f in x, y and z (1 = full resolution)
        "bbox": None,               # [xmin, ymin, xmax, ymax] in aligned px to render a region; null = all
        "rotate_deg": 0,            # 180: the volume rotated in x-y about the canvas centre (not mirrored)
        "voxel_size_nm": None,      # the volume's voxel size in nm (number, or [x, y, z]), e.g. 8 for the nominal size;
                                    # null: from the raw files' headers (their median)
        "integer_shifts": True,     # round translation-only transforms to whole px (no interpolation blur)
        # Grey levels: true uses intensity/levels.csv (per-tile windows, balanced, smoothed, per-slice).
        # false maps every tile slice through one fixed raw window (render.window), so the raw data's
        # own tile-to-tile and slice-to-slice differences show.
        "intensity": True,
        "window": None,             # [lo, hi] raw values for intensity false; null: from preview stats
        # How overlapping tiles combine. seam: each pixel from the tile whose own edge is farthest,
        # switching along the middle of the overlap over ~seam_px (sharp, no ghosting where tiles
        # disagree by a few px). cut: the same switch with no transition at all. feather: linear
        # crossfade over blend_px from each tile edge.
        "blend": "cut",
        "local_blend": "cut",       # blend in slices of align's tile-level solve and elastic windows
        "seam_px": 32,              # seam: width of the switch between tiles, full-resolution px
        "blend_px": 256,            # feather: ramp width from each tile edge, full-resolution px
        "slab": 64,                 # planes per run work unit = shard z size
        "chunk": [64, 64, 64],      # inner chunk (z, y, x) that neuroglancer fetches
        "shard_xy": 1024,           # shard size in y and x
        "num_scales": 7,            # pyramid levels s0..s{n-1}; render writes s0, pyramid the rest
        "compression": "gzip",      # none | gzip | zstd | blosc; gzip is safe for neuroglancer
        "clahe": {
            "enabled": False,       # local contrast equalisation of each output plane (a second volume: a
                                    # config that only switches it on)
            "clip_limit": 1.5,      # cv2 CLAHE clip limit
            "tile_px": 256,         # CLAHE tile size in full-resolution px
        },
        "threads": 8,               # tiles rendered concurrently (does not change the output)
        # Diagnostic volumes while an acquisition grows, never a final volume: when the inputs changed,
        # init adds the new slices to the existing volume instead of refusing (see the module docstring).
        "append": False,
        "append_margin_px": 0,      # canvas margin when a volume is created: room for later slices' drift
    }
}


def volume_name(cfg):
    """render.name, else ``<config name>.ome.zarr`` (``volume.ome.zarr`` without a name)."""
    return str((cfg.get("render") or {}).get("name") or f"{cfg.get('name') or 'volume'}.ome.zarr")


def volume_paths(cfg):
    """(volume, work folder): output_dir/<name> and output_dir/work/render/<stem>/, which holds this
    volume's render.json, tiles.csv and done/ markers."""
    name = volume_name(cfg)
    return Path(cfg["output_dir"]) / name, step_path(cfg, "render", name.removesuffix(".zarr").removesuffix(".ome"))


# ----- init -----------------------------------------------------------------------------

BLENDS = ("seam", "cut", "feather")


def nominal_voxel_nm(v):
    """render.voxel_size_nm (a number, or [x, y, z] as check.voxel_size_nm) as [z, y, x] floats > 0."""
    xyz = [v] * 3 if isinstance(v, (int, float)) and not isinstance(v, bool) else v
    if not isinstance(xyz, (list, tuple)) or len(xyz) != 3 or not all(
            isinstance(a, (int, float)) and not isinstance(a, bool) and a > 0 for a in xyz):
        raise ValueError(f"render.voxel_size_nm must be a number > 0 or [x, y, z], got {v!r}")
    return [float(xyz[2]), float(xyz[1]), float(xyz[0])]


def _settings(cfg):
    """Validated render settings that shape the output (all but ``threads``)."""
    r = {k: v for k, v in cfg["render"].items() if k != "threads"}
    r["name"] = name = volume_name(cfg)
    if Path(name).name != name or not name.endswith(".zarr"):
        raise ValueError(f"render.name must be a folder name ending in .zarr, got {name!r}")
    for key in ("blend", "local_blend"):
        if r[key] not in BLENDS:
            raise ValueError(f"render.{key} must be one of {BLENDS}, got {r[key]!r}")
    f = r["downsample"]
    if isinstance(f, bool) or not isinstance(f, int) or f < 1:
        raise ValueError(f"render.downsample must be an integer >= 1, got {f!r}")
    if r["compression"] not in omezarr.COMPRESSORS:
        raise ValueError(f"render.compression must be one of {sorted(omezarr.COMPRESSORS)}")
    b = r["bbox"]
    if b is not None and (len(b) != 4 or b[2] <= b[0] or b[3] <= b[1]):
        raise ValueError(f"render.bbox must be [xmin, ymin, xmax, ymax] with max > min, got {b}")
    if r["rotate_deg"] not in (0, 180):
        raise ValueError(f"render.rotate_deg must be 0 or 180, got {r['rotate_deg']!r}")
    if not r["rotate_deg"]:
        del r["rotate_deg"]   # unrotated: the same plan digest as volumes rendered before the setting existed
    if r["voxel_size_nm"] is None:
        del r["voxel_size_nm"]   # from the headers: the same plan digest as before the setting existed
    else:
        r["voxel_size_nm"] = nominal_voxel_nm(r["voxel_size_nm"])
    del r["append"]           # how init treats an existing volume, not what a plan renders
    m = r["append_margin_px"]
    if isinstance(m, bool) or not isinstance(m, int) or m < 0:
        raise ValueError(f"render.append_margin_px must be an integer >= 0, got {m!r}")
    if not m:
        del r["append_margin_px"]   # as rotate_deg
    return r


def _require(path, step):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the {step} step first")
    return path


# Absolute tolerance: np.allclose's default rtol=1e-5 would accept a 0.1 px offset at x = 10^4 px.
def _whole(v, tol=1e-6):
    """True if every value is an integer to within ``tol``."""
    v = np.asarray(v, float)
    return bool(np.all(np.abs(v - np.round(v)) <= tol))


def _tile_plan(cfg):
    """Per selected (z, tile): file, index, size, transform tile -> aligned, levels lo/hi."""
    plan = plan_geometry(cfg)
    if not cfg["render"]["intensity"]:
        plan["lo"], plan["hi"] = _fixed_window(cfg, plan)
        log.info("render.intensity false: one raw window %g-%g for every tile slice", *plan[["lo", "hi"]].iloc[0])
        return plan
    from .intensity import levels_path   # intensity.output: a variant's own levels
    levels = levels_path(cfg)
    if levels.exists():
        lv = pd.read_csv(levels, dtype={"tile": str})[["z", "tile", "lo", "hi"]]
        plan = plan.merge(lv, on=["z", "tile"], how="left", validate="many_to_one")
    else:
        plan["lo"] = plan["hi"] = np.nan
    n = int(plan["lo"].isna().sum())
    if n:
        log.warning("%s has no levels for %d of %d (z, tile): those tile slices are scaled to their "
                    "own p0.5/p99.5", levels, n, len(plan))
    return plan


def plan_geometry(cfg):
    """Per selected (z, tile): file, index, size, segment, transform tile -> aligned as render places the tile
    (align's tile-level solve where it has one, else align after stitch; whole-px shifts with integer_shifts),
    and blend."""
    sl = load_slices(cfg)
    if sl.empty:
        raise ValueError("no slices selected")
    stitch = transforms.read_csv(_require(step_path(cfg, "stitch", "tiles.csv"), "stitch"), ["z", "tile"])
    align = transforms.read_csv(_require(step_path(cfg, "align", "transforms.csv"), "align"), ["z"])
    keys = list(zip(sl["z"], sl["tile"]))
    missing = [k for k in keys if k not in stitch or k[0] not in align]
    if missing:
        raise ValueError(f"{len(missing)} selected (z, tile) lack a stitch or align transform, "
                         f"e.g. {missing[:3]}: re-run stitch merge / align solve")
    # Slices in align's tile-level solve windows: their own tile -> aligned transforms.
    local_path = step_path(cfg, "align", "local_tiles.csv")
    local = transforms.read_csv(local_path, ["z", "tile"]) if local_path.exists() else {}
    mats = []
    for z, tile in keys:
        T = local[(z, tile)] if (z, tile) in local else transforms.compose(align[z], stitch[(z, tile)])
        if cfg["render"]["integer_shifts"] and transforms.is_translation(T):
            # floor(x + 0.5), not rint: half-pixel shifts must round the same way for every z.
            T = transforms.translation(*np.floor(T[:, 2] + 0.5))
        mats.append(T)
    plan = sl[["z", "tile", "file", "index", "height", "width", "segment"]].copy()
    plan[transforms.COLUMNS] = np.array(mats).reshape(-1, 6)
    local_z = {z for z, _ in local}
    fields = elastic.load(cfg)
    if fields:
        local_z |= {int(z) for z in fields["weights"]}
    plan["blend"] = np.where(plan["z"].isin(local_z), cfg["render"]["local_blend"], cfg["render"]["blend"])
    if local_z:
        log.info("%d slices from align's tile-level solve or elastic windows (blend %s there)", len(local_z),
                 cfg["render"]["local_blend"])
    return plan


def _fixed_window(cfg, plan):
    """render.window, else the 1st percentile of the selected tile slices' p0.5 and the 99th
    percentile of their p99.5 in preview/stats.csv (covers nearly every tile slice, clips few)."""
    window = cfg["render"]["window"]
    if window is not None:
        lo, hi = (float(v) for v in window)
    else:
        path = _require(step_path(cfg, "preview", "stats.csv"), "preview")
        st = pd.read_csv(path, dtype={"tile": str}).merge(plan[["z", "tile"]], on=["z", "tile"])
        if st.empty:
            raise ValueError(f"{path} has none of the selected tile slices: run preview")
        lo, hi = np.percentile(st["p0_5"], 1), np.percentile(st["p99_5"], 99)
    if not hi > lo:
        raise ValueError(f"render.window must be [lo, hi] with hi > lo, got [{lo}, {hi}]")
    return lo, hi


def _canvas(plan, bbox, margin=0):
    """(x0, y0, width, height) of the full-resolution canvas in aligned px; ``margin`` px added on
    every side of the data (not of a given bbox)."""
    if bbox is None:
        boxes = np.array([transforms.bbox(transforms.from_row(r), r["width"], r["height"])
                          for r in plan.to_dict("records")])
        bbox = (*boxes[:, :2].min(axis=0), *boxes[:, 2:].max(axis=0))
        # One stray transform (e.g. a failed alignment) would silently inflate every plane.
        by_z = pd.DataFrame(boxes, columns=["x0", "y0", "x1", "y1"]).groupby(plan["z"].to_numpy())
        extent = np.c_[by_z["x1"].max() - by_z["x0"].min(), by_z["y1"].max() - by_z["y0"].min()]
        typical = np.median(extent, axis=0)
        size = np.array(bbox[2:]) - bbox[:2]
        if np.any(size > 1.5 * typical):
            log.warning("canvas %s px (x, y) is over 1.5x the median slice extent %s: check "
                        "align/transforms.csv for outliers, or set render.bbox", size.round(), typical.round())
        bbox = (bbox[0] - margin, bbox[1] - margin, bbox[2] + margin, bbox[3] + margin)
    x0, y0 = math.floor(bbox[0]), math.floor(bbox[1])
    return x0, y0, math.ceil(bbox[2]) - x0, math.ceil(bbox[3]) - y0


def frame(cfg):
    """The volume frame init would create now: {origin_xy, canvas_size_xy, downsample, rotated, plan}
    (plan: the tile plan, transform tile -> aligned per (z, tile)), for mapping tiles to volume voxels
    before the volume exists."""
    s = _settings(cfg)
    plan = _tile_plan(cfg)
    x0, y0, w, h = _canvas(plan, s["bbox"], s.get("append_margin_px", 0))
    return {"origin_xy": [x0, y0], "canvas_size_xy": [w, h], "downsample": s["downsample"],
            "rotated": s.get("rotate_deg", 0) == 180, "plan": plan}


def to_volume(frame, T):
    """2x3 transform: tile px -> volume voxels (output px of ``frame``) for a tile -> aligned T."""
    f = frame["downsample"]
    M = np.array(T, float).copy()
    M[:, 2] -= frame["origin_xy"]
    M /= f
    M[:, 2] -= (f - 1) / (2 * f)   # aligned px centre c -> output px (c - (f - 1) / 2) / f
    if frame["rotated"]:
        W, H = (int(np.ceil(v / f)) for v in frame["canvas_size_xy"])
        M = np.array([[-1.0, 0, W - 1], [0, -1.0, H - 1]]) @ np.r_[M, [[0, 0, 1]]]
    return M


def plane_sources(zs, f):
    """Source slices [(z, weight), ...] of every output plane: plane k is the mean of the k-th group of f
    consecutive selected slices (neighbours by position in ``zs``, which may skip z), so at f = 1 a plane
    is a slice."""
    return [[(z, 1.0 / len(g)) for z in g] for g in (zs[i:i + f] for i in range(0, len(zs), f))]


def _refuse_zcorrect(cfg):
    """The slice-thickness step (zcorrect) is no longer part of the pipeline: a config that switches it on
    asks for planes render does not make any more. (pipeline/preflight.py says the same before a run.)"""
    if get(cfg, "zcorrect.enabled", False):
        raise ValueError(f"zcorrect.enabled: true, but {removed_note('zcorrect')}: render no longer applies a "
                         "slice-thickness correction. Delete the zcorrect section from the config")


def _destreak_settings(cfg):
    """Full destreak section (module defaults + config) when enabled, else None."""
    if not get(cfg, "destreak.enabled", False):
        return None
    from . import destreak
    p = deep_merge(getattr(destreak, "DEFAULTS", {}), {"destreak": cfg["destreak"]})["destreak"]
    if hasattr(destreak, "settings"):
        destreak.settings({"destreak": p})
    if p.get("reference_from") is None and p.get("mode") is None:
        log.warning("destreak is enabled without a reference (destreak.reference_from / reference_to): the "
                    "FILTER-ONLY path is used, which also removes the image's own structure along the stripes. "
                    "Set destreak.mode: filter to state that choice, or give the reference detector's files")
    # mode says how the path was chosen, not what is done to the pixels: left out so plan and refstats
    # digests stay those of volumes made before the setting existed
    p.pop("mode", None)
    return p


def _recorded(settings):
    """Destreak settings as ``_destreak_settings`` records them (without mode), for use: how the path was
    chosen was checked when they were recorded, so no default mode is applied to them again."""
    return {**settings, "mode": None}


def _check_references(cfg, plan, settings):
    """With a destreak reference: every planned file's reference file exists, with its slices and size."""
    if not settings or not settings.get("reference_from"):
        return
    from . import destreak
    dcfg = {"destreak": _recorded(settings)}
    destreak.settings(dcfg)
    cache = StackCache(cfg["raw_dir"])
    bad = []
    for file, rows in plan.groupby("file"):
        ref = destreak.reference_file(file, dcfg)
        try:
            n, h, w = cache.get(ref).shape
        except (OSError, ValueError) as e:
            bad.append(f"{ref} ({type(e).__name__}: {e})")
            continue
        _, h0, w0 = cache.get(file).shape
        if (h, w) != (h0, w0) or n <= int(rows["index"].max()):
            bad.append(f"{ref}: {n} slices of {h} x {w} px, {file} needs {int(rows['index'].max()) + 1} of {h0} x {w0}")
    if bad:
        raise ValueError(f"destreak reference files missing or not matching for {len(bad)} raw files, e.g. "
                         + "; ".join(bad[:3]))
    log.info("destreak: stripe parts swapped from reference files (%d checked)", plan["file"].nunique())


def plan_meta(cfg):
    """(meta, plan): the render plan init would freeze now, with its digest in meta["digest"]; nothing is written
    (e.g. to check that a code change leaves an existing volume's plan digest as it is)."""
    s = _settings(cfg)
    _refuse_zcorrect(cfg)
    f = s["downsample"]
    plan = _tile_plan(cfg)
    zs = z_values(plan)
    x0, y0, w, h = _canvas(plan, s["bbox"], s.get("append_margin_px", 0))
    vz, vy, vx = voxel_size_nm(cfg, plan["file"].unique())
    if "voxel_size_nm" in s:
        log.info("voxel size from render.voxel_size_nm, %s nm (z, y, x); the raw headers give %.7g, %.7g, %.7g nm",
                 s["voxel_size_nm"], vz, vy, vx)
        vz, vy, vx = s["voxel_size_nm"]
    planes = plane_sources(zs, f)
    meta = {
        "volume": s["name"],
        "origin_xy": [x0, y0],
        "canvas_size_xy": [w, h],
        "shape": [len(planes), math.ceil(h / f), math.ceil(w / f)],
        "voxel_nm": [vz * f, vy * f, vx * f],
        "downsample": f,
        # Always false since the slice-thickness step was removed (26 Nov 2026). The key stays because it is
        # part of the digest below: without it every existing volume would count as changed.
        "zcorrected": False,
        "shard": [s["slab"], s["shard_xy"], s["shard_xy"]],
        "settings": s,
        "destreak": _destreak_settings(cfg),
        "shading": shading.digest(cfg),
        "elastic": elastic.load(cfg),
        "planes": planes,
    }
    pg = patchgrid.digest(cfg)
    if pg is not None:   # only when on: the same plan digest as volumes rendered before patchgrid existed
        patchgrid.load(cfg)   # missing shapes fail here, not in every run task
        meta["patchgrid"] = pg
    ps = patchsolve.digest(cfg)
    if ps is not None:   # likewise: per-slice patch maps (in place of the per-segment shapes) only when on
        patchsolve.load(cfg)
        meta["patchsolve"] = ps
    lr = layoutrel.digest(cfg)
    if lr is not None:   # likewise: the layout relations composed into the shapes (in patchgrid's digest too)
        meta["layoutrel"] = lr
    warps = _warps_for(tilesolve.load_warps(cfg), zs)
    if warps:   # likewise only when there are any
        meta["local_warps"] = warps
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    digest.update(plan.to_csv(index=False).encode())
    meta["digest"] = digest.hexdigest()
    return meta, plan


def init(cfg, overwrite=False):
    """Freeze the render plan and create the empty volume. Returns an exit code."""
    meta, plan = plan_meta(cfg)
    s = meta["settings"]
    zs = z_values(plan)
    _check_references(cfg, plan, meta["destreak"])

    root, wdir = volume_paths(cfg)
    wdir.mkdir(parents=True, exist_ok=True)
    meta_path = wdir / "render.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if old and not root.exists():   # the volume was deleted: its record and markers describe nothing
        log.info("%s is from a volume that no longer exists (%s): starting a new one", meta_path, root)
        old = {}
    if old and not overwrite:
        if old.get("digest") == meta["digest"] and (root / "zarr.json").exists():
            log.info("%s matches the current inputs and settings: volume kept", meta_path)
            return 0
        if cfg["render"]["append"] and (root / "zarr.json").exists():
            return _append(cfg, s, plan, old, root, wdir)
        log.error("render inputs or settings changed since %s was written: re-run init with "
                  "--overwrite to re-create %s (deletes everything rendered so far)", meta_path, root)
        return 1
    # render.json goes last: it marks a complete init.
    meta_path.unlink(missing_ok=True)
    shutil.rmtree(wdir / "done", ignore_errors=True)
    shutil.rmtree(root, ignore_errors=True)
    omezarr.create(root, meta["shape"], meta["voxel_nm"], num_scales=s["num_scales"], chunk=s["chunk"],
                   shard=meta["shard"], compression=s["compression"], name=cfg.get("name") or "volume")
    # After the digest: when the arrays were made (pyramid markers older than this don't count), by the
    # file system's clock like the markers; kept when init appends and rewrites the arrays' metadata.
    meta["created"] = _created_stamp(root, s["num_scales"])
    atomic_write(wdir / "tiles.csv", lambda p: plan.to_csv(p, index=False))
    atomic_write(meta_path, lambda p: Path(p).write_text(json.dumps(meta, indent=1)))
    n_slabs = math.ceil(meta["shape"][0] / s["slab"])
    log.info("created %s: shape %s (z, y, x), voxel %s nm, origin %s, %d slices -> %d planes in %d slabs "
             "(run array size <= %d)", root, meta["shape"], meta["voxel_nm"], meta["origin_xy"], len(zs),
             len(meta["planes"]), n_slabs, n_slabs)
    return 0


def _created_stamp(root, num_scales):
    """The newest modification time of the volume's array metadata files (made together by init)."""
    return max((Path(root) / f"s{k}" / "zarr.json").stat().st_mtime for k in range(num_scales))


def _anchor(old_plan, plan, zs, extent):
    """Affine taking the current plan's aligned frame onto the old plan's, fitted by least squares on
    the tile corners of slices ``zs`` that both plans hold (same file and position). A translation
    when the linear part would move no point of an ``extent`` px canvas by more than 0.5 px against
    one, so translation-only tile transforms stay translations (whole px, no interpolation)."""
    key = ["z", "tile", "file", "index"]
    both = old_plan[old_plan["z"].isin(zs)].astype({"file": str}).merge(
        plan.astype({"file": str}), on=key, suffixes=("_old", ""))
    if both.empty:
        raise ValueError("render.append: none of the last rendered slices is in the current plan")
    src, dst = [], []
    for r in both.to_dict("records"):
        pts = transforms.corners(r["width"], r["height"])
        src.append(transforms.apply(transforms.from_row(r), pts))
        dst.append(transforms.apply(transforms.from_row({k: r[f"{k}_old"] for k in transforms.COLUMNS}), pts))
    src, dst = np.concatenate(src), np.concatenate(dst)
    C = np.linalg.lstsq(np.c_[src, np.ones(len(src))], dst, rcond=None)[0].T
    if np.abs(C[:, :2] - np.eye(2)).max() * extent <= 0.5:
        return transforms.translation(*np.median(dst - src, axis=0))
    return C


def _warps_for(warps, zs):
    """align's per-tile warps ({"z/tile": field}) of the slices ``zs`` only."""
    keep = {int(z) for z in zs}
    return {k: v for k, v in (warps or {}).items() if int(k.split("/")[0]) in keep}


def _elastic_for(fields, kept_last, zs):
    """``fields`` (align's elastic.json) with the weights of slices ``zs`` only, and without the fields
    that also warp slices up to ``kept_last`` (already rendered: warping only the new ones would cut
    the volume where they meet). Returns (fields or None, [(field, first z, last z) left out])."""
    if not fields:
        return None, []
    span = {}
    for z, entries in fields["weights"].items():
        for i, _ in entries:
            a, b = span.get(i, (int(z), int(z)))
            span[i] = (min(a, int(z)), max(b, int(z)))
    keep = {i for i, (a, _) in span.items() if a > kept_last}
    weights = {}
    for z, entries in fields["weights"].items():
        if int(z) in zs and [e for e in entries if e[0] in keep]:
            weights[z] = [e for e in entries if e[0] in keep]
    dropped = sorted((i, *ab) for i, ab in span.items() if i not in keep and ab[1] > kept_last)
    return ({"fields": fields["fields"], "weights": weights} if weights else None), dropped


def _append(cfg, s, plan, old, root, wdir):
    """render.append: add the current plan's new slices to the volume of ``old`` (its render.json),
    keeping the planes up to its last full slab. Returns an exit code."""
    if old.get("zcorrected"):   # a volume made with the former slice-thickness step (zcorrect)
        log.error("render.append: %s was made with the slice-thickness correction (zcorrect, since removed from "
                  "the pipeline), so its planes interpolate between slices and none can be added: re-create it "
                  "(init --overwrite)", root.name)
        return 1
    differ = sorted(k for k in (set(s) | set(old["settings"])) - {"append_margin_px"}
                    if s.get(k) != old["settings"].get(k))
    if differ:
        log.error("render.append: render settings %s differ from those %s was made with: re-create it "
                  "(init --overwrite)", differ, root.name)
        return 1
    slab, n_old = int(s["slab"]), int(old["shape"][0])
    kept = n_old // slab * slab                       # planes kept: whole slabs only
    planes = [[[int(z), float(w)] for z, w in p] for p in plane_sources(z_values(plan), s["downsample"])]
    old_plan = pd.read_csv(wdir / "tiles.csv", dtype={"tile": str, "file": str})
    kept_z = {z for p in old["planes"][:kept] for z, _ in p}
    key = ["z", "tile", "file", "index"]

    def rows(p):
        return p.loc[p["z"].isin(kept_z), key].astype(str).sort_values(key).reset_index(drop=True)

    if planes[:kept] != old["planes"][:kept] or not rows(old_plan).equals(rows(plan)):
        log.error("render.append: the slices of the %d planes already rendered changed (e.g. a re-export "
                  "renumbered z, or the selection or exclusions changed): re-create %s (init --overwrite)",
                  kept, root.name)
        return 1

    (ox, oy), (w, h) = old["origin_xy"], old["canvas_size_xy"]
    new = plan[~plan["z"].isin(kept_z)].copy()
    ref = sorted(set(old_plan["z"]))[-16:]           # the last slices of the volume, kept or re-rendered
    C = _anchor(old_plan, plan, ref, max(w, h))
    if len(new):
        mats = []
        for r in new.to_dict("records"):
            T = transforms.compose(C, transforms.from_row(r))
            if s["integer_shifts"] and transforms.is_translation(T):
                T = transforms.translation(*np.floor(T[:, 2] + 0.5))
            mats.append(np.round(T, 10))   # the same plan (digest) when init runs again on the same inputs
        new[transforms.COLUMNS] = np.array(mats).reshape(-1, 6)
        if not cfg["render"]["intensity"]:            # the volume's one window, not one from today's stats
            new["lo"], new["hi"] = old_plan["lo"].iloc[0], old_plan["hi"].iloc[0]
        boxes = np.array([transforms.bbox(transforms.from_row(r), r["width"], r["height"])
                          for r in new.to_dict("records")])
        beyond = max(ox - boxes[:, 0].min(), oy - boxes[:, 1].min(), boxes[:, 2].max() - ox - w,
                     boxes[:, 3].max() - oy - h, 0)
        if beyond > 0:
            log.warning("render.append: new slices reach up to %.0f px beyond the volume's canvas and are cut "
                        "off there (render.append_margin_px gives room when a volume is created)", beyond)
    fields, dropped = _elastic_for(elastic.load(cfg), max(kept_z, default=-1), set(new["z"]))
    for i, a, b in dropped:
        log.warning("render.append: elastic field %d (slices %d-%d) also warps planes already rendered: not "
                    "applied to the new ones (a full render applies it)", i, a, b)
    merged = pd.concat([old_plan[old_plan["z"].isin(kept_z)], new], ignore_index=True)[list(plan.columns)]
    merged = merged.sort_values(["z", "tile"], kind="stable").reset_index(drop=True)

    meta = {k: v for k, v in old.items() if k not in ("digest", "created", "patchgrid", "patchsolve", "layoutrel")}
    meta.update(shape=[len(planes), *old["shape"][1:]], settings=s, destreak=_destreak_settings(cfg),
                shading=shading.digest(cfg), elastic=fields, planes=planes)
    _check_references(cfg, plan, meta["destreak"])
    pg = patchgrid.digest(cfg)
    if pg is not None:
        patchgrid.load(cfg)
        meta["patchgrid"] = pg
    ps = patchsolve.digest(cfg)
    if ps is not None:
        patchsolve.load(cfg)
        meta["patchsolve"] = ps
    lr = layoutrel.digest(cfg)
    if lr is not None:
        meta["layoutrel"] = lr
    meta.pop("local_warps", None)
    warps = _warps_for(tilesolve.load_warps(cfg), merged["z"])
    if warps:
        meta["local_warps"] = warps
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    digest.update(merged.to_csv(index=False).encode())
    meta["digest"] = digest.hexdigest()
    if meta["digest"] == old["digest"]:
        log.info("render.append: nothing new for %s: volume kept", root.name)
        return 0

    # Before growing the arrays: a volume made before the stamp existed is dated by their metadata files.
    meta["created"] = old.get("created") or _created_stamp(root, s["num_scales"])
    omezarr.grow(root, meta["shape"], s["num_scales"])
    done = wdir / "done"
    for m in sorted(done.glob("slab_*")):              # kept slabs stay done, the rest are redone
        k = int(m.name.removeprefix("slab_"))
        if k >= kept // slab:
            m.unlink()
        elif _done(m, old["digest"]) or _done(m, meta["digest"]):
            atomic_write(m, lambda p: Path(p).write_text(meta["digest"] + "\n"))
    atomic_write(wdir / "tiles.csv", lambda p: merged.to_csv(p, index=False))
    atomic_write(wdir / "render.json", lambda p: Path(p).write_text(json.dumps(meta, indent=1)))
    shift = transforms.apply(C, [[ox + w / 2, oy + h / 2]])[0] - [ox + w / 2, oy + h / 2]
    log.info("render.append: %s planes 0-%d kept, planes %d-%d from the current plan (%d slices new; moved "
             "into the volume's frame by (%.1f, %.1f) px at the canvas centre): shape %s", root.name, kept - 1,
             kept, len(planes) - 1, len(set(new["z"]) - set(old_plan["z"])), *shift, meta["shape"])
    return 0


def plane_meta(cfg, old_meta, f, **settings):
    """A plan for rendering single slices at downsample f on an earlier render's canvas and elastic
    fields (``old_meta``, its render.json), with the config's grey-level corrections (destreak,
    flat-field, patchgrid shapes) as init records them: for QC tools that compare slices rendered
    with the current levels (``_tile_plan``) against an old volume. The levels are windows on the
    corrected values, so a plan that kept the old volume's corrections would misrender them.
    settings: render settings to override (e.g. clahe)."""
    w, h = old_meta["canvas_size_xy"]
    meta = {k: v for k, v in old_meta.items() if k not in ("patchgrid", "patchsolve", "layoutrel")}
    meta.update({"downsample": f, "shape": [1, math.ceil(h / f), math.ceil(w / f)],
                 "settings": {**old_meta["settings"], "downsample": f, **settings},
                 "destreak": _destreak_settings(cfg), "shading": shading.digest(cfg)})
    for name, d in (("patchgrid", patchgrid.digest(cfg)), ("patchsolve", patchsolve.digest(cfg)),
                    ("layoutrel", layoutrel.digest(cfg))):
        if d is not None:
            meta[name] = d
    return meta


# ----- run ------------------------------------------------------------------------------

def _edge_distance(start, n, size, f):
    """Full-res distance to the nearer tile edge of n downsampled pixels whose f-blocks start at
    full-res index ``start`` of a tile ``size`` px long."""
    centre = start + f * np.arange(n) + (f - 1) / 2
    return np.minimum(centre + 0.5, size - 0.5 - centre)


def _ramp(start, n, size, f, blend):
    """Feathering weight: linear from the tile edge over ``blend`` full-res px."""
    d = _edge_distance(start, n, size, f)
    return (np.clip(d / blend, 0, 1) if blend > 0 else np.ones(n)).astype(np.float32)


SEAM_CAP = 30.0   # seam: edge distances are capped at SEAM_CAP * tau (weights stay within float32)


def _seam_weight(dr, dc, seam_px):
    """Seam weights exp((min(dr, cap) + min(dc, cap)) / tau), tau = seam_px / 2, cap = 30 tau, for
    full-res distances to the tile's row edges (dr) and column edges (dc). Normalised over two
    tiles side by side (same rows) the row terms cancel, leaving a logistic switch of width
    ~seam_px where their column-edge distances are equal: along the middle of the overlap, right
    up to the outer border (a nearest-edge distance would fall back to 50/50 there). Works for
    overlaps up to 2 cap = 30 x seam_px wide."""
    tau = max(float(seam_px), 1e-3) / 2
    a = np.minimum(dr / tau, SEAM_CAP)
    b = np.minimum(dc / tau, SEAM_CAP)
    return np.exp(np.add.outer(a, b) - 2 * SEAM_CAP).astype(np.float32)


def _normalise(img, lo, hi):
    """Raw intensities -> float32 [0, 1]; missing lo/hi fall back to the image's p0.5/p99.5."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        lo, hi = np.percentile(img[::4, ::4], (0.5, 99.5))
    v = np.subtract(img, np.float32(lo), dtype=np.float32)
    v *= np.float32(1.0 / max(float(hi) - float(lo), 1e-6))
    return np.clip(v, 0, 1, out=v)


def _clahe(img, valid, clip_limit, tile):
    """CLAHE of a uint8 plane over ``tile``-px tiles; no-data pixels (``~valid``) end up 0.

    No-data is first filled with values drawn from the plane's own histogram: a block of zeros
    would skew the CLAHE tiles at the data's edge, which moves with the drift from plane to plane.
    The fill is written into ``img`` itself (no plane-sized copy): pass a copy to keep the input.
    """
    invalid = ~valid
    n = int(np.count_nonzero(invalid))
    if 0 < n < img.size:
        p = cv2.calcHist([img], [0], valid.view(np.uint8), [256], [0, 256]).ravel().astype(float)
        fill = np.random.default_rng(0).choice(256, 1 << 16, p=p / p.sum()).astype(np.uint8)
        img[invalid] = np.resize(fill, n)
    grid = (math.ceil(img.shape[1] / tile), math.ceil(img.shape[0] / tile))
    out = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=grid).apply(img)
    out[invalid] = 0
    return out


class _Renderer:
    """Renders output planes from the plan frozen by init (render.json + render/tiles.csv)."""

    def __init__(self, cfg, meta, plan, pool):
        s = meta["settings"]
        self.f = int(meta["downsample"])
        self.origin = np.asarray(meta["origin_xy"], float)
        self.shape = tuple(meta["shape"][1:])
        self.blend = float(s["blend_px"])
        self.mode, self.seam = s["blend"], float(s["seam_px"])
        self.clahe = s["clahe"]
        self.pool = pool
        self.cache = StackCache(cfg["raw_dir"])
        self.tiles = {z: g.to_dict("records") for z, g in plan.groupby("z")}
        self.elastic = meta.get("elastic")
        # align's per-tile warps: {(z, tile): field in tile px}, applied on top of the tile's transform
        self.warps = {(int(k.split("/")[0]), k.split("/", 1)[1]): f for k, f in (meta.get("local_warps") or {}).items()}
        self.shading = shading.load(cfg) if meta.get("shading") else {}
        # patchgrid: per (segment, tile) its shape; flat-field and shape fused into fields once per tile position
        self.shapes, self.R = patchgrid.load(cfg) if meta.get("patchgrid") else ({}, None)
        if meta.get("patchgrid") and self.R is None:   # the plan's levels are windows on shape-corrected values
            raise ValueError("the render plan applies patchgrid shapes but patchgrid.enabled is false in the config")
        # patchsolve: a shape per (z, tile) instead (patchgrid's composed with the slice's own patch maps)
        self.per_slice = bool(meta.get("patchsolve"))
        if self.per_slice:
            self.shapes, self.R = patchsolve.load(cfg)
            if self.R is None:
                raise ValueError("the render plan applies patchsolve maps but patchsolve.enabled is false in the config")
        self.fields = {}
        self.segment = dict(zip(plan["z"], plan["segment"])) if "segment" in plan else {}
        self.kept = {}
        self.destreak = self.reference = None
        if meta.get("destreak"):
            from . import destreak
            dcfg = {**cfg, "destreak": _recorded(meta["destreak"])}
            if meta["destreak"].get("reference_from"):   # swap from a second detector's same slice
                self.reference = lambda file: destreak.reference_file(file, dcfg)
                self.destreak = lambda img, ref: destreak.destreak_from_cfg(img, dcfg, ref)
            else:
                self.destreak = lambda img, ref=None: destreak.destreak_from_cfg(img, dcfg)

    def plane(self, sources, keep=()):
        """uint8 plane = weighted mean of its source slices (0 = no data), then CLAHE.

        Source slices whose z is in ``keep`` (the next plane's sources) are kept for reuse. init's plans
        never share a slice between planes; the plan of a volume made with the former slice-thickness
        step does (consecutive planes interpolate between mostly the same two slices).
        """
        kept, self.kept = self.kept, {}
        # Submit every tile up front so the source slices render concurrently.
        jobs = {z: [self.pool.submit(self._tile, t) for t in self.tiles.get(z, [])]
                for z, _ in sources if z not in kept}
        slices = []
        for z, w in sources:
            s = kept[z] if z in kept else self._warp(z, *self._slice(jobs.pop(z)))
            if z in keep:
                self.kept[z] = s
            slices.append((w, *s))
        if len(slices) == 1:
            _, val, valid = slices[0]
        else:
            # Normalise by the weights of slices that have data, so drift edges don't darken.
            val, den = np.zeros(self.shape, np.float32), np.zeros(self.shape, np.float32)
            for w, acc, ok in slices:
                val += np.float32(w) * acc
                den += np.float32(w) * ok
            valid = den > 0
            np.divide(val, den, out=val, where=valid)
        out = cv2.convertScaleAbs(val, alpha=255.0)   # rounds to uint8; val (maybe kept) is untouched
        if self.clahe["enabled"]:
            out = _clahe(out, valid, self.clahe["clip_limit"], max(1.0, self.clahe["tile_px"] / self.f))
        return out

    def _slice(self, futures):
        """Blend one slice's placed tiles: (values in [0, 1], valid mask) over the output plane.

        Weighted tiles (seam, feather) are averaged; cut tiles give each pixel to the tile with the
        highest score (in submission order on ties, so the result is reproducible).
        """
        acc, wsum = np.zeros(self.shape, np.float32), np.zeros(self.shape, np.float32)
        cut = False
        while futures:   # in submission order (reproducible sums); each result freed once added
            placed = futures.pop(0).result()
            if placed is None:
                continue
            win, vw, ww, cut = placed
            if cut:   # wsum holds the best score so far, acc its value
                better = ww > wsum[win]
                acc[win] = np.where(better, vw, acc[win])
                wsum[win] = np.where(better, ww, wsum[win])
            else:
                acc[win] += vw
                wsum[win] += ww
        valid = wsum > 0
        if not cut:
            np.divide(acc, wsum, out=acc, where=valid)
        return acc, valid

    def _warp(self, z, val, valid, block=2048, step=16):
        """Slice z moved by its share of align's elastic fields (unchanged if none applies).

        Output pixel q takes the slice at q - D(q) (D: displacement of the content, full-res px;
        smooth, so evaluating it at q instead of q - D is exact to well under a pixel). D is
        evaluated every ``step`` output px and interpolated; rows are remapped in blocks.
        """
        if not self.elastic or str(int(z)) not in self.elastic["weights"]:
            return val, valid
        f, (H, W) = self.f, self.shape
        cols = step * np.arange(-(-W // step)) + (step - 1) / 2   # resize's sample centres
        rows = step * np.arange(-(-H // step)) + (step - 1) / 2
        dx, dy = elastic.displacement(self.elastic, z, self.origin[0] + f * cols + (f - 1) / 2,
                                      self.origin[1] + f * rows + (f - 1) / 2)
        size = (len(cols) * step, len(rows) * step)
        dx = cv2.resize((dx / f).astype(np.float32), size, interpolation=cv2.INTER_LINEAR)[:H, :W]
        dy = cv2.resize((dy / f).astype(np.float32), size, interpolation=cv2.INTER_LINEAR)[:H, :W]
        margin = int(np.ceil(np.abs(dy).max())) + 2
        out, ok = np.zeros_like(val), np.zeros(valid.shape, bool)
        src_ok = valid.astype(np.float32)
        xs = np.arange(W, dtype=np.float32)
        for r0 in range(0, H, block):
            r1 = min(H, r0 + block)
            s0, s1 = max(0, r0 - margin), min(H, r1 + margin)
            mx = xs[None, :] - dx[r0:r1]
            my = np.arange(r0, r1, dtype=np.float32)[:, None] - dy[r0:r1] - s0
            out[r0:r1] = cv2.remap(val[s0:s1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            ok[r0:r1] = cv2.remap(src_ok[s0:s1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=0) > 0.5
        return out, ok

    def _tile(self, t):
        """Read, normalise, downsample and place one tile slice.

        Returns (output window, weighted values, weights) for the window of the output plane
        the tile covers, or None if it misses the canvas.
        """
        f, (H, W) = self.f, self.shape
        T = transforms.from_row(t)
        h, w = int(t["height"]), int(t["width"])
        # Only the rows/cols that land on the canvas (all of them unless render.bbox crops).
        canvas = self.origin + f * np.array([[0, 0], [W, 0], [0, H], [W, H]], float)
        box = transforms.apply(transforms.invert(T), canvas)
        c0, r0 = (int(q) for q in np.maximum(np.floor(box.min(axis=0)) - f - 1, 0))
        c1, r1 = (int(q) for q in np.minimum(np.ceil(box.max(axis=0)) + f + 1, (w, h)))
        is_shift = transforms.is_translation(T)
        if f > 1:
            if is_shift and _whole(T[:, 2]):
                # Start on an output block boundary so area-downsampling gives exact block means.
                c0 += int((self.origin[0] - T[0, 2] - c0) % f)
                r0 += int((self.origin[1] - T[1, 2] - r0) % f)
            c1 -= (c1 - c0) % f
            r1 -= (r1 - r0) % f
        if c1 <= c0 or r1 <= r0:
            return None
        img = self.cache.read(t, slice(r0, r1), slice(c0, c1))
        if self.destreak is not None:
            ref = None
            if self.reference is not None:
                ref = self.cache.read({"file": self.reference(t["file"]), "index": t["index"]},
                                      slice(r0, r1), slice(c0, c1))
            img = self.destreak(img, ref)
        key = (self.segment.get(t["z"]), t["tile"])
        field = self.shading.get(key)
        rows, cols = slice(r0, r1), slice(c0, c1)
        if self.R is not None and np.isfinite(t["lo"]) and np.isfinite(t["hi"]):
            # patchgrid: flat-field, the tile's shape and its window as one multiply-add
            v = patchgrid.apply_fields(img, self._fields(key, field, (h, w), t["z"]), (h, w), rows, cols,
                                       (t["lo"], t["hi"]))
        else:
            if self.R is not None:   # no window: _normalise's fallback takes percentiles of the corrected values
                img = patchgrid.apply_fields(img, self._fields(key, field, (h, w), t["z"]), (h, w), rows, cols)
            elif field is not None:   # flat-field: divide by the tile's gain at these pixels
                img = np.divide(img, shading.gain_window(field, (h, w), rows, cols), dtype=np.float32)
            v = _normalise(img, t["lo"], t["hi"])
        if f > 1:
            v = cv2.resize(v, ((c1 - c0) // f, (r1 - r0) // f), interpolation=cv2.INTER_AREA)
        hv, wv = v.shape
        mode = t.get("blend", self.mode)
        cut = mode == "cut"
        dr, dc = _edge_distance(r0, hv, h, f), _edge_distance(c0, wv, w, f)
        if cut:   # score: the seam weight's exponent, so the switch is where seam mode puts it
            wt = np.add.outer(dr, dc).astype(np.float32)
        elif mode == "seam":
            wt = _seam_weight(dr, dc, self.seam)
        else:
            wt = np.outer(_ramp(r0, hv, h, f, self.blend), _ramp(c0, wv, w, f, self.blend))
        if not cut:
            v *= wt
        # Downsampled crop pixel (i, j) has its centre at tile (c0 + f*j + c, r0 + f*i + c).
        L, c = T[:, :2], (f - 1) / 2
        M = np.hstack([L, ((L @ (np.array([c0, r0]) + c) + T[:, 2] - self.origin - c) / f)[:, None]])
        tile_warp = self.warps.get((int(t["z"]), t["tile"])) if self.warps else None
        if is_shift and _whole(M[:, 2]) and tile_warp is None:
            x, y = (int(round(m)) for m in M[:, 2])
            xa, xb, ya, yb = max(x, 0), min(x + wv, W), max(y, 0), min(y + hv, H)
            if xa >= xb or ya >= yb:
                return None
            src = (slice(ya - y, yb - y), slice(xa - x, xb - x))
            return (slice(ya, yb), slice(xa, xb)), v[src], wt[src], cut
        # Warp only into the window of the plane the tile covers, never a full-plane temporary.
        p = transforms.apply(M, [[-0.5, -0.5], [wv - 0.5, -0.5], [-0.5, hv - 0.5], [wv - 0.5, hv - 0.5]])
        pad = 0 if tile_warp is None else int(np.ceil(np.abs(np.asarray(tile_warp["g"])).max() / f)) + 2
        xa, ya = (int(q) for q in np.maximum(np.floor(p.min(axis=0)) - pad, 0))
        xb, yb = (int(q) for q in np.minimum(np.ceil(p.max(axis=0)) + 1 + pad, (W, H)))
        if xa >= xb or ya >= yb:
            return None
        if tile_warp is None:
            Mw = M - [[0, 0, xa], [0, 0, ya]]

            def warp(a):
                return cv2.warpAffine(a, Mw, (xb - xa, yb - ya), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        else:   # align's per-tile warp on top of T: remap through the inverse of both
            mx, my = warp_maps(T, M, tile_warp, self.origin, f, (c0, r0), (xa, xb, ya, yb))

            def warp(a):
                return cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if cut:   # values renormalised by the warped coverage, so tile edges aren't darkened
            cover = warp(np.ones_like(v))
            vals = np.divide(warp(v), cover, out=np.zeros_like(cover), where=cover > 0)
            return (slice(ya, yb), slice(xa, xb)), vals, np.where(cover > 0.5, warp(wt), 0), cut
        # Warping premultiplied values and weights separately keeps tile edges unbiased.
        return (slice(ya, yb), slice(xa, xb)), warp(v), warp(wt), cut

    def _fields(self, key, field, tile_shape, z=None):
        """patchgrid's gain and offset fields of a tile position (identity shape where it has none); with
        patchsolve the tile slice's own (computed for every tile slice: one shape each)."""
        if self.per_slice:
            shape = self.shapes.get((int(z), key[1])) or patchgrid.identity(1)
            return patchgrid.tile_fields(shape, self.R, field, tile_shape)
        k = (*key, *tile_shape)
        if k not in self.fields:   # threads may both compute it: the same result, no lock needed
            shape = self.shapes.get(key) or patchgrid.identity(1)
            self.fields[k] = patchgrid.tile_fields(shape, self.R, field, tile_shape)
        return self.fields[k]


def warp_maps(T, M, field, origin, f, crop0, window, step=16, iterations=4):
    """cv2.remap maps (x, y float32, window shape) into a tile's downsampled crop for the output pixels
    ``window`` = (xa, xb, ya, yb) of a tile placed by T (tile px -> aligned) plus its warp ``field``
    (tile px -> displacement in aligned px): per output pixel the tile pixel q with T(q) + F(q) = P.

    M: crop pixel -> output pixel without the warp (as in _tile; the crop starts at tile pixel
    ``crop0`` = (c0, r0), downsampled by f). Exact per pixel for M; the warp's (small, smooth) share
    is solved by fixed-point iteration every ``step`` px and interpolated.
    """
    xa, xb, ya, yb = window
    c = (f - 1) / 2
    Mi = transforms.invert(M)
    xo, yo = np.arange(xa, xb, dtype=np.float64), np.arange(ya, yb, dtype=np.float64)
    mx = (Mi[0, 0] * xo[None, :] + Mi[0, 1] * yo[:, None] + Mi[0, 2]).astype(np.float32)
    my = (Mi[1, 0] * xo[None, :] + Mi[1, 1] * yo[:, None] + Mi[1, 2]).astype(np.float32)
    xs = step * np.arange(-(-(xb - xa) // step)) + (step - 1) / 2   # resize's sample centres
    ys = step * np.arange(-(-(yb - ya) // step)) + (step - 1) / 2
    X, Y = np.meshgrid(xs + xa, ys + ya)
    P = np.asarray(origin, float) + c + f * np.column_stack([X.ravel(), Y.ravel()])
    Ti = transforms.invert(T)
    q0 = transforms.apply(Ti, P)
    q = q0
    for _ in range(iterations):
        q = transforms.apply(Ti, P - tilesolve.warp_at(field, q))
    size = (len(xs) * step, len(ys) * step)
    for k, m in ((0, mx), (1, my)):   # the warp's share, in crop px
        d = ((q[:, k] - q0[:, k]) / f).reshape(X.shape).astype(np.float32)
        m += cv2.resize(d, size, interpolation=cv2.INTER_LINEAR)[:yb - ya, :xb - xa]
    return mx, my


def _done(marker, digest):
    """A slab marker counts only if it was written for the current plan (render.json digest)."""
    try:
        return marker.read_text().strip() == digest
    except FileNotFoundError:
        return False


def run(cfg, task_id, num_tasks, overwrite=False):
    """Render this task's slabs (strided) that have no done marker for the current plan yet."""
    root, wdir = volume_paths(cfg)
    meta_path = wdir / "render.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found: run `pipeline.render init` first")
    meta = json.loads(meta_path.read_text())
    # Every task reads the fields and shapes from disk: they must be the ones init planned with (the
    # levels were solved for them, and slabs already done keep their markers).
    changed = [k for k, d in (("shading", shading.digest(cfg)), ("patchgrid", patchgrid.digest(cfg)),
                              ("patchsolve", patchsolve.digest(cfg)), ("layoutrel", layoutrel.digest(cfg)))
               if d != meta.get(k)]
    if changed:
        raise ValueError(f"{' and '.join(changed)} changed since {meta_path} was written (re-solved, or "
                         "switched on or off): re-run init with --overwrite")
    arr = omezarr.open_scale(root, 0)
    slab = int(meta["settings"]["slab"])
    if omezarr.shard_shape(arr)[0] != slab:
        raise ValueError(f"render.slab {slab} != shard z {omezarr.shard_shape(arr)[0]} of {meta['volume']}: "
                         "re-run init with --overwrite")
    n, H, W = meta["shape"]
    sy = omezarr.shard_shape(arr)[1]
    rotated = meta["settings"].get("rotate_deg", 0) == 180
    mine = my_chunks(list(range(math.ceil(n / slab))), task_id, num_tasks)
    marker = {k: wdir / "done" / f"slab_{k:06d}" for k in mine}
    todo = [k for k in mine if overwrite or not _done(marker[k], meta["digest"])]
    log.info("task %d/%d: %d of my %d slabs to render", task_id, num_tasks, len(todo), len(mine))
    if not todo:
        return 0
    plan = pd.read_csv(wdir / "tiles.csv", dtype={"tile": str, "file": str})
    if plan[["lo", "hi"]].isna().any(axis=None):
        log.warning("some tile slices have no intensity levels: using their own p0.5/p99.5")
    with ThreadPoolExecutor(max(1, int(cfg["render"]["threads"]))) as pool:
        renderer = _Renderer(cfg, meta, plan, pool)
        for k in todo:
            t0 = time.monotonic()
            z0, z1 = k * slab, min((k + 1) * slab, n)
            buf = np.empty((z1 - z0, H, W), np.uint8)
            for i in range(z0, z1):
                nxt = meta["planes"][i + 1] if i + 1 < z1 else []
                plane = renderer.plane(meta["planes"][i], keep={z for z, _ in nxt})
                buf[i - z0] = plane[::-1, ::-1] if rotated else plane
            # Whole shards only, so concurrent tasks never touch the same shard. One row of shards
            # per write: a single write of the whole slab needs ~1.5x the slab again in buffers.
            for y in range(0, H, sy):
                arr[z0:z1, y:min(y + sy, H)].write(buf[:, y:y + sy]).result()
            del buf   # free it before the next slab's buffer fills
            atomic_write(marker[k], lambda p: Path(p).write_text(meta["digest"] + "\n"))
            log.info("slab %d: planes %d-%d written in %.0f s", k, z0, z1 - 1, time.monotonic() - t0)
    return 0


def main(argv=None):
    p = base_parser("Render the corrected volume (scale 0) as OME-Zarr.")
    p.add_argument("command", choices=["init", "run"], help="init (single job), then run (array over z-slabs)")
    args = p.parse_args(argv)
    cfg = setup(args, deep_merge(deep_merge(DEFAULTS, shading.DEFAULTS), patchgrid.DEFAULTS))
    if args.command == "init":
        return init(cfg, args.overwrite)
    return run(cfg, *task_info(args), overwrite=args.overwrite)


if __name__ == "__main__":
    sys.exit(main())
