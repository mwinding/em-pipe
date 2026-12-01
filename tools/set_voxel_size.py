"""Set the voxel size recorded in existing volumes' metadata (e.g. to the nominal 8 nm), without touching pixels.

    python tools/set_voxel_size.py --nm 8 LOCATION [LOCATION ...] [--dry-run] [--credentials KEYFILE]

LOCATION is an OME-Zarr volume (a folder with zarr.json, as render writes) or a Neuroglancer precomputed volume
(a folder, file:///path or gs://bucket/prefix with an ``info`` file, as precomputed exports). --nm is one number or
X,Y,Z, the size of the full-resolution scale; every scale keeps its ratio to it (s1 twice the size, and so on), and
OME-Zarr translations scale with it. Precomputed scale keys (``8_8_8``) are not renamed: only ``resolution``
changes, and a note of the change is added to ``provenance``. Each file is rewritten whole and only when its
values change; the old values are printed. Credentials for a bucket: a service-account key file (default
~/.cloudvolume/secrets/google-secret.json), whose path only is handed to the storage client.

New renders take the nominal size from render.voxel_size_nm instead.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_KEY = "~/.cloudvolume/secrets/google-secret.json"
ROUND = 9   # decimals kept: 8 x 1.5 stays 12, not 11.999999999999998


def scaled(values, base, nm):
    """values (one per axis) multiplied by nm / base per axis, rounded."""
    return [round(n * v / b, ROUND) for v, b, n in zip(values, base, nm)]


def omezarr_update(text, nm_xyz):
    """(new zarr.json text, [(scale path, old scale, new scale)]) for an OME-Zarr group; axes are z, y, x."""
    group = json.loads(text)
    ms = group["attributes"]["ome"]["multiscales"][0]
    axes = [a["name"] for a in ms["axes"]]
    if axes != ["z", "y", "x"]:
        raise ValueError(f"axes {axes}, expected z, y, x")
    nm = list(reversed(nm_xyz))
    base = None
    changes = []
    for d in ms["datasets"]:
        for t in d["coordinateTransformations"]:
            if t["type"] == "scale":
                base = base or list(t["scale"])
                old = list(t["scale"])
                t["scale"] = scaled(old, base, nm)
                changes.append((d["path"], old, t["scale"]))
        for t in d["coordinateTransformations"]:
            if t["type"] == "translation":
                t["translation"] = scaled(t["translation"], base, nm)
    return json.dumps(group, indent=2), changes


def precomputed_update(info_bytes, nm_xyz):
    """(new info bytes, [(scale key, old resolution, new resolution)]); resolutions are x, y, z."""
    info = json.loads(info_bytes)
    base = list(info["scales"][0]["resolution"])
    changes = []
    for sc in info["scales"]:
        old = list(sc["resolution"])
        sc["resolution"] = scaled(old, base, nm_xyz)
        changes.append((sc["key"], old, sc["resolution"]))
    return json.dumps(info).encode(), changes


def provenance_note(prov_bytes, old, new):
    prov = json.loads(prov_bytes) if prov_bytes else {"description": "", "owners": [], "sources": [], "processing": []}
    prov.setdefault("processing", []).append({
        "method": {"task": "set voxel size (metadata only)", "from_nm": old, "to_nm": new},
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    return json.dumps(prov, indent=1).encode()


def is_omezarr(location):
    return "://" not in location and (Path(location) / "zarr.json").is_file()


def run(location, nm_xyz, dry_run=False, credentials=DEFAULT_KEY):
    """Rewrite one volume's metadata; returns True if anything changed (or would change, with dry_run)."""
    if is_omezarr(location):
        path = Path(location) / "zarr.json"
        new, changes = omezarr_update(path.read_text(), nm_xyz)
        differs = any(o != n for _, o, n in changes)
        print(f"{location}: OME-Zarr, s0 (z, y, x) {changes[0][1]} -> {changes[0][2]} nm"
              f"{'' if differs else ' (already)'}")
        if differs and not dry_run:
            tmp = path.with_name("zarr.json.part")
            tmp.write_text(new)
            os.replace(tmp, path)
        return differs
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline.precomputed import Destination   # tensorstore: local folders and gs:// alike
    dest = Destination(location, credentials)
    info = dest.read("info")
    if info is None:
        raise FileNotFoundError(f"{location}: no zarr.json or precomputed info")
    new, changes = precomputed_update(info, nm_xyz)
    differs = any(o != n for _, o, n in changes)
    print(f"{location}: precomputed, {changes[0][0]} (x, y, z) {changes[0][1]} -> {changes[0][2]} nm"
          f"{'' if differs else ' (already)'}")
    if differs and not dry_run:
        dest.write("info", new)
        dest.write("provenance", provenance_note(dest.read("provenance"), changes[0][1], changes[0][2]))
    return differs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("locations", nargs="+", help="OME-Zarr folders, precomputed folders, file:// or gs:// volumes")
    p.add_argument("--nm", required=True, help="voxel size of the full-resolution scale: N, or X,Y,Z")
    p.add_argument("--dry-run", action="store_true", help="print the changes, write nothing")
    p.add_argument("--credentials", default=DEFAULT_KEY, help="service-account key file for gs:// (never copied)")
    a = p.parse_args(argv)
    try:
        nm = [float(v) for v in a.nm.split(",")]
    except ValueError:
        nm = []
    if len(nm) not in (1, 3) or min(nm) <= 0:
        p.error("--nm takes one number > 0, or three as X,Y,Z")
    nm_xyz = nm * 3 if len(nm) == 1 else nm
    for loc in a.locations:
        run(loc, nm_xyz, a.dry_run, a.credentials)
    return 0


if __name__ == "__main__":
    sys.exit(main())
