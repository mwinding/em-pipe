"""Does this em-pipe version leave existing volumes as they were planned? For each config: the render plan digest
init would compute now (render.plan_meta, nothing written) against the digest in the volume's render.json, and,
with window: reference, refstats' check (the statistics' digests against this config's balance and corrections).

    python dev/2026-12_patch_solve/scripts/digest_check.py [--unset render.voxel_size_nm ...] CONFIG [CONFIG ...]

--unset KEY: the dotted setting set to null first (a setting added to the config after the volume was made, e.g.
render.voxel_size_nm, whose null value leaves the plan as before it existed). --recorded-name: the volume's name as
render.json records it (a volume renamed after it was made). When the digest differs, the recorded plan's keys
that differ are listed. Exit code 1 when any digest differs.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline import intensity, refstats, render  # noqa: E402
from pipeline.config import load_config  # noqa: E402


def main(argv=None):
    logging.basicConfig(level=logging.WARNING)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("configs", nargs="+")
    p.add_argument("--unset", action="append", default=[], metavar="KEY")
    p.add_argument("--recorded-name", action="store_true")
    args = p.parse_args(argv)
    bad = 0
    for path in args.configs:
        cfg = load_config(path)
        for key in args.unset:
            *parents, last = key.split(".")
            node = cfg
            for k in parents:
                node = node[k]
            node[last] = None
        rj = render.volume_paths(cfg)[1] / "render.json"
        rec = json.loads(rj.read_text()) if rj.exists() else {}
        if args.recorded_name and rec:
            cfg["render"]["name"] = rec["settings"]["name"]
        meta, plan = render.plan_meta(cfg)
        same = rec.get("digest") == meta["digest"]
        line = (f"{Path(path).name}{' (unset ' + ', '.join(args.unset) + ')' if args.unset else ''}: plan digest "
                f"{'the same as' if same else 'DIFFERS from'} {rj} ({meta['digest'][:12]})")
        if not same and rec:
            # what differs: the recorded plan's keys (render settings key by key) and its tiles.csv
            keys = sorted(k for k in set(meta) | set(rec) if k not in ("digest", "created")
                          and k != "settings" and json.dumps(meta.get(k), sort_keys=True, default=str)
                          != json.dumps(rec.get(k), sort_keys=True, default=str))
            s_new, s_old = meta["settings"], rec.get("settings", {})
            keys += [f"settings.{k}" for k in sorted(set(s_new) | set(s_old)) if s_new.get(k) != s_old.get(k)]
            tiles = rj.with_name("tiles.csv")
            if tiles.exists():
                keys.append("tiles.csv " + ("the same" if tiles.read_text() == plan.to_csv(index=False) else "DIFFERS"))
            line += f"; differing: {', '.join(keys) or 'nothing recorded'}"
        bad += not same
        if cfg["intensity"]["window"] == "reference" and refstats.stats_path(cfg, "stats.csv").exists():
            stale, compared = refstats.stale(cfg, intensity.balanced_scale(cfg))
            line += f"; refstats: {len(compared) - len(stale)} of {len(compared)} sampled slices current"
            bad += bool(stale)
        print(line, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
