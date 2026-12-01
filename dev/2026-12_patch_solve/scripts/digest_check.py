"""Does this em-pipe version leave existing volumes as they were planned? For each config: the render plan digest
init would compute now (render.plan_meta, nothing written) against the digest in the volume's render.json, and,
with window: reference, refstats' check (the statistics' digests against this config's balance and corrections).

    python dev/2026-12_patch_solve/scripts/digest_check.py CONFIG [CONFIG ...]

Exit code 1 when any digest differs.
"""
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
    paths = argv if argv is not None else sys.argv[1:]
    bad = 0
    for path in paths:
        cfg = load_config(path)
        meta, _ = render.plan_meta(cfg)
        rj = render.volume_paths(cfg)[1] / "render.json"
        old = json.loads(rj.read_text()).get("digest") if rj.exists() else None
        same = old == meta["digest"]
        line = f"{Path(path).name}: plan digest {'the same as' if same else 'DIFFERS from'} {rj} ({meta['digest'][:12]})"
        bad += not same
        if cfg["intensity"]["window"] == "reference" and refstats.stats_path(cfg, "stats.csv").exists():
            stale, compared = refstats.stale(cfg, intensity.balanced_scale(cfg))
            line += f"; refstats: {len(compared) - len(stale)} of {len(compared)} sampled slices current"
            bad += bool(stale)
        print(line, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
