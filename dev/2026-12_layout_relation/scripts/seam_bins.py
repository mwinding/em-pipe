"""Seams patch bin by patch bin: for every in-slice patch relation (the overlaps' bins, carried to each version's
corrected values by intensity.inslice_relations) the grey difference between the two tiles at the bin's centre with
that version's levels, per segment: median and p95 of |step| over the bins, and of the bins' spread within each
overlap (|step - the overlap's median step|: a seam that is brighter at one end and darker at the other, which the
predictor's per-overlap median hides).

    python dev/2026-12_layout_relation/scripts/seam_bins.py --version NAME=CONFIG [--version ...] --out CSV
        [--every 10]

Each config's levels are intensity's for it (work/intensity/<output>/levels.csv). Every --every-th slice.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline import intensity  # noqa: E402
from pipeline.config import load_config  # noqa: E402
from pipeline.slices import load_slices  # noqa: E402


def bin_steps(cfg, every):
    rel = intensity.inslice_relations(cfg)
    zs = sorted(rel["z"].unique())[::max(1, int(every))]
    rel = rel[rel["z"].isin(zs)]
    lv = pd.read_csv(intensity.levels_path(cfg), dtype={"tile": str}).set_index(["z", "tile"])[["lo", "hi"]]
    a = lv.reindex(pd.MultiIndex.from_arrays([rel["z"], rel["a"]])).to_numpy()
    b = lv.reindex(pd.MultiIndex.from_arrays([rel["z"], rel["b"]])).to_numpy()
    m = rel["centre"].to_numpy(float)
    ga = (rel["gain"].to_numpy(float) * m + rel["offset"].to_numpy(float) - a[:, 0]) * 255.0 / (a[:, 1] - a[:, 0])
    gb = (m - b[:, 0]) * 255.0 / (b[:, 1] - b[:, 0])
    out = pd.DataFrame({"z": rel["z"].to_numpy(), "a": rel["a"].to_numpy(), "b": rel["b"].to_numpy(), "step": ga - gb,
                        "n": rel["n"].to_numpy()}).dropna()
    out["spread"] = out["step"] - out.groupby(["z", "a", "b"])["step"].transform("median")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="append", required=True, metavar="NAME=CONFIG")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--every", type=int, default=10)
    args = p.parse_args(argv)
    rows = []
    for spec in args.version:
        name, _, path = spec.partition("=")
        cfg = load_config(path)
        seg = load_slices(cfg).drop_duplicates("z").set_index("z")["segment"]
        s = bin_steps(cfg, args.every)
        s["segment"] = s["z"].map(seg)
        for sg, g in s.groupby("segment"):
            rows.append({"version": name, "segment": int(sg), "bins": len(g),
                         "median_abs": round(float(g["step"].abs().median()), 2),
                         "p95_abs": round(float(g["step"].abs().quantile(0.95)), 2),
                         "spread_median_abs": round(float(g["spread"].abs().median()), 2),
                         "spread_p95_abs": round(float(g["spread"].abs().quantile(0.95)), 2)})
        print(f"{name}: {len(s)} bins", flush=True)
    t = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
