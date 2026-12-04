"""The tables of a predict.py run (dev/2026-12_patch_solve/scripts/predict.py) side by side per version: median |step|
over boxes (and p95) at every boundary for each range and window, the signed median (the part shared by the field),
edge against inner boxes, drift, seams, flicker and the neuropil standard.

    python dev/2026-12_layout_relation/scripts/prediction_tables.py PREDICT_DIR [--versions final,lr] [--zone all]

Prints the tables (greys); nothing is written.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def steps_table(steps, versions, zone, value="median_abs"):
    s = steps[steps["zone"] == zone]
    rows = []
    for (z, rng), g in s.groupby(["z", "range"], sort=True):
        row = {"z": z, "range": rng}
        for w in ("near", "far48", "far150"):
            for v in versions:
                q = g[(g["window"] == w) & (g["version"] == v)]
                row[f"{w} {v}"] = (f"{q[value].iloc[0]:.1f} ({q['p95_abs'].iloc[0]:.1f})" if value == "median_abs"
                                   else f"{q[value].iloc[0]:+.1f}") if len(q) and pd.notna(q[value].iloc[0]) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", type=Path)
    p.add_argument("--versions", default=None, help="comma-separated (default: all in steps.csv)")
    p.add_argument("--zone", default="all")
    a = p.parse_args(argv)
    steps = pd.read_csv(a.dir / "steps.csv")
    versions = a.versions.split(",") if a.versions else list(dict.fromkeys(steps["version"]))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(f"## median |step| (p95), zone {a.zone}\n")
    print(steps_table(steps, versions, a.zone).to_string(index=False))
    print(f"\n## signed median step, zone {a.zone}\n")
    print(steps_table(steps, versions, a.zone, "median").to_string(index=False))
    for zone in ("edge", "inner"):
        if zone != a.zone:
            print(f"\n## median |step| (p95), zone {zone}\n")
            print(steps_table(steps, versions, zone).to_string(index=False))
    seams = pd.read_csv(a.dir / "seams.csv")
    print("\n## seams (median / p95 / largest |step|)\n")
    print(seams[seams["version"].isin(versions)].to_string(index=False))
    flick = pd.read_csv(a.dir / "flicker.csv")
    print("\n## flicker\n")
    print(flick[flick["version"].isin(versions)].to_string(index=False))
    info = json.loads((a.dir / "predict.json").read_text())
    print("\n## drift\n")
    for k, v in info.get("drift", {}).items():
        if k.split(" ")[0] in versions:
            print(f"- {k}: {v}")
    for k, v in info.get("drift_by_zone", {}).items():
        if k.split(" ")[0] in versions:
            print(f"- {k}: {v}")
    print("\n## neuropil standard (reference QC)\n")
    for name, qc in info.get("refstats_qc", {}).items():
        pn = (qc or {}).get("predicted_new")
        print(f"- {name}: {pn}")
        for s in (qc or {}).get("segment_changes") or []:
            print(f"  - z {s.get('z')}: grey {s.get('step_grey_new')} (old {s.get('step_grey_old')}), width "
                  f"{s.get('step_contrast_new')} (old {s.get('step_contrast_old')})")


if __name__ == "__main__":
    main()
