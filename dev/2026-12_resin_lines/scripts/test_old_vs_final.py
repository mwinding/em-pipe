"""old_vs_final.py on two small synthetic volumes: the 'old' is the 'final' shifted in z, y and x (so the offset
must be found), with a brightness step at a boundary that only the old has.

  python -m pytest dev/2026-12_resin_lines/scripts/test_old_vs_final.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
import old_vs_final as ovf  # noqa: E402
from pipeline import omezarr  # noqa: E402
from pipeline.pyramid import downsample  # noqa: E402

NZ, NY, NX, M = 240, 384, 384, 24
DZ, DY, DX = 13, -9, 21          # old[z + DZ, y + DY, x + DX] = final[z, y, x]
ZB = 120                         # boundary (final's slices)


def _write(path, data, scales=5):
    omezarr.create(path, data.shape, (8.0, 8.0, 8.0), num_scales=scales, chunk=(16, 64, 64), shard=(32, 128, 128))
    for k in range(scales):
        omezarr.open_scale(path, k)[...].write(data).result()
        data = downsample(data)


def _field():
    rng = np.random.default_rng(0)
    shape = (NZ + 2 * M, NY + 2 * M, NX + 2 * M)
    g = 0
    for sigma in (2.0, 6.0, 12.0):           # texture at several sizes, so every pyramid scale has some
        n = ndimage.gaussian_filter(rng.normal(size=shape).astype(np.float32), sigma)
        g = g + n / n.std()
    g = 140 + 15 * g
    zz, yy, xx = np.mgrid[:g.shape[0], :g.shape[1], :g.shape[2]]
    resin = (xx - g.shape[2] / 2) ** 2 + (yy - g.shape[1] / 2) ** 2 > (0.33 * g.shape[1]) ** 2
    return np.where(resin, 225 + 0.1 * (g - 140), g)


def test_offset_found_and_step_measured_on_the_same_pixels(tmp_path):
    g = _field()
    final = np.clip(g[M:M + NZ, M:M + NY, M:M + NX], 1, 255).astype(np.uint8)
    old = g[M - DZ:M - DZ + NZ, M - DY:M - DY + NY, M - DX:M - DX + NX].copy()
    old[ZB + DZ:] += np.where(old[ZB + DZ:] > 200, 6, 3)     # a step in the old only: resin +6, tissue +3
    old = np.clip(old, 1, 255).astype(np.uint8)
    _write(tmp_path / "final.ome.zarr", final)
    _write(tmp_path / "old.ome.zarr", old)
    common = ["--final", str(tmp_path / "final.ome.zarr"), "--old", str(tmp_path / "old.ome.zarr"),
              "--boundary", str(ZB), "--out", str(tmp_path / "out"), "--grid", "4", "--align-gap", "40",
              "--z-search", "3", "--crop", "24", "--quad-crop", "16", "--crop0", "128", "--crops0", "2",
              "--view-planes", "6", "--min-frac", "0.1"]
    ovf.main(["align", *common])
    al = json.loads((tmp_path / "out" / "align.json").read_text())["offsets"][str(ZB)]
    for side in ("before", "after"):
        assert (al[side]["dz"], al[side]["dy"], al[side]["dx"]) == (DZ, DY, DX)
    ovf.main(["measure", *common])
    import pandas as pd
    s = pd.read_csv(tmp_path / "out" / "boundary_summary.csv")
    get = {(r.series, r.volume, r.measure): r for r in s.itertuples()}
    assert abs(get[("resin", "final", "step")].median) < 1
    assert abs(get[("resin", "old", "step")].median - 6) < 1.5
    assert abs(get[("tissue", "old", "step")].median - 3) < 1.5
    assert (tmp_path / "out" / "maps.png").exists()
