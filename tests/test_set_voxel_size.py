"""tools/set_voxel_size.py: OME-Zarr and precomputed metadata set to a nominal voxel size; pixels untouched."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("set_voxel_size", ROOT / "tools" / "set_voxel_size.py")
sv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sv)

HEADER_NM = [7.99985595962475, 7.999856002591954, 7.999856002591954]   # z, y, x as raw headers give them


def _volume(tmp_path):
    from pipeline import omezarr
    root = tmp_path / "vol.ome.zarr"
    omezarr.create(root, (8, 64, 64), HEADER_NM, num_scales=3, chunk=(8, 32, 32), shard=(8, 64, 64))
    arr = omezarr.open_scale(root, 0)
    arr[...] = np.arange(8 * 64 * 64, dtype=np.uint64).reshape(8, 64, 64).astype(np.uint8)
    return root


def test_omezarr_scales_and_translations_become_nominal(tmp_path):
    root = _volume(tmp_path)
    pixels = (root / "s0").rglob("*")
    before = {p: p.read_bytes() for p in pixels if p.is_file()}
    assert sv.main([str(root), "--nm", "8"]) == 0
    ds = json.loads((root / "zarr.json").read_text())["attributes"]["ome"]["multiscales"][0]["datasets"]
    assert [d["coordinateTransformations"][0]["scale"] for d in ds] == [[8.0] * 3, [16.0] * 3, [32.0] * 3]
    assert [d["coordinateTransformations"][1]["translation"] for d in ds] == [[0.0] * 3, [4.0] * 3, [12.0] * 3]
    assert all(p.read_bytes() == b for p, b in before.items())          # pixels untouched
    assert not (root / "zarr.json.part").exists()
    assert sv.run(str(root), [8, 8, 8]) is False                         # a second run changes nothing


def test_dry_run_writes_nothing(tmp_path, capsys):
    root = _volume(tmp_path)
    text = (root / "zarr.json").read_text()
    assert sv.main([str(root), "--nm", "8", "--dry-run"]) == 0
    assert (root / "zarr.json").read_text() == text
    assert "-> [8.0, 8.0, 8.0]" in capsys.readouterr().out


def test_precomputed_resolution_and_provenance(tmp_path):
    vol = tmp_path / "vol.precomputed"
    vol.mkdir()
    res = [HEADER_NM[2], HEADER_NM[1], HEADER_NM[0]]
    info = {"type": "image", "data_type": "uint8", "num_channels": 1,
            "scales": [{"key": f"{8 * f}_{8 * f}_{8 * f}", "resolution": [v * f for v in res], "size": [64, 64, 8]}
                       for f in (1, 2, 4)]}
    (vol / "info").write_text(json.dumps(info))
    (vol / "provenance").write_text(json.dumps({"description": "export", "owners": [], "sources": ["x"],
                                                "processing": [{"method": {"task": "export"}}]}))
    (vol / "8_8_8").mkdir()
    (vol / "8_8_8" / "0.shard").write_bytes(b"data")
    assert sv.main([str(vol), "--nm", "8"]) == 0
    new = json.loads((vol / "info").read_text())
    assert [s["resolution"] for s in new["scales"]] == [[8.0] * 3, [16.0] * 3, [32.0] * 3]
    assert [s["key"] for s in new["scales"]] == ["8_8_8", "16_16_16", "32_32_32"]   # keys not renamed
    prov = json.loads((vol / "provenance").read_text())
    assert prov["sources"] == ["x"] and len(prov["processing"]) == 2
    assert prov["processing"][1]["method"]["to_nm"] == [8.0, 8.0, 8.0]
    assert (vol / "8_8_8" / "0.shard").read_bytes() == b"data"


def test_nm_before_the_locations_and_per_axis(tmp_path):
    root = _volume(tmp_path)
    assert sv.main(["--nm", "8", str(root), "--dry-run"]) == 0          # --nm does not swallow the locations
    assert sv.main(["--nm", "4,5,6", str(root)]) == 0
    ds = json.loads((root / "zarr.json").read_text())["attributes"]["ome"]["multiscales"][0]["datasets"]
    assert ds[0]["coordinateTransformations"][0]["scale"] == [6.0, 5.0, 4.0]   # stored z, y, x
    for bad in ("8,8", "0", "x"):
        with pytest.raises(SystemExit):
            sv.main(["--nm", bad, str(root)])


def test_refuses_a_folder_without_volume_metadata(tmp_path):
    with pytest.raises(FileNotFoundError):
        sv.run(str(tmp_path), [8, 8, 8])


def test_render_setting_gives_zyx_and_leaves_old_plans_alone():
    from pipeline import render
    assert render.nominal_voxel_nm(8) == [8.0, 8.0, 8.0]
    assert render.nominal_voxel_nm([4, 5, 6]) == [6.0, 5.0, 4.0]          # [x, y, z] in, z, y, x out
    for bad in (0, True, [8, 8], "8"):
        with pytest.raises(ValueError):
            render.nominal_voxel_nm(bad)
