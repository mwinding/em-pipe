"""tools/view_link.py: the link holds the layers (first one visible), sources, dimensions, position and layout
asked for, and neuroglancer (when installed) reads it back the same."""

import json
import sys
from pathlib import Path
from urllib.parse import unquote

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import view_link  # noqa: E402

VOXEL = (7.999856450575851e-09, 7.999856450575851e-09, 7.999856447888447e-09)


def _decode(url):
    assert url.startswith(view_link.PREFIX)
    return json.loads(unquote(url[len(view_link.PREFIX):]))


def test_link_state():
    layers = [("plain (old)", "a.ome.zarr"), ("plain, new", "b.ome.zarr"), ("pre", "c.precomputed")]
    s = view_link.state(layers, 8001, VOXEL, (10.5, 20.5, 3.5), "4panel")
    d = _decode(view_link.link(s))
    assert d == s
    assert [lay["name"] for lay in d["layers"]] == ["plain (old)", "plain, new", "pre"]
    assert [lay["visible"] for lay in d["layers"]] == [True, False, False]
    assert d["layers"][0]["source"] == "zarr3://http://localhost:8001/a.ome.zarr/"
    assert d["layers"][2]["source"] == "precomputed://http://localhost:8001/c.precomputed/"
    assert d["dimensions"] == {"x": [VOXEL[0], "m"], "y": [VOXEL[1], "m"], "z": [VOXEL[2], "m"]}
    assert d["position"] == [10.5, 20.5, 3.5] and d["layout"] == "4panel"


def test_main_writes_file(tmp_path, capsys):
    out = tmp_path / "view.txt"
    view_link.main(["--port", "8001", "--position", "1", "2", "3", "--layout", "4panel", "--out", str(out),
                    "old=a.ome.zarr/", "new=b.ome.zarr"])
    url = capsys.readouterr().out.strip()
    assert out.read_text().strip() == url
    d = _decode(url)
    assert [lay["source"] for lay in d["layers"]] == ["zarr3://http://localhost:8001/a.ome.zarr/",
                                                      "zarr3://http://localhost:8001/b.ome.zarr/"]
    with pytest.raises(SystemExit):
        view_link.main(["no-volume"])


def test_neuroglancer_reads_it_back():
    pytest.importorskip("neuroglancer")
    s = view_link.state([("old", "a.ome.zarr"), ("new", "b.ome.zarr")], 8001, VOXEL, (1.5, 2.5, 3.5), "4panel")
    assert view_link.check(view_link.link(s), s) == []
    other = dict(s, layout="xy")
    assert view_link.check(view_link.link(s), other)
    zoomed = view_link.state([("old", "a.ome.zarr")], 8001, VOXEL, (1.5, 2.5, 3.5), "4panel", cross_section_scale=2)
    assert zoomed["crossSectionScale"] == 2.0 and view_link.check(view_link.link(zoomed), zoomed) == []
    assert view_link.check(view_link.link(zoomed), dict(zoomed, crossSectionScale=1.0))


def test_contrast_sets_a_layers_range(tmp_path, capsys):
    view_link.main(["--contrast", "resin=190,250", "plain=a.ome.zarr", "resin=a.ome.zarr"])
    d = _decode(capsys.readouterr().out.strip())
    assert "shaderControls" not in d["layers"][0]
    assert d["layers"][1]["shaderControls"] == {"normalized": {"range": [190.0, 250.0]}}
    for bad in ("nolayer=1,2", "resin=250,190", "resin=1"):
        with pytest.raises(SystemExit):
            view_link.main(["--contrast", bad, "plain=a.ome.zarr", "resin=a.ome.zarr"])


def test_offset_shifts_a_layer_in_its_own_axes(capsys):
    view_link.main(["--voxel-m", "8e-9", "8e-9", "8e-9", "--offset", "slab (test)=0,0,3151", "--contrast",
                    "slab (test)=190,250", "final=a.ome.zarr", "slab (test)=b.ome.zarr"])
    d = _decode(capsys.readouterr().out.strip())
    assert d["layers"][0]["source"] == "zarr3://http://localhost:8000/a.ome.zarr/"
    src = d["layers"][1]["source"]
    assert src["url"] == "zarr3://http://localhost:8000/b.ome.zarr/"
    assert list(src["transform"]["outputDimensions"]) == ["z", "y", "x"]       # the volume's own axis order
    assert src["transform"]["matrix"] == [[1, 0, 0, 3151.0], [0, 1, 0, 0.0], [0, 0, 1, 0.0]]
    assert d["layers"][1]["shaderControls"] == {"normalized": {"range": [190.0, 250.0]}}
    s = view_link.state([("a", "a.ome.zarr")], offsets={"a": (5, 6, 7)}, voxel_m=(1e-9, 2e-9, 3e-9))
    assert s["layers"][0]["source"]["transform"] == {
        "outputDimensions": {"z": [3e-9, "m"], "y": [2e-9, "m"], "x": [1e-9, "m"]},
        "matrix": [[1, 0, 0, 7.0], [0, 1, 0, 6.0], [0, 0, 1, 5.0]]}
    for bad in ("nolayer=1,2,3", "b=1,2", "b=x,y,z"):
        with pytest.raises(SystemExit):
            view_link.main(["--offset", bad, "a=a.ome.zarr", "b=b.ome.zarr"])


def test_neuroglancer_reads_the_offset_back():
    pytest.importorskip("neuroglancer")
    s = view_link.state([("final", "a.ome.zarr"), ("slab", "b.ome.zarr")], 8000, VOXEL, (1.5, 2.5, 3200.5),
                        "4panel", offsets={"slab": (0, 0, 3151)})
    assert view_link.check(view_link.link(s), s) == []
    moved = view_link.state([("final", "a.ome.zarr"), ("slab", "b.ome.zarr")], 8000, VOXEL, (1.5, 2.5, 3200.5),
                            "4panel", offsets={"slab": (0, 0, 3150)})
    assert view_link.check(view_link.link(s), moved)                          # another offset: a difference
    plain = view_link.state([("final", "a.ome.zarr"), ("slab", "b.ome.zarr")], 8000, VOXEL, (1.5, 2.5, 3200.5),
                            "4panel")
    assert view_link.check(view_link.link(s), plain)                          # no offset asked: a difference


def test_neuroglancer_reads_the_contrast_back():
    pytest.importorskip("neuroglancer")
    s = view_link.state([("plain", "a.ome.zarr"), ("resin", "a.ome.zarr")], 8001, VOXEL, (1.5, 2.5, 3.5), "4panel",
                        contrast={"resin": (190, 250)})
    assert view_link.check(view_link.link(s), s) == []
