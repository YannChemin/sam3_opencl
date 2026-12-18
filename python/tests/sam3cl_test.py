"""Tests of the sam3cl Python module.

MODULE:     sam3cl_test
AUTHOR(S):  Yann Chemin
PURPOSE:    Load libsam3cl through the Python module and check the device,
            checkpoint and error paths; with SAM3CL_CHECKPOINT set, segment
            four flat rectangles (as tests/sam3cl_test.py does for the
            command) from a numpy array and from a georeferenced GeoTIFF.

SPDX-License-Identifier: Unlicense

Environment:
    SAM3CL_LIBRARY     libsam3cl to test (default: the installed one)
    SAM3CL_DEVICE      OpenCL device (default: the library's choice)
    SAM3CL_CHECKPOINT  SAM 3's sam3.pt; the segmentation tests are skipped
                       without it
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

import sam3cl

RECTANGLES = [  # name, first row, last row, first column, last column, colour
    ("red", 21, 100, 21, 90, (220, 40, 40)),
    ("green", 31, 80, 141, 230, (40, 200, 60)),
    ("blue", 141, 230, 31, 110, (40, 60, 220)),
    ("yellow", 151, 220, 151, 220, (230, 220, 40)),
]
SIZE = 256
GEOTRANSFORM = (500000.0, 0.5, 0.0, 4800000.0, 0.0, -0.5)
EPSG = 32631


def rectangles():
    a = np.full((SIZE, SIZE, 3), 110, np.uint8)
    for _, n, s, w, e, rgb in RECTANGLES:
        a[n - 1 : s, w - 1 : e] = rgb
    return a


@pytest.fixture(scope="module")
def ctx():
    with sam3cl.Context() as c:
        yield c


@pytest.fixture(scope="module")
def model(ctx):
    path = os.environ.get("SAM3CL_CHECKPOINT")
    if not path or not Path(path).is_file():
        pytest.skip("set SAM3CL_CHECKPOINT to SAM 3's sam3.pt")
    m = sam3cl.Model(ctx, path, batch=16)
    yield m
    m.close()


def test_version_and_abi():
    assert sam3cl.version().count(".") == 2
    assert sam3cl.abi_version() == sam3cl._lib.ABI_VERSION


def test_context(ctx):
    assert (
        ctx.device_name
        and ctx.profile in ("cpu", "igpu", "dgpu", "egpu")
        and ctx.profile_reason
    )
    assert ctx.device_name in sam3cl.list_devices()
    with pytest.raises(ValueError):
        sam3cl.Context(profile="tpu")
    with pytest.raises(ValueError):
        sam3cl.Context(precision="int8")


def test_weights_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("SAM_MODELS_DIR", str(tmp_path))
    assert sam3cl.default_weights_dir() == str(tmp_path / "sam3")
    with pytest.raises(sam3cl.Error, match="not available"):
        sam3cl.find_checkpoint(str(tmp_path))  # Never downloads unless asked.


def test_rejects_file_that_is_not_a_checkpoint(ctx, tmp_path):
    bad = tmp_path / "sam3.pt"
    bad.write_bytes(b"not a checkpoint" * 100)
    with pytest.raises(sam3cl.Error, match="cannot load"):
        sam3cl.Model(ctx, str(bad))


def check_rectangles(res):
    assert res.labels.shape == (SIZE, SIZE)
    by_id = {s["id"]: s for s in res.segments}
    for name, n, s, w, e, _ in RECTANGLES:
        k = int(res.labels[(n + s) // 2 - 1, (w + e) // 2 - 1])
        assert k > 0, f"{name} rectangle not segmented"
        assert (res.labels[n - 1 : s, w - 1 : e] == k).mean() > 0.95, name
        assert by_id[k]["pixels"] == pytest.approx(
            (s - n + 1) * (e - w + 1), rel=0.05
        ), name
        assert by_id[k]["polygon"]
    assert sum(s["pixels"] for s in res.segments) == (res.labels > 0).sum()


def test_automatic_from_array(model):
    m = model
    assert m.prompts == [] and m.load_seconds > 0
    res = m.predict(rectangles(), points_per_side=8, minsize=50)
    check_rectangles(res)
    assert (
        res.geotransform is None
        and res.masks
        and res.bitmap(0).sum() == res.masks[0]["area_px"]
    )
    with pytest.raises(TypeError):
        m.predict(rectangles(), no_such_parameter=1)


def test_automatic_from_geotiff(model, tmp_path):
    from osgeo import gdal

    m = model
    tif = tmp_path / "rects.tif"
    a = rectangles()
    ds = gdal.GetDriverByName("GTiff").Create(str(tif), SIZE, SIZE, 3, gdal.GDT_Byte)
    for b in range(3):
        ds.GetRasterBand(b + 1).WriteArray(a[:, :, b])
    ds.SetGeoTransform(GEOTRANSFORM)
    ds.SetProjection(f"EPSG:{EPSG}")
    ds = None
    res = m.predict(tif, points_per_side=8, minsize=50)
    check_rectangles(res)
    assert res.epsg == EPSG and res.geotransform == pytest.approx(GEOTRANSFORM)
    doc = json.loads(res.to("json"))
    assert len(doc["objects"]) == len(res.segments) and doc["epsg"] == EPSG
    res.write_vector(str(tmp_path / "s.gpkg"))
    res.write_raster(str(tmp_path / "s.tif"))
    res.write_annotated(str(tmp_path / "s.png"))
    labels = gdal.Open(str(tmp_path / "s.tif")).ReadAsArray()
    assert (labels == res.labels).all()
    assert (tmp_path / "s.gpkg").stat().st_size > 0 and (
        tmp_path / "s.png"
    ).stat().st_size > 0
