# SPDX-License-Identifier: Unlicense
"""Tests for the sam3cl command and library."""

import functools
import http.server
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import threading
import types
import zipfile
from collections import OrderedDict
from pathlib import Path

import pytest
from conftest import EPSG, GEOTRANSFORM, RECTANGLES, SIZE
from osgeo import gdal, ogr

# Published size of sam3.pt.
SAM3_SIZE = 3450062241


def run(exe, *args, env=None, check=True):
    """Run sam3cl; returns the completed process (text mode)."""
    e = os.environ.copy()
    e.pop("SAM3CL_CHECKPOINT", None)
    # No MetaMonitor slots from tests: sam3cl skips a missing spool folder.
    e["METAMONITOR_SPOOL"] = os.devnull + "/none"
    e.update(env or {})
    p = subprocess.run(
        [exe, *map(str, args)], capture_output=True, text=True, env=e, check=False
    )
    if check and p.returncode != 0:
        raise AssertionError(f"sam3cl failed ({p.returncode}):\n{p.stderr}")
    return p


def device_args():
    dev = os.environ.get("SAM3CL_DEVICE")
    return ["-d", dev] if dev else []


def _write_checkpoint(path, shapes):
    """Write a torch.save()-format checkpoint of zero float32 tensors with
    the given {name: shape}, wrapped as {"model": state_dict} like the SAM 2
    releases, without needing torch: stand-ins for the two torch globals
    the pickle references are registered just long enough to pickle."""
    torch_mod = types.ModuleType("torch")
    utils_mod = types.ModuleType("torch._utils")

    class FloatStorage:
        pass

    def _rebuild_tensor_v2(*args):
        pass

    FloatStorage.__module__ = "torch"
    FloatStorage.__qualname__ = "FloatStorage"
    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    vars(torch_mod)["FloatStorage"] = FloatStorage
    vars(utils_mod)["_rebuild_tensor_v2"] = _rebuild_tensor_v2

    class Storage:
        def __init__(self, key, numel):
            self.key, self.numel = key, numel

    class Tensor:
        def __init__(self, storage, shape):
            self.storage, self.shape = storage, shape

        def __reduce__(self):
            stride, s = [], 1
            for n in reversed(self.shape):
                stride.insert(0, s)
                s *= n
            return (
                _rebuild_tensor_v2,
                (
                    self.storage,
                    0,
                    tuple(self.shape),
                    tuple(stride),
                    False,
                    OrderedDict(),
                ),
            )

    class Pickler(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, Storage):
                return ("storage", FloatStorage, obj.key, "cpu", obj.numel)
            return None

    state = {}
    storages = []
    for i, (name, shape) in enumerate(shapes.items()):
        numel = 1
        for n in shape:
            numel *= n
        storages.append((str(i), numel))
        state[name] = Tensor(Storage(str(i), numel), shape)

    saved = {k: sys.modules.get(k) for k in ("torch", "torch._utils")}
    sys.modules["torch"], sys.modules["torch._utils"] = torch_mod, utils_mod
    try:
        buf = io.BytesIO()
        Pickler(buf, protocol=2).dump({"model": state})
    finally:
        for k, v in saved.items():
            if v is None:
                del sys.modules[k]
            else:
                sys.modules[k] = v

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("archive/data.pkl", buf.getvalue())
        for key, numel in storages:
            z.writestr(f"archive/data/{key}", bytes(4 * numel))


# Command line, no model needed.


def test_version(sam3cl):
    assert run(sam3cl, "-V").stdout.startswith("sam3cl ")


def test_help(sam3cl):
    out = run(sam3cl, "-h").stdout
    for opt in ("--prompt", "--profile", "--precision", "--vector", "--tile"):
        assert opt in out


def test_needs_an_image(sam3cl):
    p = run(sam3cl, check=False)
    assert p.returncode == 2
    assert "no image" in p.stderr


@pytest.mark.parametrize(
    "args",
    [
        ["--profile", "nonsense"],
        ["--precision", "fp8"],
        ["-f", "xml"],
        ["--overlap", "biggest"],
        ["--points", "eight"],
        ["--stretch", "98,2"],
        ["-t", "  "],
    ],
)
def test_rejects_invalid_options(sam3cl, tmp_path, args):
    p = run(sam3cl, *args, "-m", tmp_path / "missing.pt", "x.png", check=False)
    assert p.returncode == 2, p.stderr


def test_prompt_must_be_ascii(sam3cl):
    p = run(sam3cl, "-t", "for\u00eat", "x.png", check=False)
    assert p.returncode == 2
    assert "ASCII" in p.stderr


def test_checkpoint_and_weights_dir_are_exclusive(sam3cl, tmp_path):
    p = run(sam3cl, "-m", "a.pt", "-w", tmp_path, "x.png", check=False)
    assert p.returncode == 2
    assert "exclusive" in p.stderr


def test_missing_checkpoint(sam3cl, tmp_path):
    p = run(sam3cl, "-m", tmp_path / "missing.pt", "x.png", check=False)
    assert p.returncode == 1
    assert "missing.pt" in p.stderr


def test_default_weights_dir(sam3cl, tmp_path):
    """Without -m, sam3.pt is looked for in $SAM_MODELS_DIR/sam3."""
    p = run(sam3cl, "-n", "x.png", env={"SAM_MODELS_DIR": str(tmp_path)}, check=False)
    assert p.returncode == 1
    assert str(tmp_path / "sam3") in p.stderr


def test_download_needs_token(sam3cl, tmp_path):
    """The gated Hugging Face download is refused without a token, before
    anything is fetched."""
    p = run(
        sam3cl,
        *device_args(),
        "x.png",
        env={"SAM_MODELS_DIR": str(tmp_path), "HF_TOKEN": "", "HF_HOME": str(tmp_path)},
        check=False,
    )
    assert p.returncode == 1
    assert "token" in p.stderr.lower()
    assert not list(tmp_path.rglob("*.pt*"))


def test_list_devices(sam3cl):
    p = run(sam3cl, "--list-devices", check=False)
    if p.returncode != 0:
        pytest.skip("no OpenCL platform")  # ty: ignore[too-many-positional-arguments]
    assert "Platform 0" in p.stdout


# Checkpoint validation, with small fake checkpoints and an OpenCL device.


def _needs_device(p):
    if "OpenCL" in p.stderr and "checkpoint" not in p.stderr:
        pytest.skip("no usable OpenCL device")  # ty: ignore[too-many-positional-arguments]


def test_rejects_file_that_is_not_a_checkpoint(sam3cl, tmp_path):
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"not a zip file")
    p = run(sam3cl, *device_args(), "-m", ckpt, "x.png", check=False)
    _needs_device(p)
    assert p.returncode == 1
    assert "sam3.pt" in p.stderr


def test_rejects_sam1_checkpoint(sam3cl, tmp_path):
    ckpt = tmp_path / "sam_vit_b.pth"
    _write_checkpoint(
        ckpt,
        {
            "image_encoder.pos_embed": (1, 64, 64, 8),
            "mask_decoder.iou_token.weight": (1, 256),
        },
    )
    p = run(sam3cl, *device_args(), "-m", ckpt, "x.png", check=False)
    _needs_device(p)
    assert p.returncode == 1
    assert "SAM (version 1)" in p.stderr


def test_rejects_sam2_checkpoint(sam3cl, tmp_path):
    ckpt = tmp_path / "sam2.1_hiera_tiny.pt"
    _write_checkpoint(
        ckpt,
        {
            "image_encoder.trunk.pos_embed": (1, 96, 7, 7),
            "sam_mask_decoder.iou_token.weight": (1, 256),
        },
    )
    p = run(sam3cl, *device_args(), "-m", ckpt, "x.png", check=False)
    _needs_device(p)
    assert p.returncode == 1
    assert "SAM 2 checkpoint" in p.stderr


# Download from a local mirror.


@pytest.fixture
def mirror(tmp_path):
    """A local HTTP server standing in for the download site; yields the
    folder it serves and its URL."""
    root = tmp_path / "mirror"
    root.mkdir()

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    handler = functools.partial(Quiet, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield root, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_download_rejects_wrong_size(sam3cl, tmp_path, mirror):
    """A download that does not have the published size is discarded, not
    installed in the weights folder."""
    root, url = mirror
    (root / "sam3.pt").write_bytes(b"truncated")
    weights = tmp_path / "weights"
    p = run(
        sam3cl,
        *device_args(),
        "-w",
        weights,
        "x.png",
        env={"SAM3CL_DOWNLOAD_URL": url},
        check=False,
    )
    _needs_device(p)
    assert p.returncode == 1
    assert f"instead of {SAM3_SIZE}" in p.stderr
    assert not list(weights.glob("*.pt*"))


def test_download_fetches_missing_model(sam3cl, checkpoint, tmp_path, mirror):
    """sam3.pt missing from the weights folder (created if needed) is
    downloaded there and used."""
    if Path(checkpoint).stat().st_size != SAM3_SIZE:
        pytest.skip("checkpoint is not the published sam3.pt")  # ty: ignore[too-many-positional-arguments]
    if shutil.disk_usage(tmp_path).free < 2 * SAM3_SIZE:
        pytest.skip(f"not enough free space in {tmp_path} for a copy of sam3.pt")  # ty: ignore[too-many-positional-arguments]
    root, url = mirror
    (root / "sam3.pt").symlink_to(checkpoint)
    weights = tmp_path / "new" / "weights"
    # A missing image stops the run right after the model has loaded.
    p = run(
        sam3cl,
        *device_args(),
        "-q",
        "-w",
        weights,
        tmp_path / "missing.png",
        env={"SAM3CL_DOWNLOAD_URL": url},
        check=False,
    )
    assert p.returncode == 1
    assert "missing.png" in p.stderr
    assert (weights / "sam3.pt").stat().st_size == SAM3_SIZE
    assert not list(weights.glob("*.part"))


# Segmentation with the real model.


def _segment_ids(raster):
    ds = gdal.Open(str(raster))
    a = ds.GetRasterBand(1).ReadAsArray()
    return ds, a


def _check_rectangles(objects, labels):
    """Each rectangle is one segment of about its size."""
    by_id = {o["id"]: o for o in objects}
    for name, n, s, w, e, _ in RECTANGLES:
        k = int(labels[(n + s) // 2 - 1, (w + e) // 2 - 1])
        assert k > 0, f"{name} rectangle not segmented"
        assert (labels[n - 1 : s, w - 1 : e] == k).mean() > 0.95, name
        area = (s - n + 1) * (e - w + 1)
        assert by_id[k]["pixels"] == pytest.approx(area, rel=0.05), name


@pytest.fixture(scope="module")
def automatic(sam3cl, checkpoint, images, tmp_path_factory):
    d = tmp_path_factory.mktemp("automatic")
    run(
        sam3cl,
        *device_args(),
        "-q",
        "-m",
        checkpoint,
        "--points",
        8,
        "--minsize",
        50,
        "-f",
        "json",
        "-o",
        d / "rects.json",
        "-r",
        d / "rects.tif",
        "-g",
        d / "rects.gpkg",
        "-a",
        d / "rects_ann.png",
        images["tif"],
    )
    return d


def test_each_rectangle_is_one_segment(automatic):
    doc = json.loads((automatic / "rects.json").read_text())
    _, labels = _segment_ids(automatic / "rects.tif")
    assert doc["mode"] == "automatic"
    assert doc["layer"] == "segments"
    _check_rectangles(doc["objects"], labels)


def test_segments_form_a_partition(automatic):
    """The segments cover the image once: their pixel counts add up to the
    labelled area, and labels are the segment ids."""
    doc = json.loads((automatic / "rects.json").read_text())
    ds, labels = _segment_ids(automatic / "rects.tif")
    assert ds.GetRasterBand(1).GetNoDataValue() == 0
    assert sum(o["pixels"] for o in doc["objects"]) == (labels > 0).sum()
    assert set(labels[labels > 0].ravel()) == {o["id"] for o in doc["objects"]}


def test_georeferencing_is_kept(automatic):
    doc = json.loads((automatic / "rects.json").read_text())
    assert doc["epsg"] == EPSG
    assert doc["coordinates"].startswith("EPSG:4326")
    ds, _ = _segment_ids(automatic / "rects.tif")
    assert ds.GetGeoTransform() == pytest.approx(GEOTRANSFORM)
    for o in doc["objects"]:
        assert o["area_m2"] == pytest.approx(o["pixels"] * 0.25, rel=0.05)
        lon, lat = o["point"]
        assert 2.9 < lon < 3.1 and 43.3 < lat < 43.4


def test_vector_file(automatic):
    doc = json.loads((automatic / "rects.json").read_text())
    ds = ogr.Open(str(automatic / "rects.gpkg"))
    layer = ds.GetLayerByName("segments")
    assert layer.GetFeatureCount() == len(doc["objects"])
    assert layer.GetSpatialRef().GetAuthorityCode(None) == str(EPSG)
    for f in layer:
        assert f.GetGeometryRef().GetArea() == pytest.approx(f["area"], rel=0.05)


def test_annotated_image(automatic):
    ds = gdal.Open(str(automatic / "rects_ann.png"))
    assert (ds.RasterXSize, ds.RasterYSize, ds.RasterCount) == (SIZE, SIZE, 3)


@pytest.mark.parametrize("fmt", ["text", "geojson", "csv"])
def test_formats(sam3cl, checkpoint, images, tmp_path, fmt):
    out = tmp_path / f"rects.{fmt}"
    run(
        sam3cl,
        *device_args(),
        "-q",
        "-m",
        checkpoint,
        "--points",
        8,
        "--minsize",
        50,
        "--maxsize",
        40000,
        "-f",
        fmt,
        "-o",
        out,
        images["png"],
    )
    text = out.read_text()
    if fmt == "geojson":
        doc = json.loads(text)
        assert len(doc["features"]) == len(RECTANGLES)
        # Without georeferencing the coordinates are pixels.
        x, y = doc["features"][0]["geometry"]["coordinates"][0][0]
        assert 0 <= x <= SIZE and 0 <= y <= SIZE
    elif fmt == "csv":
        lines = text.splitlines()
        assert lines[0].startswith("id,mask,predicted_iou,stability,pixels")
        assert len(lines) == 1 + len(RECTANGLES)
    else:
        assert "segments after cleaning" in text


def test_masks_output(sam3cl, checkpoint, images, tmp_path):
    out = tmp_path / "masks.json"
    run(
        sam3cl,
        *device_args(),
        "-q",
        "-m",
        checkpoint,
        "--points",
        8,
        "--masks",
        "-f",
        "json",
        "-o",
        out,
        images["png"],
    )
    doc = json.loads(out.read_text())
    assert doc["layer"] == "masks"
    assert len(doc["objects"]) == doc["masks"] >= len(RECTANGLES)
    assert all("polygon_px" in o for o in doc["objects"])


def test_text_prompts(sam3cl, checkpoint, images, tmp_path):
    """A text prompt finds instances with scores; one that matches nothing
    finds none."""
    out = tmp_path / "found.json"
    run(
        sam3cl,
        *device_args(),
        "-q",
        "-m",
        checkpoint,
        "-t",
        "square,elephant",
        "-f",
        "json",
        "-o",
        out,
        images["png"],
    )
    doc = json.loads(out.read_text())
    assert doc["mode"] == "text"
    assert doc["prompts"] == ["square", "elephant"]
    assert doc["counts"]["square"] >= 1
    assert doc["counts"]["elephant"] == 0
    assert all(o["score"] >= 0.5 for o in doc["objects"])


@pytest.mark.parametrize(
    ("profile", "precision"), [("cpu", "fp32"), ("igpu", "fp32"), ("dgpu", "fp16")]
)
def test_profiles_and_precision_give_the_rectangles(
    sam3cl, checkpoint, images, tmp_path, profile, precision
):
    """A forced device profile, and half-precision weights, still recover
    every rectangle at the right size."""
    if profile == "cpu" and not os.environ.get("SAM3CL_SLOW"):
        pytest.skip("GPU kernels on the cpu profile are slow; set SAM3CL_SLOW=1")  # ty: ignore[too-many-positional-arguments]
    out = tmp_path / "rects.json"
    p = run(
        sam3cl,
        *device_args(),
        "-q",
        "-m",
        checkpoint,
        "-p",
        profile,
        "--precision",
        precision,
        "--points",
        8,
        "--minsize",
        50,
        "-f",
        "json",
        "-o",
        out,
        "-r",
        tmp_path / "rects.tif",
        images["png"],
        check=False,
    )
    if p.returncode and "fp16" in p.stderr:
        pytest.skip("device has no cl_khr_fp16")  # ty: ignore[too-many-positional-arguments]
    assert p.returncode == 0, p.stderr
    doc = json.loads(out.read_text())
    _, labels = _segment_ids(tmp_path / "rects.tif")
    _check_rectangles(doc["objects"], labels)
