# SPDX-License-Identifier: Unlicense
"""pytest fixtures for sam3cl.

The segmentation tests need a SAM 3 checkpoint and an OpenCL device,
neither of which can be assumed on a test machine. They are skipped unless
SAM3CL_CHECKPOINT names sam3.pt. SAM3CL_DEVICE optionally selects the
OpenCL device ('P:D' or a name substring such as 'pocl'). The sam3cl
binary is taken from $SAM3CL (default: build/sam3cl, then the one on PATH).
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

gdal.UseExceptions()

ROOT = Path(__file__).resolve().parent.parent

# Four flat-coloured rectangles on a grey background: (name, first row,
# last row, first column, last column, (r, g, b)), 1-based and inclusive.
RECTANGLES = [
    ("red", 21, 100, 21, 90, (220, 40, 40)),
    ("green", 31, 80, 141, 230, (40, 200, 60)),
    ("blue", 141, 230, 31, 110, (40, 60, 220)),
    ("yellow", 151, 220, 151, 220, (230, 220, 40)),
]
BACKGROUND = (110, 110, 110)
SIZE = 256
# Georeferencing of the GeoTIFF copy: UTM 31N, 0.5 m pixels.
GEOTRANSFORM = (500000.0, 0.5, 0.0, 4800000.0, 0.0, -0.5)
EPSG = 32631


def rectangles_array():
    a = np.empty((3, SIZE, SIZE), np.uint8)
    for b in range(3):
        a[b] = BACKGROUND[b]
    for _, n, s, w, e, rgb in RECTANGLES:
        for b in range(3):
            a[b, n - 1 : s, w - 1 : e] = rgb[b]
    return a


@pytest.fixture(scope="session")
def sam3cl():
    exe = os.environ.get("SAM3CL")
    if not exe:
        built = ROOT / "build" / "sam3cl"
        exe = str(built) if built.is_file() else shutil.which("sam3cl")
    if not exe:
        pytest.skip("sam3cl not built (cmake -B build && cmake --build build)")  # ty: ignore[too-many-positional-arguments]
    return exe


@pytest.fixture(scope="session")
def images(tmp_path_factory):
    """The rectangles image as PNG, and as a georeferenced GeoTIFF."""
    d = tmp_path_factory.mktemp("images")
    a = rectangles_array()
    mem = gdal.GetDriverByName("MEM").Create("", SIZE, SIZE, 3, gdal.GDT_Byte)
    for b in range(3):
        mem.GetRasterBand(b + 1).WriteArray(a[b])
    png = d / "rects.png"
    gdal.GetDriverByName("PNG").CreateCopy(str(png), mem)
    tif = d / "rects.tif"
    ds = gdal.GetDriverByName("GTiff").CreateCopy(str(tif), mem)
    ds.SetGeoTransform(GEOTRANSFORM)
    ds.SetProjection(f"EPSG:{EPSG}")
    ds = None
    return {"png": png, "tif": tif}


@pytest.fixture(scope="session")
def checkpoint():
    path = os.environ.get("SAM3CL_CHECKPOINT")
    if not path or not Path(path).is_file():
        pytest.skip("set SAM3CL_CHECKPOINT to SAM 3's sam3.pt")  # ty: ignore[too-many-positional-arguments]
    return path
