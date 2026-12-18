"""ctypes declarations of libsam3cl (include/sam3cl.h).

MODULE:     sam3cl._lib
AUTHOR(S):  Yann Chemin
PURPOSE:    Load libsam3cl.so.0 and declare the structures and functions of
            its public header, so that the Python module calls the library
            directly. The structures must match include/sam3cl.h field for
            field; ABI_VERSION must match SAM3CL_ABI_VERSION.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from ctypes import (
    CFUNCTYPE,
    POINTER,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_int32,
    c_int64,
    c_long,
    c_size_t,
    c_uint8,
    c_void_p,
)

# The binary interface these declarations were written for.
ABI_VERSION = 0

PROGRESS_FN = CFUNCTYPE(None, c_void_p, c_double, c_char_p)
LOG_FN = CFUNCTYPE(None, c_void_p, c_int, c_char_p)


class CtxOptions(ctypes.Structure):
    _fields_ = [
        ("device", c_char_p),
        ("profile", c_int),
        ("precision", c_int),
        ("verbose", c_int),
        ("progress", PROGRESS_FN),
        ("log", LOG_FN),
        ("user", c_void_p),
    ]


class ModelOptions(ctypes.Structure):
    _fields_ = [("prompts", POINTER(c_char_p)), ("nprompts", c_int), ("batch", c_int)]


class Image(ctypes.Structure):
    _fields_ = [
        ("width", c_int),
        ("height", c_int),
        ("stride", c_int),
        ("data", POINTER(c_uint8)),
        ("valid", POINTER(c_uint8)),
        ("owned", c_int),
    ]


class Geo(ctypes.Structure):
    _fields_ = [
        ("has_gt", c_int),
        ("gt", c_double * 6),
        ("srs_wkt", c_char_p),
        ("epsg", c_int),
    ]


class ReadOptions(ctypes.Structure):
    _fields_ = [
        ("bands", c_int * 3),
        ("pct_low", c_double),
        ("pct_high", c_double),
        ("force_stretch", c_int),
    ]


class Params(ctypes.Structure):
    _fields_ = [
        ("points_per_side", c_int),
        ("iou_thresh", c_float),
        ("stability_thresh", c_float),
        ("stability_offset", c_float),
        ("nms_thresh", c_float),
        ("crop_layers", c_int),
        ("crop_points_downscale", c_int),
        ("text_thresh", c_float),
        ("tile_size", c_int),
        ("tile_overlap", c_int),
        ("minsize", c_long),
        ("maxsize", c_long),
        ("overlap", c_int),
        ("segments", c_int),
        ("polygons", c_int),
        ("mask_polygons", c_int),
        ("simplify", c_float),
    ]


class Polygon(ctypes.Structure):
    _fields_ = [
        ("nparts", c_int),
        ("part_rings", POINTER(c_int)),
        ("nrings", c_int),
        ("ring_len", POINTER(c_int)),
        ("xy", POINTER(c_double)),
    ]


class Mask(ctypes.Structure):
    _fields_ = [
        ("prompt", c_int),
        ("score", c_float),
        ("stability", c_float),
        ("x0", c_int),
        ("y0", c_int),
        ("w", c_int),
        ("h", c_int),
        ("bitmap", POINTER(c_uint8)),
        ("area_px", c_int64),
        ("poly", POINTER(Polygon)),
    ]


class Segment(ctypes.Structure):
    _fields_ = [
        ("id", c_int),
        ("mask", c_int),
        ("cells", c_int64),
        ("cx", c_double),
        ("cy", c_double),
        ("box", c_float * 4),
        ("poly", POINTER(Polygon)),
    ]


class Result(ctypes.Structure):
    _fields_ = [
        ("width", c_int),
        ("height", c_int),
        ("nprompts", c_int),
        ("nmasks", c_int),
        ("masks", POINTER(Mask)),
        ("nsegments", c_int),
        ("segments", POINTER(Segment)),
        ("labels", POINTER(c_int32)),
        ("ncrops", c_int),
        ("tiles_x", c_int),
        ("tiles_y", c_int),
        ("t_read", c_double),
        ("t_segment", c_double),
        ("t_clean", c_double),
    ]


class WriteOptions(ctypes.Structure):
    _fields_ = [
        ("source", c_char_p),
        ("wgs84", c_int),
        ("masks", c_int),
        ("pixel_coords", c_int),
        ("raster_out", c_char_p),
        ("vector_out", c_char_p),
        ("precision", c_int),
        ("t_model", c_double),
    ]


def _load() -> ctypes.CDLL:
    name = (
        os.environ.get("SAM3CL_LIBRARY")
        or ctypes.util.find_library("sam3cl")
        or "libsam3cl.so.0"
    )
    try:
        return ctypes.CDLL(name)
    except OSError as exc:
        raise ImportError(
            f"cannot load libsam3cl ({name}): install the libsam3cl0 package, or set SAM3CL_LIBRARY"
        ) from exc


lib = _load()
libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")

_ERR = (c_char_p, c_size_t)
_SIGNATURES = {
    "sam3cl_version": (c_char_p, ()),
    "sam3cl_abi_version": (c_int, ()),
    "sam3cl_ctx_options_default": (None, (POINTER(CtxOptions),)),
    "sam3cl_ctx_create": (c_void_p, (POINTER(CtxOptions), *_ERR)),
    "sam3cl_ctx_destroy": (None, (c_void_p,)),
    "sam3cl_ctx_device_name": (c_char_p, (c_void_p,)),
    "sam3cl_ctx_platform_name": (c_char_p, (c_void_p,)),
    "sam3cl_ctx_profile": (c_int, (c_void_p,)),
    "sam3cl_ctx_profile_reason": (c_char_p, (c_void_p,)),
    "sam3cl_profile_name": (c_char_p, (c_int,)),
    "sam3cl_profile_parse": (c_int, (c_char_p,)),
    "sam3cl_precision_parse": (c_int, (c_char_p,)),
    "sam3cl_list_devices": (c_int, (c_void_p,)),
    "sam3cl_default_weights_dir": (c_int, (c_char_p, c_size_t)),
    "sam3cl_find_checkpoint": (
        c_int,
        (c_void_p, c_char_p, c_int, c_char_p, c_size_t, *_ERR),
    ),
    "sam3cl_model_options_default": (None, (POINTER(ModelOptions),)),
    "sam3cl_model_load": (c_void_p, (c_void_p, c_char_p, POINTER(ModelOptions), *_ERR)),
    "sam3cl_model_free": (None, (c_void_p,)),
    "sam3cl_model_num_prompts": (c_int, (c_void_p,)),
    "sam3cl_model_prompt": (c_char_p, (c_void_p, c_int)),
    "sam3cl_model_checkpoint": (c_char_p, (c_void_p,)),
    "sam3cl_model_load_seconds": (c_double, (c_void_p,)),
    "sam3cl_read_options_default": (None, (POINTER(ReadOptions),)),
    "sam3cl_image_read": (
        c_int,
        (c_char_p, POINTER(ReadOptions), POINTER(Image), POINTER(Geo), *_ERR),
    ),
    "sam3cl_image_from_pixels": (
        c_int,
        (POINTER(Image), c_void_p, c_int, c_int, c_int, c_int),
    ),
    "sam3cl_image_free": (None, (POINTER(Image),)),
    "sam3cl_geo_free": (None, (POINTER(Geo),)),
    "sam3cl_params_default": (None, (POINTER(Params),)),
    "sam3cl_predict": (
        POINTER(Result),
        (c_void_p, POINTER(Image), POINTER(Params), *_ERR),
    ),
    "sam3cl_result_free": (None, (POINTER(Result),)),
    "sam3cl_format_parse": (c_int, (c_char_p,)),
    "sam3cl_write_options_default": (None, (POINTER(WriteOptions),)),
    "sam3cl_write": (
        c_int,
        (
            c_void_p,
            c_int,
            c_void_p,
            POINTER(Result),
            POINTER(Geo),
            POINTER(WriteOptions),
        ),
    ),
    "sam3cl_write_vector": (
        c_int,
        (
            c_char_p,
            c_void_p,
            POINTER(Result),
            POINTER(Geo),
            POINTER(WriteOptions),
            *_ERR,
        ),
    ),
    "sam3cl_write_raster": (c_int, (c_char_p, POINTER(Result), POINTER(Geo), *_ERR)),
    "sam3cl_write_annotated": (
        c_int,
        (
            c_char_p,
            c_void_p,
            POINTER(Result),
            POINTER(Image),
            POINTER(Geo),
            c_int,
            *_ERR,
        ),
    ),
}
for _name, (_res, _args) in _SIGNATURES.items():
    _f = getattr(lib, _name)
    _f.restype = _res
    _f.argtypes = list(_args)

libc.open_memstream.restype = c_void_p
libc.open_memstream.argtypes = [POINTER(c_void_p), POINTER(c_size_t)]
libc.fclose.argtypes = [c_void_p]
libc.free.argtypes = [c_void_p]
