"""Python module for libsam3cl: Segment Anything Model 3 on OpenCL.

MODULE:     sam3cl
AUTHOR(S):  Yann Chemin
PURPOSE:    Call libsam3cl (package libsam3cl0) from Python through ctypes:
            open an OpenCL device, load SAM 3 from Meta's sam3.pt for
            automatic segmentation or text prompts, segment an image file
            (any GDAL raster, georeferencing kept) or a numpy array, and read
            the masks, segments and label image as Python objects and numpy
            arrays, or write them as JSON, GeoJSON, CSV, GIS vector files,
            label rasters and annotated images. No PyTorch is needed.

SPDX-License-Identifier: Unlicense

Example::

    import sam3cl

    with sam3cl.Context(profile="auto", precision="fp16") as ctx:
        model = sam3cl.Model(ctx, prompts=["building", "swimming pool"])
        res = model.predict("scene.tif", tile_size=1008)
        for seg in res.segments:
            print(seg["id"], seg["prompt"], seg["pixels"])
        res.write_vector("segments.gpkg")
"""

from __future__ import annotations

import ctypes
import os
from ctypes import byref, c_char_p, c_size_t, c_void_p

import numpy as np

from . import _lib
from ._lib import lib

__all__ = [
    "Context",
    "Error",
    "Model",
    "Result",
    "abi_version",
    "default_weights_dir",
    "find_checkpoint",
    "list_devices",
    "version",
]

PROFILES = ("auto", "cpu", "igpu", "dgpu", "egpu")
PRECISIONS = ("fp32", "fp16")
OVERLAPS = ("small", "large", "score")
_PIX = {1: 4, 3: 0, 4: 2}  # Channels -> sam3cl_pixfmt (gray, RGB, RGBA).
_ERRLEN = 1024


class Error(RuntimeError):
    """A libsam3cl call failed; the message is the library's."""


def version() -> str:
    """Version of the loaded libsam3cl."""
    return lib.sam3cl_version().decode()


def abi_version() -> int:
    """Binary interface version of the loaded libsam3cl."""
    return lib.sam3cl_abi_version()


if abi_version() != _lib.ABI_VERSION:
    raise ImportError(
        f"libsam3cl ABI {abi_version()} does not match this module (ABI {_lib.ABI_VERSION}): "
        "install matching libsam3cl0 and python3-sam3cl packages"
    )


def _err() -> ctypes.Array:
    return ctypes.create_string_buffer(_ERRLEN)


def _fail(what: str, err: ctypes.Array) -> Error:
    return Error(f"{what}: {err.value.decode(errors='replace') or 'unknown error'}")


def _memstream(write) -> str:
    """Run write(FILE *) into an in-memory stream and return the text."""
    buf, size = c_void_p(), c_size_t()
    f = _lib.libc.open_memstream(byref(buf), byref(size))
    if not f:
        raise Error("open_memstream failed")
    try:
        rc = write(f)
    finally:
        _lib.libc.fclose(f)
    try:
        text = ctypes.string_at(buf, size.value).decode() if buf.value else ""
    finally:
        _lib.libc.free(buf)
    if rc != 0:
        raise Error(text.strip() or "write failed")
    return text


def list_devices() -> str:
    """The OpenCL platforms and devices with their profile, as `sam3cl --list-devices`."""
    return _memstream(lambda f: 0 if lib.sam3cl_list_devices(f) >= 0 else -1)


def default_weights_dir() -> str:
    """The central weights folder (~/models/sam/sam3, or $SAM_MODELS_DIR/sam3)."""
    buf = ctypes.create_string_buffer(4096)
    if lib.sam3cl_default_weights_dir(buf, len(buf)):
        raise Error("cannot determine the weights folder")
    return buf.value.decode()


def find_checkpoint(
    folder: str | None = None, download: bool = False, ctx: Context | None = None
) -> str:
    """Path of sam3.pt in folder (default: default_weights_dir()).

    :param download: fetch it from Hugging Face when missing (gated: needs
        $HF_TOKEN or a saved `hf auth login` token); off by default, so
        nothing touches the network unless asked
    :raises Error: when the checkpoint is missing (and not downloaded)
    """
    path, err = ctypes.create_string_buffer(4096), _err()
    rc = lib.sam3cl_find_checkpoint(
        ctx._p if ctx else None,
        os.fsencode(folder) if folder else None,
        int(download),
        path,
        len(path),
        err,
        _ERRLEN,
    )
    if rc:
        raise _fail("SAM 3 checkpoint not available", err)
    return path.value.decode()


class Context:
    """An OpenCL device, shared by models.

    :param device: substring of the platform or device name, or "P:D";
        None uses $SAM3CL_DEVICE, else the first GPU that builds the kernels
    :param profile: "auto", "cpu", "igpu", "dgpu" or "egpu"
    :param precision: "fp32", or "fp16" weight storage (needs cl_khr_fp16)
    :param verbose: 0 silent, 1 messages, 2 details, 3 debugging and timing
    :param progress: callable(fraction, stage) for model loads and predictions
    :param log: callable(level, message); replaces printing on stderr
    """

    def __init__(
        self,
        device: str | None = None,
        profile: str = "auto",
        precision: str = "fp32",
        verbose: int = 0,
        progress=None,
        log=None,
    ):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
        o = _lib.CtxOptions()
        lib.sam3cl_ctx_options_default(byref(o))
        self._device = device.encode() if device else None
        o.device = self._device
        o.profile, o.precision, o.verbose = (
            PROFILES.index(profile),
            PRECISIONS.index(precision),
            verbose,
        )
        # The C callbacks must live as long as the context.
        self._progress = (
            _lib.PROGRESS_FN(
                lambda _u, frac, stage: progress(frac, (stage or b"").decode())
            )
            if progress
            else None
        )
        self._log = (
            _lib.LOG_FN(
                lambda _u, level, msg: log(level, (msg or b"").decode(errors="replace"))
            )
            if log
            else None
        )
        if self._progress:
            o.progress = self._progress
        if self._log:
            o.log = self._log
        err = _err()
        self._p = lib.sam3cl_ctx_create(byref(o), err, _ERRLEN)
        if not self._p:
            raise _fail("cannot open the OpenCL device", err)

    @property
    def device_name(self) -> str:
        return lib.sam3cl_ctx_device_name(self._p).decode()

    @property
    def platform_name(self) -> str:
        return lib.sam3cl_ctx_platform_name(self._p).decode()

    @property
    def profile(self) -> str:
        """The profile in use (the detected one when "auto" was asked)."""
        return lib.sam3cl_profile_name(lib.sam3cl_ctx_profile(self._p)).decode()

    @property
    def profile_reason(self) -> str:
        return lib.sam3cl_ctx_profile_reason(self._p).decode()

    def close(self) -> None:
        """Release the device; models loaded on it must be closed first."""
        if getattr(self, "_p", None):
            lib.sam3cl_ctx_destroy(self._p)
            self._p = None

    def __enter__(self) -> Context:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Model:
    """SAM 3 loaded on a context, for automatic segmentation or text prompts.

    :param ctx: the Context to run on (kept alive by the model)
    :param checkpoint: path of sam3.pt; None looks in default_weights_dir()
        and never downloads
    :param prompts: short English noun phrases in ASCII; none loads the
        automatic (point-grid) mode
    :param batch: point prompts decoded at once on the device
    """

    def __init__(
        self,
        ctx: Context,
        checkpoint: str | None = None,
        prompts=(),
        batch: int | None = None,
    ):
        self.ctx = ctx
        self.checkpoint = checkpoint or find_checkpoint(ctx=ctx)
        o = _lib.ModelOptions()
        lib.sam3cl_model_options_default(byref(o))
        enc = [p.encode("ascii") for p in prompts]
        self._prompts = (c_char_p * len(enc))(*enc) if enc else None
        if enc:
            o.prompts, o.nprompts = (
                ctypes.cast(self._prompts, ctypes.POINTER(c_char_p)),
                len(enc),
            )
        if batch:
            o.batch = batch
        err = _err()
        self._p = lib.sam3cl_model_load(
            ctx._p, os.fsencode(self.checkpoint), byref(o), err, _ERRLEN
        )
        if not self._p:
            raise _fail(f"cannot load {self.checkpoint}", err)

    @property
    def prompts(self) -> list[str]:
        return [
            lib.sam3cl_model_prompt(self._p, k).decode()
            for k in range(lib.sam3cl_model_num_prompts(self._p))
        ]

    @property
    def load_seconds(self) -> float:
        return lib.sam3cl_model_load_seconds(self._p)

    def predict(
        self,
        image,
        *,
        bands: tuple[int, int, int] | None = None,
        overlap: str = "small",
        **params,
    ) -> Result:
        """Segment an image file or a numpy array.

        :param image: path of any GDAL raster (georeferencing kept), or a
            uint8 array (H, W), (H, W, 3) RGB or (H, W, 4) RGBA (alpha 0 marks
            pixels without data)
        :param bands: 1-based raster bands used as R, G, B (files only)
        :param overlap: where masks overlap, "small", "large" or "score"
        :param params: any field of sam3cl_params: points_per_side,
            iou_thresh, stability_thresh, stability_offset, nms_thresh,
            crop_layers, crop_points_downscale, text_thresh, tile_size,
            tile_overlap, minsize, maxsize, segments, polygons,
            mask_polygons, simplify
        :returns: a Result
        """
        p = _lib.Params()
        lib.sam3cl_params_default(byref(p))
        names = {f[0] for f in _lib.Params._fields_} - {"overlap"}
        for key, val in params.items():
            if key not in names:
                raise TypeError(f"unknown parameter {key}")
            setattr(p, key, int(val) if isinstance(val, bool) else val)
        if overlap not in OVERLAPS:
            raise ValueError(f"overlap must be one of {', '.join(OVERLAPS)}")
        p.overlap = OVERLAPS.index(overlap)

        img, geo, err = _lib.Image(), _lib.Geo(), _err()
        if isinstance(image, (str, os.PathLike)):
            ro = _lib.ReadOptions()
            lib.sam3cl_read_options_default(byref(ro))
            if bands:
                ro.bands[:] = list(bands)
            if lib.sam3cl_image_read(
                os.fsencode(image), byref(ro), byref(img), byref(geo), err, _ERRLEN
            ):
                raise _fail(f"cannot read {image}", err)
            source = os.fspath(image)
        else:
            a = np.asarray(image)
            if a.dtype != np.uint8:
                raise TypeError("arrays must be uint8 (stretch other types first)")
            ch = 1 if a.ndim == 2 else a.shape[2] if a.ndim == 3 else 0
            if ch not in _PIX:
                raise ValueError("array shape must be (H, W), (H, W, 3) or (H, W, 4)")
            a = np.ascontiguousarray(a)
            if lib.sam3cl_image_from_pixels(
                byref(img),
                a.ctypes.data,
                a.shape[1],
                a.shape[0],
                a.strides[0],
                _PIX[ch],
            ):
                raise Error("cannot use the array")
            source = None

        r = lib.sam3cl_predict(self._p, byref(img), byref(p), err, _ERRLEN)
        if not r:
            lib.sam3cl_image_free(byref(img))
            lib.sam3cl_geo_free(byref(geo))
            raise _fail("segmentation failed", err)
        return Result(self, r, img, geo, source)

    def close(self) -> None:
        if getattr(self, "_p", None):
            lib.sam3cl_model_free(self._p)
            self._p = None

    def __enter__(self) -> Model:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def _polygon(pp) -> list[list[list[tuple[float, float]]]] | None:
    """A sam3cl_polygon as a list of polygons, each a list of rings."""
    if not pp:
        return None
    p = pp.contents
    out, ring, k = [], 0, 0
    for i in range(p.nparts):
        rings = []
        for _ in range(p.part_rings[i]):
            n = p.ring_len[ring]
            rings.append([(p.xy[2 * (k + j)], p.xy[2 * (k + j) + 1]) for j in range(n)])
            k += n
            ring += 1
        out.append(rings)
    return out


class Result:
    """A segmentation: overlapping masks, the non-overlapping segments and
    their label image.

    Attributes: width, height, masks (list of dicts: prompt, score,
    stability, box, area_px, polygon; bitmap() gives the full-size array),
    segments (list of dicts: id, mask, prompt, pixels, point, box, polygon),
    labels (int32 array of segment ids, 0 outside, or None), timing (s),
    crops, tiles, geotransform, epsg, srs_wkt.
    """

    def __init__(self, model: Model, r, img, geo, source: str | None):
        self.model, self._r, self._img, self._geo, self.source = (
            model,
            r,
            img,
            geo,
            source,
        )
        c = r.contents
        prompts = model.prompts
        self.width, self.height = c.width, c.height
        self.masks = []
        for i in range(c.nmasks):
            m = c.masks[i]
            self.masks.append(
                {
                    "prompt": prompts[m.prompt]
                    if 0 <= m.prompt < len(prompts)
                    else None,
                    "score": m.score,
                    "stability": m.stability,
                    "box": (m.x0, m.y0, m.x0 + m.w, m.y0 + m.h),
                    "area_px": m.area_px,
                    "polygon": _polygon(m.poly),
                }
            )
        self.segments = []
        for i in range(c.nsegments):
            s = c.segments[i]
            src = (
                self.masks[s.mask]["prompt"] if 0 <= s.mask < len(self.masks) else None
            )
            self.segments.append(
                {
                    "id": s.id,
                    "mask": s.mask,
                    "prompt": src,
                    "pixels": s.cells,
                    "point": (s.cx, s.cy),
                    "box": tuple(s.box),
                    "polygon": _polygon(s.poly),
                }
            )
        self.labels = (
            np.ctypeslib.as_array(c.labels, (c.height, c.width)).copy()
            if c.labels and c.width
            else None
        )
        self.timing = {"read": c.t_read, "segment": c.t_segment, "clean": c.t_clean}
        self.crops, self.tiles = c.ncrops, (c.tiles_x, c.tiles_y)
        self.geotransform = tuple(geo.gt) if geo.has_gt else None
        self.epsg = geo.epsg or None
        self.srs_wkt = geo.srs_wkt.decode() if geo.srs_wkt else None

    def bitmap(self, i: int) -> np.ndarray:
        """Mask i as a full-size uint8 array (1 inside)."""
        m = self._r.contents.masks[i]
        out = np.zeros((self.height, self.width), np.uint8)
        if m.bitmap and m.w and m.h:
            out[m.y0 : m.y0 + m.h, m.x0 : m.x0 + m.w] = np.ctypeslib.as_array(
                m.bitmap, (m.h, m.w)
            )
        return out

    def _options(
        self,
        masks: bool,
        wgs84: bool = True,
        pixel_coords: bool = False,
        precision: int | None = None,
    ):
        o = _lib.WriteOptions()
        lib.sam3cl_write_options_default(byref(o))
        o.source = self.source.encode() if self.source else None
        o.masks, o.wgs84, o.pixel_coords = int(masks), int(wgs84), int(pixel_coords)
        o.t_model = self.model.load_seconds
        if precision is not None:
            o.precision = precision
        return o

    def to(
        self,
        fmt: str = "json",
        *,
        masks: bool = False,
        wgs84: bool = True,
        pixel_coords: bool = False,
        precision=None,
    ) -> str:
        """The segments (or masks) as "text", "json", "geojson" or "csv" text."""
        f = lib.sam3cl_format_parse(fmt.encode())
        if f < 0:
            raise ValueError(f"unknown format {fmt}")
        o = self._options(masks, wgs84, pixel_coords, precision)
        return _memstream(
            lambda fp: lib.sam3cl_write(
                fp, f, self.model._p, self._r, byref(self._geo), byref(o)
            )
        )

    def write_vector(self, path: str, *, masks: bool = False) -> None:
        """A GIS vector file (driver from the extension: .gpkg, .shp, .fgb, ...)."""
        o, err = self._options(masks), _err()
        if lib.sam3cl_write_vector(
            os.fsencode(path),
            self.model._p,
            self._r,
            byref(self._geo),
            byref(o),
            err,
            _ERRLEN,
        ):
            raise _fail(f"cannot write {path}", err)

    def write_raster(self, path: str) -> None:
        """The label raster (segment ids), georeferenced if the source was."""
        err = _err()
        if lib.sam3cl_write_raster(
            os.fsencode(path), self._r, byref(self._geo), err, _ERRLEN
        ):
            raise _fail(f"cannot write {path}", err)

    def write_annotated(self, path: str, *, masks: bool = False) -> None:
        """The source image with the segments (or masks) drawn on it."""
        err = _err()
        if lib.sam3cl_write_annotated(
            os.fsencode(path),
            self.model._p,
            self._r,
            byref(self._img),
            byref(self._geo),
            int(masks),
            err,
            _ERRLEN,
        ):
            raise _fail(f"cannot write {path}", err)

    def close(self) -> None:
        if getattr(self, "_r", None):
            lib.sam3cl_result_free(self._r)
            lib.sam3cl_image_free(byref(self._img))
            lib.sam3cl_geo_free(byref(self._geo))
            self._r = None

    def __del__(self) -> None:
        self.close()
