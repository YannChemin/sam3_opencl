# sam3cl: Segment Anything Model 3 with OpenCL

`libsam3cl` runs Meta's Segment Anything Model 3 (SAM 3) on any OpenCL 1.2
device: integrated GPUs (Intel NEO, Mesa rusticl), discrete and external
GPUs, and CPUs through PoCL. It reads the original PyTorch checkpoint
`sam3.pt` directly: neither Python nor PyTorch is needed at run time. The
`sam3cl` command takes an image (any GDAL raster, georeferenced or not) and
either:

- **segments everything** (automatic mode): a grid of point prompts goes
  through SAM 3's point-prompt head, masks are filtered by predicted IoU and
  stability and de-duplicated, as SAM's automatic mask generator does; or
- **finds every instance of text prompts** (`-t "building,swimming pool"`)
  with SAM 3's concept detector.

The masks become a clean, non-overlapping segmentation (overlaps resolved,
small pieces merged into their neighbours, boundaries simplified as a
coverage so neighbours share their edges), written as:

- a human summary, **JSON** (for programs and language models), **GeoJSON**
  (WGS84 lon/lat when the image is georeferenced) or **CSV**;
- a **GIS vector file** in the raster CRS (GeoPackage, Shapefile,
  FlatGeobuf, ... chosen by extension);
- a **label raster** (UInt32 GeoTIFF of segment ids) and an **annotated
  image**.

`--masks` writes the raw overlapping masks instead of the segments.

The OpenCL engine comes from the GRASS GIS addon *i.sam3.opencl*; `sam3cl`
is the same engine without GRASS, in the shape of
[yolocl](../yolo_opencl): a C library, a command, a man page and Debian
packages.

## Quick start

```sh
sam3cl --list-devices
sam3cl photo.jpg                                  # automatic segmentation
sam3cl -t "person,bus" -a found.jpg street.jpg    # text prompts
sam3cl -t "building,swimming pool" --tile 1024 -g found.gpkg ortho.tif
sam3cl -f geojson --bands 4,3,2 -r segments.tif scene.tif > segments.geojson
sam3cl -d pocl -o out/ -f json photos/*.jpg      # one JSON file per image
```

Text output (`sam3cl -t person,bus bus.jpg`):

```
bus.jpg: 810x1080, SAM 3 text prompts, 1 crop, 18.1 s (model 1.8, segmentation 16.2, cleaning 0.1)
Device: Intel(R) Iris(R) Xe Graphics, profile igpu
Found 5 instances: 4 person, 1 bus (6 segments)
     1 mask 5    bus              score 0.95  257501 px  box (16, 232)-(801, 730)
     4 mask 1    person           score 0.97  46422 px  box (52, 399)-(245, 901)
  ...
```

JSON carries the source, image size, mode and prompts, checkpoint, device
and profile, timings, crops and tiles, the coordinate space, geotransform
and EPSG code, counts per prompt, and every object: id, mask number, prompt
and score (or predicted IoU and stability), pixel count, area in square
metres for projected rasters, box, an interior point and the polygon.
GeoJSON has one feature per segment with the same properties.

See `man sam3cl` for every option.

## SAM 3 weights

The weights are not shipped: `sam3.pt` is 3.2 GiB (3 450 062 241 bytes)
and is distributed by Meta on Hugging Face under the SAM licence, behind a
gate. Request access on <https://huggingface.co/facebook/sam3>, then make
the account's access token available as `HF_TOKEN` or with
`hf auth login` (saved in `~/.cache/huggingface/token`).

`sam3cl` looks for `sam3.pt` in `-m`, `$SAM3CL_CHECKPOINT`, or the weights
folder (`-w`, default `~/models/sam/sam3/`, or `$SAM_MODELS_DIR/sam3/` when
that variable is set), and
downloads it there on first use unless `-n` is given. The download resumes,
is checked against the published size, and is locked so that parallel runs
fetch it once. SAM 1 and SAM 2 checkpoints are recognised and refused.

## Library

```c
#include <sam3cl.h>

char err[1024];
sam3cl_ctx *ctx = sam3cl_ctx_create(NULL, err, sizeof err);   /* First GPU, profile auto. */

const char *prompts[] = {"building", "swimming pool"};
sam3cl_model_options mo;
sam3cl_model_options_default(&mo);
mo.prompts = prompts;                     /* Leave out for automatic mode. */
mo.nprompts = 2;
sam3cl_model *m = sam3cl_model_load(ctx, "sam3.pt", &mo, err, sizeof err);

sam3cl_image img;
sam3cl_geo geo;
sam3cl_image_read("scene.tif", NULL, &img, &geo, err, sizeof err);
/* or sam3cl_image_from_pixels(&img, rgb, w, h, stride, SAM3CL_PIX_RGB); */

sam3cl_params p;
sam3cl_params_default(&p);
p.tile_size = 1024;                       /* Default 0: the whole image. */
sam3cl_result *r = sam3cl_predict(m, &img, &p, err, sizeof err);
for (int i = 0; i < r->nsegments; i++) {
    const sam3cl_mask *mk = &r->masks[r->segments[i].mask];
    printf("%s %.2f %lld px\n", sam3cl_model_prompt(m, mk->prompt), mk->score,
           (long long)r->segments[i].cells);
}
sam3cl_write(stdout, SAM3CL_FMT_GEOJSON, m, r, &geo, NULL);
sam3cl_write_vector("found.gpkg", m, r, &geo, NULL, err, sizeof err);

sam3cl_result_free(r);
sam3cl_image_free(&img);
sam3cl_geo_free(&geo);
sam3cl_model_free(m);
sam3cl_ctx_destroy(ctx);
```

Build against it with `pkg-config --cflags --libs sam3cl`. A context and its
model are used from one thread at a time. The text prompts are encoded once
when the model is loaded (the 1.2 GiB text encoder is then released), so a
model serves many images with the same prompts. A progress callback and a
log callback can be set in `sam3cl_ctx_options`; nothing is printed unless
`verbose` is set. After a failed `sam3cl_predict` or `sam3cl_model_load`,
free the model: its device state may be incomplete.

In CMake, use `find_package(sam3cl)` and the target `sam3cl::sam3cl`.
`sam3cl_abi_version()` returns the binary interface version
(`SAM3CL_ABI_VERSION`, equal to the SOVERSION). `man 3 libsam3cl` has a
complete example.

## Python

The `sam3cl` module (package `python3-sam3cl`, sources in `python/`) calls
the library through ctypes; it needs numpy, not PyTorch:

```python
import sam3cl

with sam3cl.Context(profile="auto", precision="fp16") as ctx:
    model = sam3cl.Model(ctx, prompts=["building", "swimming pool"])  # sam3.pt from ~/models/sam/sam3
    res = model.predict("scene.tif", tile_size=1008)
    for seg in res.segments:
        print(seg["id"], seg["prompt"], seg["pixels"])
    res.write_vector("segments.gpkg")
```

Without prompts the model segments everything. `predict()` takes a raster
path or a uint8 numpy array and any `sam3cl_params` field as a keyword; the
result carries `masks`, `segments` and `labels` (numpy), and writes text,
JSON, GeoJSON, CSV, vector files, label rasters and annotated images.
`Context(progress=..., log=...)` takes Python callables. The module never
downloads the checkpoint unless `find_checkpoint(download=True)` is called.

## Devices and profiles

The device is chosen with `-d` (`P:D` indices or a name substring: `Intel`,
`pocl`, `rusticl`, `Radeon`) or `$SAM3CL_DEVICE`; the default is the first
GPU that builds the kernels. A profile adapts the kernels and transfers to
the device; it is detected automatically and reported with `-v`:

| Profile | Device | Strategy |
|---|---|---|
| `cpu` | CPU (PoCL) | matrix products without local memory, streaming rows with 8-wide vector loads; host-allocated buffers, mapped instead of copied |
| `igpu` | GPU sharing host memory | 8x8-block local-memory GEMM; mapped transfers, driver-placed buffers |
| `dgpu` | discrete GPU on PCIe | same kernels; buffers in device memory |
| `egpu` | GPU behind Thunderbolt/USB4 | same kernels; large transfers through a pinned staging buffer, weights resident on the device |

`-p` forces a profile, and every profile gives the same result.
`--precision fp16` stores the weight matrices as half floats (read with
`vload_half`, so no fp16 extension is needed; arithmetic stays fp32), which
halves the weight memory and the bytes the matrix products read; masks
change slightly, so compare with `fp32` on a sample first.

`-vvv` or `SAM3CL_PROFILE=1` prints the time of every kernel, with event
and wall-clock times (event times are wrong on rusticl iris), and for the
matrix products the achieved GFLOP/s, GB/s and arithmetic intensity, which
tells whether a kernel is compute- or bandwidth-bound.

The model needs about 1.7 GiB of device memory for the image weights in
fp32 and 2.5 GiB of work buffers with `--batch 32` (a smaller batch reduces
the mask decoder's share); every buffer stays below the device's maximum
allocation size.

## Speed

`bus.jpg` (810 x 1080, one crop), seconds; laptop with an i7-1165G7
(Iris Xe, 96 EU), Debian 13, on mains power (fully charged, power profile
"balanced"), 17 December 2026:

| Run | Iris Xe (NEO 25.27) | CPU, PoCL 6.0 |
|---|---:|---:|
| automatic, 32 x 32 points: image encoder | 9.0 | not timed |
| automatic: mask decoder, 1 024 prompts | 15.8 | not timed |
| automatic, whole run | 26.1 | 312.6 |
| text prompts `person,bus`, whole run | 18.7 | not timed |

Both devices give the same 36 masks and 38 segments. On the Iris Xe the
encoder's matrix products reach about 615 GFLOP/s
(arithmetic intensity 68 FLOP/byte: compute-bound). Battery power throttles
this laptop by up to an order of magnitude; compare timings only within one
power state.

The run time grows with the number of crops: `--tile` splits a large raster
into tiles that SAM 3 each sees at 1008 x 1008 pixels (finding smaller
objects), and `--crop-layers` adds zoomed-in crops.

## Accuracy

The OpenCL implementation was checked against the PyTorch reference code of
SAM 3 with the debug dumps (`SAM3CL_DUMP=dir`) and the scripts in `tools/`:
`reference_compare.py` (preprocessing, image embedding, high-resolution
features, automatic masks) and `reference_compare_text.py` (detector and
text features, text-prompt detections). They need PyTorch and the `sam3`
sources; `sam3cl` itself does not.

## Building

```sh
sudo apt install cmake pkgconf ocl-icd-opencl-dev opencl-c-headers \
    libgdal-dev libgeos-dev libcurl4-gnutls-dev zlib1g-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

GEOS 3.12 or later is needed (coverage simplification). Debian packages
(`libsam3cl0`, `libsam3cl-dev`, `sam3cl`, `python3-sam3cl`):

```sh
dpkg-buildpackage -us -uc -b
```

An OpenCL driver is needed at run time: `intel-opencl-icd` (or Intel's
compute-runtime) for Intel GPUs, `mesa-opencl-icd` (rusticl) for AMD and
Intel, `pocl-opencl-icd` for CPUs. Mesa rusticl only exposes the drivers
named in `RUSTICL_ENABLE`, for example `RUSTICL_ENABLE=radeonsi`.

## Tests

```sh
python3 -m pytest tests                          # no model: command line, checkpoint checks
SAM3CL_CHECKPOINT=~/models/sam/sam3/sam3.pt python3 -m pytest tests
```

Without `SAM3CL_CHECKPOINT` the segmentation tests are skipped. With it,
a synthetic image of four coloured rectangles (also as a georeferenced
GeoTIFF) is segmented in every output format, with text prompts, and with
forced profiles and fp16 weights (`SAM3CL_SLOW=1` adds the `cpu` profile on
a GPU). `SAM3CL_DEVICE` selects the device, `SAM3CL` the binary. They need
`python3-pytest`, `python3-numpy` and `python3-gdal`.

The Python module has its own tests, with the same rule for the checkpoint:

```sh
SAM3CL_LIBRARY=build/libsam3cl.so.0 PYTHONPATH=python python3 -m pytest python/tests
```

The Debian package runs the command tests, the module tests and a C program
built against `libsam3cl-dev` as autopkgtest, on the CPU through PoCL.

## Progress

Each run reports its progress to
[MetaMonitor](https://github.com/YannChemin/MetaMonitor) (a JSON slot in
`$XDG_RUNTIME_DIR/metamonitor/slots`, or `$METAMONITOR_SPOOL`, when that
folder exists) and, on a terminal, as a line on standard error. Library
users get the same stages through the progress callback.

## Licences

The code is released into the public domain under the Unlicense (`LICENSE`).
The text tokenizer's vocabulary, `data/bpe_simple_vocab_16e6.txt.gz`, comes
from OpenAI CLIP under the MIT licence (`LICENSE.bpe`); it is installed in
`/usr/share/sam3cl`. The label font is the public-domain X11 misc-fixed
6x13.

**Model weights are not covered by this licence.** `sam3.pt` is distributed
by Meta under the SAM licence; read it on the Hugging Face page before use.
