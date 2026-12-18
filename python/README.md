# sam3cl (Python)

Python module for libsam3cl: Segment Anything Model 3 on any OpenCL device,
without PyTorch. It loads `libsam3cl.so.0` (package `libsam3cl0`) through
ctypes and reads Meta's `sam3.pt` directly.

```python
import sam3cl

with sam3cl.Context(profile="auto", precision="fp16") as ctx:
    model = sam3cl.Model(
        ctx, prompts=["building", "swimming pool"]
    )  # sam3.pt from ~/models/sam/sam3
    res = model.predict("scene.tif", tile_size=1008)
    for seg in res.segments:
        print(seg["id"], seg["prompt"], seg["pixels"])
    res.write_vector("segments.gpkg")
```

Without prompts the model segments everything from a grid of point prompts.
`predict()` takes a path to any GDAL raster or a uint8 numpy array, and any
parameter of `sam3cl_params` as a keyword. The result has `masks`,
`segments`, `labels` (numpy), and `to("text"|"json"|"geojson"|"csv")`,
`write_vector()`, `write_raster()`, `write_annotated()`.

The checkpoint is never downloaded unless asked
(`sam3cl.find_checkpoint(download=True)`, with a Hugging Face token).

Environment: `SAM3CL_LIBRARY` (library path), `SAM3CL_DEVICE`,
`SAM_MODELS_DIR`.
