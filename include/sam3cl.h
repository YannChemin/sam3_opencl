/*
 * MODULE:     libsam3cl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Public C API of libsam3cl: run Meta's Segment Anything
 *             Model 3 (SAM 3) on any OpenCL device, straight from the
 *             original PyTorch checkpoint, either segmenting everything
 *             (automatic point-grid prompts) or finding the instances of
 *             text prompts, and write the segments as text, JSON, GeoJSON,
 *             CSV, GIS vector files, label rasters or annotated images.
 *
 * SPDX-License-Identifier: Unlicense
 *
 * Typical use:
 *
 *     sam3cl_ctx *ctx = sam3cl_ctx_create(NULL, err, sizeof(err));
 *     sam3cl_model *m = sam3cl_model_load(ctx, "sam3.pt", NULL, err,
 *                                         sizeof(err));
 *     sam3cl_image img;
 *     sam3cl_geo geo;
 *     sam3cl_image_read("scene.tif", NULL, &img, &geo, err, sizeof(err));
 *     sam3cl_params p;
 *     sam3cl_params_default(&p);
 *     sam3cl_result *r = sam3cl_predict(m, &img, &p, err, sizeof(err));
 *     sam3cl_write(stdout, SAM3CL_FMT_GEOJSON, m, r, &geo, NULL);
 *     sam3cl_result_free(r);
 *
 * Every function that can fail takes an error buffer and returns NULL or a
 * negative value on failure. Nothing is printed unless verbose output was
 * requested. After a failed sam3cl_predict() or sam3cl_model_load(), free
 * the model: its device state may be incomplete.
 */

#ifndef SAM3CL_H
#define SAM3CL_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The library is built with hidden visibility; this exports the API. */
#if defined(SAM3CL_BUILDING) && defined(__GNUC__)
#pragma GCC visibility push(default)
#endif

#define SAM3CL_VERSION_MAJOR 0
#define SAM3CL_VERSION_MINOR 2
#define SAM3CL_VERSION_PATCH 0
#define SAM3CL_VERSION "0.2.0"
/* Binary interface version: equal to the library SOVERSION, bumped with it
 * on any incompatible change. Bindings (the Python module) compare it with
 * sam3cl_abi_version() at load time. */
#define SAM3CL_ABI_VERSION 0

const char *sam3cl_version(void);
int sam3cl_abi_version(void);

/* ------------------------------------------------------------------------
 * Device context. */

typedef enum {
    SAM3CL_PROFILE_AUTO = 0, /* From the device properties. */
    SAM3CL_PROFILE_CPU,      /* CPU device (PoCL): mapped host buffers,
                                GEMM kernels without local memory. */
    SAM3CL_PROFILE_IGPU,     /* GPU sharing host memory: mapped transfers. */
    SAM3CL_PROFILE_DGPU,     /* GPU with its own memory on internal PCIe. */
    SAM3CL_PROFILE_EGPU      /* GPU behind a slow link (Thunderbolt,
                                PoCL-Remote): pinned staging buffer. */
} sam3cl_profile;

typedef enum {
    SAM3CL_PRECISION_FP32 = 0, /* Weights in single precision. */
    SAM3CL_PRECISION_FP16      /* Weight matrices stored as half, arithmetic
                                  in single precision. */
} sam3cl_precision;

/* Progress of a long call (model load, prediction, download): fraction of
 * the whole call done (0 to 1, never decreasing) and the current stage. */
typedef void (*sam3cl_progress_fn)(void *user, double fraction,
                                   const char *stage);

/* Messages: level 0 warning, 1 message, 2 detail, 3 debugging. When set,
 * it replaces printing on stderr. */
typedef void (*sam3cl_log_fn)(void *user, int level, const char *msg);

typedef struct {
    /* Device selection: a case-insensitive substring of the platform or
     * device name ("pocl", "Iris", "rusticl", "Radeon"), or "P:D" platform
     * and device indices; NULL or "" picks the first GPU whose platform
     * builds the kernels, else the first device that does. Also read from
     * $SAM3CL_DEVICE when NULL. */
    const char *device;
    sam3cl_profile profile;
    sam3cl_precision precision;
    /* 0 silent, 1 messages and warnings on stderr, 2 details, 3 debugging
     * output and per-kernel timing. */
    int verbose;
    sam3cl_progress_fn progress;
    sam3cl_log_fn log;
    void *user; /* Passed to progress and log. */
} sam3cl_ctx_options;

typedef struct sam3cl_ctx sam3cl_ctx;

void sam3cl_ctx_options_default(sam3cl_ctx_options *o);
sam3cl_ctx *sam3cl_ctx_create(const sam3cl_ctx_options *o, char *err,
                              size_t errlen);
void sam3cl_ctx_destroy(sam3cl_ctx *ctx);
const char *sam3cl_ctx_device_name(const sam3cl_ctx *ctx);
const char *sam3cl_ctx_platform_name(const sam3cl_ctx *ctx);
sam3cl_profile sam3cl_ctx_profile(const sam3cl_ctx *ctx);
/* Why the profile was chosen ("GPU sharing host memory", "forced"). */
const char *sam3cl_ctx_profile_reason(const sam3cl_ctx *ctx);
const char *sam3cl_profile_name(sam3cl_profile p);
/* Parse "auto", "cpu", "igpu", "dgpu", "egpu"; -1 if unknown. */
int sam3cl_profile_parse(const char *s);
/* Parse "fp32", "fp16"; -1 if unknown. */
int sam3cl_precision_parse(const char *s);
/* Print the OpenCL platforms and devices, with their detected profile. */
int sam3cl_list_devices(FILE *out);
/* Per-kernel timing (verbose >= 3 or $SAM3CL_PROFILE=1): calls, event and
 * wall time, achieved GFLOP/s and GB/s of the matrix products, since the
 * context was created. */
void sam3cl_print_profile(const sam3cl_ctx *ctx, FILE *out);

/* ------------------------------------------------------------------------
 * Checkpoint. SAM 3 reads Meta's original sam3.pt (3.2 GiB) directly.
 * It is gated on Hugging Face: downloading needs the access token of an
 * account that Meta has granted access to. */

#define SAM3CL_CHECKPOINT_NAME "sam3.pt"
#define SAM3CL_CHECKPOINT_SIZE 3450062241LL

/* The central weights folder: ~/models/sam/sam3, or $SAM_MODELS_DIR/sam3
 * when that variable is set (the folder shared with the GRASS module
 * i.sam3.opencl). */
int sam3cl_default_weights_dir(char *buf, size_t len);

/* Find sam3.pt in dir (NULL: the default folder) and write its path to
 * path. If it is missing and download is set, fetch it from Hugging Face
 * ($SAM3CL_DOWNLOAD_URL replaces the location), with the token in
 * $HF_TOKEN or the one saved by `hf auth login`, resuming a partial
 * download. ctx may be NULL (no progress or messages). */
int sam3cl_find_checkpoint(sam3cl_ctx *ctx, const char *dir, int download,
                           char *path, size_t pathlen, char *err,
                           size_t errlen);

/* ------------------------------------------------------------------------
 * Models. */

typedef struct {
    /* Text prompts: short English noun phrases in plain ASCII. With
     * nprompts > 0 the concept detector is loaded and every instance of
     * each prompt is searched for; otherwise the point-prompt head is
     * loaded for automatic segmentation. Prompts are encoded once, at load
     * time: load the model again to change them. */
    const char *const *prompts;
    int nprompts;
    /* Point prompts decoded at once on the device (default 32); more uses
     * more device memory. */
    int batch;
} sam3cl_model_options;

typedef struct sam3cl_model sam3cl_model;

void sam3cl_model_options_default(sam3cl_model_options *o);
sam3cl_model *sam3cl_model_load(sam3cl_ctx *ctx, const char *checkpoint,
                                const sam3cl_model_options *o, char *err,
                                size_t errlen);
void sam3cl_model_free(sam3cl_model *m);
/* 0 in automatic mode. */
int sam3cl_model_num_prompts(const sam3cl_model *m);
const char *sam3cl_model_prompt(const sam3cl_model *m, int k);
const char *sam3cl_model_checkpoint(const sam3cl_model *m);
/* Seconds spent loading (weights upload, text encoding). */
double sam3cl_model_load_seconds(const sam3cl_model *m);

/* ------------------------------------------------------------------------
 * Images. */

typedef struct {
    int width, height;
    int stride;     /* Bytes between rows (>= 3 * width). */
    uint8_t *data;  /* Interleaved 8-bit RGB. */
    uint8_t *valid; /* width * height, 0 where there is no data (nodata,
                       mask or alpha band); NULL: every pixel is valid. */
    int owned;      /* 1 if sam3cl_image_free() releases data and valid. */
} sam3cl_image;

/* Georeferencing of the source image: pixel (col, row) maps to
 * X = gt[0] + col * gt[1] + row * gt[2], Y = gt[3] + col * gt[4] + row * gt[5]
 * (GDAL convention; continuous pixel coordinates, (0, 0) is the corner of the
 * first pixel). has_gt is 0 for plain photographs. */
typedef struct {
    int has_gt;
    double gt[6];
    char *srs_wkt; /* Spatial reference, or NULL. */
    int epsg;      /* EPSG code when known, else 0. */
} sam3cl_geo;

typedef struct {
    /* Bands to use as R, G, B (1-based); {0, 0, 0} = automatic: the RGB
     * colour interpretation if present, else bands 1, 2, 3, or band 1
     * repeated for single-band rasters. */
    int bands[3];
    /* Linear stretch of each band between these percentiles of its valid
     * pixels to 0..255 (default 2 and 98), computed exactly from a
     * histogram of every pixel. Byte rasters are used as they are unless
     * force_stretch is set. */
    double pct_low, pct_high;
    int force_stretch;
} sam3cl_read_options;

void sam3cl_read_options_default(sam3cl_read_options *o);
/* Read any GDAL-readable raster (JPEG, PNG, GeoTIFF, JP2, VRT, ...). */
int sam3cl_image_read(const char *path, const sam3cl_read_options *o,
                      sam3cl_image *img, sam3cl_geo *geo, char *err,
                      size_t errlen);
typedef enum {
    SAM3CL_PIX_RGB,
    SAM3CL_PIX_BGR,
    SAM3CL_PIX_RGBA,
    SAM3CL_PIX_BGRA,
    SAM3CL_PIX_GRAY
} sam3cl_pixfmt;
/* Copy caller memory; with RGBA/BGRA, alpha 0 marks invalid pixels. */
int sam3cl_image_from_pixels(sam3cl_image *img, const uint8_t *data, int width,
                             int height, int stride, sam3cl_pixfmt fmt);
void sam3cl_image_free(sam3cl_image *img);
void sam3cl_geo_free(sam3cl_geo *geo);

/* ------------------------------------------------------------------------
 * Prediction. */

/* Which mask a pixel goes to where masks overlap. */
typedef enum {
    SAM3CL_OVERLAP_SMALL = 0, /* The smallest covering mask (finest). */
    SAM3CL_OVERLAP_LARGE,     /* The largest covering mask (coarsest). */
    SAM3CL_OVERLAP_SCORE      /* The mask with the highest score. */
} sam3cl_overlap;

typedef struct {
    /* Automatic segmentation (SAM2AutomaticMaskGenerator's parameters and
     * defaults). */
    int points_per_side;       /* Prompt grid per crop side (32). */
    float iou_thresh;          /* Minimum predicted mask IoU (0.8). */
    float stability_thresh;    /* Minimum stability score (0.95). */
    float stability_offset;    /* Logit shift of the stability score (1). */
    float nms_thresh;          /* Box IoU of duplicate masks (0.7). */
    int crop_layers;           /* Zoomed-in crop layers, 4^n crops (0). */
    int crop_points_downscale; /* points_per_side divisor per layer (1). */
    /* Text prompts. */
    float text_thresh; /* Minimum detection score (0.5). */
    /* With tile_size > 0, images larger than tile_size pixels are
     * processed in tiles overlapping by tile_overlap pixels (256), which
     * finds smaller objects in large rasters; 0 (the default) segments the
     * whole image at once. Every crop is resized to 1008 x 1008. */
    int tile_size;
    int tile_overlap;
    /* Cleaning: holes and islands smaller than minsize pixels are removed
     * from every mask (100), and with segments the pieces of the partition
     * smaller than minsize are merged into the neighbour sharing the
     * longest border. Masks larger than maxsize pixels are dropped from
     * the partition (0: no limit). */
    long minsize;
    long maxsize;
    sam3cl_overlap overlap;
    /* Build the non-overlapping, cleaned segments (1). */
    int segments;
    /* Compute polygons: of the segments, and of every mask when masks is
     * set (both 1). */
    int polygons;
    int mask_polygons;
    /* Polygon simplification tolerance in pixels (1; 0 keeps every pixel
     * edge). Segments are simplified as a coverage, so that neighbours
     * keep their shared boundaries. */
    float simplify;
} sam3cl_params;

void sam3cl_params_default(sam3cl_params *p);

/* A polygon or multipolygon in source pixel coordinates. */
typedef struct {
    int nparts;      /* Polygons. */
    int *part_rings; /* Rings per polygon (first ring is the outer one). */
    int nrings;
    int *ring_len; /* Points per ring (closed: last point == first). */
    double *xy;    /* All points, x y interleaved. */
} sam3cl_polygon;

/* One SAM 3 mask. Masks overlap. */
typedef struct {
    int prompt;      /* Text prompt index, -1 in automatic mode. */
    float score;     /* Predicted IoU, or detection score with prompts. */
    float stability; /* Stability score. */
    int x0, y0;      /* Top-left pixel of the bitmap. */
    int w, h;        /* Bitmap size (the mask's bounding box). */
    uint8_t *bitmap; /* w * h, 1 inside the mask. */
    int64_t area_px;
    sam3cl_polygon *poly; /* Outline, or NULL. */
} sam3cl_mask;

/* One segment of the non-overlapping partition: a connected piece of a
 * mask, with the smaller pieces around it merged in. */
typedef struct {
    int id;   /* Value in the label raster (1-based). */
    int mask; /* Index of the mask it comes from. */
    int64_t cells;
    double cx, cy; /* Interior point: the pixel farthest from the border. */
    float box[4];  /* x1 y1 x2 y2, pixel edges. */
    sam3cl_polygon *poly;
} sam3cl_segment;

typedef struct {
    int width, height;
    int nprompts; /* 0 in automatic mode. */
    int nmasks;
    sam3cl_mask *masks; /* Best first: by crop, then score. */
    int nsegments;
    sam3cl_segment *segments; /* segments[i].id == i + 1. */
    int32_t *labels; /* width * height segment ids, 0 outside segments. */
    int ncrops, tiles_x, tiles_y;
    /* Timing in seconds. */
    double t_read, t_segment, t_clean;
} sam3cl_result;

sam3cl_result *sam3cl_predict(sam3cl_model *m, const sam3cl_image *img,
                              const sam3cl_params *p, char *err, size_t errlen);
void sam3cl_result_free(sam3cl_result *r);

/* ------------------------------------------------------------------------
 * Output. */

typedef enum {
    SAM3CL_FMT_TEXT = 0, /* Human summary. */
    SAM3CL_FMT_JSON,     /* Structured, for programs and LLMs. */
    SAM3CL_FMT_GEOJSON,  /* FeatureCollection, for GIS. */
    SAM3CL_FMT_CSV       /* One row per segment or mask. */
} sam3cl_format;

/* Parse "text", "json", "geojson", "csv"; -1 if unknown. */
int sam3cl_format_parse(const char *s);

typedef struct {
    const char *source;     /* Image path, recorded in the output. */
    int wgs84;              /* GeoJSON in EPSG:4326 lon/lat (RFC 7946); 0
                               keeps the raster CRS. Default 1. */
    int masks;              /* Write the (overlapping) masks instead of the
                               segments. */
    int pixel_coords;       /* Also write pixel coordinates (JSON). */
    const char *raster_out; /* Paths of written files, recorded in the */
    const char *vector_out; /* output. */
    int precision;          /* Decimals of pixel coordinates (default 1). */
    double t_model;         /* Model load time, reported if > 0. */
} sam3cl_write_options;

void sam3cl_write_options_default(sam3cl_write_options *o);
int sam3cl_write(FILE *f, sam3cl_format fmt, const sam3cl_model *m,
                 const sam3cl_result *r, const sam3cl_geo *geo,
                 const sam3cl_write_options *o);

/* A GIS vector file of the segments (or masks with o->masks), with the
 * OGR driver of the extension (.gpkg, .shp, .fgb, .geojson, .sqlite,
 * .kml, ...), in the raster CRS (pixel coordinates, y down, when the image
 * is not georeferenced), replacing an existing file. Fields: id, mask
 * (segments: the 1-based mask number), prompt (text prompts), score,
 * stability (automatic mode), pixels, area (CRS units squared, or pixels
 * without georeferencing). */
int sam3cl_write_vector(const char *path, const sam3cl_model *m,
                        const sam3cl_result *r, const sam3cl_geo *geo,
                        const sam3cl_write_options *o, char *err,
                        size_t errlen);
/* The label raster (segment ids, 0 = nodata), georeferenced when geo has
 * a transform: UInt32 GeoTIFF (.tif) or UInt16 PNG (.png, at most 65535
 * segments). Needs the segments (params.segments). */
int sam3cl_write_raster(const char *path, const sam3cl_result *r,
                        const sam3cl_geo *geo, char *err, size_t errlen);
/* An image for people: the source with the segments (or masks) in colour,
 * their outlines and, with text prompts, their labels. */
int sam3cl_write_annotated(const char *path, const sam3cl_model *m,
                           const sam3cl_result *r, const sam3cl_image *img,
                           const sam3cl_geo *geo, int masks, char *err,
                           size_t errlen);

#if defined(SAM3CL_BUILDING) && defined(__GNUC__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif
