/*
 * MODULE:     sam3cl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Command-line front end of libsam3cl: segment images with SAM 3
 *             on an OpenCL device, automatically or from text prompts, and
 *             write the segments as text, JSON, GeoJSON, CSV, GIS vector
 *             files, label rasters and annotated images. Progress goes to
 *             the terminal and to MetaMonitor
 *             (https://github.com/YannChemin/MetaMonitor).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <errno.h>
#include <getopt.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "sam3cl.h"

static const char *ext_of(sam3cl_format f)
{
    static const char *e[] = {".txt", ".json", ".geojson", ".csv"};

    return e[f];
}

static void usage(FILE *f)
{
    fprintf(
        f,
        "Usage: sam3cl [options] IMAGE...\n"
        "Segment images with Meta's Segment Anything Model 3 (SAM 3) on an "
        "OpenCL\n"
        "device. IMAGE is any GDAL raster (JPEG, PNG, GeoTIFF, ...); '-' "
        "reads stdin.\n"
        "Without prompts everything is segmented (point-grid prompts); with "
        "-t, every\n"
        "instance of the text prompts is found.\n"
        "\n"
        "Model and device:\n"
        "  -m, --checkpoint FILE   SAM 3 checkpoint sam3.pt (default "
        "$SAM3CL_CHECKPOINT,\n"
        "                          else sam3.pt in the weights folder)\n"
        "  -w, --weights-dir DIR   weights folder (default "
        "~/models/sam/sam3/, or\n"
        "                          $SAM_MODELS_DIR/sam3/ if set); a missing "
        "sam3.pt is\n"
        "                          downloaded there from Hugging Face "
        "(gated: needs\n"
        "                          $HF_TOKEN)\n"
        "  -n, --offline           never download the checkpoint\n"
        "  -d, --device SPEC       OpenCL device: 'P:D' indices or a name "
        "substring\n"
        "                          (e.g. 'Intel', 'pocl', 'gfx803'); "
        "default\n"
        "                          $SAM3CL_DEVICE, or the first GPU\n"
        "  -p, --profile P         auto|cpu|igpu|dgpu|egpu (default auto)\n"
        "      --precision P       fp32|fp16: storage of the weight matrices\n"
        "                          (default fp32)\n"
        "      --batch N           point prompts decoded at once (default "
        "32)\n"
        "      --list-devices      list OpenCL devices and their detected "
        "profiles\n"
        "\n"
        "Text prompts:\n"
        "  -t, --prompt TEXT       short English noun phrase; repeat or "
        "separate with\n"
        "                          commas (\"building,swimming pool\")\n"
        "      --threshold X       minimum detection score (default 0.5)\n"
        "\n"
        "Automatic segmentation:\n"
        "      --points N          prompt points per crop side (default 32)\n"
        "      --iou X             minimum predicted mask IoU (default 0.8)\n"
        "      --stability X       minimum stability score (default 0.95)\n"
        "      --stability-offset X  logit shift of the stability score "
        "(default 1)\n"
        "      --nms X             box IoU of duplicate masks (default 0.7)\n"
        "      --crop-layers N     zoomed-in crop layers, 4^n crops "
        "(default 0)\n"
        "      --crop-downscale N  points divisor per crop layer (default 1)\n"
        "\n"
        "Tiling and cleaning:\n"
        "      --tile N            split larger images into N x N pixel "
        "tiles (default:\n"
        "                          the whole image, resized to 1008 x 1008 "
        "by SAM 3)\n"
        "      --tile-overlap N    tile overlap in pixels (default 256)\n"
        "      --minsize N         smaller holes, islands and pieces are "
        "removed or\n"
        "                          merged, pixels (default 100)\n"
        "      --maxsize N         larger masks are left out of the segments "
        "(e.g. a\n"
        "                          background mask), pixels\n"
        "      --overlap RULE      small|large|score: mask kept where masks "
        "overlap\n"
        "                          (default small)\n"
        "      --simplify X        boundary simplification, pixels (default "
        "1, 0 = off)\n"
        "\n"
        "Output:\n"
        "  -f, --format F          text|json|geojson|csv (default text)\n"
        "  -o, --output PATH       output file; a directory (or a path ending "
        "in '/')\n"
        "                          gets one file per image (default stdout)\n"
        "  -g, --vector PATH       GIS vector file by extension (.gpkg, .shp, "
        ".fgb,\n"
        "                          .geojson, ...) in the raster CRS\n"
        "  -r, --raster PATH       segment label raster (.tif UInt32, .png "
        "UInt16)\n"
        "  -a, --annotate PATH     image with the segments in colour\n"
        "      --masks             output the overlapping masks instead of "
        "the segments\n"
        "      --native-crs        GeoJSON/JSON in the raster CRS instead of "
        "WGS84\n"
        "      --pixel-coords      JSON: also polygons in pixel coordinates\n"
        "      --decimals N        decimals of pixel coordinates (default 1)\n"
        "\n"
        "Input:\n"
        "      --bands R,G,B       bands to use (1-based), e.g. 4,3,2\n"
        "      --stretch LO,HI     percentile stretch, also of 8-bit data "
        "(default 2,98\n"
        "                          for other data types)\n"
        "\n"
        "  -v, --verbose           more messages (-vv details, -vvv kernel "
        "timing)\n"
        "  -q, --quiet             no messages and no progress\n"
        "  -V, --version           print the version\n"
        "  -h, --help              this help\n");
}

/* ------------------------------------------------------------------------
 * Progress: a line on the terminal, and a MetaMonitor slot
 * (https://github.com/YannChemin/MetaMonitor): a JSON file replaced
 * atomically, at most once a second. Best effort; never fails the run. */

static struct {
    char dir[PATH_MAX], id[64], name[128];
    int tty;
    double last_slot, last_tty;
    /* Whole run: the model load counts as LOAD_UNITS images. */
    int nimg, img;
    int loading;
    double pct;
} pg;

#define LOAD_UNITS 0.5

static double now_s(void)
{
    struct timeval tv;

    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

static void mm_init(int tty)
{
    const char *d = getenv("METAMONITOR_SPOOL");
    char buf[PATH_MAX];
    struct stat st;

    pg.tty = tty;
    if (!d) {
        const char *x = getenv("XDG_RUNTIME_DIR");

        if (x)
            snprintf(buf, sizeof(buf), "%s/metamonitor/slots", x);
        else
            snprintf(buf, sizeof(buf), "/run/user/%u/metamonitor/slots",
                     (unsigned)getuid());
        d = buf;
    }
    if (stat(d, &st) == 0 && S_ISDIR(st.st_mode))
        snprintf(pg.dir, sizeof(pg.dir), "%s", d);
    snprintf(pg.id, sizeof(pg.id), "sam3cl-%ld", (long)getpid());
}

static void mm_write(double pct, const char *detail, const char *state,
                     int force)
{
    char tmp[PATH_MAX + 80], dst[PATH_MAX + 80];
    const double t = now_s();
    FILE *f;

    if (!pg.dir[0] || (!force && t - pg.last_slot < 1.0))
        return;
    pg.last_slot = t;
    snprintf(tmp, sizeof(tmp), "%s/.%s.tmp", pg.dir, pg.id);
    snprintf(dst, sizeof(dst), "%s/%s", pg.dir, pg.id);
    f = fopen(tmp, "w");
    if (!f)
        return;
    fprintf(f, "{\"name\":\"%s\",\"percent\":%.1f,\"detail\":\"", pg.name, pct);
    for (const char *s = detail; s && *s; s++)
        if (*s != '"' && *s != '\\' && (unsigned char)*s >= 0x20)
            fputc(*s, f);
    fprintf(f, "\",\"state\":\"%s\",\"pid\":%ld}\n", state, (long)getpid());
    if (fclose(f) == 0)
        (void)rename(tmp, dst);
    else
        (void)unlink(tmp);
}

static void on_progress(void *user, double frac, const char *stage)
{
    const double units =
        pg.loading ? LOAD_UNITS * frac : LOAD_UNITS + pg.img + frac;
    double pct = 100.0 * units / (LOAD_UNITS + pg.nimg);
    char detail[160];

    (void)user;
    if (pct < pg.pct)
        pct = pg.pct;
    pg.pct = pct;
    if (pg.loading)
        snprintf(detail, sizeof(detail), "model: %s", stage);
    else
        snprintf(detail, sizeof(detail), "image %d/%d: %s", pg.img + 1, pg.nimg,
                 stage);
    mm_write(pct, detail, "running", 0);
    if (pg.tty && now_s() - pg.last_tty >= 0.2) {
        pg.last_tty = now_s();
        fprintf(stderr, "\rsam3cl: %5.1f%%  %-40s", pct, detail);
        fflush(stderr);
    }
}

static void tty_clear(void)
{
    if (pg.tty && pg.last_tty > 0) {
        fprintf(stderr, "\r%60s\r", "");
        fflush(stderr);
        pg.last_tty = 0;
    }
}

/* ------------------------------------------------------------------------
 * Helpers. */

static int is_dir_path(const char *p)
{
    struct stat st;
    const size_t n = strlen(p);

    if (n && p[n - 1] == '/')
        return 1;
    return stat(p, &st) == 0 && S_ISDIR(st.st_mode);
}

/* File stem of an image path ("dir/a.b.jpg" -> "a.b"). */
static void stem(const char *path, char *out, size_t n)
{
    const char *b = strrchr(path, '/');
    const char *e;

    b = b ? b + 1 : path;
    if (!strcmp(path, "-"))
        b = "stdin";
    snprintf(out, n, "%s", b);
    e = strrchr(out, '.');
    if (e && e != out)
        out[e - out] = 0;
}

static void join(char *out, size_t n, const char *dir, const char *name,
                 const char *suffix)
{
    const size_t l = strlen(dir);

    snprintf(out, n, "%s%s%s%s", dir, l && dir[l - 1] != '/' ? "/" : "", name,
             suffix);
}

static int parse_double(const char *s, double *v, const char *what)
{
    char *end;

    errno = 0;
    *v = strtod(s, &end);
    if (errno || end == s || *end) {
        fprintf(stderr, "sam3cl: invalid %s '%s'\n", what, s);
        return -1;
    }
    return 0;
}

static int parse_int(const char *s, int *v, const char *what)
{
    double d;

    if (parse_double(s, &d, what) < 0)
        return -1;
    if (d != (int)d) {
        fprintf(stderr, "sam3cl: %s must be an integer\n", what);
        return -1;
    }
    *v = (int)d;
    return 0;
}

/* Split comma-separated prompts into the list, trimming blanks. */
static int add_prompts(const char *arg, char ***list, int *n)
{
    char *dup = strdup(arg), *save = NULL;

    for (char *t = strtok_r(dup, ",", &save); t;
         t = strtok_r(NULL, ",", &save)) {
        char *e;

        while (*t == ' ' || *t == '\t')
            t++;
        e = t + strlen(t);
        while (e > t && (e[-1] == ' ' || e[-1] == '\t'))
            *--e = '\0';
        if (!*t) {
            fprintf(stderr, "sam3cl: empty text prompt in '%s'\n", arg);
            free(dup);
            return -1;
        }
        for (const unsigned char *c = (const unsigned char *)t; *c; c++)
            if (*c >= 0x80) {
                fprintf(stderr,
                        "sam3cl: text prompt '%s' is not plain ASCII "
                        "(the tokenizer's Unicode cleaning is not "
                        "implemented)\n",
                        t);
                free(dup);
                return -1;
            }
        *list = realloc(*list, sizeof(char *) * (*n + 1));
        (*list)[(*n)++] = strdup(t);
    }
    free(dup);
    return 0;
}

enum {
    O_LIST = 256,
    O_PRECISION,
    O_BATCH,
    O_THRESHOLD,
    O_POINTS,
    O_IOU,
    O_STAB,
    O_STABOFF,
    O_NMS,
    O_CROPL,
    O_CROPD,
    O_TILE,
    O_TILEOV,
    O_MINSIZE,
    O_MAXSIZE,
    O_OVERLAP,
    O_SIMPLIFY,
    O_MASKS,
    O_NATIVE,
    O_PIXEL,
    O_DECIMALS,
    O_BANDS,
    O_STRETCH
};

int main(int argc, char **argv)
{
    static const struct option longopts[] = {
        {"checkpoint", 1, 0, 'm'},
        {"weights-dir", 1, 0, 'w'},
        {"offline", 0, 0, 'n'},
        {"device", 1, 0, 'd'},
        {"profile", 1, 0, 'p'},
        {"precision", 1, 0, O_PRECISION},
        {"batch", 1, 0, O_BATCH},
        {"list-devices", 0, 0, O_LIST},
        {"prompt", 1, 0, 't'},
        {"threshold", 1, 0, O_THRESHOLD},
        {"points", 1, 0, O_POINTS},
        {"iou", 1, 0, O_IOU},
        {"stability", 1, 0, O_STAB},
        {"stability-offset", 1, 0, O_STABOFF},
        {"nms", 1, 0, O_NMS},
        {"crop-layers", 1, 0, O_CROPL},
        {"crop-downscale", 1, 0, O_CROPD},
        {"tile", 1, 0, O_TILE},
        {"tile-overlap", 1, 0, O_TILEOV},
        {"minsize", 1, 0, O_MINSIZE},
        {"maxsize", 1, 0, O_MAXSIZE},
        {"overlap", 1, 0, O_OVERLAP},
        {"simplify", 1, 0, O_SIMPLIFY},
        {"format", 1, 0, 'f'},
        {"output", 1, 0, 'o'},
        {"vector", 1, 0, 'g'},
        {"raster", 1, 0, 'r'},
        {"annotate", 1, 0, 'a'},
        {"masks", 0, 0, O_MASKS},
        {"native-crs", 0, 0, O_NATIVE},
        {"pixel-coords", 0, 0, O_PIXEL},
        {"decimals", 1, 0, O_DECIMALS},
        {"bands", 1, 0, O_BANDS},
        {"stretch", 1, 0, O_STRETCH},
        {"verbose", 0, 0, 'v'},
        {"quiet", 0, 0, 'q'},
        {"version", 0, 0, 'V'},
        {"help", 0, 0, 'h'},
        {0, 0, 0, 0}};
    const char *checkpoint = getenv("SAM3CL_CHECKPOINT"), *wdir = NULL;
    const char *out = NULL, *vector = NULL, *raster = NULL, *annotate = NULL;
    sam3cl_ctx_options co;
    sam3cl_model_options mo;
    sam3cl_params p;
    sam3cl_read_options ro;
    sam3cl_write_options wo;
    sam3cl_format fmt = SAM3CL_FMT_TEXT;
    int list = 0, verbose = 0, quiet = 0, offline = 0, opt, rc = 0, nimg;
    int out_dir = 0, vec_dir = 0, ras_dir = 0, ann_dir = 0, v, nprompts = 0;
    char **prompts = NULL, ckpt[PATH_MAX], err[2048];
    sam3cl_ctx *ctx = NULL;
    sam3cl_model *m = NULL;
    FILE *fo = stdout;
    double d;

    if (checkpoint && !*checkpoint)
        checkpoint = NULL;
    sam3cl_ctx_options_default(&co);
    sam3cl_model_options_default(&mo);
    sam3cl_params_default(&p);
    sam3cl_read_options_default(&ro);
    sam3cl_write_options_default(&wo);
    while ((opt = getopt_long(argc, argv, "m:w:nd:p:t:f:o:g:r:a:vqVh", longopts,
                              NULL)) != -1) {
        switch (opt) {
        case 'm':
            checkpoint = optarg;
            break;
        case 'w':
            wdir = optarg;
            break;
        case 'n':
            offline = 1;
            break;
        case 'd':
            co.device = optarg;
            break;
        case 'p':
            if ((v = sam3cl_profile_parse(optarg)) < 0) {
                fprintf(stderr, "sam3cl: unknown profile '%s'\n", optarg);
                return 2;
            }
            co.profile = (sam3cl_profile)v;
            break;
        case O_PRECISION:
            if ((v = sam3cl_precision_parse(optarg)) < 0) {
                fprintf(stderr, "sam3cl: unknown precision '%s'\n", optarg);
                return 2;
            }
            co.precision = (sam3cl_precision)v;
            break;
        case O_BATCH:
            if (parse_int(optarg, &mo.batch, "batch") < 0)
                return 2;
            break;
        case O_LIST:
            list = 1;
            break;
        case 't':
            if (add_prompts(optarg, &prompts, &nprompts) < 0)
                return 2;
            break;
        case O_THRESHOLD:
            if (parse_double(optarg, &d, "threshold") < 0)
                return 2;
            p.text_thresh = (float)d;
            break;
        case O_POINTS:
            if (parse_int(optarg, &p.points_per_side, "points") < 0)
                return 2;
            break;
        case O_IOU:
            if (parse_double(optarg, &d, "IoU") < 0)
                return 2;
            p.iou_thresh = (float)d;
            break;
        case O_STAB:
            if (parse_double(optarg, &d, "stability") < 0)
                return 2;
            p.stability_thresh = (float)d;
            break;
        case O_STABOFF:
            if (parse_double(optarg, &d, "stability offset") < 0)
                return 2;
            p.stability_offset = (float)d;
            break;
        case O_NMS:
            if (parse_double(optarg, &d, "NMS threshold") < 0)
                return 2;
            p.nms_thresh = (float)d;
            break;
        case O_CROPL:
            if (parse_int(optarg, &p.crop_layers, "crop layers") < 0)
                return 2;
            break;
        case O_CROPD:
            if (parse_int(optarg, &p.crop_points_downscale, "crop downscale") <
                0)
                return 2;
            break;
        case O_TILE:
            if (parse_int(optarg, &p.tile_size, "tile") < 0)
                return 2;
            break;
        case O_TILEOV:
            if (parse_int(optarg, &p.tile_overlap, "tile overlap") < 0)
                return 2;
            break;
        case O_MINSIZE:
            if (parse_int(optarg, &v, "minsize") < 0)
                return 2;
            p.minsize = v;
            break;
        case O_MAXSIZE:
            if (parse_double(optarg, &d, "maxsize") < 0)
                return 2;
            p.maxsize = (long)d;
            break;
        case O_OVERLAP:
            if (!strcmp(optarg, "small"))
                p.overlap = SAM3CL_OVERLAP_SMALL;
            else if (!strcmp(optarg, "large"))
                p.overlap = SAM3CL_OVERLAP_LARGE;
            else if (!strcmp(optarg, "score"))
                p.overlap = SAM3CL_OVERLAP_SCORE;
            else {
                fprintf(stderr, "sam3cl: unknown overlap rule '%s'\n", optarg);
                return 2;
            }
            break;
        case O_SIMPLIFY:
            if (parse_double(optarg, &d, "simplify") < 0)
                return 2;
            p.simplify = (float)d;
            break;
        case 'f':
            if ((v = sam3cl_format_parse(optarg)) < 0) {
                fprintf(stderr, "sam3cl: unknown format '%s'\n", optarg);
                return 2;
            }
            fmt = (sam3cl_format)v;
            break;
        case 'o':
            out = optarg;
            break;
        case 'g':
            vector = optarg;
            break;
        case 'r':
            raster = optarg;
            break;
        case 'a':
            annotate = optarg;
            break;
        case O_MASKS:
            wo.masks = 1;
            break;
        case O_NATIVE:
            wo.wgs84 = 0;
            break;
        case O_PIXEL:
            wo.pixel_coords = 1;
            break;
        case O_DECIMALS:
            if (parse_int(optarg, &wo.precision, "decimals") < 0)
                return 2;
            break;
        case O_BANDS:
            if (sscanf(optarg, "%d,%d,%d", &ro.bands[0], &ro.bands[1],
                       &ro.bands[2]) != 3 &&
                sscanf(optarg, "%d", &ro.bands[0]) != 1) {
                fprintf(stderr, "sam3cl: --bands takes R,G,B or one band\n");
                return 2;
            }
            break;
        case O_STRETCH:
            if (sscanf(optarg, "%lf,%lf", &ro.pct_low, &ro.pct_high) != 2 ||
                !(ro.pct_low >= 0 && ro.pct_high <= 100 &&
                  ro.pct_high > ro.pct_low)) {
                fprintf(stderr, "sam3cl: --stretch takes two increasing "
                                "percentiles LO,HI\n");
                return 2;
            }
            ro.force_stretch = 1;
            break;
        case 'v':
            verbose++;
            break;
        case 'q':
            quiet = 1;
            break;
        case 'V':
            printf("sam3cl %s\n", sam3cl_version());
            return 0;
        case 'h':
            usage(stdout);
            return 0;
        default:
            usage(stderr);
            return 2;
        }
    }
    if (list)
        return sam3cl_list_devices(stdout) < 0;
    nimg = argc - optind;
    if (nimg < 1) {
        fprintf(stderr, "sam3cl: no image given (see --help)\n");
        return 2;
    }
    if (checkpoint && wdir) {
        fprintf(stderr, "sam3cl: -m and -w are mutually exclusive\n");
        return 2;
    }
    co.verbose = quiet ? 0 : verbose;
    mo.prompts = (const char *const *)prompts;
    mo.nprompts = nprompts;
    /* Segments are built unless only masks are written. */
    p.segments = !wo.masks || raster;
    p.mask_polygons = wo.masks;

    out_dir = out && is_dir_path(out);
    vec_dir = vector && (nimg > 1 || is_dir_path(vector));
    ras_dir = raster && (nimg > 1 || is_dir_path(raster));
    ann_dir = annotate && (nimg > 1 || is_dir_path(annotate));
    if (out && !out_dir && nimg > 1 && fmt != SAM3CL_FMT_TEXT) {
        fprintf(stderr,
                "sam3cl: several images in one %s file are not "
                "supported; give a directory to -o\n",
                fmt == SAM3CL_FMT_CSV ? "CSV" : "JSON");
        return 2;
    }
    if (!out && nimg > 1 && fmt == SAM3CL_FMT_GEOJSON) {
        fprintf(stderr, "sam3cl: several images in one GeoJSON stream are not "
                        "supported; give a directory to -o\n");
        return 2;
    }

    /* The checkpoint is located (not yet downloaded) before the OpenCL
     * device is set up, so that a wrong path fails at once. */
    if (checkpoint) {
        if (access(checkpoint, R_OK) != 0) {
            fprintf(stderr, "sam3cl: %s: %s\n", checkpoint, strerror(errno));
            return 1;
        }
        snprintf(ckpt, sizeof(ckpt), "%s", checkpoint);
    }
    else if (sam3cl_find_checkpoint(NULL, wdir, 0, ckpt, sizeof(ckpt), err,
                                    sizeof(err)) < 0 &&
             offline) {
        fprintf(stderr, "sam3cl: %s\n", err);
        return 1;
    }

    mm_init(!quiet && isatty(STDERR_FILENO));
    snprintf(pg.name, sizeof(pg.name), "sam3cl %s%s",
             argv[optind] + (strrchr(argv[optind], '/')
                                 ? strrchr(argv[optind], '/') - argv[optind] + 1
                                 : 0),
             nimg > 1 ? " ..." : "");
    pg.nimg = nimg;
    pg.loading = 1;
    co.progress = on_progress;
    mm_write(0, "starting", "running", 1);

    ctx = sam3cl_ctx_create(&co, err, sizeof(err));
    if (!ctx) {
        tty_clear();
        fprintf(stderr, "sam3cl: %s\n", err);
        rc = 1;
        goto end;
    }
    if (verbose)
        fprintf(stderr, "sam3cl: device %s [%s], profile %s (%s)\n",
                sam3cl_ctx_device_name(ctx), sam3cl_ctx_platform_name(ctx),
                sam3cl_profile_name(sam3cl_ctx_profile(ctx)),
                sam3cl_ctx_profile_reason(ctx));
    if (!checkpoint && sam3cl_find_checkpoint(ctx, wdir, 1, ckpt, sizeof(ckpt),
                                              err, sizeof(err)) < 0) {
        tty_clear();
        fprintf(stderr, "sam3cl: %s\n", err);
        rc = 1;
        goto end;
    }
    m = sam3cl_model_load(ctx, ckpt, &mo, err, sizeof(err));
    if (!m) {
        tty_clear();
        fprintf(stderr, "sam3cl: %s\n", err);
        rc = 1;
        goto end;
    }
    pg.loading = 0;
    wo.t_model = sam3cl_model_load_seconds(m);

    if (out_dir)
        mkdir(out, 0777);
    if (vec_dir)
        mkdir(vector, 0777);
    if (ras_dir)
        mkdir(raster, 0777);
    if (ann_dir)
        mkdir(annotate, 0777);
    if (out && !out_dir) {
        fo = fopen(out, "w");
        if (!fo) {
            fprintf(stderr, "sam3cl: %s: %s\n", out, strerror(errno));
            rc = 1;
            goto end;
        }
    }

    for (int i = optind; i < argc; i++) {
        const char *src = strcmp(argv[i], "-") ? argv[i] : "/vsistdin/";
        char st[256], path[PATH_MAX], vpath[PATH_MAX], rpath[PATH_MAX],
            apath[PATH_MAX];
        sam3cl_image img;
        sam3cl_geo geo;
        sam3cl_result *r;
        FILE *f = fo;

        pg.img = i - optind;
        stem(argv[i], st, sizeof(st));
        on_progress(NULL, 0, "reading");
        if (sam3cl_image_read(src, &ro, &img, &geo, err, sizeof(err)) < 0) {
            tty_clear();
            fprintf(stderr, "sam3cl: %s\n", err);
            rc = 1;
            continue;
        }
        r = sam3cl_predict(m, &img, &p, err, sizeof(err));
        tty_clear();
        if (!r) {
            fprintf(stderr, "sam3cl: %s: %s\n", argv[i], err);
            sam3cl_image_free(&img);
            sam3cl_geo_free(&geo);
            rc = 1;
            /* The device state may be incomplete after a failure. */
            break;
        }
        wo.source = argv[i];
        wo.vector_out = wo.raster_out = NULL;
        if (vector) {
            if (vec_dir)
                join(vpath, sizeof(vpath), vector, st, ".gpkg");
            else
                snprintf(vpath, sizeof(vpath), "%s", vector);
            if (sam3cl_write_vector(vpath, m, r, &geo, &wo, err, sizeof(err)) <
                0) {
                fprintf(stderr, "sam3cl: %s\n", err);
                rc = 1;
            }
            else
                wo.vector_out = vpath;
        }
        if (raster) {
            if (ras_dir)
                join(rpath, sizeof(rpath), raster, st, "_segments.tif");
            else
                snprintf(rpath, sizeof(rpath), "%s", raster);
            if (sam3cl_write_raster(rpath, r, &geo, err, sizeof(err)) < 0) {
                fprintf(stderr, "sam3cl: %s\n", err);
                rc = 1;
            }
            else
                wo.raster_out = rpath;
        }
        if (annotate) {
            if (ann_dir)
                join(apath, sizeof(apath), annotate, st, "_sam3.jpg");
            else
                snprintf(apath, sizeof(apath), "%s", annotate);
            if (sam3cl_write_annotated(apath, m, r, &img, &geo, wo.masks, err,
                                       sizeof(err)) < 0) {
                fprintf(stderr, "sam3cl: %s\n", err);
                rc = 1;
            }
            else if (verbose && !quiet)
                fprintf(stderr, "sam3cl: wrote %s\n", apath);
        }
        if (out_dir) {
            join(path, sizeof(path), out, st, ext_of(fmt));
            f = fopen(path, "w");
            if (!f) {
                fprintf(stderr, "sam3cl: %s: %s\n", path, strerror(errno));
                rc = 1;
            }
        }
        if (f) {
            if (sam3cl_write(f, fmt, m, r, &geo, &wo) < 0) {
                fprintf(stderr, "sam3cl: %s: writing the result failed\n",
                        argv[i]);
                rc = 1;
            }
            if (fmt == SAM3CL_FMT_TEXT && nimg > 1 && !out_dir)
                fputc('\n', f);
            if (f != fo)
                fclose(f);
            else
                fflush(f);
        }
        /* The model load is only reported with the first image. */
        wo.t_model = 0;
        sam3cl_result_free(r);
        sam3cl_image_free(&img);
        sam3cl_geo_free(&geo);
    }
    if (verbose >= 3 || (getenv("SAM3CL_PROFILE") &&
                         strcmp(getenv("SAM3CL_PROFILE"), "0") != 0))
        sam3cl_print_profile(ctx, stderr);
end:
    tty_clear();
    mm_write(rc ? pg.pct : 100.0, rc ? "finished with errors" : "finished",
             rc ? "failed" : "done", 1);
    if (fo && fo != stdout)
        fclose(fo);
    sam3cl_model_free(m);
    sam3cl_ctx_destroy(ctx);
    for (int k = 0; k < nprompts; k++)
        free(prompts[k]);
    free(prompts);
    return rc;
}
