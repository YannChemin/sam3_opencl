/*
 * MODULE:     libsam3cl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Public entry points: device context, checkpoint lookup and
 *             download, model loading (point-prompt head or text concept
 *             detector) and prediction.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "internal.h"

#include "download.h"
#include "progress.h"
#include "pth_loader.h"

/* GCC flags arguments as possibly clobbered by longjmp() even though none
 * is assigned after setjmp(); every local that is, is volatile. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wclobbered"
#endif

#define DOWNLOAD_URL "https://huggingface.co/facebook/sam3/resolve/main"

const char *sam3cl_version(void)
{
    return SAM3CL_VERSION;
}

int sam3cl_abi_version(void)
{
    return SAM3CL_ABI_VERSION;
}

/* ------------------------------------------------------------------------
 * Device context. */

void sam3cl_ctx_options_default(sam3cl_ctx_options *o)
{
    memset(o, 0, sizeof(*o));
}

const char *sam3cl_profile_name(sam3cl_profile p)
{
    static const char *names[] = {"auto", "cpu", "igpu", "dgpu", "egpu"};

    return p >= SAM3CL_PROFILE_AUTO && p <= SAM3CL_PROFILE_EGPU ? names[p]
                                                                : "?";
}

int sam3cl_profile_parse(const char *s)
{
    for (int p = SAM3CL_PROFILE_AUTO; s && p <= SAM3CL_PROFILE_EGPU; p++)
        if (!strcmp(s, sam3cl_profile_name((sam3cl_profile)p)))
            return p;
    return -1;
}

int sam3cl_precision_parse(const char *s)
{
    if (s && !strcmp(s, "fp32"))
        return SAM3CL_PRECISION_FP32;
    if (s && !strcmp(s, "fp16"))
        return SAM3CL_PRECISION_FP16;
    return -1;
}

/* enum ocl_arch and sam3cl_profile list the same profiles, after auto. */
static sam3cl_profile profile_of_arch(int arch)
{
    return (sam3cl_profile)(arch + 1);
}

sam3cl_ctx *sam3cl_ctx_create(const sam3cl_ctx_options *opts, char *err,
                              size_t errlen)
{
    sam3cl_ctx_options def;
    const sam3cl_ctx_options *o = opts ? opts : &def;
    sam3cl_ctx *volatile c;
    const char *sel, *why = "";
    struct sc_frame fr;

    sam3cl_ctx_options_default(&def);
    if (o->profile < SAM3CL_PROFILE_AUTO || o->profile > SAM3CL_PROFILE_EGPU ||
        (o->precision != SAM3CL_PRECISION_FP32 &&
         o->precision != SAM3CL_PRECISION_FP16)) {
        ctx_err(err, errlen, "invalid profile or precision");
        return NULL;
    }
    c = calloc(1, sizeof(*c));
    if (!c) {
        ctx_err(err, errlen, "out of memory");
        return NULL;
    }
    c->verbose = o->verbose;
    c->progress = o->progress;
    c->log = o->log;
    c->user = o->user;
    sel = o->device ? o->device : getenv("SAM3CL_DEVICE");

    sc_enter(&fr, c, err, errlen);
    if (setjmp(fr.jb)) {
        sc_leave(&fr);
        ocl_free(&c->ocl);
        free(c);
        return NULL;
    }
    ocl_init(&c->ocl, sel,
             o->profile == SAM3CL_PROFILE_AUTO ? -1 : (int)o->profile - 1,
             o->precision == SAM3CL_PRECISION_FP16, &why);
    c->profile = profile_of_arch(c->ocl.arch);
    snprintf(c->profile_why, sizeof(c->profile_why), "%s", why);
    sc_leave(&fr);
    return c;
}

void sam3cl_ctx_destroy(sam3cl_ctx *c)
{
    if (!c)
        return;
    ocl_free(&c->ocl);
    free(c);
}

const char *sam3cl_ctx_device_name(const sam3cl_ctx *c)
{
    return c->ocl.device_name;
}

const char *sam3cl_ctx_platform_name(const sam3cl_ctx *c)
{
    return c->ocl.platform_name;
}

sam3cl_profile sam3cl_ctx_profile(const sam3cl_ctx *c)
{
    return c->profile;
}

const char *sam3cl_ctx_profile_reason(const sam3cl_ctx *c)
{
    return c->profile_why;
}

void sam3cl_print_profile(const sam3cl_ctx *c, FILE *out)
{
    if (c && c->ocl.profile)
        sam_print_profile(out);
}

int sam3cl_list_devices(FILE *out)
{
    cl_platform_id plats[16];
    cl_uint np = 0;

    if (clGetPlatformIDs(16, plats, &np) != CL_SUCCESS || np == 0) {
        fprintf(out, "No OpenCL platform found.\n");
        return -1;
    }
    for (cl_uint p = 0; p < np; p++) {
        cl_device_id devs[16];
        cl_uint nd = 0;
        char pname[256] = "";

        clGetPlatformInfo(plats[p], CL_PLATFORM_NAME, sizeof(pname), pname,
                          NULL);
        fprintf(out, "Platform %u: %s\n", p, pname);
        if (clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, 16, devs, &nd) !=
            CL_SUCCESS)
            continue;
        for (cl_uint d = 0; d < nd; d++) {
            char dname[256] = "", ext[8192] = "";
            cl_ulong mem = 0, alloc = 0;
            cl_uint cu = 0;
            const char *why;
            const int arch = ocl_detect_arch(devs[d], &why);

            clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(dname), dname,
                            NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem),
                            &mem, NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_MAX_MEM_ALLOC_SIZE,
                            sizeof(alloc), &alloc, NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu),
                            &cu, NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_EXTENSIONS, sizeof(ext), ext,
                            NULL);
            fprintf(out,
                    "  %u:%u  %s  [%s: %s; %u compute units, %.1f GiB, max "
                    "buffer %.1f GiB%s]\n",
                    p, d, dname, sam3cl_profile_name(profile_of_arch(arch)),
                    why, cu, mem / 1073741824.0, alloc / 1073741824.0,
                    strstr(ext, "cl_khr_fp16") ? ", fp16" : "");
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------
 * Checkpoint. */

int sam3cl_default_weights_dir(char *buf, size_t len)
{
    const char *base = getenv("SAM_MODELS_DIR"), *home = getenv("HOME");
    int n;

    if (base && *base)
        n = snprintf(buf, len, "%s/sam3", base);
    else
        n = snprintf(buf, len, "%s/models/sam/sam3", home ? home : ".");
    return n < 0 || (size_t)n >= len ? -1 : 0;
}

/* The Hugging Face access token: $HF_TOKEN, else the file written by
 * `hf auth login` ($HF_HOME/token, by default ~/.cache/huggingface/token).
 * Empty if there is none. */
static void hf_token(char *tok, size_t len)
{
    const char *env = getenv("HF_TOKEN"), *home = getenv("HF_HOME");
    char path[PATH_MAX];
    FILE *fp;
    size_t n;

    tok[0] = '\0';
    if (env && *env) {
        snprintf(tok, len, "%s", env);
        return;
    }
    if (home && *home)
        snprintf(path, sizeof(path), "%s/token", home);
    else
        snprintf(path, sizeof(path), "%s/.cache/huggingface/token",
                 getenv("HOME") ? getenv("HOME") : ".");
    fp = fopen(path, "r");
    if (!fp)
        return;
    if (!fgets(tok, (int)len, fp))
        tok[0] = '\0';
    fclose(fp);
    n = strlen(tok);
    while (n && (tok[n - 1] == '\n' || tok[n - 1] == '\r' ||
                 tok[n - 1] == ' ' || tok[n - 1] == '\t'))
        tok[--n] = '\0';
}

int sam3cl_find_checkpoint(sam3cl_ctx *ctx, const char *dir, int download,
                           char *path, size_t pathlen, char *err, size_t errlen)
{
    char defdir[PATH_MAX], token[512], url[PATH_MAX], *auth = NULL;
    const char *base = getenv("SAM3CL_DOWNLOAD_URL");
    struct sc_frame fr;
    struct stat st;

    if (!dir || !*dir) {
        if (sam3cl_default_weights_dir(defdir, sizeof(defdir)) < 0) {
            ctx_err(err, errlen, "weights folder path too long");
            return -1;
        }
        dir = defdir;
    }
    if (snprintf(path, pathlen, "%s/%s", dir, SAM3CL_CHECKPOINT_NAME) >=
        (int)pathlen) {
        ctx_err(err, errlen, "checkpoint path too long");
        return -1;
    }
    if (stat(path, &st) == 0 && S_ISREG(st.st_mode))
        return 0;
    if (errno != ENOENT && errno != ENOTDIR) {
        ctx_err(err, errlen, "cannot read %s: %s", path, strerror(errno));
        return -1;
    }
    if (!download) {
        ctx_err(err, errlen, "no SAM 3 checkpoint (%s) in weights folder %s",
                SAM3CL_CHECKPOINT_NAME, dir);
        return -1;
    }
    hf_token(token, sizeof(token));
    if (!base || !*base) {
        base = DOWNLOAD_URL;
        if (!*token) {
            ctx_err(err, errlen,
                    "SAM 3 is not in weights folder %s and downloading it "
                    "needs a Hugging Face access token: request access on "
                    "https://huggingface.co/facebook/sam3, then set HF_TOKEN "
                    "or run 'hf auth login' (or download %s/%s yourself)",
                    dir, DOWNLOAD_URL, SAM3CL_CHECKPOINT_NAME);
            return -1;
        }
    }
    snprintf(url, sizeof(url), "%s/%s", base, SAM3CL_CHECKPOINT_NAME);
    sc_enter(&fr, ctx, err, errlen);
    if (setjmp(fr.jb)) {
        sc_leave(&fr);
        free(auth);
        return -1;
    }
    if (*token)
        sc_asprintf(&auth, "Authorization: Bearer %s", token);
    download_file(url, path, SAM3CL_CHECKPOINT_SIZE, auth);
    sc_leave(&fr);
    free(auth);
    return 0;
}

/* ------------------------------------------------------------------------
 * Models. */

void sam3cl_model_options_default(sam3cl_model_options *o)
{
    memset(o, 0, sizeof(*o));
    o->batch = 32;
}

static void check_prompts(const sam3cl_model_options *o)
{
    for (int k = 0; k < o->nprompts; k++) {
        const char *s = o->prompts[k];
        int blank = 1;

        for (const unsigned char *c = (const unsigned char *)s; s && *c; c++) {
            /* The tokenizer's Unicode cleaning (ftfy) is not ported. */
            if (*c >= 0x80)
                sc_fatal(_("text prompt '%s' is not plain ASCII"), s);
            if (*c != ' ' && *c != '\t')
                blank = 0;
        }
        if (!s || blank)
            sc_fatal(_("empty text prompt"));
    }
}

sam3cl_model *sam3cl_model_load(sam3cl_ctx *ctx, const char *checkpoint,
                                const sam3cl_model_options *opts, char *err,
                                size_t errlen)
{
    sam3cl_model_options def;
    const sam3cl_model_options *const o = opts ? opts : &def;
    sam3cl_model *volatile m = NULL;
    struct pth_file pf;
    volatile int pf_open = 0;
    struct sc_frame fr;
    double gib, t0 = now_s();

    sam3cl_model_options_default(&def);
    memset(&pf, 0, sizeof(pf));
    sc_enter(&fr, ctx, err, errlen);
    if (setjmp(fr.jb)) {
        sc_leave(&fr);
        if (pf_open)
            pth_close(&pf);
        sam3cl_model_free(m);
        return NULL;
    }
    if (o->batch < 1 || o->batch > 256)
        sc_fatal(_("batch must be between 1 and 256"));
    if (o->nprompts < 0 || (o->nprompts > 0 && !o->prompts))
        sc_fatal(_("invalid prompt list"));
    check_prompts(o);
    progress_reset();

    m = sc_calloc(1, sizeof(*m));
    m->ctx = ctx;
    m->batch = o->batch;
    m->checkpoint = sc_strdup(checkpoint);
    if (o->nprompts) {
        m->prompts = sc_calloc(o->nprompts, sizeof(char *));
        for (int k = 0; k < o->nprompts; k++) {
            const char *s = o->prompts[k];
            size_t n;

            while (*s == ' ' || *s == '\t')
                s++;
            m->prompts[k] = sc_strdup(s);
            n = strlen(m->prompts[k]);
            while (n && (m->prompts[k][n - 1] == ' ' ||
                         m->prompts[k][n - 1] == '\t'))
                m->prompts[k][--n] = '\0';
            m->nprompts = k + 1;
        }
    }

    pth_open(&pf, checkpoint);
    pf_open = 1;
    if (!sam_is_sam3(&pf)) {
        if (pth_find(&pf, "image_encoder.pos_embed"))
            sc_fatal(_("%s is a SAM (version 1) checkpoint; sam3cl reads "
                       "SAM 3's sam3.pt"),
                     checkpoint);
        if (pth_find(&pf, "image_encoder.trunk.pos_embed"))
            sc_fatal(_("%s is a SAM 2 checkpoint; sam3cl reads SAM 3's "
                       "sam3.pt"),
                     checkpoint);
        sc_fatal(_("%s is not a SAM 3 checkpoint with the point-prompt "
                   "head"),
                 checkpoint);
    }
    /* The tensors this mode reads: the whole detector for text prompts,
     * the vision trunk, its SAM 2 neck and the point head otherwise. */
    gib = m->nprompts ? pth_bytes(&pf, "detector.")
                      : pth_bytes(&pf, "detector.backbone.vision_backbone.") +
                            pth_bytes(&pf, "tracker.sam_");
    gib /= 1073741824.0;
    progress_plan(PG_LOAD, gib);
    progress_begin(PG_LOAD, gib);
    sam_load(&m->sm, &ctx->ocl, &pf, m->batch, m->nprompts == 0);
    if (m->nprompts)
        m->text = text_load(&m->sm, &pf, m->nprompts, m->prompts);
    progress_end();
    pth_close(&pf);
    pf_open = 0;
    m->t_load = now_s() - t0;
    sc_message(_("Model ready in %.1f s"), m->t_load);
    progress_finish();
    sc_leave(&fr);
    return m;
}

void sam3cl_model_free(sam3cl_model *m)
{
    struct sc_frame fr;
    char err[256];

    if (!m)
        return;
    /* Releasing never fails, but runs inside a frame all the same. */
    sc_enter(&fr, m->ctx, err, sizeof(err));
    if (setjmp(fr.jb) == 0) {
        text_free(m->text);
        sam_free(&m->sm);
    }
    sc_leave(&fr);
    for (int k = 0; k < m->nprompts; k++)
        free(m->prompts[k]);
    free(m->prompts);
    free(m->checkpoint);
    free(m);
}

int sam3cl_model_num_prompts(const sam3cl_model *m)
{
    return m->nprompts;
}

const char *sam3cl_model_prompt(const sam3cl_model *m, int k)
{
    return k >= 0 && k < m->nprompts ? m->prompts[k] : NULL;
}

const char *sam3cl_model_checkpoint(const sam3cl_model *m)
{
    return m->checkpoint;
}

double sam3cl_model_load_seconds(const sam3cl_model *m)
{
    return m->t_load;
}

/* ------------------------------------------------------------------------
 * Prediction. */

void sam3cl_params_default(sam3cl_params *p)
{
    memset(p, 0, sizeof(*p));
    p->points_per_side = 32;
    p->iou_thresh = 0.8f;
    p->stability_thresh = 0.95f;
    p->stability_offset = 1.0f;
    p->nms_thresh = 0.7f;
    p->crop_layers = 0;
    p->crop_points_downscale = 1;
    p->text_thresh = 0.5f;
    p->tile_size = 0;
    p->tile_overlap = 256;
    p->minsize = 100;
    p->maxsize = 0;
    p->overlap = SAM3CL_OVERLAP_SMALL;
    p->segments = 1;
    p->polygons = 1;
    p->mask_polygons = 1;
    p->simplify = 1.0f;
}

void sam3cl_result_free(sam3cl_result *r)
{
    if (!r)
        return;
    for (int i = 0; i < r->nmasks; i++) {
        free(r->masks[i].bitmap);
        polygon_free(r->masks[i].poly);
    }
    for (int i = 0; i < r->nsegments; i++)
        polygon_free(r->segments[i].poly);
    free(r->masks);
    free(r->segments);
    free(r->labels);
    free(r);
}

static void check_params(const sam3cl_params *p)
{
    if (p->points_per_side < 1 || p->points_per_side > 128)
        sc_fatal(_("points per side must be between 1 and 128"));
    if (!(p->iou_thresh >= 0 && p->iou_thresh <= 1) ||
        !(p->stability_thresh >= 0 && p->stability_thresh <= 1) ||
        !(p->nms_thresh >= 0 && p->nms_thresh <= 1) ||
        !(p->text_thresh >= 0 && p->text_thresh <= 1))
        sc_fatal(_("thresholds must be between 0 and 1"));
    if (p->crop_layers < 0 || p->crop_layers > 3)
        sc_fatal(_("crop layers must be between 0 and 3"));
    if (p->crop_points_downscale < 1 || p->crop_points_downscale > 8)
        sc_fatal(_("crop points downscale must be between 1 and 8"));
    if (p->tile_size != 0 && p->tile_size < 64)
        sc_fatal(_("tile size must be 0 (whole image) or at least 64 "
                   "pixels"));
    if (p->tile_size &&
        (p->tile_overlap < 0 || p->tile_overlap * 2 > p->tile_size))
        sc_fatal(_("tile overlap must be between 0 and half the tile size"));
    if (p->minsize < 0 || p->maxsize < 0 || !(p->simplify >= 0))
        sc_fatal(_("sizes and simplification tolerance must not be "
                   "negative"));
}

static void dump_masks(const char *dir, const struct mask_list *l)
{
    char path[PATH_MAX];
    FILE *fp;
    int i;

    snprintf(path, sizeof(path), "%s/masks.csv", dir);
    fp = fopen(path, "w");
    if (!fp)
        sc_fatal(_("Unable to write debug dump <%s>"), path);
    fprintf(fp, "x0,y0,x1,y1,area,predicted_iou,stability,label\n");
    for (i = 0; i < l->n; i++)
        fprintf(fp, "%d,%d,%d,%d,%ld,%.6f,%.6f,%d\n", l->v[i].x0, l->v[i].y0,
                l->v[i].x1, l->v[i].y1, l->v[i].area, l->v[i].iou,
                l->v[i].stability, l->v[i].label);
    fclose(fp);
}

/* Move the generator's masks into the result, clipped to the valid
 * pixels (masks entirely outside them are dropped). */
static void take_masks(sam3cl_result *r, struct mask_list *l,
                       const uint8_t *valid)
{
    int n = 0;

    r->masks = sc_calloc(l->n ? l->n : 1, sizeof(sam3cl_mask));
    for (int i = 0; i < l->n; i++) {
        struct sam_mask *mk = &l->v[i];
        sam3cl_mask *o = &r->masks[n];

        o->prompt = mk->label;
        o->score = mk->iou;
        o->stability = mk->stability;
        o->x0 = mk->x0;
        o->y0 = mk->y0;
        o->w = mk->x1 - mk->x0 + 1;
        o->h = mk->y1 - mk->y0 + 1;
        o->bitmap = mk->m;
        mk->m = NULL;
        o->area_px = 0;
        for (int y = 0; y < o->h; y++)
            for (int x = 0; x < o->w; x++) {
                uint8_t *b = &o->bitmap[(size_t)y * o->w + x];

                if (*b && valid &&
                    !valid[(size_t)(o->y0 + y) * r->width + o->x0 + x])
                    *b = 0;
                o->area_px += *b != 0;
            }
        if (o->area_px == 0) {
            free(o->bitmap);
            o->bitmap = NULL;
            continue;
        }
        n++;
    }
    r->nmasks = n;
}

sam3cl_result *sam3cl_predict(sam3cl_model *m, const sam3cl_image *img,
                              const sam3cl_params *params, char *err,
                              size_t errlen)
{
    sam3cl_params def;
    const sam3cl_params *const p = params ? params : &def;
    sam3cl_result *volatile r = NULL;
    struct mask_list masks;
    struct amg_params ap;
    struct sam_image si;
    uint8_t *volatile packed = NULL;
    volatile int have_masks = 0;
    struct sc_frame fr;
    double t0, t1;

    sam3cl_params_default(&def);
    memset(&masks, 0, sizeof(masks));
    sc_enter(&fr, m->ctx, err, errlen);
    if (setjmp(fr.jb)) {
        sc_leave(&fr);
        if (have_masks)
            mask_list_free(&masks);
        sam3cl_result_free(r);
        free(packed);
        return NULL;
    }
    if (!img || !img->data || img->width <= 0 || img->height <= 0 ||
        img->stride < 3 * img->width)
        sc_fatal(_("invalid image"));
    check_params(p);
    progress_reset();
    t0 = now_s();

    /* The generator wants tightly packed rows. */
    si.rows = img->height;
    si.cols = img->width;
    si.valid = img->valid;
    if (img->stride == 3 * img->width)
        si.rgb = img->data;
    else {
        packed = sc_malloc((size_t)img->width * img->height * 3);
        for (int y = 0; y < img->height; y++)
            memcpy(packed + (size_t)y * img->width * 3,
                   img->data + (size_t)y * img->stride, (size_t)img->width * 3);
        si.rgb = packed;
    }

    memset(&ap, 0, sizeof(ap));
    ap.points_per_side = p->points_per_side;
    ap.pred_iou_thresh = p->iou_thresh;
    ap.stability_thresh = p->stability_thresh;
    ap.stability_offset = p->stability_offset;
    ap.box_nms_thresh = p->nms_thresh;
    ap.crop_layers = p->crop_layers;
    ap.crop_nms_thresh = 0.7;
    ap.crop_overlap_ratio = 512.0 / 1500.0;
    ap.crop_points_downscale = p->crop_points_downscale;
    ap.min_region_area = (int)p->minsize;
    /* Without tiling the whole image is one crop, resized to 1008 x 1008
     * as Sam3Processor does. */
    ap.tile_size = p->tile_size
                       ? p->tile_size
                       : (img->width > img->height ? img->width : img->height);
    ap.tile_overlap = p->tile_size ? p->tile_overlap : 0;
    ap.dump_dir = getenv("SAM3CL_DUMP");
    if (ap.dump_dir && !*ap.dump_dir)
        ap.dump_dir = NULL;
    ap.text = m->text;
    ap.nprompts = m->nprompts;
    ap.text_thresh = p->text_thresh;

    r = sc_calloc(1, sizeof(*r));
    r->width = img->width;
    r->height = img->height;
    r->nprompts = m->nprompts;
    r->ncrops =
        amg_crops(img->width, img->height, &ap, &r->tiles_x, &r->tiles_y);

    amg_plan(img->width, img->height, &ap, m->batch);
    if (p->segments || (p->mask_polygons && p->polygons))
        progress_plan(PG_VECTOR, 1);
    have_masks = 1;
    amg_generate(&m->sm, &si, &ap, &masks);
    if (ap.dump_dir)
        dump_masks(ap.dump_dir, &masks);
    take_masks(r, &masks, img->valid);
    mask_list_free(&masks);
    have_masks = 0;
    t1 = now_s();
    r->t_segment = t1 - t0;
    sc_message(_("Segmentation took %.1f s"), r->t_segment);

    if (p->segments || (p->mask_polygons && p->polygons)) {
        progress_begin(PG_VECTOR, 1);
        if (p->segments) {
            char msg[512];

            build_segments(r, img, p, msg, sizeof(msg));
            progress_part(0.4, 1);
            if (p->polygons &&
                segment_polygons(r, p->simplify, msg, sizeof(msg)) < 0)
                sc_fatal("%s", msg);
        }
        progress_part(0.8, 1);
        if (p->polygons && p->mask_polygons)
            for (int i = 0; i < r->nmasks; i++) {
                sam3cl_mask *mk = &r->masks[i];

                mk->poly = mask_to_polygon(mk->bitmap, mk->w, mk->h, mk->x0,
                                           mk->y0, p->simplify);
                progress_part(0.8 + 0.2 * (i + 1) / r->nmasks, 1);
            }
        progress_end();
    }
    r->t_clean = now_s() - t1;
    progress_finish();
    free(packed);
    sc_leave(&fr);
    return r;
}
