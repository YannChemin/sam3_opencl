/*
 * MODULE:     libsam3cl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Result writers: a text summary for people, JSON for programs
 *             and language models, GeoJSON for GIS (WGS84 lon/lat when the
 *             image is georeferenced), CSV, GIS vector files through OGR,
 *             the label raster and annotated images.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <cpl_conv.h>
#include <cpl_string.h>
#include <gdal.h>
#include <ogr_api.h>
#include <ogr_srs_api.h>

#include "font6x13.h"
#include "internal.h"

int sam3cl_format_parse(const char *s)
{
    static const char *names[] = {"text", "json", "geojson", "csv"};

    for (int i = 0; s && i < 4; i++)
        if (!strcasecmp(s, names[i]))
            return i;
    if (s && (!strcasecmp(s, "txt") || !strcasecmp(s, "human")))
        return SAM3CL_FMT_TEXT;
    return -1;
}

void sam3cl_write_options_default(sam3cl_write_options *o)
{
    memset(o, 0, sizeof(*o));
    o->wgs84 = 1;
    o->precision = 1;
}

/* ------------------------------------------------------------------------
 * The objects written: segments, or masks. */

struct item {
    int id;   /* 1-based. */
    int mask; /* 0-based mask index. */
    int64_t pixels;
    float box[4];
    double px, py; /* Interior point (segments) or box centre (masks). */
    const sam3cl_polygon *poly;
};

static int use_masks(const sam3cl_result *r, const sam3cl_write_options *o)
{
    return o->masks || !r->segments;
}

static int nitems(const sam3cl_result *r, const sam3cl_write_options *o)
{
    return use_masks(r, o) ? r->nmasks : r->nsegments;
}

static void get_item(const sam3cl_result *r, const sam3cl_write_options *o,
                     int i, struct item *it)
{
    if (use_masks(r, o)) {
        const sam3cl_mask *mk = &r->masks[i];

        it->id = i + 1;
        it->mask = i;
        it->pixels = mk->area_px;
        it->box[0] = (float)mk->x0;
        it->box[1] = (float)mk->y0;
        it->box[2] = (float)(mk->x0 + mk->w);
        it->box[3] = (float)(mk->y0 + mk->h);
        it->px = mk->x0 + mk->w / 2.0;
        it->py = mk->y0 + mk->h / 2.0;
        it->poly = mk->poly;
    }
    else {
        const sam3cl_segment *s = &r->segments[i];

        it->id = s->id;
        it->mask = s->mask;
        it->pixels = s->cells;
        memcpy(it->box, s->box, sizeof(it->box));
        it->px = s->cx;
        it->py = s->cy;
        it->poly = s->poly;
    }
}

static const char *prompt_of(const sam3cl_model *m, const sam3cl_result *r,
                             int mask)
{
    const int k = r->masks[mask].prompt;

    return k >= 0 ? sam3cl_model_prompt(m, k) : NULL;
}

/* ------------------------------------------------------------------------
 * Coordinates: source pixels to the output space. */

enum space { SP_PIXEL, SP_NATIVE, SP_WGS84 };

struct xform {
    enum space sp;
    const sam3cl_geo *geo;
    OGRCoordinateTransformationH ct;
    OGRSpatialReferenceH src, dst;
    double pix_area; /* Area of one pixel in CRS units squared. */
    int metres;      /* CRS linear unit is the metre. */
    int prec;        /* Decimals of written coordinates. */
};

static void xform_init(struct xform *t, const sam3cl_geo *geo, int wgs84,
                       int precision)
{
    memset(t, 0, sizeof(*t));
    t->geo = geo;
    t->prec = precision;
    if (!geo || !geo->has_gt)
        return;
    t->sp = SP_NATIVE;
    t->prec = 3;
    t->pix_area = fabs(geo->gt[1] * geo->gt[5] - geo->gt[2] * geo->gt[4]);
    if (geo->srs_wkt) {
        t->src = OSRNewSpatialReference(geo->srs_wkt);
        if (t->src && OSRIsProjected(t->src)) {
            char *unit = NULL;
            const double f = OSRGetLinearUnits(t->src, &unit);

            t->metres = fabs(f - 1.0) < 1e-9;
        }
        else if (t->src && OSRIsGeographic(t->src))
            t->prec = 8;
    }
    if (wgs84 && t->src) {
        t->dst = OSRNewSpatialReference(NULL);
        OSRImportFromEPSG(t->dst, 4326);
        OSRSetAxisMappingStrategy(t->src, OAMS_TRADITIONAL_GIS_ORDER);
        OSRSetAxisMappingStrategy(t->dst, OAMS_TRADITIONAL_GIS_ORDER);
        t->ct = OCTNewCoordinateTransformation(t->src, t->dst);
        if (t->ct) {
            t->sp = SP_WGS84;
            t->prec = 7;
        }
    }
}

static void xform_free(struct xform *t)
{
    if (t->ct)
        OCTDestroyCoordinateTransformation(t->ct);
    if (t->src)
        OSRDestroySpatialReference(t->src);
    if (t->dst)
        OSRDestroySpatialReference(t->dst);
}

static void to_out(const struct xform *t, double px, double py, double *x,
                   double *y)
{
    const double *g;

    if (t->sp == SP_PIXEL) {
        *x = px;
        *y = py;
        return;
    }
    g = t->geo->gt;
    *x = g[0] + px * g[1] + py * g[2];
    *y = g[3] + px * g[4] + py * g[5];
    if (t->sp == SP_WGS84)
        OCTTransform(t->ct, 1, x, y, NULL);
}

/* Area in CRS units squared of a pixel-space area; NAN without a
 * transform. */
static double area_units(const struct xform *t, double px)
{
    return t->sp == SP_PIXEL ? NAN : px * t->pix_area;
}

/* Area of an item: its polygon's, else its pixel count. */
static double item_area_px(const struct item *it)
{
    return it->poly ? polygon_area(it->poly) : (double)it->pixels;
}

/* ------------------------------------------------------------------------
 * Helpers. */

static void json_string(FILE *f, const char *s)
{
    fputc('"', f);
    for (; s && *s; s++) {
        const unsigned char c = (unsigned char)*s;

        if (c == '"' || c == '\\')
            fprintf(f, "\\%c", c);
        else if (c == '\n')
            fputs("\\n", f);
        else if (c == '\t')
            fputs("\\t", f);
        else if (c < 0x20)
            fprintf(f, "\\u%04x", c);
        else
            fputc(c, f);
    }
    fputc('"', f);
}

static void csv_string(FILE *f, const char *s)
{
    if (!strpbrk(s, ",\"\n")) {
        fputs(s, f);
        return;
    }
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"')
            fputc('"', f);
        fputc(*s, f);
    }
    fputc('"', f);
}

/* A number with at most prec decimals, trailing zeros removed (JSON). */
static void num(FILE *f, double v, int prec)
{
    char b[64];
    int n;

    if (!isfinite(v)) {
        fputs("null", f);
        return;
    }
    n = snprintf(b, sizeof(b), "%.*f", prec, v);
    if (strchr(b, '.')) {
        while (n > 0 && b[n - 1] == '0')
            b[--n] = 0;
        if (n > 0 && b[n - 1] == '.')
            b[--n] = 0;
    }
    if (!strcmp(b, "-0"))
        strcpy(b, "0");
    fputs(b, f);
}

static void point(FILE *f, const struct xform *t, double px, double py)
{
    double x, y;

    to_out(t, px, py, &x, &y);
    fputc('[', f);
    num(f, x, t->prec);
    fputc(',', f);
    num(f, y, t->prec);
    fputc(']', f);
}

/* Polygon (or multipolygon) coordinates array, GeoJSON style. */
static void poly_coords(FILE *f, const struct xform *t, const sam3cl_polygon *p,
                        int multi)
{
    int ring = 0, pt = 0;

    if (multi)
        fputc('[', f);
    for (int q = 0; q < p->nparts; q++) {
        if (q)
            fputc(',', f);
        fputc('[', f);
        for (int r = 0; r < p->part_rings[q]; r++, ring++) {
            if (r)
                fputc(',', f);
            fputc('[', f);
            for (int i = 0; i < p->ring_len[ring]; i++, pt++) {
                if (i)
                    fputc(',', f);
                point(f, t, p->xy[2 * pt], p->xy[2 * pt + 1]);
            }
            fputc(']', f);
        }
        fputc(']', f);
        if (!multi)
            break;
    }
    if (multi)
        fputc(']', f);
}

static void geometry(FILE *f, const struct xform *t, const struct item *it)
{
    if (it->poly && it->poly->nparts > 0) {
        const int multi = it->poly->nparts > 1;

        fprintf(f, "{\"type\":\"%s\",\"coordinates\":",
                multi ? "MultiPolygon" : "Polygon");
        poly_coords(f, t, it->poly, multi);
        fputc('}', f);
        return;
    }
    fputs("{\"type\":\"Polygon\",\"coordinates\":[[", f);
    {
        const double x[5] = {it->box[0], it->box[2], it->box[2], it->box[0],
                             it->box[0]};
        const double y[5] = {it->box[1], it->box[1], it->box[3], it->box[3],
                             it->box[1]};

        for (int k = 0; k < 5; k++) {
            if (k)
                fputc(',', f);
            point(f, t, x[k], y[k]);
        }
    }
    fputs("]]}", f);
}

/* Instances per prompt (counts[k] for prompt k): the masks written, each
 * counted once however many segments it was split into. */
static void prompt_counts(const sam3cl_result *r, const sam3cl_write_options *o,
                          int *counts)
{
    char *seen = calloc(r->nmasks ? r->nmasks : 1, 1);
    struct item it;

    memset(counts, 0, sizeof(int) * (r->nprompts ? r->nprompts : 1));
    for (int i = 0; seen && i < nitems(r, o); i++) {
        get_item(r, o, i, &it);
        if (r->masks[it.mask].prompt >= 0 && !seen[it.mask]) {
            seen[it.mask] = 1;
            counts[r->masks[it.mask].prompt]++;
        }
    }
    free(seen);
}

static int cmp_pixels_desc(const void *a, const void *b)
{
    const int64_t x = ((const int64_t *)a)[0], y = ((const int64_t *)b)[0];

    return x < y ? 1 : x > y ? -1 : 0;
}

/* ------------------------------------------------------------------------
 * Text. */

#define TEXT_MAX_LINES 40

static void write_text(FILE *f, const sam3cl_model *m, const sam3cl_result *r,
                       const sam3cl_geo *geo, const sam3cl_write_options *o,
                       const struct xform *t)
{
    const char *src = o->source ? o->source : "image";
    const int n = nitems(r, o), masks = use_masks(r, o);
    int64_t *order;
    struct item it;

    fprintf(f, "%s: %dx%d, SAM 3 %s, %d crop%s", src, r->width, r->height,
            r->nprompts ? "text prompts" : "automatic segmentation", r->ncrops,
            r->ncrops > 1 ? "s" : "");
    if (r->tiles_x * r->tiles_y > 1)
        fprintf(f, " (%d x %d tiles)", r->tiles_x, r->tiles_y);
    fprintf(f, ", %.1f s (", r->t_segment + r->t_clean + o->t_model);
    if (o->t_model > 0)
        fprintf(f, "model %.1f, ", o->t_model);
    fprintf(f, "segmentation %.1f, cleaning %.1f)\n", r->t_segment, r->t_clean);
    fprintf(f, "Device: %s, profile %s\n", sam3cl_ctx_device_name(m->ctx),
            sam3cl_profile_name(sam3cl_ctx_profile(m->ctx)));
    if (geo && geo->has_gt) {
        fprintf(f, "Georeferenced: pixel %.4g x %.4g", fabs(geo->gt[1]),
                fabs(geo->gt[5]));
        if (geo->epsg)
            fprintf(f, ", EPSG:%d", geo->epsg);
        else if (geo->srs_wkt)
            fprintf(f, ", CRS without EPSG code");
        fputc('\n', f);
    }

    if (r->nprompts) {
        int *cnt = calloc(r->nprompts, sizeof(int));

        int ninst = 0;

        if (cnt)
            prompt_counts(r, o, cnt);
        for (int k = 0; cnt && k < r->nprompts; k++)
            ninst += cnt[k];
        if (n == 0)
            fprintf(f, "No instance found.\n");
        else {
            fprintf(f, "Found %d instance%s:", ninst, ninst > 1 ? "s" : "");
            for (int k = 0, first = 1; cnt && k < r->nprompts; k++)
                if (cnt[k]) {
                    fprintf(f, "%s %d %s", first ? "" : ",", cnt[k],
                            sam3cl_model_prompt(m, k));
                    first = 0;
                }
            if (!masks)
                fprintf(f, " (%d segment%s)", n, n > 1 ? "s" : "");
            fputc('\n', f);
        }
        free(cnt);
    }
    else if (masks)
        fprintf(f, "%d masks\n", r->nmasks);
    else
        fprintf(f, "%d masks, %d segments after cleaning\n", r->nmasks,
                r->nsegments);

    /* The largest items first, at most TEXT_MAX_LINES of them. */
    order = malloc(sizeof(int64_t) * 2 * (n ? n : 1));
    for (int i = 0; order && i < n; i++) {
        get_item(r, o, i, &it);
        order[2 * i] = it.pixels;
        order[2 * i + 1] = i;
    }
    if (order)
        qsort(order, n, 2 * sizeof(int64_t), cmp_pixels_desc);
    for (int j = 0; order && j < n && j < TEXT_MAX_LINES; j++) {
        const sam3cl_mask *mk;
        const char *pr;

        get_item(r, o, (int)order[2 * j + 1], &it);
        mk = &r->masks[it.mask];
        pr = prompt_of(m, r, it.mask);
        fprintf(f, "  %4d ", it.id);
        if (!masks)
            fprintf(f, "mask %-4d ", it.mask + 1);
        if (pr)
            fprintf(f, "%-16s score %.2f", pr, mk->score);
        else
            fprintf(f, "iou %.2f stability %.2f", mk->score, mk->stability);
        fprintf(f, "  %lld px", (long long)it.pixels);
        if (t->metres)
            fprintf(f, " (%.1f m2)", area_units(t, item_area_px(&it)));
        fprintf(f, "  box (%.0f, %.0f)-(%.0f, %.0f)", it.box[0], it.box[1],
                it.box[2], it.box[3]);
        if (t->sp != SP_PIXEL) {
            double x, y;

            to_out(t, it.px, it.py, &x, &y);
            if (t->sp == SP_WGS84)
                fprintf(f, "  at lon %.6f lat %.6f", x, y);
            else
                fprintf(f, "  at %.2f %.2f", x, y);
        }
        fputc('\n', f);
    }
    if (n > TEXT_MAX_LINES)
        fprintf(f,
                "  ... and %d smaller %s (all of them with -f json, "
                "geojson or csv)\n",
                n - TEXT_MAX_LINES, masks ? "masks" : "segments");
    free(order);
    if (o->raster_out)
        fprintf(f, "Raster written: %s\n", o->raster_out);
    if (o->vector_out)
        fprintf(f, "Vector written: %s\n", o->vector_out);
}

/* ------------------------------------------------------------------------
 * JSON. */

static void json_item_body(FILE *f, const sam3cl_model *m,
                           const sam3cl_result *r,
                           const sam3cl_write_options *o, const struct item *it,
                           const struct xform *t, const struct xform *pix)
{
    const sam3cl_mask *mk = &r->masks[it->mask];
    const char *pr = prompt_of(m, r, it->mask);

    fprintf(f, "\"id\":%d", it->id);
    if (!use_masks(r, o))
        fprintf(f, ",\"mask\":%d", it->mask + 1);
    if (pr) {
        fputs(",\"prompt\":", f);
        json_string(f, pr);
        fputs(",\"score\":", f);
        num(f, mk->score, 4);
    }
    else {
        fputs(",\"predicted_iou\":", f);
        num(f, mk->score, 4);
        fputs(",\"stability\":", f);
        num(f, mk->stability, 4);
    }
    fprintf(f, ",\"pixels\":%lld", (long long)it->pixels);
    if (t->sp != SP_PIXEL) {
        fprintf(f, ",\"area_%s\":", t->metres ? "m2" : "crs_units2");
        num(f, area_units(t, item_area_px(it)), 3);
    }
    fputs(",\"box\":[", f);
    for (int k = 0; k < 4; k++) {
        if (k)
            fputc(',', f);
        num(f, it->box[k], pix->prec);
    }
    fputs("],\"point_px\":", f);
    point(f, pix, it->px, it->py);
    if (t->sp != SP_PIXEL) {
        fputs(",\"point\":", f);
        point(f, t, it->px, it->py);
    }
}

static void write_json(FILE *f, const sam3cl_model *m, const sam3cl_result *r,
                       const sam3cl_geo *geo, const sam3cl_write_options *o,
                       const struct xform *t)
{
    struct xform pix;
    struct item it;
    const int n = nitems(r, o);

    memset(&pix, 0, sizeof(pix));
    pix.prec = o->precision;
    fputs("{\"source\":", f);
    json_string(f, o->source ? o->source : "");
    fprintf(f, ",\"width\":%d,\"height\":%d,\"mode\":", r->width, r->height);
    json_string(f, r->nprompts ? "text" : "automatic");
    if (r->nprompts) {
        fputs(",\"prompts\":[", f);
        for (int k = 0; k < r->nprompts; k++) {
            if (k)
                fputc(',', f);
            json_string(f, sam3cl_model_prompt(m, k));
        }
        fputc(']', f);
    }
    fputs(",\"model\":\"SAM 3\",\"checkpoint\":", f);
    json_string(f, sam3cl_model_checkpoint(m));
    fprintf(f, ",\"library\":\"libsam3cl %s\",\"device\":", sam3cl_version());
    json_string(f, sam3cl_ctx_device_name(m->ctx));
    fputs(",\"profile\":", f);
    json_string(f, sam3cl_profile_name(sam3cl_ctx_profile(m->ctx)));
    fputs(",\"timing_s\":{", f);
    if (o->t_model > 0) {
        fputs("\"model\":", f);
        num(f, o->t_model, 2);
        fputc(',', f);
    }
    fputs("\"segmentation\":", f);
    num(f, r->t_segment, 2);
    fputs(",\"cleaning\":", f);
    num(f, r->t_clean, 2);
    fprintf(f, "},\"crops\":%d,\"tiles\":[%d,%d]", r->ncrops, r->tiles_x,
            r->tiles_y);
    fputs(",\"coordinates\":", f);
    json_string(f, t->sp == SP_WGS84 ? "EPSG:4326 lon/lat"
                   : t->sp == SP_NATIVE
                       ? "raster CRS"
                       : "pixels (x right, y down, origin at the "
                         "top-left image corner)");
    if (geo && geo->has_gt) {
        fputs(",\"geotransform\":[", f);
        for (int k = 0; k < 6; k++) {
            if (k)
                fputc(',', f);
            fprintf(f, "%.12g", geo->gt[k]);
        }
        fputc(']', f);
        if (geo->epsg)
            fprintf(f, ",\"epsg\":%d", geo->epsg);
    }
    if (o->raster_out) {
        fputs(",\"raster\":", f);
        json_string(f, o->raster_out);
    }
    if (o->vector_out) {
        fputs(",\"vector\":", f);
        json_string(f, o->vector_out);
    }
    fprintf(f, ",\"masks\":%d", r->nmasks);
    if (r->segments)
        fprintf(f, ",\"segments\":%d", r->nsegments);
    if (r->nprompts) {
        int *cnt = calloc(r->nprompts, sizeof(int));

        if (cnt) {
            prompt_counts(r, o, cnt);
            fputs(",\"counts\":{", f);
            for (int k = 0, first = 1; k < r->nprompts; k++) {
                if (!first)
                    fputc(',', f);
                first = 0;
                json_string(f, sam3cl_model_prompt(m, k));
                fprintf(f, ":%d", cnt[k]);
            }
            fputc('}', f);
            free(cnt);
        }
    }
    fputs(",\"layer\":", f);
    json_string(f, use_masks(r, o) ? "masks" : "segments");
    fputs(",\"objects\":[", f);
    for (int i = 0; i < n; i++) {
        get_item(r, o, i, &it);
        fputs(i ? ",\n{" : "\n{", f);
        json_item_body(f, m, r, o, &it, t, &pix);
        if (it.poly && (o->pixel_coords || t->sp == SP_PIXEL)) {
            fputs(",\"polygon_px\":", f);
            poly_coords(f, &pix, it.poly, 1);
        }
        if (it.poly && t->sp != SP_PIXEL) {
            fputs(",\"polygon\":", f);
            poly_coords(f, t, it.poly, 1);
        }
        fputc('}', f);
    }
    fputs("]}\n", f);
}

/* ------------------------------------------------------------------------
 * GeoJSON. */

static void write_geojson(FILE *f, const sam3cl_model *m,
                          const sam3cl_result *r, const sam3cl_geo *geo,
                          const sam3cl_write_options *o, const struct xform *t)
{
    struct xform pix;
    struct item it;

    memset(&pix, 0, sizeof(pix));
    pix.prec = o->precision;
    fputs("{\"type\":\"FeatureCollection\"", f);
    if (t->sp == SP_NATIVE && geo && geo->epsg)
        fprintf(f,
                ",\"crs\":{\"type\":\"name\",\"properties\":{\"name\":"
                "\"urn:ogc:def:crs:EPSG::%d\"}}",
                geo->epsg);
    fputs(",\"features\":[", f);
    for (int i = 0; i < nitems(r, o); i++) {
        get_item(r, o, i, &it);
        fputs(i ? ",\n" : "\n", f);
        fputs("{\"type\":\"Feature\",\"geometry\":", f);
        geometry(f, t, &it);
        fputs(",\"properties\":{", f);
        json_item_body(f, m, r, o, &it, t, &pix);
        if (o->source) {
            fputs(",\"source\":", f);
            json_string(f, o->source);
        }
        fputs("}}", f);
    }
    fputs("\n]}\n", f);
}

/* ------------------------------------------------------------------------
 * CSV. */

static void write_csv(FILE *f, const sam3cl_model *m, const sam3cl_result *r,
                      const sam3cl_write_options *o, const struct xform *t)
{
    const int geo = t->sp != SP_PIXEL, masks = use_masks(r, o);
    struct item it;

    fprintf(f, "id%s,%s,pixels,x1,y1,x2,y2,px,py", masks ? "" : ",mask",
            r->nprompts ? "prompt,score" : "predicted_iou,stability");
    if (geo)
        fprintf(f, ",%s,%s,%s", t->metres ? "area_m2" : "area_crs_units2",
                t->sp == SP_WGS84 ? "lon" : "x_crs",
                t->sp == SP_WGS84 ? "lat" : "y_crs");
    fputc('\n', f);
    for (int i = 0; i < nitems(r, o); i++) {
        const sam3cl_mask *mk;
        const char *pr;

        get_item(r, o, i, &it);
        mk = &r->masks[it.mask];
        pr = prompt_of(m, r, it.mask);
        fprintf(f, "%d", it.id);
        if (!masks)
            fprintf(f, ",%d", it.mask + 1);
        fputc(',', f);
        if (pr) {
            csv_string(f, pr);
            fprintf(f, ",%.4f", mk->score);
        }
        else
            fprintf(f, "%.4f,%.4f", mk->score, mk->stability);
        fprintf(f, ",%lld,%.0f,%.0f,%.0f,%.0f,%.*f,%.*f", (long long)it.pixels,
                it.box[0], it.box[1], it.box[2], it.box[3], o->precision, it.px,
                o->precision, it.py);
        if (geo) {
            double x, y;

            to_out(t, it.px, it.py, &x, &y);
            fprintf(f, ",%.3f", area_units(t, item_area_px(&it)));
            fprintf(f, t->sp == SP_WGS84 ? ",%.7f,%.7f" : ",%.3f,%.3f", x, y);
        }
        fputc('\n', f);
    }
}

int sam3cl_write(FILE *f, sam3cl_format fmt, const sam3cl_model *m,
                 const sam3cl_result *r, const sam3cl_geo *geo,
                 const sam3cl_write_options *o)
{
    sam3cl_write_options def;
    struct xform t;
    int rc = 0;

    if (!o) {
        sam3cl_write_options_default(&def);
        o = &def;
    }
    xform_init(&t, geo, fmt == SAM3CL_FMT_TEXT || o->wgs84, o->precision);
    switch (fmt) {
    case SAM3CL_FMT_TEXT:
        write_text(f, m, r, geo, o, &t);
        break;
    case SAM3CL_FMT_JSON:
        write_json(f, m, r, geo, o, &t);
        break;
    case SAM3CL_FMT_GEOJSON:
        write_geojson(f, m, r, geo, o, &t);
        break;
    case SAM3CL_FMT_CSV:
        write_csv(f, m, r, o, &t);
        break;
    default:
        rc = -1;
    }
    xform_free(&t);
    return rc < 0 || ferror(f) ? -1 : 0;
}

/* ------------------------------------------------------------------------
 * GIS vector files. */

/* The OGR driver that creates vector files with this extension. */
static GDALDriverH vector_driver(const char *path)
{
    const char *e = strrchr(path, '.');

    if (!e || strchr(e, '/'))
        return NULL;
    e++;
    if (!strcasecmp(e, "json"))
        e = "geojson";
    for (int i = 0; i < GDALGetDriverCount(); i++) {
        GDALDriverH d = GDALGetDriver(i);
        const char *ext = GDALGetMetadataItem(d, GDAL_DMD_EXTENSIONS, NULL);
        char **list;
        int hit = 0;

        if (!ext || !GDALGetMetadataItem(d, GDAL_DCAP_VECTOR, NULL) ||
            !GDALGetMetadataItem(d, GDAL_DCAP_CREATE, NULL))
            continue;
        list = CSLTokenizeString2(ext, " ", 0);
        for (int k = 0; list && list[k]; k++)
            if (!strcasecmp(list[k], e))
                hit = 1;
        CSLDestroy(list);
        if (hit)
            return d;
    }
    return NULL;
}

/* An OGR polygon in the raster CRS (pixel coordinates without a
 * transform). */
static OGRGeometryH ogr_polygon(const struct item *it, const sam3cl_geo *geo)
{
    OGRGeometryH mp = OGR_G_CreateGeometry(wkbMultiPolygon);
    const double *g = geo && geo->has_gt ? geo->gt : NULL;
    int ring = 0, pt = 0;

#define MAP(px, py, X, Y)                                                      \
    do {                                                                       \
        X = g ? g[0] + (px) * g[1] + (py) * g[2] : (px);                       \
        Y = g ? g[3] + (px) * g[4] + (py) * g[5] : (py);                       \
    } while (0)

    if (!it->poly) {
        OGRGeometryH poly = OGR_G_CreateGeometry(wkbPolygon);
        OGRGeometryH lr = OGR_G_CreateGeometry(wkbLinearRing);
        const double x[5] = {it->box[0], it->box[2], it->box[2], it->box[0],
                             it->box[0]};
        const double y[5] = {it->box[1], it->box[1], it->box[3], it->box[3],
                             it->box[1]};

        for (int k = 0; k < 5; k++) {
            double X, Y;

            MAP(x[k], y[k], X, Y);
            OGR_G_AddPoint_2D(lr, X, Y);
        }
        OGR_G_AddGeometryDirectly(poly, lr);
        OGR_G_AddGeometryDirectly(mp, poly);
        return mp;
    }
    for (int q = 0; q < it->poly->nparts; q++) {
        OGRGeometryH poly = OGR_G_CreateGeometry(wkbPolygon);

        for (int r = 0; r < it->poly->part_rings[q]; r++, ring++) {
            OGRGeometryH lr = OGR_G_CreateGeometry(wkbLinearRing);

            for (int i = 0; i < it->poly->ring_len[ring]; i++, pt++) {
                double X, Y;

                MAP(it->poly->xy[2 * pt], it->poly->xy[2 * pt + 1], X, Y);
                OGR_G_AddPoint_2D(lr, X, Y);
            }
            OGR_G_AddGeometryDirectly(poly, lr);
        }
        OGR_G_AddGeometryDirectly(mp, poly);
    }
#undef MAP
    return mp;
}

int sam3cl_write_vector(const char *path, const sam3cl_model *m,
                        const sam3cl_result *r, const sam3cl_geo *geo,
                        const sam3cl_write_options *o, char *err, size_t errlen)
{
    sam3cl_write_options def;
    int masks;
    GDALDriverH drv;
    GDALDatasetH ds;
    OGRSpatialReferenceH srs = NULL;
    OGRLayerH layer;
    OGRFeatureDefnH defn;
    VSIStatBufL st;
    struct item it;
    struct xform t;
    char **lopts = NULL;
    int rc = -1;

    if (!o) {
        sam3cl_write_options_default(&def);
        o = &def;
    }
    masks = use_masks(r, o);
    GDALAllRegister();
    drv = vector_driver(path);
    if (!drv) {
        ctx_err(err, errlen,
                "%s: no GDAL vector driver writes this extension (use .gpkg, "
                ".shp, .fgb, .geojson, .sqlite, .kml, ...)",
                path);
        return -1;
    }
    /* Replace an existing file, as the other outputs do. */
    if (VSIStatL(path, &st) == 0) {
        CPLPushErrorHandler(CPLQuietErrorHandler);
        if (GDALDeleteDataset(drv, path) != CE_None)
            VSIUnlink(path);
        CPLPopErrorHandler();
    }
    CPLPushErrorHandler(CPLQuietErrorHandler);
    ds = GDALCreate(drv, path, 0, 0, 0, GDT_Unknown, NULL);
    CPLPopErrorHandler();
    if (!ds) {
        ctx_err(err, errlen, "cannot create %s: %s", path,
                CPLGetLastErrorMsg());
        return -1;
    }
    if (geo && geo->has_gt && geo->srs_wkt) {
        srs = OSRNewSpatialReference(geo->srs_wkt);
        if (srs)
            OSRSetAxisMappingStrategy(srs, OAMS_TRADITIONAL_GIS_ORDER);
    }
    if (!strcmp(GDALGetDriverShortName(drv), "GPKG") ||
        !strcmp(GDALGetDriverShortName(drv), "SQLite"))
        lopts = CSLSetNameValue(lopts, "SPATIAL_INDEX", "YES");
    CPLPushErrorHandler(CPLQuietErrorHandler);
    layer = GDALDatasetCreateLayer(ds, masks ? "masks" : "segments", srs,
                                   wkbMultiPolygon, lopts);
    CPLPopErrorHandler();
    CSLDestroy(lopts);
    if (!layer) {
        ctx_err(err, errlen, "%s: cannot create a layer: %s", path,
                CPLGetLastErrorMsg());
        goto done;
    }
    {
        struct {
            const char *name;
            OGRFieldType type;
            int on;
        } fields[] = {{"id", OFTInteger, 1},
                      {"mask", OFTInteger, !masks},
                      {"prompt", OFTString, r->nprompts > 0},
                      {"score", OFTReal, 1},
                      {"stability", OFTReal, r->nprompts == 0},
                      {"pixels", OFTInteger64, 1},
                      {"area", OFTReal, 1}};

        for (size_t k = 0; k < sizeof(fields) / sizeof(fields[0]); k++) {
            OGRFieldDefnH fd;

            if (!fields[k].on)
                continue;
            fd = OGR_Fld_Create(fields[k].name, fields[k].type);
            if (fields[k].type == OFTString)
                OGR_Fld_SetWidth(fd, 255);
            if (OGR_L_CreateField(layer, fd, TRUE) != OGRERR_NONE) {
                OGR_Fld_Destroy(fd);
                ctx_err(err, errlen, "%s: cannot create field %s", path,
                        fields[k].name);
                goto done;
            }
            OGR_Fld_Destroy(fd);
        }
    }
    xform_init(&t, geo, 0, 3);
    defn = OGR_L_GetLayerDefn(layer);
    if (OGR_L_StartTransaction(layer) != OGRERR_NONE)
        sc_debug(1, "%s: no transaction support", path);
    for (int i = 0; i < nitems(r, o); i++) {
        OGRFeatureH f = OGR_F_Create(defn);
        const sam3cl_mask *mk;
        const char *pr;
        int fi;

        get_item(r, o, i, &it);
        mk = &r->masks[it.mask];
        pr = prompt_of(m, r, it.mask);
        OGR_F_SetFieldInteger(f, OGR_F_GetFieldIndex(f, "id"), it.id);
        if ((fi = OGR_F_GetFieldIndex(f, "mask")) >= 0)
            OGR_F_SetFieldInteger(f, fi, it.mask + 1);
        if ((fi = OGR_F_GetFieldIndex(f, "prompt")) >= 0 && pr)
            OGR_F_SetFieldString(f, fi, pr);
        OGR_F_SetFieldDouble(f, OGR_F_GetFieldIndex(f, "score"), mk->score);
        if ((fi = OGR_F_GetFieldIndex(f, "stability")) >= 0)
            OGR_F_SetFieldDouble(f, fi, mk->stability);
        OGR_F_SetFieldInteger64(f, OGR_F_GetFieldIndex(f, "pixels"), it.pixels);
        OGR_F_SetFieldDouble(f, OGR_F_GetFieldIndex(f, "area"),
                             t.sp == SP_PIXEL
                                 ? item_area_px(&it)
                                 : area_units(&t, item_area_px(&it)));
        OGR_F_SetGeometryDirectly(f, ogr_polygon(&it, geo));
        if (OGR_L_CreateFeature(layer, f) != OGRERR_NONE) {
            OGR_F_Destroy(f);
            if (OGR_L_RollbackTransaction(layer) != OGRERR_NONE)
                sc_debug(1, "%s: rollback failed", path);
            xform_free(&t);
            ctx_err(err, errlen, "%s: writing feature %d failed: %s", path,
                    it.id, CPLGetLastErrorMsg());
            goto done;
        }
        OGR_F_Destroy(f);
    }
    xform_free(&t);
    if (OGR_L_CommitTransaction(layer) != OGRERR_NONE &&
        CPLGetLastErrorType() >= CE_Failure) {
        ctx_err(err, errlen, "%s: writing failed: %s", path,
                CPLGetLastErrorMsg());
        goto done;
    }
    rc = 0;
done:
    if (srs)
        OSRDestroySpatialReference(srs);
    GDALClose(ds);
    return rc;
}

/* ------------------------------------------------------------------------
 * Rasters and images. */

static const char *raster_driver(const char *path)
{
    const char *e = strrchr(path, '.');

    if (!e)
        return "GTiff";
    e++;
    if (!strcasecmp(e, "png"))
        return "PNG";
    if (!strcasecmp(e, "jpg") || !strcasecmp(e, "jpeg"))
        return "JPEG";
    if (!strcasecmp(e, "webp"))
        return "WEBP";
    return "GTiff";
}

/* Copy an in-memory dataset to path with the driver of its extension. */
static int save_mem(GDALDatasetH mem, const char *path, char *err,
                    size_t errlen)
{
    const char *dn = raster_driver(path);
    GDALDriverH drv = GDALGetDriverByName(dn);
    char **opts = NULL;
    GDALDatasetH out;

    if (!drv) {
        ctx_err(err, errlen, "GDAL driver %s is not available", dn);
        return -1;
    }
    if (!strcmp(dn, "GTiff")) {
        opts = CSLSetNameValue(opts, "COMPRESS", "DEFLATE");
        opts = CSLSetNameValue(opts, "TILED", "YES");
    }
    else if (!strcmp(dn, "JPEG"))
        opts = CSLSetNameValue(opts, "QUALITY", "90");
    CPLPushErrorHandler(CPLQuietErrorHandler);
    out = GDALCreateCopy(drv, path, mem, FALSE, opts, NULL, NULL);
    CPLPopErrorHandler();
    CSLDestroy(opts);
    if (!out) {
        ctx_err(err, errlen, "writing %s: %s", path, CPLGetLastErrorMsg());
        return -1;
    }
    GDALClose(out);
    return 0;
}

static GDALDatasetH mem_create(int w, int h, int nb, GDALDataType t,
                               const sam3cl_geo *geo)
{
    GDALDriverH md = GDALGetDriverByName("MEM");
    GDALDatasetH ds = md ? GDALCreate(md, "", w, h, nb, t, NULL) : NULL;

    if (ds && geo && geo->has_gt) {
        GDALSetGeoTransform(ds, (double *)geo->gt);
        if (geo->srs_wkt)
            GDALSetProjection(ds, geo->srs_wkt);
    }
    return ds;
}

int sam3cl_write_raster(const char *path, const sam3cl_result *r,
                        const sam3cl_geo *geo, char *err, size_t errlen)
{
    const int png = !strcmp(raster_driver(path), "PNG");
    const GDALDataType t = png ? GDT_UInt16 : GDT_UInt32;
    GDALDatasetH ds;
    GDALRasterBandH b;
    int rc;

    if (!r->labels) {
        ctx_err(err, errlen, "no segments were built (segments disabled)");
        return -1;
    }
    if (strcmp(raster_driver(path), "GTiff") && !png) {
        ctx_err(err, errlen,
                "%s: the label raster is written as GeoTIFF "
                "(.tif) or 16-bit PNG (.png)",
                path);
        return -1;
    }
    if (png && r->nsegments > 65535) {
        ctx_err(err, errlen, "%d segments do not fit in a 16-bit PNG; use .tif",
                r->nsegments);
        return -1;
    }
    GDALAllRegister();
    ds = mem_create(r->width, r->height, 1, t, geo);
    if (!ds) {
        ctx_err(err, errlen, "GDAL MEM driver unavailable");
        return -1;
    }
    b = GDALGetRasterBand(ds, 1);
    /* Labels are non-negative: the Int32 buffer reads as UInt32. */
    if (GDALRasterIO(b, GF_Write, 0, 0, r->width, r->height, r->labels,
                     r->width, r->height, GDT_Int32, 0, 0) != CE_None) {
        ctx_err(err, errlen, "in-memory raster write failed: %s",
                CPLGetLastErrorMsg());
        GDALClose(ds);
        return -1;
    }
    GDALSetRasterNoDataValue(b, 0);
    GDALSetDescription(b, "segment");
    GDALSetMetadataItem(ds, "SAM3CL_VERSION", SAM3CL_VERSION, NULL);
    rc = save_mem(ds, path, err, errlen);
    GDALClose(ds);
    return rc;
}

struct canvas {
    uint8_t *p;
    int w, h;
};

static void put(struct canvas *c, int x, int y, const uint8_t *rgb, float a)
{
    uint8_t *q;

    if (x < 0 || y < 0 || x >= c->w || y >= c->h)
        return;
    q = c->p + ((size_t)y * c->w + x) * 3;
    for (int i = 0; i < 3; i++)
        q[i] = (uint8_t)(q[i] * (1 - a) + rgb[i] * a + 0.5f);
}

/* A saturated colour per id, spread around the hue circle by the golden
 * ratio so that neighbours differ. */
static void id_color(int id, uint8_t *rgb)
{
    const double h = fmod(id * 0.618033988749895, 1.0) * 6.0;
    const double s = 0.75, v = 0.95, f = h - floor(h);
    const double p = v * (1 - s), q = v * (1 - s * f),
                 t = v * (1 - s * (1 - f));
    double r, g, b;

    switch ((int)h) {
    case 0:
        r = v, g = t, b = p;
        break;
    case 1:
        r = q, g = v, b = p;
        break;
    case 2:
        r = p, g = v, b = t;
        break;
    case 3:
        r = p, g = q, b = v;
        break;
    case 4:
        r = t, g = p, b = v;
        break;
    default:
        r = v, g = p, b = q;
    }
    rgb[0] = (uint8_t)(r * 255 + 0.5);
    rgb[1] = (uint8_t)(g * 255 + 0.5);
    rgb[2] = (uint8_t)(b * 255 + 0.5);
}

/* Text with a filled background, scaled sc times, centred on (x, y). */
static void text(struct canvas *c, int x, int y, const char *s, int sc,
                 const uint8_t *bg)
{
    const int n = (int)strlen(s);
    const uint8_t white[3] = {255, 255, 255}, black[3] = {0, 0, 0};
    const int lum = bg[0] * 299 + bg[1] * 587 + bg[2] * 114;
    const uint8_t *fg = lum > 150000 ? black : white;

    x -= (n * FONT_W * sc + 2) / 2;
    y -= (FONT_H * sc + 2) / 2;
    /* Keep the label inside the image. */
    if (x + n * FONT_W * sc + 2 > c->w)
        x = c->w - (n * FONT_W * sc + 2);
    if (y + FONT_H * sc + 2 > c->h)
        y = c->h - (FONT_H * sc + 2);
    x = x < 0 ? 0 : x;
    y = y < 0 ? 0 : y;
    for (int yy = 0; yy < FONT_H * sc + 2; yy++)
        for (int xx = 0; xx < n * FONT_W * sc + 2; xx++)
            put(c, x + xx, y + yy, bg, 1.0f);
    for (int i = 0; i < n; i++) {
        const unsigned char ch = (unsigned char)s[i];
        const unsigned char *g =
            ch >= 32 && ch < 127 ? font6x13[ch - 32] : font6x13[0];

        for (int row = 0; row < FONT_H; row++)
            for (int col = 0; col < FONT_W; col++)
                if (g[row] >> (5 - col) & 1)
                    for (int a = 0; a < sc; a++)
                        for (int b = 0; b < sc; b++)
                            put(c, x + 1 + (i * FONT_W + col) * sc + b,
                                y + 1 + row * sc + a, fg, 1.0f);
    }
}

int sam3cl_write_annotated(const char *path, const sam3cl_model *m,
                           const sam3cl_result *r, const sam3cl_image *img,
                           const sam3cl_geo *geo, int masks, char *err,
                           size_t errlen)
{
    const int w = img->width, h = img->height;
    const int lw = (w + h) / 1500 + 1;
    const int sc = (w + h) >= 2000 ? (w + h) / 1000 : 1;
    const uint8_t edge[3] = {255, 255, 255};
    struct canvas cv;
    int32_t *lab;
    GDALDatasetH ds;
    int rc;

    masks = masks || !r->labels;
    GDALAllRegister();
    cv.w = w;
    cv.h = h;
    cv.p = malloc((size_t)w * h * 3);
    lab = masks ? calloc((size_t)w * h, sizeof(int32_t)) : r->labels;
    if (!cv.p || !lab) {
        free(cv.p);
        if (masks)
            free(lab);
        ctx_err(err, errlen, "out of memory");
        return -1;
    }
    for (int y = 0; y < h; y++)
        memcpy(cv.p + (size_t)y * w * 3, img->data + (size_t)y * img->stride,
               (size_t)w * 3);
    if (masks) {
        /* Largest first, so that smaller masks stay visible on top. */
        int64_t *order = malloc(sizeof(int64_t) * 2 * (r->nmasks + 1));

        for (int i = 0; order && i < r->nmasks; i++) {
            order[2 * i] = r->masks[i].area_px;
            order[2 * i + 1] = i;
        }
        if (order)
            qsort(order, r->nmasks, 2 * sizeof(int64_t), cmp_pixels_desc);
        for (int j = 0; order && j < r->nmasks; j++) {
            const int i = (int)order[2 * j + 1];
            const sam3cl_mask *mk = &r->masks[i];

            for (int y = 0; y < mk->h; y++)
                for (int x = 0; x < mk->w; x++)
                    if (mk->bitmap[(size_t)y * mk->w + x])
                        lab[(size_t)(mk->y0 + y) * w + mk->x0 + x] = i + 1;
        }
        free(order);
    }
    /* Colour fill and outlines where the label changes. */
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const int32_t k = lab[(size_t)y * w + x];
            uint8_t col[3];
            int border = 0;

            for (int d = 1; d <= lw && !border; d++)
                border = (x + d < w && lab[(size_t)y * w + x + d] != k) ||
                         (y + d < h && lab[(size_t)(y + d) * w + x] != k) ||
                         (x >= d && lab[(size_t)y * w + x - d] != k) ||
                         (y >= d && lab[(size_t)(y - d) * w + x] != k);
            if (k > 0) {
                id_color(k, col);
                put(&cv, x, y, col, 0.45f);
            }
            if (border)
                put(&cv, x, y, edge, 0.9f);
        }
    /* Labels of text-prompt instances, on the largest segment of each. */
    if (r->nprompts) {
        const int n = masks ? r->nmasks : r->nsegments;
        int *best = masks ? NULL : malloc(sizeof(int) * (r->nmasks + 1));

        for (int i = 0; best && i < r->nmasks; i++)
            best[i] = -1;
        for (int i = 0; best && i < n; i++) {
            const int k = r->segments[i].mask;

            if (best[k] < 0 ||
                r->segments[i].cells > r->segments[best[k]].cells)
                best[k] = i;
        }
        for (int i = 0; i < n; i++) {
            if (!masks && (!best || best[r->segments[i].mask] != i))
                continue;
            const int mi = masks ? i : r->segments[i].mask;
            const sam3cl_mask *mk = &r->masks[mi];
            const double px = masks ? mk->x0 + mk->w / 2.0 : r->segments[i].cx;
            const double py = masks ? mk->y0 + mk->h / 2.0 : r->segments[i].cy;
            char s[96];
            uint8_t col[3];

            id_color(masks ? i + 1 : r->segments[i].id, col);
            snprintf(s, sizeof(s), "%s %.2f",
                     sam3cl_model_prompt(m, mk->prompt), mk->score);
            text(&cv, (int)px, (int)py, s, sc, col);
        }
        free(best);
    }
    if (masks)
        free(lab);

    ds = mem_create(w, h, 3, GDT_Byte, geo);
    if (!ds) {
        free(cv.p);
        ctx_err(err, errlen, "GDAL MEM driver unavailable");
        return -1;
    }
    if (GDALDatasetRasterIO(ds, GF_Write, 0, 0, w, h, cv.p, w, h, GDT_Byte, 3,
                            NULL, 3, (GSpacing)w * 3, 1) != CE_None) {
        ctx_err(err, errlen, "in-memory raster write failed: %s",
                CPLGetLastErrorMsg());
        GDALClose(ds);
        free(cv.p);
        return -1;
    }
    for (int i = 1; i <= 3; i++)
        GDALSetRasterColorInterpretation(
            GDALGetRasterBand(ds, i), (GDALColorInterp)(GCI_RedBand + i - 1));
    rc = save_mem(ds, path, err, errlen);
    GDALClose(ds);
    free(cv.p);
    return rc;
}
