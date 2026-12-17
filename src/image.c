/*
 * MODULE:     libsam3cl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Image input through GDAL (any raster format, band choice,
 *             exact percentile stretch of non-8-bit data, validity from
 *             nodata, mask and alpha bands, EXIF orientation,
 *             georeferencing) and the SAM 3 encoder preprocessing.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <cpl_conv.h>
#include <gdal.h>
#include <ogr_srs_api.h>

#include "internal.h"

/* Sam3Processor: mean and std 0.5 on [0, 1] intensities. */
static const float pixel_mean[3] = {0.5f, 0.5f, 0.5f};
static const float pixel_std[3] = {0.5f, 0.5f, 0.5f};

#define NBINS 65536

void sam3cl_read_options_default(sam3cl_read_options *o)
{
    memset(o, 0, sizeof(*o));
    o->pct_low = 2.0;
    o->pct_high = 98.0;
}

void sam3cl_image_free(sam3cl_image *img)
{
    if (img && img->owned) {
        free(img->data);
        free(img->valid);
    }
    if (img)
        memset(img, 0, sizeof(*img));
}

void sam3cl_geo_free(sam3cl_geo *geo)
{
    if (!geo)
        return;
    CPLFree(geo->srs_wkt);
    memset(geo, 0, sizeof(*geo));
}

int sam3cl_image_from_pixels(sam3cl_image *img, const uint8_t *data, int width,
                             int height, int stride, sam3cl_pixfmt fmt)
{
    const int cn = fmt == SAM3CL_PIX_GRAY                           ? 1
                   : fmt == SAM3CL_PIX_RGB || fmt == SAM3CL_PIX_BGR ? 3
                                                                    : 4;
    int any_invalid = 0;

    memset(img, 0, sizeof(*img));
    if (width <= 0 || height <= 0 || !data)
        return -1;
    if (stride <= 0)
        stride = width * cn;
    img->data = malloc((size_t)width * height * 3);
    img->valid = cn == 4 ? malloc((size_t)width * height) : NULL;
    if (!img->data || (cn == 4 && !img->valid)) {
        free(img->data);
        free(img->valid);
        img->data = img->valid = NULL;
        return -1;
    }
    img->width = width;
    img->height = height;
    img->stride = width * 3;
    img->owned = 1;
    for (int y = 0; y < height; y++) {
        const uint8_t *s = data + (size_t)y * stride;
        uint8_t *d = img->data + (size_t)y * img->stride;

        for (int x = 0; x < width; x++, s += cn, d += 3) {
            if (cn == 1)
                d[0] = d[1] = d[2] = s[0];
            else if (fmt == SAM3CL_PIX_BGR || fmt == SAM3CL_PIX_BGRA) {
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
            }
            else {
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
            }
            if (cn == 4) {
                img->valid[(size_t)y * width + x] = s[3] != 0;
                any_invalid |= s[3] == 0;
            }
        }
    }
    if (img->valid && !any_invalid) {
        free(img->valid);
        img->valid = NULL;
    }
    return 0;
}

/* Apply an EXIF orientation (2..8) to an image and its validity mask, as
 * image viewers do. */
static uint8_t *orient(const uint8_t *src, int w, int h, int cn, int o)
{
    const int nw = o >= 5 ? h : w, nh = o >= 5 ? w : h;
    uint8_t *d = malloc((size_t)nw * nh * cn);

    if (!d)
        return NULL;
    for (int y = 0; y < nh; y++)
        for (int x = 0; x < nw; x++) {
            int sx, sy;

            switch (o) {
            case 2:
                sx = w - 1 - x;
                sy = y;
                break;
            case 3:
                sx = w - 1 - x;
                sy = h - 1 - y;
                break;
            case 4:
                sx = x;
                sy = h - 1 - y;
                break;
            case 5:
                sx = y;
                sy = x;
                break;
            case 6:
                sx = y;
                sy = h - 1 - x;
                break;
            case 7:
                sx = w - 1 - y;
                sy = h - 1 - x;
                break;
            default:
                sx = w - 1 - y;
                sy = x;
                break;
            }
            memcpy(d + ((size_t)y * nw + x) * cn,
                   src + ((size_t)sy * w + sx) * cn, cn);
        }
    return d;
}

static int apply_orientation(sam3cl_image *img, int o)
{
    uint8_t *d, *v = NULL;

    if (o < 2 || o > 8)
        return 0;
    d = orient(img->data, img->width, img->height, 3, o);
    if (img->valid)
        v = orient(img->valid, img->width, img->height, 1, o);
    if (!d || (img->valid && !v)) {
        free(d);
        free(v);
        return -1;
    }
    free(img->data);
    free(img->valid);
    img->data = d;
    img->valid = v;
    if (o >= 5) {
        const int t = img->width;

        img->width = img->height;
        img->height = t;
    }
    img->stride = img->width * 3;
    return 0;
}

/* Value at percentile pct (0..100) of a histogram over [min, max]. */
static double hist_percentile(const long *hist, long total, double min,
                              double max, double pct)
{
    double target = pct / 100.0 * (total - 1), width = (max - min) / NBINS;
    long cum = 0;
    int b;

    for (b = 0; b < NBINS; b++) {
        if (cum + hist[b] > target) {
            double frac = hist[b] ? (target - cum) / hist[b] : 0.0;

            return min + (b + frac) * width;
        }
        cum += hist[b];
    }
    return max;
}

/* Linear stretch of a band between its lo and hi percentiles over the
 * valid pixels to 0..255: range pass, histogram pass, conversion pass
 * (the stretch of i.sam3.opencl). */
static int stretch_band(GDALRasterBandH b, int w, int h, const uint8_t *valid,
                        double plo, double phi, uint8_t *out, char *err,
                        size_t errlen)
{
    double *row = malloc(sizeof(double) * w), min = INFINITY, max = -INFINITY;
    double vlo = 0, vhi = 0;
    long *hist = calloc(NBINS, sizeof(long)), total = 0;
    int pass, x, y;

    if (!row || !hist) {
        free(row);
        free(hist);
        ctx_err(err, errlen, "out of memory");
        return -1;
    }
    for (pass = 0; pass < 3; pass++) {
        for (y = 0; y < h; y++) {
            if (GDALRasterIO(b, GF_Read, 0, y, w, 1, row, w, 1, GDT_Float64, 0,
                             0) != CE_None) {
                ctx_err(err, errlen, "read error: %s", CPLGetLastErrorMsg());
                free(row);
                free(hist);
                return -1;
            }
            for (x = 0; x < w; x++) {
                const size_t i = (size_t)y * w + x;
                const double v = row[x];

                if (!valid[i] || !isfinite(v))
                    continue;
                if (pass == 0) {
                    min = v < min ? v : min;
                    max = v > max ? v : max;
                    total++;
                }
                else if (pass == 1) {
                    const double r = max > min ? (v - min) / (max - min) : 0;
                    const int k = (int)(r * NBINS);

                    hist[k >= NBINS ? NBINS - 1 : k]++;
                }
                else {
                    const double s =
                        vhi > vlo ? (v - vlo) / (vhi - vlo) * 255.0 : 0.0;

                    out[3 * i] = s <= 0.0     ? 0
                                 : s >= 255.0 ? 255
                                              : (uint8_t)(s + 0.5);
                }
            }
        }
        if (pass == 0 && total == 0)
            break;
        if (pass == 1) {
            vlo = plo < 0 ? min : hist_percentile(hist, total, min, max, plo);
            vhi = phi < 0 ? max : hist_percentile(hist, total, min, max, phi);
            if (!(vhi > vlo)) {
                vlo = min;
                vhi = max;
            }
            sc_verbose(_("Band %d: stretch %g .. %g (range %g .. %g)"),
                       GDALGetBandNumber(b), vlo, vhi, min, max);
        }
    }
    free(row);
    free(hist);
    return 0;
}

int sam3cl_image_read(const char *path, const sam3cl_read_options *ro,
                      sam3cl_image *img, sam3cl_geo *geo, char *err,
                      size_t errlen)
{
    sam3cl_read_options def;
    GDALDatasetH ds;
    GDALColorTableH ct = NULL;
    int nb, bands[3], w, h, byte, rc = -1, any_invalid = 0;
    uint8_t *mrow = NULL;

    if (!ro) {
        sam3cl_read_options_default(&def);
        ro = &def;
    }
    memset(img, 0, sizeof(*img));
    if (geo)
        memset(geo, 0, sizeof(*geo));
    GDALAllRegister();
    CPLPushErrorHandler(CPLQuietErrorHandler);
    ds = GDALOpenEx(path, GDAL_OF_RASTER | GDAL_OF_READONLY, NULL, NULL, NULL);
    CPLPopErrorHandler();
    if (!ds) {
        VSIStatBufL st;
        const char *why = CPLGetLastErrorMsg();

        /* GDAL gives no message for a path that does not exist. */
        if (!*why && strncmp(path, "/vsi", 4) != 0 && VSIStatL(path, &st) != 0)
            why = "no such file";
        else if (!*why)
            why = "format not recognised by GDAL";
        ctx_err(err, errlen, "%s: cannot open as a raster (%s)", path, why);
        return -1;
    }
    nb = GDALGetRasterCount(ds);
    w = GDALGetRasterXSize(ds);
    h = GDALGetRasterYSize(ds);
    if (nb < 1) {
        ctx_err(err, errlen, "%s: no raster band", path);
        goto done;
    }
    if (ro->bands[0] > 0) {
        for (int i = 0; i < 3; i++) {
            bands[i] = ro->bands[i] > 0 ? ro->bands[i] : ro->bands[0];
            if (bands[i] > nb) {
                ctx_err(err, errlen, "%s has %d bands; band %d requested", path,
                        nb, bands[i]);
                goto done;
            }
        }
    }
    else if (nb >= 3) {
        int r = 0, g = 0, b = 0;

        for (int i = 1; i <= nb; i++) {
            const GDALColorInterp ci =
                GDALGetRasterColorInterpretation(GDALGetRasterBand(ds, i));

            if (ci == GCI_RedBand && !r)
                r = i;
            else if (ci == GCI_GreenBand && !g)
                g = i;
            else if (ci == GCI_BlueBand && !b)
                b = i;
        }
        bands[0] = r ? r : 1;
        bands[1] = g ? g : 2;
        bands[2] = b ? b : 3;
    }
    else {
        bands[0] = bands[1] = bands[2] = 1;
        ct = GDALGetRasterColorTable(GDALGetRasterBand(ds, 1));
    }
    byte = 1;
    for (int i = 0; i < 3; i++)
        if (GDALGetRasterDataType(GDALGetRasterBand(ds, bands[i])) != GDT_Byte)
            byte = 0;
    img->data = calloc((size_t)w * h, 3);
    img->valid = malloc((size_t)w * h);
    mrow = malloc(w);
    img->owned = 1;
    if (!img->data || !img->valid || !mrow) {
        ctx_err(err, errlen,
                "%s: %dx%d pixels do not fit in memory; use a "
                "VRT or gdal_translate -srcwin to cut it",
                path, w, h);
        goto done;
    }
    img->width = w;
    img->height = h;
    img->stride = w * 3;

    /* Valid pixels: those every used band's mask (nodata value, mask band,
     * alpha band) marks as valid; GDAL's mask is 255 everywhere without
     * any of them. */
    memset(img->valid, 1, (size_t)w * h);
    for (int c = 0; c < 3; c++) {
        GDALRasterBandH mb = GDALGetMaskBand(GDALGetRasterBand(ds, bands[c]));

        if (GDALGetMaskFlags(GDALGetRasterBand(ds, bands[c])) == GMF_ALL_VALID)
            continue;
        for (int y = 0; y < h; y++) {
            if (GDALRasterIO(mb, GF_Read, 0, y, w, 1, mrow, w, 1, GDT_Byte, 0,
                             0) != CE_None) {
                ctx_err(err, errlen, "%s: mask read error: %s", path,
                        CPLGetLastErrorMsg());
                goto done;
            }
            for (int x = 0; x < w; x++)
                if (!mrow[x]) {
                    img->valid[(size_t)y * w + x] = 0;
                    any_invalid = 1;
                }
        }
    }

    if (byte && !ro->force_stretch) {
        if (GDALDatasetRasterIO(ds, GF_Read, 0, 0, w, h, img->data, w, h,
                                GDT_Byte, 3, bands, 3, (GSpacing)w * 3,
                                1) != CE_None) {
            ctx_err(err, errlen, "%s: read error: %s", path,
                    CPLGetLastErrorMsg());
            goto done;
        }
        if (ct) {
            /* Palette image: expand the colour table. */
            for (size_t i = 0; i < (size_t)w * h; i++) {
                const GDALColorEntry *e =
                    GDALGetColorEntry(ct, img->data[3 * i]);

                if (e) {
                    img->data[3 * i] = (uint8_t)e->c1;
                    img->data[3 * i + 1] = (uint8_t)e->c2;
                    img->data[3 * i + 2] = (uint8_t)e->c3;
                }
            }
        }
    }
    else {
        for (int c = 0; c < 3; c++) {
            if (c > 0 && bands[c] == bands[0]) {
                for (size_t i = 0; i < (size_t)w * h; i++)
                    img->data[3 * i + c] = img->data[3 * i];
                continue;
            }
            if (stretch_band(GDALGetRasterBand(ds, bands[c]), w, h, img->valid,
                             ro->pct_low, ro->pct_high, img->data + c, err,
                             errlen) < 0)
                goto done;
        }
    }
    if (any_invalid) {
        /* No-data pixels are black, as in i.sam3.opencl. */
        for (size_t i = 0; i < (size_t)w * h; i++)
            if (!img->valid[i])
                img->data[3 * i] = img->data[3 * i + 1] = img->data[3 * i + 2] =
                    0;
    }
    else {
        free(img->valid);
        img->valid = NULL;
    }
    if (geo) {
        double gt[6];

        if (GDALGetGeoTransform(ds, gt) == CE_None &&
            !(gt[0] == 0 && gt[1] == 1 && gt[2] == 0 && gt[3] == 0 &&
              gt[4] == 0 && fabs(gt[5]) == 1)) {
            OGRSpatialReferenceH srs = GDALGetSpatialRef(ds);

            geo->has_gt = 1;
            memcpy(geo->gt, gt, sizeof(gt));
            if (srs) {
                const char *code;

                OSRExportToWkt(srs, &geo->srs_wkt);
                code = OSRGetAuthorityCode(srs, NULL);
                if (code && OSRGetAuthorityName(srs, NULL) &&
                    strcmp(OSRGetAuthorityName(srs, NULL), "EPSG") == 0)
                    geo->epsg = atoi(code);
            }
        }
    }
    if (!geo || !geo->has_gt) {
        const char *o = GDALGetMetadataItem(ds, "EXIF_Orientation", NULL);

        if (o && apply_orientation(img, atoi(o)) < 0) {
            ctx_err(err, errlen, "out of memory");
            goto done;
        }
    }
    rc = 0;
done:
    free(mrow);
    if (rc < 0)
        sam3cl_image_free(img);
    GDALClose(ds);
    return rc;
}

/* torchvision's 8-bit bilinear resampling with antialias, which is what
 * Sam3Processor.set_image() runs before converting to float: PyTorch's
 * CPU uint8 kernel (UpSampleKernel.cpp, _compute_index_ranges_int16_weights,
 * and UpSampleKernelAVXAntialias.h), itself adapted from PIL. Per output
 * pixel, a triangle filter widened by the downscale factor; horizontal
 * pass first, each pass rounded and clipped to 8 bits. Unlike PIL's fixed
 * 22 bits, the weights' fixed-point precision is per axis: the largest
 * one at which the biggest weight still fits in int16. */

#define MAX_PRECISION_BITS 22

struct coeffs {
    int ksize;
    int prec;    /* Fixed-point precision of kk. */
    int *bounds; /* xmin, count per output pixel. */
    int *kk;     /* ksize fixed-point weights per output pixel. */
};

static void precompute_coeffs(int in, int out, struct coeffs *c)
{
    double scale = (double)in / out;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    double support = 1.0 * filterscale, ss = 1.0 / filterscale;
    double *w = NULL, wt_max = 0.0;
    int xx, x;

    c->ksize = (int)ceil(support) * 2 + 1;
    c->bounds = sc_malloc(2 * out * sizeof(int));
    c->kk = sc_calloc((size_t)out * c->ksize, sizeof(int));
    w = sc_calloc((size_t)out * c->ksize, sizeof(double));

    for (xx = 0; xx < out; xx++) {
        double center = (xx + 0.5) * scale, ww = 0.0;
        double *k = w + (size_t)xx * c->ksize;
        int xmin = (int)(center - support + 0.5);
        int xmax = (int)(center + support + 0.5);

        if (xmin < 0)
            xmin = 0;
        if (xmax > in)
            xmax = in;
        xmax -= xmin;
        /* Rounding can make the window one wider than the kernel. */
        if (xmax > c->ksize)
            xmax = c->ksize;
        if (xmax < 0)
            xmax = 0;
        for (x = 0; x < xmax; x++) {
            double t = fabs((x + xmin - center + 0.5) * ss);

            k[x] = t < 1.0 ? 1.0 - t : 0.0;
            ww += k[x];
        }
        if (ww != 0.0)
            for (x = 0; x < xmax; x++) {
                k[x] /= ww;
                if (k[x] > wt_max)
                    wt_max = k[x];
            }
        c->bounds[2 * xx] = xmin;
        c->bounds[2 * xx + 1] = xmax;
    }

    for (c->prec = 0; c->prec < MAX_PRECISION_BITS; c->prec++)
        if ((int)(0.5 + wt_max * (1 << (c->prec + 1))) >= (1 << 15))
            break;
    for (xx = 0; xx < out * c->ksize; xx++) {
        double v = w[xx] * (1 << c->prec);

        c->kk[xx] = v < 0 ? (int)(-0.5 + v) : (int)(0.5 + v);
    }
    free(w);
}

static unsigned char clip8(int64_t v, int prec)
{
    v >>= prec;
    return v < 0 ? 0 : v > 255 ? 255 : (unsigned char)v;
}

/* Resize an interleaved 3-channel image (w x h, row stride stride
 * pixels) to nw x nh. */
static unsigned char *aa_resize(const unsigned char *src, int w, int h,
                                int stride, int nw, int nh)
{
    struct coeffs cx, cy;
    unsigned char *tmp, *dst;
    int x, y, c, i;

    precompute_coeffs(w, nw, &cx);
    precompute_coeffs(h, nh, &cy);
    tmp = sc_malloc((size_t)nw * h * 3);
    dst = sc_malloc((size_t)nw * nh * 3);

#pragma omp parallel for private(x, c, i)
    for (y = 0; y < h; y++) {
        for (x = 0; x < nw; x++) {
            const int *k = cx.kk + (size_t)x * cx.ksize;
            int xmin = cx.bounds[2 * x], cnt = cx.bounds[2 * x + 1];

            for (c = 0; c < 3; c++) {
                int64_t ss = (int64_t)1 << (cx.prec - 1);

                for (i = 0; i < cnt; i++)
                    ss +=
                        (int64_t)src[((size_t)y * stride + xmin + i) * 3 + c] *
                        k[i];
                tmp[((size_t)y * nw + x) * 3 + c] = clip8(ss, cx.prec);
            }
        }
    }

#pragma omp parallel for private(x, c, i)
    for (y = 0; y < nh; y++) {
        const int *k = cy.kk + (size_t)y * cy.ksize;
        int ymin = cy.bounds[2 * y], cnt = cy.bounds[2 * y + 1];

        for (x = 0; x < nw; x++) {
            for (c = 0; c < 3; c++) {
                int64_t ss = (int64_t)1 << (cy.prec - 1);

                for (i = 0; i < cnt; i++)
                    ss += (int64_t)tmp[((size_t)(ymin + i) * nw + x) * 3 + c] *
                          k[i];
                dst[((size_t)y * nw + x) * 3 + c] = clip8(ss, cy.prec);
            }
        }
    }

    free(tmp);
    free(cx.bounds);
    free(cx.kk);
    free(cy.bounds);
    free(cy.kk);
    return dst;
}

void image_encoder_input(const struct sam_image *img, int x0, int y0, int w,
                         int h, float *out)
{
    const unsigned char *src = img->rgb + ((size_t)y0 * img->cols + x0) * 3;
    unsigned char *rs = NULL;
    int x, y, c, stride = img->cols;

    /* Resampling is skipped when the size is unchanged. */
    if (w != SAM_IMG || h != SAM_IMG) {
        rs = aa_resize(src, w, h, img->cols, SAM_IMG, SAM_IMG);
        src = rs;
        stride = SAM_IMG;
    }

    for (c = 0; c < 3; c++)
        for (y = 0; y < SAM_IMG; y++)
            for (x = 0; x < SAM_IMG; x++)
                out[((size_t)c * SAM_IMG + y) * SAM_IMG + x] =
                    (src[((size_t)y * stride + x) * 3 + c] / 255.0f -
                     pixel_mean[c]) /
                    pixel_std[c];

    free(rs);
}
