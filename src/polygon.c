/*
 * MODULE:     libsam3cl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Polygons of masks and segments. Masks are vectorised one by
 *             one with GDALPolygonize and simplified on their own. The
 *             segments form a partition: they are vectorised together and
 *             simplified as a coverage (GEOS), so that neighbouring
 *             segments keep identical shared boundaries, without gaps or
 *             overlaps.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <gdal.h>
#include <gdal_alg.h>
#include <geos_c.h>
#include <ogr_api.h>

#include "internal.h"

void polygon_free(sam3cl_polygon *p)
{
    if (!p)
        return;
    free(p->part_rings);
    free(p->ring_len);
    free(p->xy);
    free(p);
}

/* Shoelace area of the rings, holes subtracted. */
double polygon_area(const sam3cl_polygon *p)
{
    double total = 0;
    int ring = 0, pt = 0;

    if (!p)
        return 0;
    for (int q = 0; q < p->nparts; q++)
        for (int r = 0; r < p->part_rings[q]; r++, ring++) {
            const double *v = p->xy + 2 * pt;
            const int n = p->ring_len[ring];
            double a = 0;

            for (int i = 0; i + 1 < n; i++)
                a += v[2 * i] * v[2 * i + 3] - v[2 * i + 2] * v[2 * i + 1];
            total += r == 0 ? fabs(a) / 2 : -fabs(a) / 2;
            pt += n;
        }
    return total;
}

static sam3cl_polygon *polygon_alloc(int nparts, int nrings, int npts)
{
    sam3cl_polygon *p;

    if (nparts == 0 || npts == 0)
        return NULL;
    p = sc_calloc(1, sizeof(*p));
    p->part_rings = sc_malloc(sizeof(int) * nparts);
    p->ring_len = sc_malloc(sizeof(int) * nrings);
    p->xy = sc_malloc(sizeof(double) * 2 * npts);
    p->nrings = nrings;
    return p;
}

/* OGR geometries (from GDALPolygonize). */

static void ogr_count(OGRGeometryH g, int *parts, int *rings, int *pts)
{
    const OGRwkbGeometryType t = wkbFlatten(OGR_G_GetGeometryType(g));

    if (t == wkbPolygon) {
        (*parts)++;
        *rings += OGR_G_GetGeometryCount(g);
        for (int r = 0; r < OGR_G_GetGeometryCount(g); r++)
            *pts += OGR_G_GetPointCount(OGR_G_GetGeometryRef(g, r));
        return;
    }
    for (int i = 0; i < OGR_G_GetGeometryCount(g); i++)
        ogr_count(OGR_G_GetGeometryRef(g, i), parts, rings, pts);
}

static void ogr_fill(OGRGeometryH g, sam3cl_polygon *p, int *ring, int *pt)
{
    const OGRwkbGeometryType t = wkbFlatten(OGR_G_GetGeometryType(g));

    if (t == wkbPolygon) {
        const int nr = OGR_G_GetGeometryCount(g);

        p->part_rings[p->nparts++] = nr;
        for (int r = 0; r < nr; r++) {
            OGRGeometryH rg = OGR_G_GetGeometryRef(g, r);
            const int np = OGR_G_GetPointCount(rg);

            p->ring_len[(*ring)++] = np;
            for (int i = 0; i < np; i++, (*pt)++) {
                p->xy[2 * *pt] = OGR_G_GetX(rg, i);
                p->xy[2 * *pt + 1] = OGR_G_GetY(rg, i);
            }
        }
        return;
    }
    for (int i = 0; i < OGR_G_GetGeometryCount(g); i++)
        ogr_fill(OGR_G_GetGeometryRef(g, i), p, ring, pt);
}

static sam3cl_polygon *from_ogr(OGRGeometryH g)
{
    int parts = 0, rings = 0, pts = 0, ring = 0, pt = 0;
    sam3cl_polygon *p;

    ogr_count(g, &parts, &rings, &pts);
    p = polygon_alloc(parts, rings, pts);
    if (p)
        ogr_fill(g, p, &ring, &pt);
    return p;
}

static GDALDriverH mem_vector_driver(void)
{
    GDALDriverH d = GDALGetDriverByName("MEM");

    if (d && GDALGetMetadataItem(d, GDAL_DCAP_VECTOR, NULL))
        return d;
    return GDALGetDriverByName("Memory");
}

/* Polygonise the values 1..nval of an Int32 raster (0 is background); one
 * multipolygon per value in out[value - 1], NULL where absent. */
static int polygonize(const int32_t *data, int w, int h, const double *gt,
                      int conn8, int nval, OGRGeometryH *out)
{
    GDALDriverH md = GDALGetDriverByName("MEM"), vd = mem_vector_driver();
    GDALDatasetH ds, vds;
    GDALRasterBandH band;
    OGRLayerH layer;
    OGRFieldDefnH fd;
    OGRFeatureH f;
    char *opts[2] = {NULL, NULL};
    int rc = -1;

    for (int i = 0; i < nval; i++)
        out[i] = NULL;
    if (!md || !vd)
        return -1;
    ds = GDALCreate(md, "", w, h, 1, GDT_Int32, NULL);
    if (!ds)
        return -1;
    GDALSetGeoTransform(ds, (double *)gt);
    band = GDALGetRasterBand(ds, 1);
    if (GDALRasterIO(band, GF_Write, 0, 0, w, h, (void *)data, w, h, GDT_Int32,
                     0, 0) != CE_None) {
        GDALClose(ds);
        return -1;
    }
    vds = GDALCreate(vd, "", 0, 0, 0, GDT_Unknown, NULL);
    if (!vds) {
        GDALClose(ds);
        return -1;
    }
    layer = GDALDatasetCreateLayer(vds, "poly", NULL, wkbPolygon, NULL);
    fd = OGR_Fld_Create("v", OFTInteger);
    OGR_L_CreateField(layer, fd, TRUE);
    OGR_Fld_Destroy(fd);
    if (conn8)
        opts[0] = "8CONNECTED=8";
    /* The band is its own mask: value 0 is not polygonised. */
    if (GDALPolygonize(band, band, layer, 0, opts, NULL, NULL) != CE_None)
        goto done;
    OGR_L_ResetReading(layer);
    while ((f = OGR_L_GetNextFeature(layer)) != NULL) {
        const int v = OGR_F_GetFieldAsInteger(f, 0);
        OGRGeometryH g = OGR_F_GetGeometryRef(f);

        if (g && v >= 1 && v <= nval) {
            if (!out[v - 1])
                out[v - 1] = OGR_G_CreateGeometry(wkbMultiPolygon);
            OGR_G_AddGeometry(out[v - 1], g);
        }
        OGR_F_Destroy(f);
    }
    rc = 0;
done:
    GDALClose(vds);
    GDALClose(ds);
    return rc;
}

sam3cl_polygon *mask_to_polygon(const uint8_t *mask, int w, int h, double x0,
                                double y0, double simplify)
{
    const double gt[6] = {x0, 1, 0, y0, 0, 1};
    int32_t *v = sc_malloc(sizeof(int32_t) * (size_t)w * h);
    OGRGeometryH g;
    sam3cl_polygon *p;

    for (size_t i = 0; i < (size_t)w * h; i++)
        v[i] = mask[i] != 0;
    GDALAllRegister();
    if (polygonize(v, w, h, gt, 1, 1, &g) < 0 || !g) {
        free(v);
        return NULL;
    }
    free(v);
    if (simplify > 0) {
        OGRGeometryH s = OGR_G_SimplifyPreserveTopology(g, simplify);

        if (s && !OGR_G_IsEmpty(s)) {
            OGR_G_DestroyGeometry(g);
            g = s;
        }
        else if (s)
            OGR_G_DestroyGeometry(s);
    }
    p = from_ogr(g);
    OGR_G_DestroyGeometry(g);
    return p;
}

/* GEOS geometries (coverage simplification). */

static void geos_msg(const char *fmt, ...)
{
    (void)fmt;
}

static void geos_count(GEOSContextHandle_t gh, const GEOSGeometry *g,
                       int *parts, int *rings, int *pts)
{
    const int t = GEOSGeomTypeId_r(gh, g);

    if (t == GEOS_POLYGON) {
        const int ni = GEOSGetNumInteriorRings_r(gh, g);

        if (GEOSisEmpty_r(gh, g))
            return;
        (*parts)++;
        *rings += 1 + ni;
        *pts += GEOSGetNumCoordinates_r(gh, g);
        return;
    }
    for (int i = 0; i < GEOSGetNumGeometries_r(gh, g); i++)
        geos_count(gh, GEOSGetGeometryN_r(gh, g, i), parts, rings, pts);
}

static void geos_ring(GEOSContextHandle_t gh, const GEOSGeometry *r,
                      sam3cl_polygon *p, int *ring, int *pt)
{
    const GEOSCoordSequence *cs = GEOSGeom_getCoordSeq_r(gh, r);
    unsigned int n = 0;

    GEOSCoordSeq_getSize_r(gh, cs, &n);
    p->ring_len[(*ring)++] = (int)n;
    for (unsigned int i = 0; i < n; i++, (*pt)++)
        GEOSCoordSeq_getXY_r(gh, cs, i, &p->xy[2 * *pt], &p->xy[2 * *pt + 1]);
}

static void geos_fill(GEOSContextHandle_t gh, const GEOSGeometry *g,
                      sam3cl_polygon *p, int *ring, int *pt)
{
    const int t = GEOSGeomTypeId_r(gh, g);

    if (t == GEOS_POLYGON) {
        const int ni = GEOSGetNumInteriorRings_r(gh, g);

        if (GEOSisEmpty_r(gh, g))
            return;
        p->part_rings[p->nparts++] = 1 + ni;
        geos_ring(gh, GEOSGetExteriorRing_r(gh, g), p, ring, pt);
        for (int i = 0; i < ni; i++)
            geos_ring(gh, GEOSGetInteriorRingN_r(gh, g, i), p, ring, pt);
        return;
    }
    for (int i = 0; i < GEOSGetNumGeometries_r(gh, g); i++)
        geos_fill(gh, GEOSGetGeometryN_r(gh, g, i), p, ring, pt);
}

static sam3cl_polygon *from_geos(GEOSContextHandle_t gh, const GEOSGeometry *g)
{
    int parts = 0, rings = 0, pts = 0, ring = 0, pt = 0;
    sam3cl_polygon *p;

    geos_count(gh, g, &parts, &rings, &pts);
    p = polygon_alloc(parts, rings, pts);
    if (p)
        geos_fill(gh, g, p, &ring, &pt);
    return p;
}

int segment_polygons(sam3cl_result *r, double simplify, char *err,
                     size_t errlen)
{
    const double gt[6] = {0, 1, 0, 0, 0, 1};
    const int n = r->nsegments;
    OGRGeometryH *g;
    GEOSContextHandle_t gh = NULL;
    GEOSWKBReader *rd = NULL;
    GEOSGeometry **parts = NULL, *coll = NULL, *simp = NULL;
    int rc = -1, i;

    if (n == 0)
        return 0;
    GDALAllRegister();
    g = sc_calloc(n, sizeof(OGRGeometryH));
    if (polygonize(r->labels, r->width, r->height, gt, 0, n, g) < 0) {
        ctx_err(err, errlen, "vectorising the segments failed");
        goto done;
    }
    if (simplify <= 0) {
        for (i = 0; i < n; i++)
            if (g[i])
                r->segments[i].poly = from_ogr(g[i]);
        rc = 0;
        goto done;
    }

    /* Simplify the whole coverage at once; empty segments (none expected)
     * keep an empty polygon so that the collection stays index-aligned. */
    gh = GEOS_init_r();
    GEOSContext_setNoticeHandler_r(gh, geos_msg);
    GEOSContext_setErrorHandler_r(gh, geos_msg);
    rd = GEOSWKBReader_create_r(gh);
    parts = sc_calloc(n, sizeof(GEOSGeometry *));
    for (i = 0; i < n; i++) {
        if (g[i]) {
            const size_t len = OGR_G_WkbSize(g[i]);
            unsigned char *wkb = sc_malloc(len);

            OGR_G_ExportToWkb(g[i], wkbNDR, wkb);
            parts[i] = GEOSWKBReader_read_r(gh, rd, wkb, len);
            free(wkb);
        }
        if (!parts[i])
            parts[i] = GEOSGeom_createEmptyPolygon_r(gh);
    }
    coll = GEOSGeom_createCollection_r(gh, GEOS_GEOMETRYCOLLECTION, parts, n);
    free(parts);
    parts = NULL;
    simp = coll ? GEOSCoverageSimplifyVW_r(gh, coll, simplify, 0) : NULL;
    if (!simp || GEOSGetNumGeometries_r(gh, simp) != n) {
        ctx_err(err, errlen,
                "simplifying the segment boundaries failed (GEOS coverage "
                "simplification); --simplify 0 keeps the pixel edges");
        goto done;
    }
    for (i = 0; i < n; i++)
        r->segments[i].poly = from_geos(gh, GEOSGetGeometryN_r(gh, simp, i));
    rc = 0;
done:
    for (i = 0; i < n; i++)
        if (g[i])
            OGR_G_DestroyGeometry(g[i]);
    free(g);
    if (gh) {
        if (simp)
            GEOSGeom_destroy_r(gh, simp);
        if (coll)
            GEOSGeom_destroy_r(gh, coll);
        if (rd)
            GEOSWKBReader_destroy_r(gh, rd);
        GEOS_finish_r(gh);
    }
    return rc;
}
