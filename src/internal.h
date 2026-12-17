/*
 * MODULE:     libsam3cl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Internal structures shared by the libsam3cl sources.
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef SAM3CL_INTERNAL_H
#define SAM3CL_INTERNAL_H

#include "amg.h"
#include "compat.h"
#include "ocl_backend.h"
#include "sam3_model.h"
#include "sam3_text.h"
#include "sam3cl.h"

struct sam3cl_ctx {
    struct ocl_backend ocl;
    sam3cl_profile profile;
    char profile_why[128];
    int verbose;
    sam3cl_progress_fn progress;
    sam3cl_log_fn log;
    void *user;
};

struct sam3cl_model {
    sam3cl_ctx *ctx;
    struct sam_model sm;
    struct sam3_text *text;
    char **prompts;
    int nprompts;
    int batch;
    char *checkpoint;
    double t_load;
};

/* Format an error message into a caller's buffer. */
void ctx_err(char *err, size_t errlen, const char *fmt, ...) SC_PRINTF(3, 4);
double now_s(void);

/* segments.c: the non-overlapping, cleaned partition of the masks. */
int build_segments(sam3cl_result *r, const sam3cl_image *img,
                   const sam3cl_params *p, char *err, size_t errlen);

/* polygon.c (GDAL/OGR and GEOS). */
sam3cl_polygon *mask_to_polygon(const uint8_t *mask, int w, int h, double x0,
                                double y0, double simplify);
int segment_polygons(sam3cl_result *r, double simplify, char *err,
                     size_t errlen);
void polygon_free(sam3cl_polygon *p);
double polygon_area(const sam3cl_polygon *p);

#endif
