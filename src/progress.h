/* SPDX-License-Identifier: Unlicense */

/* Progress of one API call (model load, prediction): one rising fraction
 * over all its stages, passed to the context's progress callback (which the
 * sam3cl command forwards to MetaMonitor,
 * https://github.com/YannChemin/MetaMonitor). */

#ifndef SAM3CL_PROGRESS_H
#define SAM3CL_PROGRESS_H

#include <stddef.h>

enum progress_kind {
    PG_READ,   /* Input pixels, in millions. */
    PG_LOAD,   /* Checkpoint tensors, in GiB. */
    PG_BUILD,  /* OpenCL program build. */
    PG_ENCODE, /* Image encoder, per crop. */
    PG_DECODE, /* Mask decoder, per batch of point prompts. */
    PG_TEXT,   /* Concept detector and masks, per prompt and crop. */
    PG_CLEAN,  /* Cross-crop NMS and small-region removal. */
    PG_VECTOR, /* Mask painting and vectorization, per run. */
    PG_NKINDS
};

/* Add units of work of one kind to the run's plan. */
void progress_plan(enum progress_kind k, double units);

/* Start units of work of one kind (planned or not), advance through them
 * with progress_part(), and close them with progress_end(). */
void progress_begin(enum progress_kind k, double units);
void progress_part(double done, double total);
void progress_end(void);

/* Bytes read from the checkpoint, advancing an open PG_LOAD stage. */
void progress_bytes(size_t n);

/* Report 100 %. */
void progress_finish(void);

/* Forget the plan of the previous call (on this thread). */
void progress_reset(void);

/* Report a fraction directly, outside a plan (downloads). */
void progress_raw(double fraction, const char *stage);

#endif /* SAM3CL_PROGRESS_H */
