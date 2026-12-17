/*
 * MODULE:     libsam3cl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Runtime services of the SAM 3 engine: checked allocation,
 *             messages, and fatal errors that unwind to the public API
 *             call in progress, which reports them in its error buffer.
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef SAM3CL_COMPAT_H
#define SAM3CL_COMPAT_H

#include <limits.h>
#include <setjmp.h>
#include <stddef.h>
#include <stdlib.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

/* Message strings are marked for a future translation catalogue. */
#define _(s) (s)

struct sam3cl_ctx;

/* One public API call in progress on this thread. The engine reports a
 * fatal error by jumping back to it (sc_fatal), so that deep code keeps
 * the simple control flow of a command-line program while the library
 * returns an error instead of exiting. */
struct sc_frame {
    jmp_buf jb;
    char *err;
    size_t errlen;
    struct sam3cl_ctx *ctx;
    struct sc_frame *prev;
};

/* Enter and leave an API call. Use as:
 *
 *     struct sc_frame fr;
 *     sc_enter(&fr, ctx, err, errlen);
 *     if (setjmp(fr.jb)) {
 *         sc_leave(&fr);
 *         ...release what the call had acquired...
 *         return NULL;
 *     }
 *     ...
 *     sc_leave(&fr);
 *
 * Locals changed after setjmp() and read in the error branch must be
 * volatile. */
void sc_enter(struct sc_frame *fr, struct sam3cl_ctx *ctx, char *err,
              size_t errlen);
void sc_leave(struct sc_frame *fr);

/* The context of the API call in progress (NULL outside one). */
struct sam3cl_ctx *sc_ctx(void);

#if defined(__GNUC__)
#define SC_PRINTF(a, b) __attribute__((format(printf, a, b)))
#define SC_NORETURN __attribute__((noreturn))
#else
#define SC_PRINTF(a, b)
#define SC_NORETURN
#endif

/* Report an error and unwind to the API call; outside an API call, print
 * it and exit (which only a programming error can cause). */
SC_NORETURN void sc_fatal(const char *fmt, ...) SC_PRINTF(1, 2);

/* Messages, shown on stderr (or passed to the log callback) according to
 * the context's verbosity: warnings and messages from 1, details from 2,
 * debugging output from 3. */
void sc_warning(const char *fmt, ...) SC_PRINTF(1, 2);
void sc_message(const char *fmt, ...) SC_PRINTF(1, 2);
void sc_verbose(const char *fmt, ...) SC_PRINTF(1, 2);
void sc_debug(int level, const char *fmt, ...) SC_PRINTF(2, 3);

/* Allocation that cannot fail: running out of memory is a fatal error. */
void *sc_malloc(size_t n);
void *sc_calloc(size_t n, size_t size);
void *sc_realloc(void *p, size_t n);
char *sc_strdup(const char *s);
int sc_asprintf(char **out, const char *fmt, ...) SC_PRINTF(2, 3);

#endif
