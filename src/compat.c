/*
 * MODULE:     libsam3cl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Runtime services of the SAM 3 engine: checked allocation,
 *             messages through the context's verbosity or log callback,
 *             and fatal errors unwinding to the public API call.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>

#include "internal.h"

static _Thread_local struct sc_frame *cur;

void sc_enter(struct sc_frame *fr, struct sam3cl_ctx *ctx, char *err,
              size_t errlen)
{
    fr->err = err;
    fr->errlen = errlen;
    fr->ctx = ctx;
    fr->prev = cur;
    if (err && errlen)
        err[0] = '\0';
    cur = fr;
}

void sc_leave(struct sc_frame *fr)
{
    cur = fr->prev;
}

struct sam3cl_ctx *sc_ctx(void)
{
    return cur ? cur->ctx : NULL;
}

void ctx_err(char *err, size_t errlen, const char *fmt, ...)
{
    va_list ap;

    if (!err || !errlen)
        return;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

double now_s(void)
{
    struct timeval tv;

    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

void sc_fatal(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    if (cur) {
        if (cur->err && cur->errlen)
            vsnprintf(cur->err, cur->errlen, fmt, ap);
        va_end(ap);
        longjmp(cur->jb, 1);
    }
    fputs("sam3cl: internal error outside an API call: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    abort();
}

/* Level 0 warning, 1 message, 2 detail, 3 debugging. */
static void vlog(int level, const char *fmt, va_list ap)
{
    struct sam3cl_ctx *c = sc_ctx();
    char buf[2048];

    if (!c)
        return;
    if (c->log) {
        vsnprintf(buf, sizeof(buf), fmt, ap);
        c->log(c->user, level, buf);
        return;
    }
    if (c->verbose < (level ? level : 1))
        return;
    vsnprintf(buf, sizeof(buf), fmt, ap);
    fprintf(stderr, "sam3cl: %s%s\n", level == 0 ? "warning: " : "", buf);
}

void sc_warning(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vlog(0, fmt, ap);
    va_end(ap);
}

void sc_message(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vlog(1, fmt, ap);
    va_end(ap);
}

void sc_verbose(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vlog(2, fmt, ap);
    va_end(ap);
}

void sc_debug(int level, const char *fmt, ...)
{
    va_list ap;

    (void)level;
    va_start(ap, fmt);
    vlog(3, fmt, ap);
    va_end(ap);
}

void *sc_malloc(size_t n)
{
    void *p = malloc(n ? n : 1);

    if (!p)
        sc_fatal("out of memory (%zu bytes)", n);
    return p;
}

void *sc_calloc(size_t n, size_t size)
{
    void *p = calloc(n ? n : 1, size ? size : 1);

    if (!p)
        sc_fatal("out of memory (%zu x %zu bytes)", n, size);
    return p;
}

void *sc_realloc(void *p, size_t n)
{
    void *q = realloc(p, n ? n : 1);

    if (!q)
        sc_fatal("out of memory (%zu bytes)", n);
    return q;
}

char *sc_strdup(const char *s)
{
    return s ? strcpy(sc_malloc(strlen(s) + 1), s) : NULL;
}

int sc_asprintf(char **out, const char *fmt, ...)
{
    va_list ap;
    int n;

    va_start(ap, fmt);
    n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    *out = sc_malloc((size_t)n + 1);
    va_start(ap, fmt);
    vsnprintf(*out, (size_t)n + 1, fmt, ap);
    va_end(ap);
    return n;
}
