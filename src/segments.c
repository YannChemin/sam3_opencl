/*
 * MODULE:     libsam3cl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    The non-overlapping partition of the SAM 3 masks: overlap
 *             resolution, merging of pieces smaller than the minimum
 *             size into the neighbour sharing the longest border, and an
 *             interior point per segment (the GRASS module
 *             i.sam3.opencl's cleaning, without its vector output).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

/* Overlap resolution: paint masks so that the winning mask of every pixel
 * is painted last. */

struct paint_order {
    int idx;
    double k1, k2;
};

static int cmp_paint(const void *a, const void *b)
{
    const struct paint_order *x = a, *y = b;

    if (x->k1 != y->k1)
        return x->k1 < y->k1 ? -1 : 1;
    if (x->k2 != y->k2)
        return x->k2 < y->k2 ? -1 : 1;
    return x->idx - y->idx;
}

/* Mask number (1-based) per pixel, 0 where no mask, -1 where no data. */
static int *paint_labels(const sam3cl_result *r, const uint8_t *valid,
                         sam3cl_overlap rule, long maxsize)
{
    const int cols = r->width;
    struct paint_order *o = sc_malloc((r->nmasks ? r->nmasks : 1) * sizeof(*o));
    int *lab = sc_calloc((size_t)r->height * cols, sizeof(int));
    int i, x, y, dropped = 0;

    for (i = 0; i < r->nmasks; i++) {
        const sam3cl_mask *mk = &r->masks[i];

        o[i].idx = i;
        switch (rule) {
        case SAM3CL_OVERLAP_SMALL:
            o[i].k1 = -(double)mk->area_px;
            o[i].k2 = mk->score;
            break;
        case SAM3CL_OVERLAP_LARGE:
            o[i].k1 = (double)mk->area_px;
            o[i].k2 = mk->score;
            break;
        default:
            o[i].k1 = mk->score;
            o[i].k2 = mk->stability;
        }
    }
    qsort(o, r->nmasks, sizeof(*o), cmp_paint);

    for (i = 0; i < r->nmasks; i++) {
        const sam3cl_mask *mk = &r->masks[o[i].idx];

        if (maxsize > 0 && mk->area_px > maxsize) {
            dropped++;
            continue;
        }
        for (y = 0; y < mk->h; y++)
            for (x = 0; x < mk->w; x++)
                if (mk->bitmap[(size_t)y * mk->w + x])
                    lab[(size_t)(mk->y0 + y) * cols + mk->x0 + x] =
                        o[i].idx + 1;
    }
    if (dropped)
        sc_message(_("%d masks larger than %ld pixels left out of the "
                     "segments"),
                   dropped, maxsize);
    if (valid)
        for (size_t c = 0; c < (size_t)r->height * cols; c++)
            if (!valid[c])
                lab[c] = -1;
    free(o);
    return lab;
}

/* 4-connected components of equal key (key -1 marks NULL cells).
 * Returns the component count. */
static int label_regions(const int *key, int rows, int cols, int *comp,
                         int **ckey, long **csize)
{
    size_t n = (size_t)rows * cols, i;
    int *stack = sc_malloc(n * sizeof(int));
    int nc = 0, cap = 1024;

    *ckey = sc_malloc(cap * sizeof(int));
    *csize = sc_malloc(cap * sizeof(long));
    for (i = 0; i < n; i++)
        comp[i] = -1;

    for (i = 0; i < n; i++) {
        size_t sp = 0;
        int k = key[i];

        if (comp[i] >= 0)
            continue;
        if (nc == cap) {
            cap *= 2;
            *ckey = sc_realloc(*ckey, cap * sizeof(int));
            *csize = sc_realloc(*csize, cap * sizeof(long));
        }
        (*ckey)[nc] = k;
        (*csize)[nc] = 0;
        comp[i] = nc;
        stack[sp++] = (int)i;
        while (sp) {
            int c = stack[--sp], r = c / cols, cc = c % cols;
            int nb[4], j;

            (*csize)[nc]++;
            nb[0] = cc > 0 ? c - 1 : -1;
            nb[1] = cc < cols - 1 ? c + 1 : -1;
            nb[2] = r > 0 ? c - cols : -1;
            nb[3] = r < rows - 1 ? c + cols : -1;
            for (j = 0; j < 4; j++)
                if (nb[j] >= 0 && comp[nb[j]] < 0 && key[nb[j]] == k) {
                    comp[nb[j]] = nc;
                    stack[sp++] = nb[j];
                }
        }
        nc++;
    }
    free(stack);
    return nc;
}

static int uf_find(int *parent, int a)
{
    while (parent[a] != a) {
        parent[a] = parent[parent[a]];
        a = parent[a];
    }
    return a;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;

    return x < y ? -1 : x > y;
}

struct by_size {
    int c;
    long s;
};

static int cmp_size(const void *a, const void *b)
{
    const struct by_size *x = a, *y = b;

    if (x->s != y->s)
        return x->s < y->s ? -1 : 1;
    return x->c - y->c;
}

/* Merge every component smaller than minsize into the neighbouring
 * component it shares the longest border with (NULL cells excluded),
 * smallest first. Returns the union-find parent array; ckey is updated
 * so that roots carry the key of the merged region. */
static int *merge_small(const int *comp, int rows, int cols, int nc, int *ckey,
                        const long *csize, long minsize)
{
    int *parent = sc_malloc(nc * sizeof(int));
    int *next = sc_malloc(nc * sizeof(int)),
        *tail = sc_malloc(nc * sizeof(int));
    long *size = sc_malloc(nc * sizeof(long)), *acc;
    int *adj_start, *adj_nb, *touched, ntouched, c, r;
    long *adj_cnt;
    uint64_t *pairs = NULL;
    size_t np = 0, pcap = 0, i, nu;
    struct by_size *order;
    int norder = 0;

    for (c = 0; c < nc; c++) {
        parent[c] = c;
        next[c] = -1;
        tail[c] = c;
        size[c] = csize[c];
    }
    if (minsize <= 1)
        goto done;

    /* Unique adjacent component pairs with their shared border length. */
    for (r = 0; r < rows; r++) {
        for (c = 0; c < cols; c++) {
            size_t i0 = (size_t)r * cols + c;
            int a = comp[i0], k;

            for (k = 0; k < 2; k++) {
                int b;

                if (k == 0 && c + 1 >= cols)
                    continue;
                if (k == 1 && r + 1 >= rows)
                    continue;
                b = comp[k == 0 ? i0 + 1 : i0 + cols];
                if (a == b)
                    continue;
                if (np == pcap) {
                    pcap = pcap ? 2 * pcap : 65536;
                    pairs = sc_realloc(pairs, pcap * sizeof(uint64_t));
                }
                pairs[np++] = a < b ? ((uint64_t)a << 32) | (uint32_t)b
                                    : ((uint64_t)b << 32) | (uint32_t)a;
            }
        }
    }
    qsort(pairs, np, sizeof(uint64_t), cmp_u64);

    /* CSR adjacency, both directions. */
    adj_start = sc_calloc(nc + 1, sizeof(int));
    for (i = 0; i < np; i++) {
        if (i > 0 && pairs[i] == pairs[i - 1])
            continue;
        adj_start[(int)(pairs[i] >> 32) + 1]++;
        adj_start[(int)(pairs[i] & 0xffffffffu) + 1]++;
    }
    for (c = 0; c < nc; c++)
        adj_start[c + 1] += adj_start[c];
    nu = adj_start[nc];
    adj_nb = sc_malloc((nu ? nu : 1) * sizeof(int));
    adj_cnt = sc_malloc((nu ? nu : 1) * sizeof(long));
    {
        int *fill = sc_malloc(nc * sizeof(int));

        memcpy(fill, adj_start, nc * sizeof(int));
        for (i = 0; i < np;) {
            size_t j = i;
            int a = (int)(pairs[i] >> 32), b = (int)(pairs[i] & 0xffffffffu);

            while (j < np && pairs[j] == pairs[i])
                j++;
            adj_nb[fill[a]] = b;
            adj_cnt[fill[a]++] = (long)(j - i);
            adj_nb[fill[b]] = a;
            adj_cnt[fill[b]++] = (long)(j - i);
            i = j;
        }
        free(fill);
    }
    free(pairs);

    order = sc_malloc(nc * sizeof(struct by_size));
    for (c = 0; c < nc; c++)
        if (csize[c] < minsize && ckey[c] != -1) {
            order[norder].c = c;
            order[norder++].s = csize[c];
        }
    qsort(order, norder, sizeof(struct by_size), cmp_size);

    acc = sc_calloc(nc, sizeof(long));
    touched = sc_malloc(nc * sizeof(int));
    for (i = 0; i < (size_t)norder; i++) {
        int root = uf_find(parent, order[i].c), best = -1, m, j;

        if (size[root] >= minsize)
            continue;
        ntouched = 0;
        for (m = root; m >= 0; m = next[m]) {
            for (j = adj_start[m]; j < adj_start[m + 1]; j++) {
                int nr = uf_find(parent, adj_nb[j]);

                if (nr == root || ckey[nr] == -1)
                    continue;
                if (!acc[nr])
                    touched[ntouched++] = nr;
                acc[nr] += adj_cnt[j];
            }
        }
        for (j = 0; j < ntouched; j++) {
            int t = touched[j];

            if (best < 0 || acc[t] > acc[best] ||
                (acc[t] == acc[best] && size[t] > size[best]))
                best = t;
        }
        for (j = 0; j < ntouched; j++)
            acc[touched[j]] = 0;

        if (best < 0) {
            /* Enclosed by NULL cells only: drop it as unlabelled. */
            ckey[root] = 0;
            continue;
        }
        parent[root] = best;
        size[best] += size[root];
        next[tail[best]] = root;
        tail[best] = tail[root];
    }
    free(acc);
    free(touched);
    free(order);
    free(adj_start);
    free(adj_nb);
    free(adj_cnt);

done:
    free(next);
    free(tail);
    free(size);
    return parent;
}

/* Interior point of every segment. */
struct pole {
    int best_cell;
    int best_dist;
};

/* Chamfer (3-4) distance to the segment border; picks for every
 * segment the cell farthest inside it, a robust centroid location that
 * survives boundary simplification. */
static void find_poles(const int *K, int rows, int cols, struct pole *seg)
{
    size_t n = (size_t)rows * cols, i;
    int *D = sc_malloc(n * sizeof(int)), r, c;

    for (r = 0; r < rows; r++)
        for (c = 0; c < cols; c++) {
            size_t i0 = (size_t)r * cols + c;
            int k = K[i0], border;

            border = r == 0 || c == 0 || r == rows - 1 || c == cols - 1 ||
                     K[i0 - 1] != k || K[i0 + 1] != k || K[i0 - cols] != k ||
                     K[i0 + cols] != k;
            D[i0] = border ? 3 : INT32_MAX / 2;
        }

#define RELAX(nr, nc, w)                                                       \
    do {                                                                       \
        if ((nr) >= 0 && (nr) < rows && (nc) >= 0 && (nc) < cols) {            \
            size_t j = (size_t)(nr) * cols + (nc);                             \
            if (K[j] == K[i0] && D[j] + (w) < D[i0])                           \
                D[i0] = D[j] + (w);                                            \
        }                                                                      \
    } while (0)

    for (r = 0; r < rows; r++)
        for (c = 0; c < cols; c++) {
            size_t i0 = (size_t)r * cols + c;

            RELAX(r, c - 1, 3);
            RELAX(r - 1, c, 3);
            RELAX(r - 1, c - 1, 4);
            RELAX(r - 1, c + 1, 4);
        }
    for (r = rows - 1; r >= 0; r--)
        for (c = cols - 1; c >= 0; c--) {
            size_t i0 = (size_t)r * cols + c;

            RELAX(r, c + 1, 3);
            RELAX(r + 1, c, 3);
            RELAX(r + 1, c + 1, 4);
            RELAX(r + 1, c - 1, 4);
        }
#undef RELAX

    for (i = 0; i < n; i++) {
        int k = K[i];

        if (k > 0 && D[i] > seg[k].best_dist) {
            seg[k].best_dist = D[i];
            seg[k].best_cell = (int)i;
        }
    }
    free(D);
}

int build_segments(sam3cl_result *r, const sam3cl_image *img,
                   const sam3cl_params *p, char *err, size_t errlen)
{
    const int rows = r->height, cols = r->width;
    const size_t n = (size_t)rows * cols;
    int *lab, *comp, *ckey, *parent, *catof, *K, nc, ncat = 0, c;
    struct pole *pole;
    long *csize;
    size_t i;

    (void)err;
    (void)errlen;
    lab = paint_labels(r, img->valid, p->overlap, p->maxsize);
    comp = sc_malloc(n * sizeof(int));
    nc = label_regions(lab, rows, cols, comp, &ckey, &csize);
    sc_verbose(_("%d connected pieces before cleaning"), nc);
    if (p->minsize > 1)
        sc_message(_("Merging pieces smaller than %ld pixels..."), p->minsize);
    parent = merge_small(comp, rows, cols, nc, ckey, csize, p->minsize);

    /* One id per final region carrying a mask. */
    catof = sc_calloc(nc, sizeof(int));
    for (c = 0; c < nc; c++)
        if (uf_find(parent, c) == c && ckey[c] > 0)
            catof[c] = ++ncat;
    r->segments = sc_calloc(ncat ? ncat : 1, sizeof(sam3cl_segment));
    r->nsegments = ncat;
    for (c = 0; c < ncat; c++) {
        r->segments[c].id = c + 1;
        r->segments[c].box[0] = r->segments[c].box[1] = INFINITY;
        r->segments[c].box[2] = r->segments[c].box[3] = -INFINITY;
    }
    K = lab; /* Reused: segment id per pixel, 0 = none. */
    for (i = 0; i < n; i++) {
        int root = uf_find(parent, comp[i]), k = catof[root];

        K[i] = k;
        if (k > 0) {
            sam3cl_segment *s = &r->segments[k - 1];
            const float x = (float)(i % cols), y = (float)(i / cols);

            s->mask = ckey[root] - 1;
            s->cells++;
            s->box[0] = fminf(s->box[0], x);
            s->box[1] = fminf(s->box[1], y);
            s->box[2] = fmaxf(s->box[2], x + 1);
            s->box[3] = fmaxf(s->box[3], y + 1);
        }
    }
    free(comp);
    free(ckey);
    free(csize);
    free(parent);
    free(catof);
    sc_message(_("%d segments after cleaning"), ncat);

    pole = sc_malloc((ncat + 1) * sizeof(struct pole));
    for (c = 0; c <= ncat; c++) {
        pole[c].best_dist = -1;
        pole[c].best_cell = 0;
    }
    find_poles(K, rows, cols, pole);
    for (c = 1; c <= ncat; c++) {
        r->segments[c - 1].cx = pole[c].best_cell % cols + 0.5;
        r->segments[c - 1].cy = pole[c].best_cell / cols + 0.5;
    }
    free(pole);
    r->labels = K;
    return 0;
}
