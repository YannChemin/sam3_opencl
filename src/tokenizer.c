/*
 * MODULE:     libsam3cl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    C port of the CLIP byte-pair encoding tokenizer used by the
 *             SAM 3 text encoder (sam3.model.tokenizer_ve).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <zlib.h>

#include "compat.h"

#include "tokenizer.h"

#define VOCAB_FILE "bpe_simple_vocab_16e6.txt.gz"
#define N_MERGES (49152 - 256 - 2) /* Merges used by SimpleTokenizer. */
#define VOCAB_SIZE (512 + N_MERGES + 2)
#define TABLE_SIZE (1 << 18)

/* Open-addressing string table mapping keys to integers. */
struct table {
    char **keys;
    int *vals;
};

static uint32_t hash(const char *s)
{
    uint32_t h = 2166136261u;

    while (*s)
        h = (h ^ (unsigned char)*s++) * 16777619u;
    return h;
}

static void table_put(struct table *t, const char *key, int val)
{
    uint32_t i = hash(key) & (TABLE_SIZE - 1);

    while (t->keys[i]) {
        if (strcmp(t->keys[i], key) == 0) {
            t->vals[i] = val; /* The last one wins, as in dict(zip()). */
            return;
        }
        i = (i + 1) & (TABLE_SIZE - 1);
    }
    t->keys[i] = sc_strdup(key);
    t->vals[i] = val;
}

static int table_get(const struct table *t, const char *key)
{
    uint32_t i = hash(key) & (TABLE_SIZE - 1);

    while (t->keys[i]) {
        if (strcmp(t->keys[i], key) == 0)
            return t->vals[i];
        i = (i + 1) & (TABLE_SIZE - 1);
    }
    return -1;
}

struct bpe_tokenizer {
    struct table vocab;     /* Symbol (UTF-8) -> token id. */
    struct table ranks;     /* "first second" -> merge rank. */
    char byte_char[256][3]; /* bytes_to_unicode as UTF-8 strings. */
};

/* bytes_to_unicode(): printable bytes map to themselves as code points,
 * the others to 256 + n, in byte order. */
static void bytes_to_unicode(int cp[256])
{
    int b, n = 0;

    for (b = 0; b < 256; b++) {
        if ((b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) ||
            (b >= 0xAE && b <= 0xFF))
            cp[b] = b;
        else
            cp[b] = 256 + n++;
    }
}

static void utf8(int cp, char *out)
{
    if (cp < 0x80) {
        out[0] = (char)cp;
        out[1] = '\0';
    }
    else {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        out[2] = '\0';
    }
}

/* The vocabulary: $SAM3CL_BPE, else the installed data folder, else the
 * source tree (for programs run from the build directory). */
static gzFile open_vocab(char **path)
{
    const char *env = getenv("SAM3CL_BPE");
    const char *cand[3] = {NULL, SAM3CL_DATADIR "/" VOCAB_FILE,
                           SAM3CL_SOURCE_DATADIR "/" VOCAB_FILE};
    gzFile fp = NULL;
    int i;

    if (env && *env)
        cand[0] = env;
    for (i = 0; i < 3 && !fp; i++)
        if (cand[i] && (fp = gzopen(cand[i], "rb")))
            *path = sc_strdup(cand[i]);
    if (!fp)
        sc_fatal(_("Text tokenizer vocabulary %s not found (searched "
                   "$SAM3CL_BPE and %s)"),
                 VOCAB_FILE, SAM3CL_DATADIR);
    return fp;
}

struct bpe_tokenizer *tokenizer_load(void)
{
    struct bpe_tokenizer *tk = sc_calloc(1, sizeof(*tk));
    char line[1024], sym[2048], *path = NULL;
    int cp[256], b, id = 0, n = 0;
    gzFile fp;

    tk->vocab.keys = sc_calloc(TABLE_SIZE, sizeof(char *));
    tk->vocab.vals = sc_calloc(TABLE_SIZE, sizeof(int));
    tk->ranks.keys = sc_calloc(TABLE_SIZE, sizeof(char *));
    tk->ranks.vals = sc_calloc(TABLE_SIZE, sizeof(int));

    /* Vocabulary: the 256 byte symbols in bytes_to_unicode order (bytes
     * that map to themselves first), the same with </w>, the merges, and
     * the start and end tokens. */
    bytes_to_unicode(cp);
    {
        int order[256], k = 0;

        for (b = 0; b < 256; b++)
            if (cp[b] < 256)
                order[k++] = b;
        for (b = 0; b < 256; b++)
            if (cp[b] >= 256)
                order[k++] = b;
        for (b = 0; b < 256; b++)
            utf8(cp[b], tk->byte_char[b]);
        for (k = 0; k < 256; k++)
            table_put(&tk->vocab, tk->byte_char[order[k]], id++);
        for (k = 0; k < 256; k++) {
            snprintf(sym, sizeof(sym), "%s</w>", tk->byte_char[order[k]]);
            table_put(&tk->vocab, sym, id++);
        }
    }

    fp = open_vocab(&path);
    sc_verbose(_("Text tokenizer vocabulary <%s>"), path);
    free(path);
    if (!gzgets(fp, line, sizeof(line)))
        sc_fatal(_("Empty tokenizer vocabulary"));
    while (n < N_MERGES && gzgets(fp, line, sizeof(line))) {
        char *sp;

        line[strcspn(line, "\r\n")] = '\0';
        sp = strchr(line, ' ');
        if (!sp)
            sc_fatal(_("Malformed tokenizer merge <%s>"), line);
        table_put(&tk->ranks, line, n++);
        *sp = '\0';
        snprintf(sym, sizeof(sym), "%s%s", line, sp + 1);
        table_put(&tk->vocab, sym, id++);
    }
    gzclose(fp);
    if (n != N_MERGES)
        sc_fatal(_("Tokenizer vocabulary has %d merges, expected %d"), n,
                 N_MERGES);
    table_put(&tk->vocab, "<start_of_text>", id++);
    table_put(&tk->vocab, "<end_of_text>", id++);
    if (id != VOCAB_SIZE)
        sc_fatal(_("Tokenizer vocabulary has %d symbols, expected %d"), id,
                 VOCAB_SIZE);
    return tk;
}

/* Byte-pair encode one pre-token (already mapped through
 * bytes_to_unicode), appending its ids. */
static void bpe(const struct bpe_tokenizer *tk, const char *const *chars,
                int nchars, int *ids, int *nids, int max)
{
    char **w = sc_malloc(nchars * sizeof(char *)), key[4096];
    int n = nchars, i, j;

    for (i = 0; i < n; i++) {
        if (i == n - 1)
            sc_asprintf(&w[i], "%s</w>", chars[i]);
        else
            w[i] = sc_strdup(chars[i]);
    }
    for (;;) {
        int best = -1, rank = 0x7fffffff;

        for (i = 0; i + 1 < n; i++) {
            int r;

            snprintf(key, sizeof(key), "%s %s", w[i], w[i + 1]);
            r = table_get(&tk->ranks, key);
            if (r >= 0 && r < rank) {
                rank = r;
                best = i;
            }
        }
        if (best < 0)
            break;
        {
            char *first = sc_strdup(w[best]), *second = sc_strdup(w[best + 1]);
            int m = 0;

            for (i = 0; i < n;) {
                if (i + 1 < n && strcmp(w[i], first) == 0 &&
                    strcmp(w[i + 1], second) == 0) {
                    char *merged;

                    sc_asprintf(&merged, "%s%s", first, second);
                    free(w[i]);
                    free(w[i + 1]);
                    w[m++] = merged;
                    i += 2;
                }
                else
                    w[m++] = w[i++];
            }
            n = m;
            free(first);
            free(second);
        }
        if (n == 1)
            break;
    }
    for (j = 0; j < n; j++) {
        int v = table_get(&tk->vocab, w[j]);

        if (v < 0)
            sc_fatal(_("Token <%s> missing from the vocabulary"), w[j]);
        if (*nids < max)
            ids[(*nids)++] = v;
        free(w[j]);
    }
    free(w);
}

int tokenizer_encode(const struct bpe_tokenizer *tk, const char *text, int *ids)
{
    static const char *contractions[] = {"'s", "'t",  "'re", "'ve",
                                         "'m", "'ll", "'d"};
    /* Room for every pre-token before the truncation to TOK_CONTEXT. */
    int all[1024], n = 0, i, k;
    size_t len = strlen(text);
    char *s = sc_malloc(len + 1);
    const char *chars[1024];
    size_t j = 0;

    /* whitespace_clean(basic_clean()).lower(), for ASCII text. */
    for (i = 0; text[i]; i++)
        if ((unsigned char)text[i] >= 0x80)
            sc_fatal(_("Text prompt <%s> is not plain ASCII"), text);
    for (i = 0; text[i]; i++) {
        if (isspace((unsigned char)text[i])) {
            if (j > 0 && s[j - 1] != ' ')
                s[j++] = ' ';
        }
        else
            s[j++] = (char)tolower((unsigned char)text[i]);
    }
    while (j > 0 && s[j - 1] == ' ')
        j--;
    s[j] = '\0';

    all[n++] = table_get(&tk->vocab, "<start_of_text>");
    /* The pre-tokenizing pattern: contractions, letter runs, single
     * digits, runs of other non-space characters. */
    for (i = 0; s[i];) {
        int start = i, end = i, matched = 0;

        if (s[i] == ' ') {
            i++;
            continue;
        }
        for (k = 0; k < 7 && !matched; k++) {
            size_t cl = strlen(contractions[k]);

            if (strncmp(s + i, contractions[k], cl) == 0) {
                end = i + (int)cl;
                matched = 1;
            }
        }
        if (!matched && isalpha((unsigned char)s[i])) {
            for (end = i; isalpha((unsigned char)s[end]); end++)
                ;
            matched = 1;
        }
        if (!matched && isdigit((unsigned char)s[i])) {
            end = i + 1;
            matched = 1;
        }
        if (!matched)
            for (end = i;
                 s[end] && s[end] != ' ' && !isalnum((unsigned char)s[end]);
                 end++)
                ;
        for (k = start; k < end; k++)
            chars[k - start] = tk->byte_char[(unsigned char)s[k]];
        bpe(tk, chars, end - start, all, &n, 1023);
        i = end;
    }
    all[n++] = table_get(&tk->vocab, "<end_of_text>");
    free(s);

    if (n > TOK_CONTEXT) {
        n = TOK_CONTEXT;
        all[n - 1] = table_get(&tk->vocab, "<end_of_text>");
    }
    memcpy(ids, all, n * sizeof(int));
    return n;
}

void tokenizer_free(struct bpe_tokenizer *tk)
{
    int i;

    if (!tk)
        return;
    for (i = 0; i < TABLE_SIZE; i++) {
        free(tk->vocab.keys[i]);
        free(tk->ranks.keys[i]);
    }
    free(tk->vocab.keys);
    free(tk->vocab.vals);
    free(tk->ranks.keys);
    free(tk->ranks.vals);
    free(tk);
}
