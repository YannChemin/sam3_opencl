/* SPDX-License-Identifier: Unlicense */

#ifndef SAM3CL_TOKENIZER_H
#define SAM3CL_TOKENIZER_H

#define TOK_CONTEXT 32 /* SAM 3 text context length. */

struct bpe_tokenizer;

/* Load CLIP's byte-pair encoding vocabulary (bpe_simple_vocab_16e6.txt.gz),
 * looked up in $SAM3CL_BPE and the installed data folder. Fatal if it is
 * not found. */
struct bpe_tokenizer *tokenizer_load(void);

/* Tokenize text as SimpleTokenizer does for SAM 3 (lower-case cleaning,
 * start and end tokens, truncation to TOK_CONTEXT). Writes the token
 * ids to ids[TOK_CONTEXT] and returns their number, padding excluded.
 * Fatal for non-ASCII text, which needs Unicode cleaning the library does
 * not implement. */
int tokenizer_encode(const struct bpe_tokenizer *tk, const char *text,
                     int *ids);

void tokenizer_free(struct bpe_tokenizer *tk);

#endif /* SAM3CL_TOKENIZER_H */
