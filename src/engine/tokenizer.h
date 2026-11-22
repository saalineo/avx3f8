#pragma once
#include <stddef.h>
#include <stdint.h>

/* Tokenizer blob (little endian; every section 64-byte aligned, used in place):
 *   tok_header (128 B) | u32 offs[vocab+1] into pool | f32 score[vocab] (type 0) |
 *   u32 byte_to_id[256] (type 1) | u32 merges[n][3] = {a, b, merged id}, index = rank (type 1) | pool
 * type 0: llama2.c SentencePiece-style (scores pick merges, <0xHH> byte-fallback tokens).
 * type 1: byte-level BPE; pool pieces are already raw bytes (exporter undoes the GPT-2 byte<->unicode map). */
#define TOK_MAGIC 0x54335641u   /* "AV3T" */
#define TOK_NONE 0xFFFFFFFFu

struct tok_header {
    uint32_t magic, version, type, vocab, max_len, bos, eos;
    uint32_t im_start, im_end, think_start, think_end, nl;
    uint32_t n_merges, off_offs, off_scores, off_b2i, off_merges, off_pool;
    uint32_t pad[14];
};

struct tokenizer {
    const struct tok_header *h;
    const uint32_t *offs, *b2i, *merges;
    const float *scores;
    const uint8_t *pool;
    uint32_t *sorted;      /* type 0: ids sorted by piece bytes */
    uint32_t *ht;          /* type 1: open-addressing (a,b) -> merge index+1 */
    uint32_t ht_mask;
    uint8_t scratch;
};

int tok_init(struct tokenizer *t, const void *blob, size_t size);   /* 0 ok, -1 error */
/* Encodes NUL-terminated UTF-8 text. type 0 adds BOS (and the SentencePiece dummy-prefix space) when bos != 0.
 * Returns token count, or -1 if max_out is too small. No special-token parsing: callers insert ids directly. */
int tok_encode(const struct tokenizer *t, const char *text, int bos, int *out, int max_out);
/* Bytes for token id (after prev); *len set. Pointer valid until the next call. */
const uint8_t *tok_piece(struct tokenizer *t, int prev, int id, int *len);

/* One user turn of the chat template, built from the blob's special-token ids (not hard-coded text):
 *   [<|im_end|> "\n"]  (continuing a conversation: closes the previous assistant turn)
 *   <|im_start|> "user\n" msg <|im_end|> "\n" <|im_start|> "assistant\n" [<think> "\n\n" </think> "\n\n"]
 * The think block is the non-thinking-mode prefix. Tokenizers without chat tokens get plain text (BOS when first).
 * msg must be a single line. Returns the token count or -1 if max_out is too small. */
/* *think_tail (optional) = number of trailing think-block tokens, which a caller keeping history must drop again. */
int tok_chat_turn(const struct tokenizer *t, int first, const char *msg, int *out, int max_out, int *think_tail);
