#pragma once
#include <stddef.h>
#include <stdint.h>

/* Model blob (little endian, every tensor 64-byte aligned, used in place):
 *   av_header (128 B) | u64 table[n_tensors] | tensors...
 * Table: [0]=tok_emb [1]=final_norm [2]=cls (0 when tied), then AV_NL entries per layer:
 *   att_norm wq wk wv wo q_norm k_norm ffn_norm w1 w2 w3   (q_norm/k_norm are 0 without QK-norm).
 * Norms: fp32. quant=8: matrices are int8 [rows*cols] (padded to 64 B) followed by fp32 scales [rows*cols/group] (Q8_0).
 * quant=32: matrices are plain fp32 [rows*cols]; a slow ground-truth mode for tests, never used on the kernel path. */
#define AV_MAGIC 0x46335641u   /* "AV3F" */
#define AV_FLAG_ROPE_INTERLEAVED 1u   /* RoPE pairs (2i,2i+1) (llama2.c) instead of (i,i+hd/2) (HF) */
#define AV_FLAG_QK_NORM 2u
#define AV_FLAG_TIED 4u               /* classifier = tok_emb */
#define AV_NL 11
#define AV_TILE 8   /* prompt tokens processed together in prefill */

struct av_header {
    uint32_t magic, version, dim, hidden, n_layers, n_heads, n_kv_heads, head_dim, vocab, max_seq;
    uint32_t quant, group, flags;
    float rope_theta, norm_eps;
    uint32_t pad;
    uint64_t table_off, n_tensors, total_size;
    uint8_t reserved[40];
};

struct qmat { const int8_t *q; const float *s; const float *f; int rows, cols; };   /* f != 0: fp32 weights (test mode) */
struct layer {
    const float *att_norm, *q_norm, *k_norm, *ffn_norm;
    struct qmat wq, wk, wv, wo, w1, w2, w3;
};

struct engine {
    int dim, hidden, n_layers, n_heads, n_kv, hd, vocab, ctx, gs, q_dim, kv_dim, big, rope_interleaved, qk_norm, fp32, kv16;
    float eps;
    struct qmat emb, cls;
    const float *final_norm;
    struct layer *layers;
    /* state: per-token activation rows for AV_TILE tokens; row strides dim / big / hidden / q_dim / kv_dim */
    float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits, *xs, *cos, *sin;
    void *kc, *vc;   /* [layer][kv head][pos][hd], fp16 (uint16_t) when kv16 else fp32 */
    int8_t *xq;
};

/* NULL on a malformed blob. ctx is capped to the model's max_seq. Weights are used in place.
 * kv_f16 != 0 stores the KV cache as IEEE half (half the memory traffic; values must stay below 65504). */
struct engine *engine_create(const void *blob, size_t size, int max_ctx, int kv_f16);
/* Runs one token at position pos (0-based, pos < ctx); returns logits[vocab] owned by the engine. */
float *engine_forward(struct engine *e, int token, int pos);
/* Feeds n prompt tokens at positions pos0.. in tiles of AV_TILE (weights read once per tile) and returns the logits
 * after the last one. Bit-identical to n engine_forward calls. */
float *engine_prefill(struct engine *e, const int *tokens, int n, int pos0);
int engine_argmax(const struct engine *e);

/* Next token from the current logits. temp_milli <= 0 or topk <= 1: greedy. Otherwise temperature = temp_milli/1000 over
 * the topk (<= 40) largest logits (partial selection, never a full sort), drawn with *rng (xorshift64*; seed != 0). */
int engine_sample(const struct engine *e, int temp_milli, int topk, uint64_t *rng);
