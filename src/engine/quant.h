#pragma once
#include <stdint.h>

/* Q8_0 activations: q[n] int8, s[n/gs] fp32 (s = max|x|/127). n multiple of gs, gs multiple of 32, 32B-aligned buffers. */
void q8_quantize(int8_t *q, float *s, const float *x, int n, int gs);

/* out[r] = dot(W[r], x) for r<rows. W: rows x cols int8 (row stride cols) + fp32 scales [rows*cols/gs]. */
void q8_matmul(float *out, const int8_t *wq, const float *ws, const int8_t *xq, const float *xs,
               int rows, int cols, int gs);

/* Batched: T activation vectors (xq row stride ldx bytes, xs row stride ldxs) against the same weights; out[t*ldo + r].
 * Each weight row is loaded once per 4 tokens. Per (row, token) the arithmetic is identical to q8_matmul. */
void q8_matmul_t(float *out, int ldo, const int8_t *wq, const float *ws, const int8_t *xq, int ldx,
                 const float *xs, int ldxs, int T, int rows, int cols, int gs);

/* Runtime dispatch: nonzero selects the AVX512-VNNI(+VL) vpdpbusd kernels. Same integer results as the AVX2 kernels.
 * Only call with nonzero after the CPU check and XCR0 opmask/ZMM enable (cpu_init does both). */
void q8_use_vnni(int on);

/* Optional parallel-for, installed by the platform (kernel: smp.c). av_parallel(fn, ctx, n, align) must call fn(ctx, r0, r1)
 * over disjoint ranges that cover [0, n) -- possibly on several cores, range starts multiples of align -- and return only
 * when all are done. Used for matmul rows (align 8) and attention (token, head) tasks (align 1). Every item is computed by
 * the same code in the same order whatever the split, so results are bit-identical. NULL: the calling core does it all. */
typedef void (*av_range_fn)(void *ctx, int r0, int r1);
extern void (*av_parallel)(av_range_fn fn, void *ctx, int n, int align);
