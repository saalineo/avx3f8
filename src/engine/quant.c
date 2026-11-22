#include "quant.h"
#include "../math.h"

static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

void q8_quantize(int8_t *q, float *s, const float *x, int n, int gs) {
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int g = 0; g < n / gs; g++) {
        const float *xg = x + g * gs;
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < gs; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(xg + i), absm));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float m = _mm_cvtss_f32(m4);
        s[g] = m / 127.0f;
        __m256 inv = _mm256_set1_ps(m > 0 ? 127.0f / m : 0.0f);
        for (int i = 0; i < gs; i += 32) {
            __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + i), inv));
            __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + i + 8), inv));
            __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + i + 16), inv));
            __m256i d = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + i + 24), inv));
            __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
            _mm256_storeu_si256((__m256i *)(q + g * gs + i), _mm256_permutevar8x32_epi32(p, fix));
        }
    }
}

static int use_vnni;
void q8_use_vnni(int on) { use_vnni = on; }

#define SUF avx2
#define ACC(a, ax, sw) _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sw), ones))
#include "quant_kernels.inc"
#undef SUF
#undef ACC

#pragma GCC push_options
#pragma GCC target("avx512vnni,avx512vl")   /* EVEX vpdpbusd on ymm; caller must have enabled XCR0 opmask/ZMM state */
#define SUF vnni
#define ACC(a, ax, sw) _mm256_dpbusd_epi32(a, ax, sw)
#include "quant_kernels.inc"
#undef SUF
#undef ACC
#pragma GCC pop_options

void (*av_parallel)(av_range_fn fn, void *ctx, int n, int align);
#define PAR_MIN_ROWS 256   /* below this the barrier costs more than it saves */

struct mm_ctx {
    float *out; int ldo; const int8_t *wq; const float *ws; const int8_t *xq; int ldx; const float *xs; int ldxs;
    int T, cols, gs;
};

static void mm_range(void *c, int r0, int r1) {
    const struct mm_ctx *m = c;
    const int8_t *w = m->wq + (long)r0 * m->cols;
    const float *ws = m->ws + (long)r0 * (m->cols / m->gs);
    if (m->T == 1) {
        if (use_vnni) matmul_vnni(m->out + r0, w, ws, m->xq, m->xs, r1 - r0, m->cols, m->gs);
        else matmul_avx2(m->out + r0, w, ws, m->xq, m->xs, r1 - r0, m->cols, m->gs);
    } else {
        if (use_vnni) matmul_t_vnni(m->out + r0, m->ldo, w, ws, m->xq, m->ldx, m->xs, m->ldxs, m->T, r1 - r0, m->cols, m->gs);
        else matmul_t_avx2(m->out + r0, m->ldo, w, ws, m->xq, m->ldx, m->xs, m->ldxs, m->T, r1 - r0, m->cols, m->gs);
    }
}

static void run_rows(struct mm_ctx *m, int rows) {
    if (av_parallel && rows >= PAR_MIN_ROWS) av_parallel(mm_range, m, rows, 8);
    else mm_range(m, 0, rows);
}

void q8_matmul(float *out, const int8_t *wq, const float *ws, const int8_t *xq, const float *xs,
               int rows, int cols, int gs) {
    struct mm_ctx m = { out, 0, wq, ws, xq, 0, xs, 0, 1, cols, gs };
    run_rows(&m, rows);
}

void q8_matmul_t(float *out, int ldo, const int8_t *wq, const float *ws, const int8_t *xq, int ldx,
                 const float *xs, int ldxs, int T, int rows, int cols, int gs) {
    struct mm_ctx m = { out, ldo, wq, ws, xq, ldx, xs, ldxs, T, cols, gs };
    run_rows(&m, rows);
}
