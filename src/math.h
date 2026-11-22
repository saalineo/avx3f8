#pragma once
/* No libm: everything the engine needs. Names are av_-prefixed so tests can compare against libm in one binary.
 * Scalar functions take/return float, so only AVX code may call them; the no-SIMD side sees only the int selftest. */

/* 8-lane ymm vfmadd231ps: lane i = (i+1)*2 + 0.25; returns sum*1000 (expected 74000). */
int avx2_fma_selftest(void);

#ifdef __AVX2__
#ifndef _MM_MALLOC_H_INCLUDED
#define _MM_MALLOC_H_INCLUDED   /* freestanding: keep immintrin.h from pulling in <stdlib.h> */
#endif
#include <immintrin.h>

/* exp(x) for 8 lanes: x<-87.3365 -> 0, x>88 -> +inf (2^n must stay a normal float; softmax/SiLU never go there). Cephes polynomial, ~1-2 ulp. */
static inline __m256 av_exp256_ps(__m256 x) {
    const __m256 inf = _mm256_set1_ps(__builtin_inff());
    __m256 over = _mm256_cmp_ps(x, _mm256_set1_ps(88.0f), _CMP_GT_OQ);
    __m256 under = _mm256_cmp_ps(x, _mm256_set1_ps(-87.3365f), _CMP_LT_OQ);
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3365f)), _mm256_set1_ps(88.0f));
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(_mm256_mul_ps(y, r), r, _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    y = _mm256_mul_ps(y, _mm256_castsi256_ps(e));
    y = _mm256_blendv_ps(y, inf, over);
    return _mm256_andnot_ps(under, y);
}
#endif

float av_sqrtf(float x);     /* correctly rounded (sqrtss) */
float av_fabsf(float x);
float av_expf(float x);
float av_sinf(float x);      /* double-precision internally: result is the correctly rounded float in practice */
float av_cosf(float x);
float av_powf(float x, float y);   /* x > 0 only */
