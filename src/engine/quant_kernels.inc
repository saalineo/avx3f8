/* Included twice by quant.c (SUF = avx2 / vnni). ACC(acc, |x|, sign(w,x)) adds 4 int8 products per int32 lane:
 * u8*s8 pair sums are <= 2*127*127 < 32767 so maddubs cannot saturate, and dpbusd has no intermediate rounding either,
 * so both variants give the exact same integers (hence the same floats). */
#define CAT_(a, b) a##_##b
#define CAT(a, b) CAT_(a, b)
#define K(n) CAT(n, SUF)

static inline float K(dot_row)(const int8_t *w, const float *ws, const int8_t *x, const float *xs, int cols, int gs) {
    const __m256i ones = _mm256_set1_epi16(1); (void)ones;
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < cols / gs; g++) {
        __m256i ia = _mm256_setzero_si256();
        for (int k = g * gs; k < (g + 1) * gs; k += 32) {
            __m256i xv = _mm256_load_si256((const __m256i *)(x + k));
            __m256i wv = _mm256_load_si256((const __m256i *)(w + k));
            ia = ACC(ia, _mm256_sign_epi8(xv, xv), _mm256_sign_epi8(wv, xv));
        }
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ia), _mm256_set1_ps(ws[g] * xs[g]), acc);
    }
    return hsum(acc);
}

/* One weight row against 4 tokens: the weight chunk is loaded once, |x| and sign(w,x) per token. */
static inline void K(dot_tok4)(float *o, int ldo, const int8_t *w, const float *wsr, const int8_t *x, int ldx,
                               const float *xs, int ldxs, int cols, int gs) {
    const __m256i ones = _mm256_set1_epi16(1); (void)ones;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    const int8_t *x0 = x, *x1 = x + ldx, *x2 = x + 2L * ldx, *x3 = x + 3L * ldx;
    for (int g = 0; g < cols / gs; g++) {
        __m256i i0 = _mm256_setzero_si256(), i1 = i0, i2 = i0, i3 = i0;
        for (int k = g * gs; k < (g + 1) * gs; k += 32) {
            __m256i wv = _mm256_load_si256((const __m256i *)(w + k));
            __m256i v0 = _mm256_load_si256((const __m256i *)(x0 + k)), v1 = _mm256_load_si256((const __m256i *)(x1 + k));
            __m256i v2 = _mm256_load_si256((const __m256i *)(x2 + k)), v3 = _mm256_load_si256((const __m256i *)(x3 + k));
            i0 = ACC(i0, _mm256_sign_epi8(v0, v0), _mm256_sign_epi8(wv, v0));
            i1 = ACC(i1, _mm256_sign_epi8(v1, v1), _mm256_sign_epi8(wv, v1));
            i2 = ACC(i2, _mm256_sign_epi8(v2, v2), _mm256_sign_epi8(wv, v2));
            i3 = ACC(i3, _mm256_sign_epi8(v3, v3), _mm256_sign_epi8(wv, v3));
        }
        float w_s = wsr[g];
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), _mm256_set1_ps(w_s * xs[g]), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), _mm256_set1_ps(w_s * xs[ldxs + g]), a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i2), _mm256_set1_ps(w_s * xs[2L * ldxs + g]), a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i3), _mm256_set1_ps(w_s * xs[3L * ldxs + g]), a3);
    }
    o[0] = hsum(a0); o[ldo] = hsum(a1); o[2L * ldo] = hsum(a2); o[3L * ldo] = hsum(a3);
}

static void K(matmul)(float *out, const int8_t *wq, const float *ws, const int8_t *xq, const float *xs,
                      int rows, int cols, int gs) {
    for (int r = 0; r < rows; r++) out[r] = K(dot_row)(wq + (long)r * cols, ws + (long)r * (cols / gs), xq, xs, cols, gs);
}

static void K(matmul_t)(float *out, int ldo, const int8_t *wq, const float *ws, const int8_t *xq, int ldx,
                        const float *xs, int ldxs, int T, int rows, int cols, int gs) {
    for (int r = 0; r < rows; r++) {
        const int8_t *w = wq + (long)r * cols;
        const float *wsr = ws + (long)r * (cols / gs);
        int t = 0;
        for (; t + 4 <= T; t += 4)
            K(dot_tok4)(out + (long)t * ldo + r, ldo, w, wsr, xq + (long)t * ldx, ldx, xs + (long)t * ldxs, ldxs, cols, gs);
        for (; t < T; t++) out[(long)t * ldo + r] = K(dot_row)(w, wsr, xq + (long)t * ldx, xs + (long)t * ldxs, cols, gs);
    }
}

#undef K
#undef CAT
#undef CAT_
