#include "engine.h"
#include "platform.h"
#include "quant.h"
#include "../math.h"

static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    __m256 a = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) { __m256 v = _mm256_loadu_ps(x + i); a = _mm256_fmadd_ps(v, v, a); }
    float ss = 1.0f / av_sqrtf(hsum(a) / (float)n + eps);
    __m256 s = _mm256_set1_ps(ss);
    for (int i = 0; i < n; i += 8)
        _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_loadu_ps(w + i), _mm256_mul_ps(s, _mm256_loadu_ps(x + i))));
}

static float dotf(const float *a, const float *b, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    return hsum(acc);
}

/* KV cache access, fp32 or fp16 (F16C). off is in elements. */
#define F16(v) _mm256_cvtps_ph((v), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)
static void kv_store(void *c, int f16, size_t off, const float *src, int n) {
    if (!f16) { float *d = (float *)c + off; for (int i = 0; i < n; i++) d[i] = src[i]; return; }
    uint16_t *d = (uint16_t *)c + off;
    for (int i = 0; i < n; i += 8) _mm_storeu_si128((__m128i *)(d + i), F16(_mm256_loadu_ps(src + i)));
}
static float kv_dot(const float *q, const void *c, int f16, size_t off, int n) {
    if (!f16) return dotf(q, (const float *)c + off, n);
    const uint16_t *k = (const uint16_t *)c + off;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i))), acc);
    return hsum(acc);
}
static void kv_axpy(float *o, float a, const void *c, int f16, size_t off, int n) {   /* o += a * v */
    __m256 av = _mm256_set1_ps(a);
    for (int i = 0; i < n; i += 8) {
        __m256 v = f16 ? _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)((const uint16_t *)c + off + i)))
                       : _mm256_loadu_ps((const float *)c + off + i);
        _mm256_storeu_ps(o + i, _mm256_fmadd_ps(av, v, _mm256_loadu_ps(o + i)));
    }
}

/* In place over a[0..n); a must have room up to the next multiple of 8. */
static void softmax(float *a, int n) {
    int n8 = (n + 7) & ~7;
    for (int i = n; i < n8; i++) a[i] = -1e30f;
    __m256 m = _mm256_set1_ps(-1e30f);
    for (int i = 0; i < n8; i += 8) m = _mm256_max_ps(m, _mm256_loadu_ps(a + i));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    __m256 mx = _mm256_set1_ps(_mm_cvtss_f32(m4)), sum = _mm256_setzero_ps();
    for (int i = 0; i < n8; i += 8) {
        __m256 e = av_exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(a + i), mx));
        _mm256_storeu_ps(a + i, e);
        sum = _mm256_add_ps(sum, e);
    }
    __m256 inv = _mm256_set1_ps(1.0f / hsum(sum));
    for (int i = 0; i < n8; i += 8) _mm256_storeu_ps(a + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), inv));
}

static void rope(float *v, int heads, int hd, int interleaved, const float *c, const float *s) {
    int half = hd / 2;
    for (int h = 0; h < heads; h++) {
        float *p = v + h * hd;
        for (int i = 0; i < half; i++) {
            int i0 = interleaved ? 2 * i : i, i1 = interleaved ? 2 * i + 1 : i + half;
            float a = p[i0], b = p[i1];
            p[i0] = a * c[i] - b * s[i];
            p[i1] = a * s[i] + b * c[i];
        }
    }
}

/* Quantize T input rows once (Q8 mode), then run any number of matmuls on them. x rows are ldx floats apart. */
static void prep(struct engine *e, const float *x, int ldx, int n, int T) {
    if (e->fp32) return;
    for (int t = 0; t < T; t++) q8_quantize(e->xq + (long)t * e->big, e->xs + (long)t * (e->big / e->gs), x + (long)t * ldx, n, e->gs);
}
static void mm(const struct engine *e, float *out, int ldo, const struct qmat *m, const float *x, int ldx, int T) {
    if (m->f) {
        for (int t = 0; t < T; t++)
            for (int r = 0; r < m->rows; r++) out[(long)t * ldo + r] = dotf(m->f + (long)r * m->cols, x + (long)t * ldx, m->cols);
    } else if (T == 1) {
        q8_matmul(out, m->q, m->s, e->xq, e->xs, m->rows, m->cols, e->gs);
    } else {
        q8_matmul_t(out, ldo, m->q, m->s, e->xq, e->big, e->xs, e->big / e->gs, T, m->rows, m->cols, e->gs);
    }
}

static struct qmat qmat_at(const uint8_t *base, uint64_t off, int rows, int cols, int fp32) {
    struct qmat m = { (const int8_t *)(base + off), 0, 0, rows, cols };
    if (fp32) m.f = (const float *)(base + off);
    else m.s = (const float *)(base + off + (((uint64_t)rows * cols + 63) & ~63ULL));
    return m;
}

struct engine *engine_create(const void *blob, size_t size, int max_ctx, int kv_f16) {
    const struct av_header *h = blob;
    const uint8_t *b = blob;
    if (size < sizeof *h || h->magic != AV_MAGIC || h->version != 1 || (h->quant != 8 && h->quant != 32) || h->total_size != size ||
        ((uintptr_t)blob & 63)) { plat_log("engine: bad blob header\n"); return 0; }
    if (h->group % 32 || h->dim % h->group || h->hidden % h->group || (h->n_heads * h->head_dim) % h->group ||
        h->head_dim % 8 || h->n_heads % h->n_kv_heads) { plat_log("engine: unsupported dims\n"); return 0; }
    uint64_t nt = 3 + (uint64_t)AV_NL * h->n_layers;
    if (h->n_tensors != nt || h->table_off + 8 * nt > size) { plat_log("engine: bad tensor table\n"); return 0; }
    const uint64_t *t = (const uint64_t *)(b + h->table_off);
    for (uint64_t i = 0; i < nt; i++) if (t[i] > size || (t[i] & 63)) { plat_log("engine: bad tensor offset\n"); return 0; }

    struct engine *e = plat_calloc(sizeof *e);
    if (!e) return 0;
    e->dim = h->dim; e->hidden = h->hidden; e->n_layers = h->n_layers; e->n_heads = h->n_heads;
    e->n_kv = h->n_kv_heads; e->hd = h->head_dim; e->vocab = h->vocab; e->gs = h->group; e->eps = h->norm_eps;
    e->q_dim = e->n_heads * e->hd; e->kv_dim = e->n_kv * e->hd;
    e->ctx = max_ctx < (int)h->max_seq ? max_ctx : (int)h->max_seq;
    e->rope_interleaved = !!(h->flags & AV_FLAG_ROPE_INTERLEAVED);
    e->qk_norm = !!(h->flags & AV_FLAG_QK_NORM);
    e->fp32 = h->quant == 32;
    e->kv16 = !!kv_f16;
    e->emb = qmat_at(b, t[0], e->vocab, e->dim, e->fp32);
    e->final_norm = (const float *)(b + t[1]);
    e->cls = (h->flags & AV_FLAG_TIED) ? e->emb : qmat_at(b, t[2], e->vocab, e->dim, e->fp32);
    e->layers = plat_calloc(sizeof(struct layer) * e->n_layers);
    if (!e->layers) return 0;
    for (int l = 0; l < e->n_layers; l++) {
        const uint64_t *lt = t + 3 + (uint64_t)AV_NL * l;
        struct layer *L = &e->layers[l];
        L->att_norm = (const float *)(b + lt[0]);
        L->wq = qmat_at(b, lt[1], e->q_dim, e->dim, e->fp32);
        L->wk = qmat_at(b, lt[2], e->kv_dim, e->dim, e->fp32);
        L->wv = qmat_at(b, lt[3], e->kv_dim, e->dim, e->fp32);
        L->wo = qmat_at(b, lt[4], e->dim, e->q_dim, e->fp32);
        if (e->qk_norm) { L->q_norm = (const float *)(b + lt[5]); L->k_norm = (const float *)(b + lt[6]); }
        L->ffn_norm = (const float *)(b + lt[7]);
        L->w1 = qmat_at(b, lt[8], e->hidden, e->dim, e->fp32);
        L->w2 = qmat_at(b, lt[9], e->dim, e->hidden, e->fp32);
        L->w3 = qmat_at(b, lt[10], e->hidden, e->dim, e->fp32);
    }
    int big = e->dim > e->hidden ? e->dim : e->hidden;
    if (e->q_dim > big) big = e->q_dim;
    e->big = big;
    const int TL = AV_TILE;
    size_t kv = (size_t)e->n_layers * e->n_kv * e->ctx * e->hd * (e->kv16 ? 2 : 4);
    e->x = plat_calloc(4 * TL * e->dim); e->xb = plat_calloc(4 * TL * big); e->xb2 = plat_calloc(4 * TL * e->dim);
    e->hb = plat_calloc(4 * TL * e->hidden); e->hb2 = plat_calloc(4 * TL * e->hidden);
    e->q = plat_calloc(4 * TL * e->q_dim); e->k = plat_calloc(4 * TL * e->kv_dim); e->v = plat_calloc(4 * TL * e->kv_dim);
    e->att = plat_calloc(4 * (size_t)AV_TILE * e->n_heads * (e->ctx + 8)); e->logits = plat_calloc(4 * e->vocab);
    e->xq = plat_calloc((size_t)TL * big); e->xs = plat_calloc(4 * (size_t)TL * (big / e->gs));
    e->cos = plat_calloc(4 * e->ctx * (e->hd / 2)); e->sin = plat_calloc(4 * e->ctx * (e->hd / 2));
    e->kc = plat_calloc(kv); e->vc = plat_calloc(kv);
    if (!(e->x && e->xb && e->xb2 && e->hb && e->hb2 && e->q && e->k && e->v && e->att && e->logits && e->xq &&
          e->xs && e->cos && e->sin && e->kc && e->vc)) { plat_log("engine: out of memory\n"); return 0; }
    for (int p = 0; p < e->ctx; p++)
        for (int i = 0; i < e->hd / 2; i++) {
            float freq = 1.0f / av_powf(h->rope_theta, (float)(2 * i) / (float)e->hd), val = (float)p * freq;
            e->cos[p * (e->hd / 2) + i] = av_cosf(val);
            e->sin[p * (e->hd / 2) + i] = av_sinf(val);
        }
    return e;
}

struct att_ctx { struct engine *e; int l, pos0, rep; };

/* Attention for tasks r0..r1-1 (task = token * n_heads + head). Scratch row = att + r0*(ctx+8): ranges have distinct r0 and
 * run their tasks one after another, so no two cores share scratch; every task does exactly what the serial code did. */
static void att_range(void *c, int r0, int r1) {
    const struct att_ctx *a = c;
    struct engine *e = a->e;
    const int hd = e->hd, nkv = e->n_kv, ctx = e->ctx, big = e->big;
    float *att = e->att + (size_t)r0 * (ctx + 8);
    for (int i = r0; i < r1; i++) {
        const int t = i / e->n_heads, h = i % e->n_heads, pos = a->pos0 + t;
        const float *qh = e->q + (long)t * e->q_dim + h * hd;
        size_t base = (((size_t)a->l * nkv + h / a->rep) * ctx) * hd;
        for (int p = 0; p <= pos; p++) att[p] = kv_dot(qh, e->kc, e->kv16, base + (size_t)p * hd, hd) / av_sqrtf((float)hd);
        softmax(att, pos + 1);
        float *o = e->xb + (long)t * big + h * hd;
        for (int j = 0; j < hd; j++) o[j] = 0;
        for (int p = 0; p <= pos; p++) kv_axpy(o, att[p], e->vc, e->kv16, base + (size_t)p * hd, hd);
    }
}

/* T tokens at positions pos0..pos0+T-1 through all layers. K/V of the whole tile are cached before attention runs;
 * token t only reads positions <= pos0+t, so the result is the same as feeding the tokens one at a time. */
static float *forward_t(struct engine *e, const int *tok, int T, int pos0, int want_logits) {
    const int dim = e->dim, hd = e->hd, nkv = e->n_kv, ctx = e->ctx, half = hd / 2, big = e->big, rep = e->n_heads / nkv;
    for (int t = 0; t < T; t++) {   /* embedding rows -> fp32 */
        float *x = e->x + (long)t * dim;
        if (e->fp32) for (int i = 0; i < dim; i++) x[i] = e->emb.f[(long)tok[t] * dim + i];
        else {
            const int8_t *r = e->emb.q + (long)tok[t] * dim;
            const float *s = e->emb.s + (long)tok[t] * (dim / e->gs);
            for (int i = 0; i < dim; i++) x[i] = (float)r[i] * s[i / e->gs];
        }
    }
    for (int l = 0; l < e->n_layers; l++) {
        const struct layer *L = &e->layers[l];
        for (int t = 0; t < T; t++) rmsnorm(e->xb + (long)t * big, e->x + (long)t * dim, L->att_norm, dim, e->eps);
        prep(e, e->xb, big, dim, T);
        mm(e, e->q, e->q_dim, &L->wq, e->xb, big, T);
        mm(e, e->k, e->kv_dim, &L->wk, e->xb, big, T);
        mm(e, e->v, e->kv_dim, &L->wv, e->xb, big, T);
        for (int t = 0; t < T; t++) {
            const int pos = pos0 + t;
            float *q = e->q + (long)t * e->q_dim, *k = e->k + (long)t * e->kv_dim, *v = e->v + (long)t * e->kv_dim;
            if (e->qk_norm) {
                for (int h = 0; h < e->n_heads; h++) rmsnorm(q + h * hd, q + h * hd, L->q_norm, hd, e->eps);
                for (int h = 0; h < nkv; h++) rmsnorm(k + h * hd, k + h * hd, L->k_norm, hd, e->eps);
            }
            rope(q, e->n_heads, hd, e->rope_interleaved, e->cos + pos * half, e->sin + pos * half);
            rope(k, nkv, hd, e->rope_interleaved, e->cos + pos * half, e->sin + pos * half);
            for (int h = 0; h < nkv; h++) {   /* cache layout [layer][kv head][pos][hd] */
                size_t o = (((size_t)l * nkv + h) * ctx + pos) * hd;
                kv_store(e->kc, e->kv16, o, k + h * hd, hd);
                kv_store(e->vc, e->kv16, o, v + h * hd, hd);
            }
        }
        {   /* attention: independent (token, head) tasks, spread over cores when the context is long enough to matter */
            struct att_ctx a = { e, l, pos0, rep };
            int tasks = T * e->n_heads;
            if (av_parallel && pos0 + T >= 32) av_parallel(att_range, &a, tasks, 1);
            else att_range(&a, 0, tasks);
        }
        prep(e, e->xb, big, e->q_dim, T);
        mm(e, e->xb2, dim, &L->wo, e->xb, big, T);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < dim; i += 8) {
                float *x = e->x + (long)t * dim;
                _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(e->xb2 + (long)t * dim + i)));
            }

        for (int t = 0; t < T; t++) rmsnorm(e->xb + (long)t * big, e->x + (long)t * dim, L->ffn_norm, dim, e->eps);
        prep(e, e->xb, big, dim, T);
        mm(e, e->hb, e->hidden, &L->w1, e->xb, big, T);
        mm(e, e->hb2, e->hidden, &L->w3, e->xb, big, T);
        for (long i = 0; i < (long)T * e->hidden; i += 8) {   /* silu(h1) * h3 */
            __m256 v = _mm256_loadu_ps(e->hb + i);
            __m256 sg = _mm256_div_ps(_mm256_set1_ps(1.0f),
                                      _mm256_add_ps(_mm256_set1_ps(1.0f), av_exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), v))));
            _mm256_storeu_ps(e->hb + i, _mm256_mul_ps(_mm256_mul_ps(v, sg), _mm256_loadu_ps(e->hb2 + i)));
        }
        prep(e, e->hb, e->hidden, e->hidden, T);
        mm(e, e->xb, big, &L->w2, e->hb, e->hidden, T);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < dim; i += 8) {
                float *x = e->x + (long)t * dim;
                _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(e->xb + (long)t * big + i)));
            }
    }
    if (!want_logits) return 0;
    float *xl = e->x + (long)(T - 1) * dim;   /* only the last token's logits are needed */
    rmsnorm(xl, xl, e->final_norm, dim, e->eps);
    prep(e, xl, dim, dim, 1);
    mm(e, e->logits, e->vocab, &e->cls, xl, dim, 1);
    return e->logits;
}

float *engine_forward(struct engine *e, int token, int pos) { return forward_t(e, &token, 1, pos, 1); }

float *engine_prefill(struct engine *e, const int *tokens, int n, int pos0) {
    float *r = 0;
    for (int i = 0; i < n; i += AV_TILE) {
        int T = n - i < AV_TILE ? n - i : AV_TILE;
        r = forward_t(e, tokens + i, T, pos0 + i, i + T >= n);
    }
    return r;
}

int engine_argmax(const struct engine *e) {
    int best = 0;
    for (int i = 1; i < e->vocab; i++) if (e->logits[i] > e->logits[best]) best = i;
    return best;
}

int engine_sample(const struct engine *e, int temp_milli, int topk, uint64_t *rng) {
    if (temp_milli <= 0 || topk <= 1) return engine_argmax(e);
    if (topk > 40) topk = 40;
    float tv[40]; int ti[40], n = 0;
    const float *l = e->logits;
    for (int i = 0; i < e->vocab; i++) {   /* insertion into a sorted top-k; strict compares keep the earlier index on ties */
        float v = l[i];
        if (n == topk && !(v > tv[n - 1])) continue;
        int j = n < topk ? n++ : n - 1;
        while (j > 0 && tv[j - 1] < v) { tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; j--; }
        tv[j] = v; ti[j] = i;
    }
    float p[40], sum = 0, inv_t = 1000.0f / (float)temp_milli;
    for (int i = 0; i < n; i++) { p[i] = av_expf((tv[i] - tv[0]) * inv_t); sum += p[i]; }
    uint64_t x = *rng ? *rng : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *rng = x;
    float u = (float)((x * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f) * sum, c = 0;
    for (int i = 0; i < n; i++) { c += p[i]; if (u < c) return ti[i]; }
    return ti[n - 1];
}
