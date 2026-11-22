/* Hosted harness: the engine/ sources compiled unchanged as a Linux program.
 *   host_main gen   MODEL TOK "prompt" STEPS [ids_out]       greedy generate, llama2.c run.c loop semantics
 *   host_main force MODEL TOK IDS_FILE                       teacher-forced: argmax after each given token
 *   host_main enc   TOK "text"                               token ids of text (no BOS), one per line
 *   host_main prefcheck MODEL TOK "text"                      logits after engine_prefill vs token-by-token: bitwise
 *   host_main logitdiff MODEL TOK IDS [F32MODEL]              logit error: fp16 KV cache vs fp32 KV cache (same Q8 weights),
 *                                                              and Q8 weights vs fp32 weights for scale
 *   host_main chatenc TOK FIRST(0|1) "message"                 ids of one chat-template user turn
 *   host_main chat MODEL TOK "msg1" "msg2" ...                 the kernel REPL's multi-turn logic (greedy), replies on stdout
 *   host_main sampletest                                      engine_sample frequencies vs softmax(top-k / T)
 *   env: TEMP=milli TOPK=k SEED=n for gen (default greedy), KV32=1, NOVNNI=1, PREFILL=1
 *   host_main math                                           expf/sinf/cosf/powf vs libm (double) accuracy
 * Token ids go to stdout, one per line. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "engine/engine.h"
#include "engine/tokenizer.h"
#include "engine/quant.h"
#include "engine/chat.h"
#include "../src/math.h"

static void *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    void *p = aligned_alloc(64, (*n + 63) & ~63ul);
    if (fread(p, 1, *n, f) != *n) { perror("read"); exit(1); }
    fclose(f);
    return p;
}

/* "@path" reads the text from a file verbatim (bash $(...) would strip trailing newlines). */
static const char *arg_text(const char *a) {
    if (a[0] != '@') return a;
    size_t n; char *p = slurp(a + 1, &n); p = realloc(p, n + 1); p[n] = 0;
    return p;
}

/* Row-split hook for the invariance test: uneven chunks (multiples of 8 except the tail), executed in reverse order. */
static void split_run(av_range_fn fn, void *ctx, int rows, int align) {
    int cut[5] = { 0, rows / 5 / align * align, rows * 3 / 5 / align * align, (rows * 4 / 5 + align - 1) / align * align, rows };
    for (int i = 3; i >= 0; i--) if (cut[i] < cut[i + 1]) fn(ctx, cut[i], cut[i + 1]);
}

static void host_emit(const uint8_t *p, int n, void *arg) { (void)arg; fwrite(p, 1, n, stdout); }

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static int ulp_diff(float a, float b) {
    int x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4);
    return abs(x - y);
}

static int math_test(void) {
    double maxrel = 0; float worst = 0; int maxulp = 0; long n = 0;
    for (uint32_t u = 0; u < 0x80000000u; u += 7) {            /* every 7th positive float; negatives mirrored below */
        for (int sgn = 0; sgn < 2; sgn++) {
            uint32_t b = u | (sgn ? 0x80000000u : 0); float x; memcpy(&x, &b, 4);
            if (!(x > -87.3365f && x <= 88.0f)) continue;
            float r = av_expf(x); double ref = exp((double)x);
            double rel = fabs(r - ref) / ref; n++;
            if (rel > maxrel) { maxrel = rel; worst = x; }
            int ud = ulp_diff(r, (float)ref); if (ud > maxulp) maxulp = ud;
        }
    }
    printf("expf  [-87.3365,88]: %ld pts, max rel err %.3e at x=%g, max %d ulp\n", n, maxrel, worst, maxulp);
    if (av_expf(-100.f) != 0 || !isinf(av_expf(100.f))) { printf("expf out-of-range FAIL\n"); return 1; }
    int bad = maxrel > 3e-7; 
    double ms = 0, mc = 0, mp = 0; int us = 0, uc = 0, up = 0;
    for (double a = -4000; a <= 4000; a += 0.00137) {   /* position*freq range used by RoPE (pos<~4096, freq<=1) */
        float x = (float)a;
        double es = fabs(av_sinf(x) - sin((double)x)), ec = fabs(av_cosf(x) - cos((double)x));
        if (es > ms) ms = es;
        if (ec > mc) mc = ec;
        int d = ulp_diff(av_sinf(x), (float)sin((double)x)); if (d > us && fabs(sin((double)x)) > 1e-3) us = d;
        d = ulp_diff(av_cosf(x), (float)cos((double)x)); if (d > uc && fabs(cos((double)x)) > 1e-3) uc = d;
    }
    printf("sinf/cosf [-4000,4000]: max abs err %.3e / %.3e, max ulp (|v|>1e-3) %d / %d\n", ms, mc, us, uc);
    bad |= ms > 1e-7 || mc > 1e-7;
    for (double t = 1.0; t <= 1000000.0; t *= 1.0007) for (double y = 0; y <= 1.0; y += 1.0 / 64) {
        float r = av_powf((float)t, (float)y); double ref = pow((double)(float)t, (double)(float)y);
        double rel = fabs(r - ref) / ref; if (rel > mp) mp = rel;
        int d = ulp_diff(r, (float)ref); if (d > up) up = d;
    }
    printf("powf  x in [1,1e6], y in [0,1]: max rel err %.3e, max %d ulp\n", mp, up);
    bad |= mp > 1e-6;
    float s = av_sqrtf(2.0f); printf("sqrtf(2)=%.9g libm=%.9g\n", s, sqrtf(2.0f)); bad |= s != sqrtf(2.0f);
    printf("%s\n", bad ? "MATH FAIL" : "MATH PASS");
    return bad;
}

static int sample_test(void) {
    struct engine e = { 0 }; float lg[50];
    e.vocab = 50; e.logits = lg;
    uint64_t st = 12345; int bad = 0;
    for (int i = 0; i < 50; i++) { st = st * 6364136223846793005ULL + 1442695040888963407ULL; lg[i] = (float)((st >> 40) % 1000) / 100.0f; }
    int cfg[][2] = { { 1000, 40 }, { 500, 5 }, { 2000, 10 }, { 700, 1 } };
    for (int c = 0; c < 4; c++) {
        int T = cfg[c][0], K = cfg[c][1]; long cnt[50] = { 0 }; uint64_t rng = 99; const long N = 400000;
        for (long i = 0; i < N; i++) cnt[engine_sample(&e, T, K, &rng)]++;
        int idx[50]; for (int i = 0; i < 50; i++) idx[i] = i;
        for (int i = 0; i < 50; i++) for (int j = i + 1; j < 50; j++) if (lg[idx[j]] > lg[idx[i]]) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
        double z = 0, maxerr = 0; int kk = K > 40 ? 40 : K; if (K <= 1) kk = 1;
        for (int i = 0; i < kk; i++) z += exp((lg[idx[i]] - lg[idx[0]]) * 1000.0 / T);
        long outside = 0; for (int i = kk; i < 50; i++) outside += cnt[idx[i]];
        for (int i = 0; i < kk; i++) { double p = exp((lg[idx[i]] - lg[idx[0]]) * 1000.0 / T) / z, f = (double)cnt[idx[i]] / N; if (fabs(p - f) > maxerr) maxerr = fabs(p - f); }
        printf("temp=%.2f topk=%2d: max |freq - p| = %.4f, draws outside top-k = %ld\n", T / 1000.0, K, maxerr, outside);
        bad |= maxerr > 0.005 || outside;
    }
    printf("%s\n", bad ? "SAMPLE FAIL" : "SAMPLE PASS");
    return bad;
}

int main(int argc, char **argv) {
    __builtin_cpu_init();
    int vn = __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vl") && !getenv("NOVNNI");
    q8_use_vnni(vn);
    if (argc >= 2 && !strcmp(argv[1], "math")) return math_test();
    if (argc >= 2 && !strcmp(argv[1], "sampletest")) return sample_test();
    if (argc >= 5 && !strcmp(argv[1], "chatenc")) {
        size_t tsz; void *tb = slurp(argv[2], &tsz); struct tokenizer tk;
        if (tok_init(&tk, tb, tsz)) return 1;
        int ids[65536], n = tok_chat_turn(&tk, atoi(argv[3]), argv[4], ids, 65536, 0);
        for (int i = 0; i < n; i++) printf("%d\n", ids[i]);
        return n < 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "enc")) {
        size_t tsz; void *tb = slurp(argv[2], &tsz); struct tokenizer tk;
        if (tok_init(&tk, tb, tsz)) return 1;
        int ids[65536], n = tok_encode(&tk, arg_text(argv[3]), 0, ids, 65536);
        for (int i = 0; i < n; i++) printf("%d\n", ids[i]);
        return 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "info")) { printf("q8 kernels: %s\n", vn ? "avx512-vnni" : "avx2"); return 0; }
    if (argc < 5) { fprintf(stderr, "usage: see header comment\n"); return 2; }
    size_t msz, tsz;
    void *mb = slurp(argv[2], &msz), *tb = slurp(argv[3], &tsz);
    struct tokenizer tk;
    if (tok_init(&tk, tb, tsz)) { fprintf(stderr, "tok_init failed\n"); return 1; }
    int ctx = 2048, kv16 = !getenv("KV32");   /* KV32=1: fp32 cache (ground truth) */
    struct engine *e = engine_create(mb, msz, ctx, kv16);
    if (!e) return 1;

    if (!strcmp(argv[1], "logitdiff")) {
        size_t n = 0; int ids[8192], v;
        FILE *f = fopen(argv[4], "r"); if (!f) { perror(argv[4]); return 1; }
        while (n < 8192 && fscanf(f, "%d", &v) == 1) ids[n++] = v;
        fclose(f);
        struct engine *a = engine_create(mb, msz, ctx, 0), *b = engine_create(mb, msz, ctx, 1), *c = 0;
        if (argc > 5) { size_t fs; void *fb = slurp(argv[5], &fs); c = engine_create(fb, fs, ctx, 0); }
        double sum_kv = 0, sum_w = 0; float mx_kv = 0, mx_w = 0; double rms_kv = 0, rms_w = 0, ref = 0;
        for (size_t i = 0; i < n; i++) {
            float *la = engine_forward(a, ids[i], (int)i), *lb = engine_forward(b, ids[i], (int)i);
            float *lc = c ? engine_forward(c, ids[i], (int)i) : 0, pk = 0, pw = 0;
            for (int j = 0; j < a->vocab; j++) {
                float d = fabsf(la[j] - lb[j]); if (d > pk) pk = d; rms_kv += (double)d * d; ref += (double)la[j] * la[j];
                if (lc) { float w = fabsf(la[j] - lc[j]); if (w > pw) pw = w; rms_w += (double)w * w; }
            }
            sum_kv += pk; sum_w += pw; if (pk > mx_kv) mx_kv = pk; if (pw > mx_w) mx_w = pw;
        }
        double nn = (double)n * a->vocab;
        printf("%zu positions | fp16-vs-fp32 KV cache: mean max|dlogit| %.4f, worst %.4f, rms %.5f\n", n, sum_kv / n, mx_kv, sqrt(rms_kv / nn));
        if (c) printf("            | Q8-vs-fp32 weights (scale): mean max|dlogit| %.4f, worst %.4f, rms %.5f   (logit rms %.2f)\n", sum_w / n, mx_w, sqrt(rms_w / nn), sqrt(ref / nn));
        return 0;
    }
    if (!strcmp(argv[1], "chat")) {   /* same chat.c the kernel runs; TEMP/TOPK/SEED apply, default greedy */
        struct chat c; chat_init(&c);
        if (getenv("TEMP")) c.temp = atoi(getenv("TEMP"));
        if (getenv("TOPK")) c.topk = atoi(getenv("TOPK"));
        if (getenv("SEED")) c.seed = c.rng = strtoull(getenv("SEED"), 0, 10);
        for (int m = 4; m < argc; m++) {
            printf("you> %s\nbot> ", argv[m]);
            if (chat_turn(e, &tk, &c, argv[m], host_emit, 0)) { printf("[context full]\n"); break; }
            printf("\n"); fflush(stdout);
        }
        return 0;
    }
    if (!strcmp(argv[1], "prefcheck")) {
        const char *txt = arg_text(argv[4]);
        int pt[4096], np = tok_encode(&tk, txt, 1, pt, 4096);
        struct engine *e2 = engine_create(mb, msz, ctx, kv16);
        float *a = 0;
        for (int i = 0; i < np; i++) a = engine_forward(e, pt[i], i);
        float *b = engine_prefill(e2, pt, np, 0);
        int bad = memcmp(a, b, sizeof(float) * e->vocab) != 0;
        if (np > 9) {   /* prefill split in two calls: the second starts at pos0 > 0 with a ragged tile boundary */
            struct engine *e4 = engine_create(mb, msz, ctx, kv16);
            int cut = np / 2 + 1;
            engine_prefill(e4, pt, cut, 0);
            float *d = engine_prefill(e4, pt + cut, np - cut, cut);
            int bad3 = memcmp(a, d, sizeof(float) * e->vocab) != 0;
            printf("prefcheck %d tokens: split prefill (pos0=%d) vs sequential logits %s\n", np, cut, bad3 ? "DIFFER" : "bit-identical");
            bad |= bad3;
        }
        printf("prefcheck %d tokens: prefill vs sequential logits %s\n", np, bad ? "DIFFER" : "bit-identical");
        {   /* the same prefill with the matmul rows cut into uneven chunks run in reverse order (what SMP does) */
            struct engine *e5 = engine_create(mb, msz, ctx, kv16);
            av_parallel = split_run;
            float *g = engine_prefill(e5, pt, np, 0);
            int bad4 = memcmp(b, g, sizeof(float) * e->vocab) != 0;
            for (int i = 0; i < 3; i++) g = engine_forward(e5, 1000 + i, np + i);
            av_parallel = 0;
            float *g2 = 0; for (int i = 0; i < 3; i++) g2 = engine_forward(e, 1000 + i, np + i);   /* e: sequential, no hook */
            bad4 |= memcmp(g, g2, sizeof(float) * e->vocab) != 0;
            printf("prefcheck %d tokens: row-split (reverse order) prefill+decode vs unsplit logits %s\n", np, bad4 ? "DIFFER" : "bit-identical");
            bad |= bad4;
        }
        if (vn) {   /* same input through the AVX2 kernels: logits must be bit-identical to the VNNI ones */
            struct engine *e3 = engine_create(mb, msz, ctx, kv16);
            q8_use_vnni(0);
            float *c = engine_prefill(e3, pt, np, 0);
            int bad2 = memcmp(b, c, sizeof(float) * e->vocab) != 0;
            printf("prefcheck %d tokens: vnni vs avx2 logits %s\n", np, bad2 ? "DIFFER" : "bit-identical");
            bad |= bad2;
        }
        return bad;
    }
    if (!strcmp(argv[1], "force")) {
        size_t n = 0; int ids[8192], v;
        FILE *f = fopen(argv[4], "r");
        if (!f) { perror(argv[4]); return 1; }
        while (n < 8192 && fscanf(f, "%d", &v) == 1) ids[n++] = v;
        fclose(f);
        if ((int)n > e->ctx) n = e->ctx;
        for (size_t i = 0; i < n; i++) {
            engine_forward(e, ids[i], (int)i);
            int b = engine_argmax(e), b2 = b ? 0 : 1;   /* argv[5] set: also print the top-1/top-2 logit gap in milli-units */
            for (int k = 0; k < e->vocab; k++) if (k != b && e->logits[k] > e->logits[b2]) b2 = k;
            if (argc > 5) printf("%d %d\n", b, (int)(1000 * (e->logits[b] - e->logits[b2]))); else printf("%d\n", b);
        }
        return 0;
    }
    int steps = atoi(argv[5]);
    const char *prompt = arg_text(argv[4]);
    int *pt = malloc(sizeof(int) * (strlen(prompt) + 8));
    int np = tok_encode(&tk, prompt, 1, pt, (int)strlen(prompt) + 8);
    if (np < 1) { fprintf(stderr, "encode failed\n"); return 1; }
    if (steps > e->ctx) steps = e->ctx;
    int token = pt[0], pos = 0, next;
    int temp = getenv("TEMP") ? atoi(getenv("TEMP")) : 0, topk = getenv("TOPK") ? atoi(getenv("TOPK")) : 40;
    uint64_t rng = getenv("SEED") ? strtoull(getenv("SEED"), 0, 10) : 1;
    double t0 = now(), tdec = 0; int ndec = 0;
    if (getenv("PREFILL") && steps >= np) {   /* tiled prefill path (what the kernel runs); default path stays sequential */
        for (int i = 1; i < np; i++) printf("%d\n", pt[i]);
        float *lg = engine_prefill(e, pt, np, 0); (void)lg;
        double tp = now() - t0, a = now(); int g = 0;
        for (pos = np - 1; pos < steps;) {
            next = engine_sample(e, temp, topk, &rng); pos++;
            if (next == (int)tk.h->bos) break;
            printf("%d\n", next); g++;
            token = next;
            if (pos >= steps) break;
            engine_forward(e, token, pos);
        }
        fprintf(stderr, "[prefill %d tok in %.3fs = %.1f tok/s; decode %d tok %.1f tok/s]\n", np, tp, np / tp, g, g / (now() - a));
        return 0;
    }
    while (pos < steps) {
        double a = now();
        engine_forward(e, token, pos);
        next = pos < np - 1 ? pt[pos + 1] : engine_sample(e, temp, topk, &rng);
        if (pos >= np - 1) { tdec += now() - a; ndec++; }
        pos++;
        if (next == (int)tk.h->bos) break;
        printf("%d\n", next);
        int len; const uint8_t *p = tok_piece(&tk, token, next, &len);
        fwrite(p, 1, len, stderr);
        token = next;
    }
    fprintf(stderr, "\n[%d prompt tok, %d steps, %.1f tok/s decode, %.2fs total]\n", np, pos, ndec / tdec, now() - t0);
    return 0;
}
