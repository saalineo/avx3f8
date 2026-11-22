#define LIMINE_API_REVISION 2
#include "limine.h"
#include "uart.h"
#include "idt.h"
#include "cpu.h"
#include "math.h"
#include "mem.h"
#include "engine/engine.h"
#include "engine/tokenizer.h"
#include "engine/quant.h"
#include "engine/chat.h"
#include "smp.h"

__attribute__((used, section(".limine_requests_start"))) static LIMINE_REQUESTS_START_MARKER
__attribute__((used, section(".limine_requests"))) static LIMINE_BASE_REVISION(3)
__attribute__((used, section(".limine_requests"))) static volatile struct limine_stack_size_request stack_req = {
    .id = LIMINE_STACK_SIZE_REQUEST, .revision = 0, .stack_size = 256 * 1024 };
__attribute__((used, section(".limine_requests"))) static volatile struct limine_hhdm_request hhdm_req = {
    .id = LIMINE_HHDM_REQUEST, .revision = 0 };
__attribute__((used, section(".limine_requests"))) static volatile struct limine_memmap_request memmap_req = {
    .id = LIMINE_MEMMAP_REQUEST, .revision = 0 };
__attribute__((used, section(".limine_requests"))) static volatile struct limine_module_request module_req = {
    .id = LIMINE_MODULE_REQUEST, .revision = 0 };
__attribute__((used, section(".limine_requests"))) static volatile struct limine_mp_request mp_req = {
    .id = LIMINE_MP_REQUEST, .revision = 0, .flags = 0 };
__attribute__((used, section(".limine_requests_end"))) static LIMINE_REQUESTS_END_MARKER

static void halt(void) { for (;;) __asm__ volatile("cli; hlt"); }

static int arena_selftest(void) {
    size_t u0 = arena_used();
    uint8_t *a = arena_alloc(1), *b = arena_alloc(100), *c = arena_alloc(64);
    if (!a || !b || !c) return 0;
    if (((uint64_t)a | (uint64_t)b | (uint64_t)c) & 63) return 0;
    if (b - a != 64 || c - b != 128 || arena_used() - u0 != 64 + 128 + 64) return 0;
    memset(a, 0xAB, 64); memset(b, 0xCD, 128); memset(c, 0xEF, 64);
    if (a[63] != 0xAB || b[0] != 0xCD || b[127] != 0xCD || c[0] != 0xEF) return 0;
    if (arena_alloc(arena_size())) return 0;             /* exhaustion returns NULL, not wraps */
    arena_reset();
    uint8_t *z = arena_calloc(4096);                      /* same memory, dirtied above: must be zeroed */
    if (z != a) return 0;
    for (int i = 0; i < 4096; i++) if (z[i]) return 0;
    arena_reset();
    return arena_used() == 0;
}

static int streq(const char *a, const char *b) { while (*a && *a == *b) a++, b++; return *a == *b; }

static struct limine_file *find_module(const char *tag) {
    if (!module_req.response) return 0;
    for (uint64_t i = 0; i < module_req.response->module_count; i++) {
        struct limine_file *m = module_req.response->modules[i];
        if (m->cmdline && streq(m->cmdline, tag)) return m;
    }
    return 0;
}

static void exit_qemu(void) { __asm__ volatile("outb %0,%1" :: "a"((uint8_t)0), "Nd"((uint16_t)0xF4)); }

/* cycles -> milliseconds / tokens-per-second*100, integer only */
static uint64_t ms_of(uint64_t cyc) { return cyc * 1000 / cpu_tsc_hz; }
static uint64_t tps100(uint64_t n, uint64_t cyc) { return cyc ? n * cpu_tsc_hz * 100 / cyc : 0; }

#ifdef NOVNNI
#define NOVNNI_FLAG 1
#else
#define NOVNNI_FLAG 0
#endif
#ifdef NOKV16
#define NOKV16_FLAG 1
#else
#define NOKV16_FLAG 0
#endif
#ifdef ONESHOT
#ifndef TEMP_MILLI
#define TEMP_MILLI 0   /* 0 = greedy */
#endif
#ifndef TOPK
#define TOPK 40
#endif
#ifndef SEED
#define SEED 1
#endif
#endif
#ifndef THREADS
/* Threads sharing matmul rows (smp_start clamps to the CPUs present). 6 = the physical core count of the i5-11400H test
 * machine, measured best: decode 28.3/46.8/57.7/62.1 tok/s on 1/2/4/6 threads, then 60.4 (8) and 35.0 (12): SMT siblings and
 * host oversubscription make the spin barrier collapse. Override with `make THREADS=n`. */
#define THREADS 6
#endif
#ifndef CTX
#define CTX 2048
#endif
#ifdef ONESHOT
#define MAXIDS 4096
static int ids[MAXIDS];

#ifdef LOGITS_HASH   /* FNV-1a over the raw bits of every step's full logits vector: exact cross-configuration comparison */
static uint64_t lhash = 1469598103934665603ULL;
static void hash_logits(const struct engine *e) {
    const uint32_t *w = (const uint32_t *)e->logits;
    for (int i = 0; i < e->vocab; i++) { lhash ^= w[i]; lhash *= 1099511628211ULL; }
}
#define HASHSTEP(e) hash_logits(e)
#else
#define HASHSTEP(e) ((void)0)
#endif

/* Prompt goes through engine_prefill in tiles; then greedy decode, one token at a time. The printed id sequence
 * (forced prompt ids, then generated) matches tests/host_main.c's sequential run.c-style loop. */
static void generate(struct engine *e, struct tokenizer *tk, const char *prompt, int steps) {
    int pt[1024];
    int np = tok_encode(tk, prompt, 1, pt, 1024);
    if (np < 1) { uart_printf("encode failed\n"); return; }
    if (steps > MAXIDS) steps = MAXIDS;
    if (steps < np) steps = np;
    int n = 0, pos = np - 1, token = pt[0];
    uint64_t rng = SEED;
    uint64_t t0 = rdtsc(), t_first, t_end;
    uart_printf("--- generation ---\n");
    for (int i = 1; i < np; i++) {   /* forced prompt ids, echoed like run.c does */
        ids[n++] = pt[i];
        int len; const uint8_t *p = tok_piece(tk, pt[i - 1], pt[i], &len);
        for (int k = 0; k < len; k++) uart_putc((char)p[k]);
    }
    engine_prefill(e, pt, np, 0);
    t_first = rdtsc();
    token = pt[np - 1];
    while (pos < steps) {
        HASHSTEP(e);
        int next = engine_sample(e, TEMP_MILLI, TOPK, &rng);
        pos++;
        if (next == (int)tk->h->bos) break;
        ids[n++] = next;
        int len; const uint8_t *p = tok_piece(tk, token, next, &len);
        for (int i = 0; i < len; i++) uart_putc((char)p[i]);
        token = next;
        if (pos >= steps) break;
        engine_forward(e, token, pos);
    }
    t_end = rdtsc();
    uart_printf("\n--- end ---\nIDS:");
    for (int i = 0; i < n; i++) uart_printf(" %d", ids[i]);
#ifdef LOGITS_HASH
    uart_printf("\nLOGITS_FNV: %016lx", lhash);
#endif
    uint64_t ngen = (uint64_t)(n - (np - 1));
    uint64_t dec = ngen > 1 ? tps100(ngen - 1, t_end - t_first) : 0, pre = tps100((uint64_t)np, t_first - t0);
    uart_printf("\nSTATS: prompt=%d gen=%lu ttft_ms=%lu prefill_tps=%lu.%02lu decode_tps=%lu.%02lu arena_used_mb=%lu\n",
                np, ngen, ms_of(t_first - t0), pre / 100, pre % 100, dec / 100, dec % 100, (uint64_t)(arena_used() >> 20));
}

#endif /* ONESHOT */

#ifndef ONESHOT
static char line[1024];

static int parse_u64(const char *s, uint64_t *o) {
    if (!*s) return 0;
    uint64_t v = 0;
    for (; *s; s++) { if (*s < '0' || *s > '9') return 0; v = v * 10 + (uint64_t)(*s - '0'); }
    *o = v; return 1;
}

/* "0", "0.7", "1.25" -> milli-units (max 3 decimals, <= 10.000) */
static int parse_milli(const char *s, int *o) {
    int whole = 0, frac = 0, nd = 0, seen = 0;
    for (; *s >= '0' && *s <= '9'; s++) { whole = whole * 10 + (*s - '0'); seen = 1; if (whole > 10) return 0; }
    if (*s == '.') for (s++; *s >= '0' && *s <= '9'; s++, nd++) { if (nd >= 3) return 0; frac = frac * 10 + (*s - '0'); seen = 1; }
    if (*s || !seen) return 0;
    for (; nd < 3; nd++) frac *= 10;
    int v = whole * 1000 + frac;
    if (v > 10000) return 0;
    *o = v; return 1;
}

static void print_stats(const struct chat *c, const struct limine_file *mm, const struct limine_file *tm, const struct engine *e) {
    uint64_t pre = tps100(c->np, c->c_prefill), dec = c->ng > 1 ? tps100(c->ng - 1, c->c_decode) : 0;
    uart_printf("[stats] prompt %lu tok | generated %lu tok | TTFT %lu ms | prefill %lu.%02lu tok/s | decode %lu.%02lu tok/s | history rewrite %lu ms\n",
                c->np, c->ng, ms_of(c->c_prefill), pre / 100, pre % 100, dec / 100, dec % 100, ms_of(c->c_rewrite));
    uart_printf("[stats] arena peak %lu MB (used %lu of %lu MB) | ctx %d/%d | model @%lx tokenizer @%lx\n",
                (uint64_t)(arena_peak() >> 20), (uint64_t)(arena_used() >> 20), (uint64_t)(arena_size() >> 20), c->pos, e->ctx,
                (uint64_t)mm->address, (uint64_t)tm->address);
}

static void uart_emit(const uint8_t *p, int n, void *arg) { (void)arg; for (int i = 0; i < n; i++) uart_putc((char)p[i]); }

static void repl(struct engine *e, struct tokenizer *tk, struct limine_file *mm, struct limine_file *tm) {
    static struct chat c;
    chat_init(&c);
    uart_printf("\nready. commands: /reset  /seed N  /temp X  /stats  /quit   (temperature 0 = greedy)\n");
    for (;;) {
        uart_printf("you> ");
        if (!uart_readline(line, sizeof line)) continue;
        if (line[0] != '/') {
            uart_printf("bot> ");
            if (chat_turn(e, tk, &c, line, uart_emit, 0)) { uart_printf("[context full: %d/%d tokens used, /reset to start over]\n", c.pos, e->ctx); continue; }
            uart_printf("%s\n", c.stop == 1 ? " [max reply length]" : c.stop == 2 ? " [context limit]" : "");
            print_stats(&c, mm, tm, e);
            continue;
        }
        uint64_t v; int t;
        if (streq(line, "/reset")) { c.pos = 0; uart_printf("conversation reset (KV cache emptied)\n"); }
        else if (streq(line, "/stats")) {
            print_stats(&c, mm, tm, e);
            uart_printf("[stats] temp %d.%03d seed %lu | q8 kernels %s | kv cache %s | tsc %lu MHz\n", c.temp / 1000, c.temp % 1000,
                        c.seed, cpu_has_vnni && !NOVNNI_FLAG ? "avx512-vnni" : "avx2", e->kv16 ? "fp16" : "fp32", cpu_tsc_hz / 1000000);
        }
        else if (streq(line, "/quit")) { uart_printf("bye\n"); exit_qemu(); halt(); }
        else if (line[1] == 's' && line[5] == ' ' && line[2] == 'e' && parse_u64(line + 6, &v)) { c.seed = c.rng = v; uart_printf("seed %lu\n", v); }
        else if (line[1] == 't' && line[5] == ' ' && line[2] == 'e' && parse_milli(line + 6, &t)) {
            c.temp = t; uart_printf("temperature %d.%03d%s\n", t / 1000, t % 1000, t ? "" : " (greedy)");
        }
        else uart_printf("unknown or malformed command: %s\n", line);
    }
}
#endif /* !ONESHOT */

void kmain(void) {
    uart_init();
    if (!LIMINE_BASE_REVISION_SUPPORTED) { uart_printf("limine base revision 3 unsupported\n"); halt(); }
    uart_printf("avx3f8 alive (limine base rev %lu)\n", (uint64_t)LIMINE_LOADED_BASE_REVISION);
    idt_init();
    cpu_init();
#ifdef NOVNNI
    q8_use_vnni(0);
#else
    q8_use_vnni(cpu_has_vnni);
#endif
    uart_printf("q8 kernels: %s\n", cpu_has_vnni && !NOVNNI_FLAG ? "avx512-vnni" : "avx2");
    int r = avx2_fma_selftest();
    uart_printf("avx2 fma selftest: %d (expect 74000) %s\n", r, r == 74000 ? "PASS" : "FAIL");
    if (!hhdm_req.response || !memmap_req.response) { uart_printf("limine: no hhdm/memmap\n"); halt(); }
    mem_init(memmap_req.response, hhdm_req.response->offset);
    uart_printf("arena selftest: %s\n", arena_selftest() ? "PASS" : "FAIL");
#ifdef DEBUG_UD2
    uart_printf("executing ud2\n");
    __asm__ volatile("ud2");
#endif
    struct limine_file *mm = find_module("model"), *tm = find_module("tokenizer");
    if (!mm || !tm) { uart_printf("modules 'model'/'tokenizer' missing\n"); halt(); }
    uart_printf("model     addr=%lx size=%lu\ntokenizer addr=%lx size=%lu\n", (uint64_t)mm->address, mm->size,
                (uint64_t)tm->address, tm->size);
    static struct tokenizer tk;
    if (tok_init(&tk, tm->address, tm->size)) { uart_printf("tokenizer init failed\n"); halt(); }
    int nthreads = smp_start(mp_req.response, THREADS);
    if (nthreads > 1) av_parallel = smp_parallel;
    struct engine *e = engine_create(mm->address, mm->size, CTX, !NOKV16_FLAG);
    if (!e) halt();
    uart_printf("engine ready: arena used %lu MiB, tsc %lu MHz, kv cache %s\n", (uint64_t)(arena_used() >> 20), cpu_tsc_hz / 1000000, NOKV16_FLAG ? "fp32" : "fp16");
#ifdef ONESHOT
    generate(e, &tk, PROMPT, STEPS);
    uart_printf("DONE\n");
    exit_qemu();
    halt();
#else
    repl(e, &tk, mm, tm);
#endif
}
