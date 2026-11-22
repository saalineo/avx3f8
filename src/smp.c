#define LIMINE_API_REVISION 2
#include "limine.h"
#include "smp.h"
#include "cpu.h"
#include "idt.h"
#include "uart.h"

/* Job hand-off without locks: the BSP fills `job`, then bumps `seq` (release). Each worker spins on `seq`, runs its row
 * slice, and stores the seq it finished into its own cache-line-padded `ack`. The BSP runs slice 0 and waits for every
 * started worker's ack, so workers never touch `job` after smp_parallel returns. */
struct job { void (*fn)(void *, int, int); void *ctx; int rows, n, align; } __attribute__((aligned(64)));
struct padded { volatile unsigned v; char pad[60]; } __attribute__((aligned(64)));

static struct job job;
static struct padded seq;
static struct padded ack[MAX_CPUS];
static struct padded up[MAX_CPUS];          /* 1 = worker running, 2 = AP could not unlock SIMD */
static int part_of[MAX_CPUS];               /* slot -> participant index 1..n-1 */
static int slot_of[MAX_CPUS];               /* participant index -> slot */
static int nthr = 1;
static unsigned cur;                        /* last seq published (BSP only) */

static void slice(int p, int n, int rows, int align, int *r0, int *r1) {
    int chunk = (((rows + n - 1) / n) + align - 1) / align * align;   /* aligned: matmul cores stream whole cache lines */
    *r0 = p * chunk > rows ? rows : p * chunk;
    *r1 = *r0 + chunk > rows ? rows : *r0 + chunk;
}

static void ap_entry(struct limine_mp_info *info) {
    int me = (int)info->extra_argument;
    idt_init_ap(me);
    if (!cpu_enable_simd()) { __atomic_store_n(&up[me].v, 2, __ATOMIC_RELEASE); for (;;) __asm__ volatile("cli; hlt"); }
#ifdef DEBUG_AP_UD2
    if (me == 1) __asm__ volatile("ud2");   /* proves an AP's own GDT/TSS/IDT work: expect a dump naming this CPU */
#endif
    __atomic_store_n(&up[me].v, 1, __ATOMIC_RELEASE);
    unsigned last = 0;
    for (;;) {
        unsigned s;
        while ((s = __atomic_load_n(&seq.v, __ATOMIC_ACQUIRE)) == last) __builtin_ia32_pause();
        last = s;
        int r0, r1;
        slice(part_of[me], job.n, job.rows, job.align, &r0, &r1);
        if (r0 < r1) job.fn(job.ctx, r0, r1);
        __atomic_store_n(&ack[me].v, s, __ATOMIC_RELEASE);
    }
}

int smp_start(struct limine_mp_response *mp, int max_threads) {
    if (!mp || max_threads < 2 || mp->cpu_count < 2) { uart_printf("smp: single core (cpus=%lu)\n", mp ? mp->cpu_count : 0); return 1; }
    int want = max_threads < MAX_CPUS ? max_threads : MAX_CPUS, slot = 1;
    for (uint64_t i = 0; i < mp->cpu_count && slot < want; i++) {
        struct limine_mp_info *c = mp->cpus[i];
        if (c->lapic_id == mp->bsp_lapic_id) continue;
        c->extra_argument = (uint64_t)slot;
        __atomic_store_n(&c->goto_address, ap_entry, __ATOMIC_SEQ_CST);   /* the atomic write releases the parked AP */
        slot++;
    }
    int started = slot - 1, ok = 0;
    for (int s = 1; s <= started; s++) {
        for (unsigned long spin = 0; spin < 2000000000UL && !__atomic_load_n(&up[s].v, __ATOMIC_ACQUIRE); spin++) __builtin_ia32_pause();
        unsigned st = __atomic_load_n(&up[s].v, __ATOMIC_ACQUIRE);
        if (st == 1) { part_of[s] = ++ok; slot_of[ok] = s; }
        else uart_printf("smp: AP %d %s, not used\n", s, st ? "lacks the SIMD features" : "did not start");
    }
    nthr = 1 + ok;
    uart_printf("smp: %d threads (BSP + %d APs of %lu CPUs)\n", nthr, ok, mp->cpu_count);
    return nthr;
}

int smp_threads(void) { return nthr; }

void smp_parallel(void (*fn)(void *, int, int), void *ctx, int rows, int align) {
    if (nthr == 1) { fn(ctx, 0, rows); return; }
    job.fn = fn; job.ctx = ctx; job.rows = rows; job.n = nthr; job.align = align;
    unsigned s = ++cur;
    __atomic_store_n(&seq.v, s, __ATOMIC_RELEASE);
    int r0, r1;
    slice(0, nthr, rows, align, &r0, &r1);
    if (r0 < r1) fn(ctx, r0, r1);
    for (int p = 1; p < nthr; p++)
        while (__atomic_load_n(&ack[slot_of[p]].v, __ATOMIC_ACQUIRE) != s) __builtin_ia32_pause();
}
