#include "cpu.h"
#include "uart.h"

uint64_t cpu_tsc_hz;
int cpu_has_avx512f, cpu_has_vnni;

static inline void cpuid(uint32_t leaf, uint32_t sub, uint32_t r[4]) {
    __asm__ volatile("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "a"(leaf), "c"(sub));
}
static inline void outb(uint16_t p, uint8_t v) { __asm__ volatile("outb %0,%1" :: "a"(v), "Nd"(p)); }
static inline uint8_t inb(uint16_t p) { uint8_t v; __asm__ volatile("inb %1,%0" : "=a"(v) : "Nd"(p)); return v; }

static void die(const char *what) {
    uart_printf("cpu: missing %s, cannot run AVX2 engine. halting\n", what);
    for (;;) __asm__ volatile("cli; hlt");
}

/* PIT channel 2, mode 0, 59659 ticks of 1.193182 MHz = 50 ms; TSC delta over that gives Hz. */
static uint64_t calibrate_tsc(void) {
    const uint32_t ticks = 59659;
    uint8_t g = inb(0x61) & 0xFC;
    outb(0x61, g);                       /* gate low, speaker off */
    outb(0x43, 0xB0);                    /* ch2, lo/hi, mode 0, binary */
    outb(0x42, ticks & 0xFF); outb(0x42, ticks >> 8);
    outb(0x61, g | 1);                   /* gate high: counting starts */
    uint64_t t0 = rdtsc();
    while (!(inb(0x61) & 0x20)) __asm__ volatile("pause");
    uint64_t t1 = rdtsc();
    outb(0x61, g);
    return (t1 - t0) * 1193182ULL / ticks;
}

int cpu_enable_simd(void) {
    uint32_t r[4];
    cpuid(0, 0, r);
    if (r[0] < 0xD) return 0;
    cpuid(1, 0, r);
    if ((r[3] & 0x07000000) != 0x07000000) return 0;                   /* FXSR SSE SSE2 */
    if ((r[2] & ((1u << 26) | (1u << 28) | (1u << 12) | (1u << 29))) != ((1u << 26) | (1u << 28) | (1u << 12) | (1u << 29))) return 0;   /* XSAVE AVX FMA F16C */
    cpuid(7, 0, r);
    if (!(r[1] & (1u << 5))) return 0;                                 /* AVX2 */
    if (cpu_has_vnni && !(((r[1] >> 16) & 1) && ((r[1] >> 31) & 1) && ((r[2] >> 11) & 1))) return 0;
    cpuid(0xD, 0, r);
    if ((r[0] & 7) != 7 || (cpu_has_vnni && (r[0] & 0xE0) != 0xE0)) return 0;

    uint64_t cr0, cr4;
    __asm__ volatile("mov %%cr0,%0" : "=r"(cr0));
    cr0 &= ~((1ULL << 2) | (1ULL << 3));             /* EM, TS */
    cr0 |= 1ULL << 1;                                /* MP */
    __asm__ volatile("mov %0,%%cr0" :: "r"(cr0));
    __asm__ volatile("mov %%cr4,%0" : "=r"(cr4));
    cr4 |= (1ULL << 9) | (1ULL << 10) | (1ULL << 18);/* OSFXSR OSXMMEXCPT OSXSAVE */
    __asm__ volatile("mov %0,%%cr4" :: "r"(cr4));
    uint32_t lo, hi;                                 /* every feature above was just verified: xsetbv cannot #GP */
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    lo |= 7 | (cpu_has_vnni ? 0xE0 : 0);             /* opmask + ZMM_Hi256 + Hi16_ZMM: EVEX (VNNI path) needs them */
    __asm__ volatile("xsetbv" :: "a"(lo), "d"(hi), "c"(0));
    uint32_t mxcsr = 0x1F80;
    __asm__ volatile("fninit; ldmxcsr %0" :: "m"(mxcsr));
    return 1;
}

void cpu_init(void) {
    uint32_t r[4];
    cpuid(0, 0, r);
    uint32_t maxleaf = r[0];
    if (maxleaf < 7) die("CPUID leaf 7");
    cpuid(1, 0, r);
    uint32_t c1 = r[2], d1 = r[3];
    if (!(d1 & (1u << 24))) die("FXSR");
    if (!(d1 & (1u << 25))) die("SSE");
    if (!(d1 & (1u << 26))) die("SSE2");
    if (!(c1 & (1u << 26))) die("XSAVE");
    if (!(c1 & (1u << 28))) die("AVX");
    if (!(c1 & (1u << 12))) die("FMA");
    if (!(c1 & (1u << 29))) die("F16C");
    cpuid(7, 0, r);
    if (!(r[1] & (1u << 5))) die("AVX2");
    cpu_has_avx512f = (r[1] >> 16) & 1;
    int vnni512 = cpu_has_avx512f && ((r[1] >> 31) & 1) && ((r[2] >> 11) & 1);   /* F + VL + VNNI */
    if (maxleaf < 0xD) die("CPUID leaf 0xD");
    cpuid(0xD, 0, r);
    if ((r[0] & 7) != 7) die("XCR0 x87/SSE/AVX state support");

    if (vnni512 && (r[0] & 0xE0) == 0xE0) cpu_has_vnni = 1;   /* usable only if XCR0 can also enable opmask + ZMM state */
    if (!cpu_enable_simd()) die("SIMD unlock");

    uint32_t lo, hi;
    cpu_tsc_hz = calibrate_tsc();
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    uart_printf("cpu: AVX2+FMA ok, avx512f=%d avx512-vnni(+vl) usable=%d XCR0=%lx\n", cpu_has_avx512f, cpu_has_vnni, (uint64_t)lo);
    uart_printf("cpu: TSC %lu.%03lu MHz\n", cpu_tsc_hz / 1000000, (cpu_tsc_hz / 1000) % 1000);
}
