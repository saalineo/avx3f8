#pragma once
#include <stdint.h>

extern uint64_t cpu_tsc_hz;
extern int cpu_has_avx512f;   /* reporting only */
extern int cpu_has_vnni;      /* AVX512-VNNI+VL usable: CPU supports it and XCR0 state is enabled */

/* Silent per-CPU unlock (CR0/CR4/XCR0/x87/MXCSR) after re-verifying the CPU's features; 0 if this CPU cannot run the
 * engine. Called by cpu_init on the BSP and by every AP before it touches a vector register. */
int cpu_enable_simd(void);

#define MAX_CPUS 16   /* per-CPU GDT/TSS/#DF stacks in idt.c, worker slots in smp.c */

/* Checks CPUID, unlocks SSE/AVX in CR0/CR4/XCR0, fninit, MXCSR, calibrates TSC. Halts with a message if unsupported. */
void cpu_init(void);
static inline uint64_t rdtsc(void) {
    uint32_t lo, hi;
    __asm__ volatile("lfence; rdtsc; lfence" : "=a"(lo), "=d"(hi) :: "memory");
    return ((uint64_t)hi << 32) | lo;
}
