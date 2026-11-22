#pragma once
/* The only file in engine/ that knows where it runs. Kernel: arena + UART + TSC. Hosted: libc, for tests. */
#include <stddef.h>
#include <stdint.h>

#ifdef AV3F8_HOSTED
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <x86intrin.h>
static inline void *plat_calloc(size_t n) {   /* 64-byte aligned, zeroed */
    n = (n + 63) & ~(size_t)63;
    void *p = aligned_alloc(64, n ? n : 64);
    if (p) memset(p, 0, n);
    return p;
}
#define plat_log(...) fprintf(stderr, __VA_ARGS__)
static inline uint64_t plat_rdtsc(void) { return __rdtsc(); }
#else
#include "mem.h"
#include "uart.h"
#include "cpu.h"
static inline void *plat_calloc(size_t n) { return arena_calloc(n); }
#define plat_log(...) uart_printf(__VA_ARGS__)
static inline uint64_t plat_rdtsc(void) { return rdtsc(); }
#endif
