#pragma once
struct limine_mp_response;

/* Starts up to max_threads-1 APs (each: own GDT/TSS/IDT, SIMD unlock, then a worker loop). Returns the number of
 * threads that will share matmul rows, including the BSP. Prints what happened. */
int smp_start(struct limine_mp_response *mp, int max_threads);
int smp_threads(void);
/* Matches av_parallel: fn(ctx, r0, r1) over disjoint ranges of [0, n), starts multiples of align, BSP + workers,
 * returns when all are done. */
void smp_parallel(void (*fn)(void *ctx, int r0, int r1), void *ctx, int n, int align);
