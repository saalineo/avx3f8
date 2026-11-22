#pragma once
#include <stddef.h>
#include <stdint.h>
void *memcpy(void *d, const void *s, size_t n);
void *memmove(void *d, const void *s, size_t n);
void *memset(void *d, int c, size_t n);
int memcmp(const void *a, const void *b, size_t n);

struct limine_memmap_response;
/* Dumps the memmap, then runs the arena in the largest USABLE region (via HHDM), start rounded up to 2 MiB. */
void mem_init(struct limine_memmap_response *mm, uint64_t hhdm);

/* 64-byte-aligned bump arena. Returns NULL when exhausted. No free; arena_reset releases everything. */
void *arena_alloc(size_t n);
void *arena_calloc(size_t n);
size_t arena_used(void);
size_t arena_size(void);
size_t arena_peak(void);   /* high-water mark of arena_used since boot */
void arena_reset(void);
