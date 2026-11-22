#define LIMINE_API_REVISION 2
#include "limine.h"
#include "mem.h"
#include "uart.h"

void *memcpy(void *d, const void *s, size_t n) {
    void *r = d;
    __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) :: "memory");
    return r;
}

void *memset(void *d, int c, size_t n) {
    void *r = d;
    __asm__ volatile("rep stosb" : "+D"(d), "+c"(n) : "a"(c) : "memory");
    return r;
}

void *memmove(void *d, const void *s, size_t n) {
    if ((char *)d <= (const char *)s || (char *)d >= (const char *)s + n) return memcpy(d, s, n);
    char *dp = (char *)d + n - 1; const char *sp = (const char *)s + n - 1; /* DF=1: start at last byte */
    __asm__ volatile("std; rep movsb; cld" : "+D"(dp), "+S"(sp), "+c"(n) :: "memory");
    return d;
}

int memcmp(const void *a, const void *b, size_t n) {
    const unsigned char *x = a, *y = b;
    for (; n; n--, x++, y++) if (*x != *y) return *x - *y;
    return 0;
}

static uint8_t *arena_base;
static size_t arena_cap, arena_off, arena_hi;

void *arena_alloc(size_t n) {
    size_t a = (n + 63) & ~(size_t)63;
    if (a < n || a > arena_cap - arena_off) return 0;
    void *p = arena_base + arena_off;
    arena_off += a;
    if (arena_off > arena_hi) arena_hi = arena_off;
    return p;
}
void *arena_calloc(size_t n) { void *p = arena_alloc(n); if (p) memset(p, 0, n); return p; }
size_t arena_used(void) { return arena_off; }
size_t arena_size(void) { return arena_cap; }
size_t arena_peak(void) { return arena_hi; }
void arena_reset(void) { arena_off = 0; }

static const char *const type_name[] = { "usable", "reserved", "acpi-reclaim", "acpi-nvs", "bad",
                                         "bootloader", "kernel+modules", "framebuffer" };

void mem_init(struct limine_memmap_response *mm, uint64_t hhdm) {
    struct limine_memmap_entry *best = 0;
    uart_printf("memmap: %lu entries, hhdm=%016lx\n", mm->entry_count, hhdm);
    for (uint64_t i = 0; i < mm->entry_count; i++) {
        struct limine_memmap_entry *e = mm->entries[i];
        uart_printf("  %016lx +%010lx %6lu KiB  %s\n", e->base, e->length, e->length >> 10,
                    e->type < 8 ? type_name[e->type] : "?");
        if (e->type == LIMINE_MEMMAP_USABLE && (!best || e->length > best->length)) best = e;
    }
    if (!best) { uart_printf("mem: no usable region\n"); for (;;) __asm__ volatile("cli; hlt"); }
    uint64_t start = (best->base + 0x1FFFFF) & ~0x1FFFFFULL, end = best->base + best->length;
    if (start >= end) { start = best->base; }
    arena_base = (uint8_t *)(hhdm + start);
    arena_cap = (size_t)(end - start);
    arena_off = 0;
    uart_printf("arena: phys %lx virt %lx size %lu MiB (2 MiB aligned: %d)\n", start, (uint64_t)arena_base,
                (uint64_t)(arena_cap >> 20), (start & 0x1FFFFF) == 0);
}
