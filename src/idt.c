#include <stdint.h>
#include "idt.h"
#include "uart.h"
#include "cpu.h"

struct gate { uint16_t lo, sel; uint8_t ist, attr; uint16_t mid; uint32_t hi, zero; } __attribute__((packed));
struct dtr { uint16_t lim; uint64_t base; } __attribute__((packed));
struct tss { uint32_t r0; uint64_t rsp[3]; uint64_t r1; uint64_t ist[7]; uint64_t r2; uint16_t r3, iomap; } __attribute__((packed));

static struct gate idt[256] __attribute__((aligned(16)));
static uint64_t gdt[MAX_CPUS][5] __attribute__((aligned(16)));   /* per CPU: null, code64, data, tss(2 slots); ltr marks its TSS busy */
static struct tss tss[MAX_CPUS];
static uint8_t df_stack[MAX_CPUS][16384] __attribute__((aligned(16)));

/* Each stub is padded to 16 bytes: [pushq $0] pushq $vec; jmp common. Vectors with a CPU error code skip the dummy. */
__asm__(
    ".text\n.balign 16\nisr_base:\n"
    ".set i,0\n"
    ".rept 32\n"
    ".balign 16\n"
    ".if ((0x60227D00 >> i) & 1) == 0\n pushq $0\n.endif\n"
    " pushq $i\n jmp isr_common\n"
    ".set i,i+1\n"
    ".endr\n"
    "isr_common:\n"
    " mov %rsp,%rdi\n and $-16,%rsp\n call exc_c\n"
    "1: cli\n hlt\n jmp 1b\n"
);
extern char isr_base[];

static const char *const names[32] = {
    "#DE","#DB","NMI","#BP","#OF","#BR","#UD","#NM","#DF","#MF","#TS","#NP","#SS","#GP","#PF","rsv",
    "#MF","#AC","#MC","#XM","#VE","#CP","rsv","rsv","rsv","rsv","rsv","rsv","#HV","#VC","#SX","rsv" };

void exc_c(uint64_t *f) {   /* f: vector, err, rip, cs, rflags, rsp, ss */
    uint64_t cr0, cr2, cr4;
    __asm__ volatile("mov %%cr0,%0; mov %%cr2,%1; mov %%cr4,%2" : "=r"(cr0), "=r"(cr2), "=r"(cr4));
    uint32_t apic;
    __asm__ volatile("cpuid" : "=b"(apic) : "a"(1) : "ecx", "edx");
    uart_printf("\n*** EXCEPTION %lu %s err=%lx on cpu with APIC id %lu\n", f[0], f[0] < 32 ? names[f[0]] : "?", f[1], (uint64_t)(apic >> 24));
    uart_printf("RIP=%016lx CS=%04lx RFLAGS=%016lx\n", f[2], f[3], f[4]);
    uart_printf("RSP=%016lx SS=%04lx CR2=%016lx\n", f[5], f[6], cr2);
    uart_printf("CR0=%016lx CR4=%016lx\nhalted\n", cr0, cr4);
}

/* GDT + TSS (IST1 = #DF stack) + IDT for one CPU. Selectors are identical on every CPU; the IDT itself is shared. */
static void load_cpu(int cpu) {
    uint64_t *g = gdt[cpu];
    g[1] = 0x00209A0000000000ULL;   /* 64-bit code, DPL0 */
    g[2] = 0x0000920000000000ULL;   /* data */
    tss[cpu].ist[0] = (uint64_t)df_stack[cpu] + sizeof df_stack[cpu];
    tss[cpu].iomap = sizeof(struct tss);
    uint64_t b = (uint64_t)&tss[cpu], l = sizeof(struct tss) - 1;
    g[3] = (l & 0xFFFF) | ((b & 0xFFFFFF) << 16) | (0x89ULL << 40) | (((l >> 16) & 0xF) << 48) | (((b >> 24) & 0xFF) << 56);
    g[4] = b >> 32;
    struct dtr gd = { sizeof gdt[0] - 1, (uint64_t)g };
    __asm__ volatile(
        "lgdt %0\n"
        "pushq $0x08\n leaq 1f(%%rip),%%rax\n pushq %%rax\n lretq\n"
        "1: mov $0x10,%%ax\n mov %%ax,%%ds\n mov %%ax,%%es\n mov %%ax,%%ss\n"
        "xor %%eax,%%eax\n mov %%ax,%%fs\n mov %%ax,%%gs\n"
        "mov $0x18,%%ax\n ltr %%ax\n"
        :: "m"(gd) : "rax", "memory");
    struct dtr id = { sizeof idt - 1, (uint64_t)idt };
    __asm__ volatile("lidt %0" :: "m"(id));
}

void idt_init(void) {
    for (int v = 0; v < 32; v++) {
        uint64_t h = (uint64_t)isr_base + 16 * v;
        idt[v] = (struct gate){ h & 0xFFFF, 0x08, v == 8 ? 1 : 0, 0x8E, (h >> 16) & 0xFFFF, h >> 32, 0 };
    }
    load_cpu(0);
}

void idt_init_ap(int cpu) { load_cpu(cpu); }
