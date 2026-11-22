#pragma once
/* Installs own GDT+TSS (IST1 for #DF) and an IDT for vectors 0-31. Faults dump over UART and halt. */
void idt_init(void);
/* An AP loads its own GDT/TSS (own #DF stack) and the shared IDT. cpu: 1..MAX_CPUS-1 (0 is the BSP). */
void idt_init_ap(int cpu);
