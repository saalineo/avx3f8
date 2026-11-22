#include <stdarg.h>
#include "uart.h"

#define COM1 0x3F8

static inline void outb(uint16_t p, uint8_t v) { __asm__ volatile("outb %0,%1" :: "a"(v), "Nd"(p)); }
static inline uint8_t inb(uint16_t p) { uint8_t v; __asm__ volatile("inb %1,%0" : "=a"(v) : "Nd"(p)); return v; }

void uart_init(void) {
    outb(COM1 + 1, 0x00);          /* IER: no interrupts, we poll */
    outb(COM1 + 3, 0x80);          /* LCR: DLAB */
    outb(COM1 + 0, 0x01);          /* divisor 1 = 115200 baud */
    outb(COM1 + 1, 0x00);
    outb(COM1 + 3, 0x03);          /* 8N1 */
    outb(COM1 + 2, 0xC7);          /* FIFO on, clear, 14-byte threshold */
    outb(COM1 + 4, 0x0B);          /* DTR RTS OUT2 */
}

void uart_putc(char c) {
    while (!(inb(COM1 + 5) & 0x20)) __asm__ volatile("pause");
    outb(COM1, (uint8_t)c);
}

int uart_getc(void) {
    while (!(inb(COM1 + 5) & 0x01)) __asm__ volatile("pause");
    return inb(COM1);
}

int uart_readline(char *buf, int max) {
    static int prev_cr;   /* survives across calls: the LF of a CRLF arrives after the line was already returned */
    int n = 0;
    for (;;) {
        int c = uart_getc();
        if (c == '\n' && prev_cr) { prev_cr = 0; continue; }   /* LF of a CRLF pair */
        prev_cr = c == '\r';
        if (c == '\r' || c == '\n') { uart_puts("\r\n"); buf[n] = 0; return n; }
        if (c == 0x7F || c == 8) {
            if (n) { do n--; while (n > 0 && (buf[n] & 0xC0) == 0x80); uart_puts("\b \b"); }
            continue;
        }
        if (c < 32 && c != '\t') continue;   /* other control bytes (ESC sequences etc.) are dropped */
        if (n < max - 1) { buf[n++] = (char)c; uart_putc((char)c); }
    }
}

void uart_puts(const char *s) { while (*s) uart_putc(*s++); }

static void put_num(uint64_t v, unsigned base, int neg, int width, int zero) {
    char b[24]; int n = 0;
    do { b[n++] = "0123456789abcdef"[v % base]; v /= base; } while (v);
    if (neg) { if (zero) { uart_putc('-'); width--; } else b[n++] = '-'; }
    for (int pad = width - n; pad > 0; pad--) uart_putc(zero ? '0' : ' ');
    while (n) uart_putc(b[--n]);
}

void uart_printf(const char *f, ...) {
    va_list ap; va_start(ap, f);
    for (; *f; f++) {
        if (*f != '%') { if (*f == '\n') uart_putc('\r'); uart_putc(*f); continue; }
        f++;
        int zero = 0, width = 0, lng = 0;
        if (*f == '0') { zero = 1; f++; }
        while (*f >= '0' && *f <= '9') width = width * 10 + (*f++ - '0');
        if (*f == 'l') { lng = 1; f++; }
        switch (*f) {
        case 's': { const char *s = va_arg(ap, const char *); uart_puts(s ? s : "(null)"); break; }
        case 'c': uart_putc((char)va_arg(ap, int)); break;
        case 'd': { int64_t v = lng ? va_arg(ap, int64_t) : va_arg(ap, int);
                    put_num(v < 0 ? -(uint64_t)v : (uint64_t)v, 10, v < 0, width, zero); break; }
        case 'u': put_num(lng ? va_arg(ap, uint64_t) : va_arg(ap, unsigned), 10, 0, width, zero); break;
        case 'x': put_num(lng ? va_arg(ap, uint64_t) : va_arg(ap, unsigned), 16, 0, width, zero); break;
        case '%': uart_putc('%'); break;
        default: uart_putc('%'); if (*f) uart_putc(*f); else f--; break;
        }
    }
    va_end(ap);
}
