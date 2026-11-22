#pragma once
#include <stdint.h>
void uart_init(void);
void uart_putc(char c);
void uart_puts(const char *s);
/* %s %c %d %u %lu %ld %lx %x, optional 0 flag and width. No floats, ever. */
void uart_printf(const char *fmt, ...);

int uart_getc(void);                              /* blocks, polling LSR bit 0 */
/* Reads one line with echo: backspace/DEL erase a UTF-8 character, CR, LF or CRLF end it. NUL-terminated, returns length. */
int uart_readline(char *buf, int max);
