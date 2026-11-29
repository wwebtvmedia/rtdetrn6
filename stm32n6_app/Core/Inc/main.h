#ifndef MAIN_H
#define MAIN_H

#include "stm32n6xx_hal.h"

void SystemClock_Config(void);
void Error_Handler(void);

/* Boot progress beacon: blink the user LED (PO1) n times, then pause.
 * Lets a headless board (no UART) report how far boot got — the last
 * full count seen before a hang is the last step that completed. */
void led_step(uint8_t n);

/* Two-LED interleave (green PO1 <-> red PG10) — the "in the application" sign. */
void led_interleave(uint8_t cycles);

/* Direct-UART log (bypasses newlib printf). */
void uart_log(const char *s);
void uart_log_char(char c);
void uart_log_hex(uint32_t v);

/* NPU + RIF + RISAF bring-up — must run before any ST.AI / NPU use. */
void NPU_RIF_Init(void);

#endif /* MAIN_H */
