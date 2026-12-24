/* Draining the vision-board UART without trusting the driver's event sizes. Pure C99 (host-tested).
 *
 * The ESP-IDF 5.5 UART ISR (components/esp_driver_uart/src/uart.c) copies the received bytes into the driver's ring buffer
 * first and only then posts a UART_DATA event; when the event queue is full the event is dropped and the bytes stay in the
 * ring. Reading only ev.size bytes per event would then leave the reader behind the wire for good: every later packet's
 * tail would still be in the ring when its end-of-burst timeout event is handled, so the quiet-line rule would fail every
 * packet. The link task therefore reads every buffered byte on every event and on every tick, and runs the quiet-line rule
 * only when nothing is left in the ring. */
#ifndef UART_DRAIN_H
#define UART_DRAIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int (*buffered)(void *user, size_t *n);                   /* bytes in the driver's ring (uart_get_buffered_data_len); 0 = ok */
    int (*read)(void *user, uint8_t *buf, size_t n);          /* uart_read_bytes(..., 0): bytes read, <= 0 none */
    void (*sink)(void *user, const uint8_t *buf, size_t n);   /* we2_link_rx */
    void *user;
} ud_port_t;

/* Reads every byte the ring holds (at most max_rounds refills, so a flooding line cannot hold the task), handing each chunk
 * to sink; the scratch buffer is wiped before return. Returns the bytes read. */
#define UD_MAX_ROUNDS 64   /* refills per call: 64 x 256 B = 16 KB, twice the driver ring (APP_WE2_RX_BUF 8 KB) */
size_t ud_drain(const ud_port_t *p, uint8_t *scratch, size_t scratch_len, int max_rounds);
/* One UART_DATA event: drain, then 1 when the quiet-line rule may run (the event carried the receive timeout and the ring
 * is empty after the drain), else 0. */
int ud_on_data_event(const ud_port_t *p, uint8_t *scratch, size_t scratch_len, int timeout_flag);

#ifdef __cplusplus
}
#endif
#endif
