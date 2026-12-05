/*
 * Link I/O buffers for dp_link on WE2 UART1: a packet queue for transmit and a byte ring for receive.
 *
 * TX: the main loop builds each packet in a free slot (dpv_txq_begin / dpv_txq_commit). The UART driver sends one slot per
 * DMA transfer (dpv_txq_front, then dpv_txq_pop from the DMA-done interrupt), so every packet leaves the chip in one piece
 * (the quiet-line rule of docs/LINK_PROTOCOL.md section 4). Single producer (main loop), single consumer (TX DMA path).
 * dpv_txq_void_type removes queued packets of one type and wipes their bytes (VIEW_STOP); the caller holds the platform
 * lock (interrupts off) around it. A slot that is on the wire when that happens is wiped as soon as its DMA completes.
 *
 * RX: the UART receive interrupt pushes bytes (dpv_rxring_push), the main loop pops them into the dp_link decoder. The ring
 * records the arrival time of the last byte (microseconds, wraps at 2^32) for the quiet-line rule.
 *
 * C99, no allocation: the caller provides the memory (on the WE2 it sits in SRAM, which the UART DMA can reach).
 */
#ifndef DPV_LINKIO_H
#define DPV_LINKIO_H

#include <stddef.h>
#include <stdint.h>

#include "dpv_config.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { DPV_TXS_VOID = 1u, DPV_TXS_WIPE_AFTER = 2u };

typedef struct {
    uint16_t len;
    uint8_t type;
    uint8_t flags;
    uint8_t data[DPV_TXQ_SLOT_BYTES];
} dpv_txslot_t;

typedef struct {
    dpv_txslot_t *slots;
    uint32_t nslots;
    volatile uint32_t head;      /* next slot to fill (producer) */
    volatile uint32_t tail;      /* next slot to send (consumer) */
    volatile uint32_t in_flight; /* 1 while slots[tail] is being sent */
    uint32_t dropped;            /* packets refused because the queue was full */
    volatile uint32_t sent;
    uint8_t seq;                 /* sender's packet counter (dp_link seq) */
} dpv_txq_t;

void dpv_txq_init(dpv_txq_t *q, dpv_txslot_t *slots, uint32_t nslots);
/* Free slot data for a packet of up to DPV_TXQ_SLOT_BYTES, or NULL (and dropped++) if the queue is full. */
uint8_t *dpv_txq_begin(dpv_txq_t *q);
/* Publish the packet written at dpv_txq_begin's pointer (len bytes; type = dp_link message type). */
void dpv_txq_commit(dpv_txq_t *q, uint16_t len, uint8_t type);
/* Number of packets waiting (including the one in flight). */
uint32_t dpv_txq_count(const dpv_txq_t *q);
/* Consumer: the next packet to send, or NULL. Skips (and frees) voided slots. Marks it in flight. */
const uint8_t *dpv_txq_front(dpv_txq_t *q, uint16_t *len);
/* Consumer: the packet returned by dpv_txq_front is on the wire; free its slot (wiping it if asked). */
void dpv_txq_pop(dpv_txq_t *q);
/* Producer, under the platform lock: drop every queued packet of this type and wipe it (the in-flight one is wiped after its
 * DMA). Returns the number of packets dropped. */
uint32_t dpv_txq_void_type(dpv_txq_t *q, uint8_t type);

typedef struct {
    uint8_t *buf;
    uint32_t size;               /* power of two */
    volatile uint32_t w, r;
    volatile uint32_t overflow;  /* bytes lost because the ring was full */
    volatile uint32_t last_us;   /* arrival time of the last byte */
    volatile uint32_t total;
} dpv_rxring_t;

void dpv_rxring_init(dpv_rxring_t *g, uint8_t *buf, uint32_t size);
void dpv_rxring_push(dpv_rxring_t *g, uint8_t b, uint32_t now_us);   /* interrupt context */
int dpv_rxring_pop(dpv_rxring_t *g, uint8_t *b);                     /* main loop: 1 = got a byte */
uint32_t dpv_rxring_level(const dpv_rxring_t *g);

#ifdef __cplusplus
}
#endif

#endif /* DPV_LINKIO_H */
