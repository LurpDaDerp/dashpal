/*
 * dashpal_vision: 64-bit cycle clock from the SDK's SysTick set-up, safe in interrupt context (portable, host-tested).
 *
 * The SDK runs SysTick from reload 0xFFFFFF at the lowest priority (SystemCoreClockInit / SysTick_Config) and counts its
 * wraps in g_time_loop (SysTick_Handler). Inside an interrupt of higher priority, or with interrupts off, a wrap that has
 * happened is not yet counted: the SysTick exception is only pending (SCB->ICSR PENDSTSET). A plain "loops << 24 + elapsed"
 * then runs 2^24 cycles (41.9 ms at 400 MHz) behind. This reader adds that pending wrap.
 *
 * Read order: loops, pending, VAL, pending, loops. When both loop reads and both pending reads agree, VAL belongs to that
 * state: if the wrap is pending it happened before the VAL read (else the second pending read would differ), so one wrap
 * is added. In thread mode with interrupts on, the handler runs at once and the loop reads differ instead: retry.
 * Two uncounted wraps (an interrupt that runs for more than 42 ms) cannot be seen; nothing in this app runs that long in
 * an interrupt.
 */
#ifndef DPV_CLOCK_H
#define DPV_CLOCK_H

#include <stdint.h>

typedef struct {
    uint32_t (*loops)(void);    /* g_time_loop */
    uint32_t (*val)(void);      /* SysTick->VAL (counts down from 0xFFFFFF) */
    uint32_t (*pending)(void);  /* non-zero while the SysTick exception is pending (SCB->ICSR & SCB_ICSR_PENDSTSET_Msk) */
} dpv_clock_src_t;

static inline uint64_t dpv_clock_cycles(const dpv_clock_src_t *s)
{
    uint32_t l0, l1, p0, p1, v;
    int tries = 8;
    do {
        l0 = s->loops();
        p0 = s->pending() ? 1u : 0u;
        v = s->val() & 0xFFFFFFu;
        p1 = s->pending() ? 1u : 0u;
        l1 = s->loops();
    } while ((l0 != l1 || p0 != p1) && --tries > 0);
    return (((uint64_t)l1 + (uint64_t)p1) << 24) + (uint64_t)(0xFFFFFFu - v);
}

#endif /* DPV_CLOCK_H */
