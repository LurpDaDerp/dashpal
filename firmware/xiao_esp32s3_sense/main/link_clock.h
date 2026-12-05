/* Clock mapping from the vision board's capture time to XIAO uptime (docs/rewrite/ARCHITECTURE.md section 6).
 *
 * Every FRAME carries t_cap_us, the WE2's own capture clock. The XIAO maps it to its own uptime with
 *     offset = min over the last 10 s of (XIAO receive time - t_cap_us)      (smallest-delay filter)
 *     mapped = t_cap_us + offset
 * so the mapped time is never later than the receive time, and a constant transport delay drops out. Engine time and
 * event t_ms stay XIAO uptime, as the app requires.
 *
 * The filter keeps a monotonic queue: samples in arrival order whose delays rise from front to back, so the front is
 * the minimum of the window. A sample older than the window leaves the front; a new sample removes every queued sample
 * with a delay at least as large (they can never be the minimum again). Each sample is added and removed once.
 *
 * Reset the filter when the WE2 reboots (a new HELLO, or t_cap jumping back by more than 1 s): its capture clock
 * restarts, and the old offset would hold for up to 10 s and map the new frames into the past (T4_verify.md).
 *
 * Pure C99, no allocation, single context (the link task). Host-tested by tests/test_xiao_link.py. */
#ifndef LINK_CLOCK_H
#define LINK_CLOCK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LINK_CLOCK_WINDOW_US 10000000LL   /* 10 s (contract) */
#define LINK_CLOCK_CAP 512                /* queued samples; at 15 fps a 10 s window holds at most 150 */
#define LINK_CLOCK_BACKSTEP_US 1000000LL  /* t_cap going back by more than this = the WE2 rebooted */

typedef struct {
    int64_t rx_us[LINK_CLOCK_CAP];
    int64_t delay_us[LINK_CLOCK_CAP];
    uint16_t head, count;
    int64_t last_tcap_us;   /* the last t_cap seen (-1: none since the reset) */
    uint32_t resets;        /* filter resets (WE2 reboots seen) */
    uint32_t overflows;     /* samples dropped from the front because the queue was full */
} link_clock_t;

void link_clock_init(link_clock_t *c);
/* forget every sample (the WE2 rebooted) */
void link_clock_reset(link_clock_t *c);
/* Add the sample (rx_us = XIAO uptime when the FRAME arrived, t_cap_us = its capture time) and return the mapped time
 * in XIAO uptime microseconds. A t_cap that steps back by more than LINK_CLOCK_BACKSTEP_US resets the filter first. */
int64_t link_clock_add(link_clock_t *c, int64_t rx_us, uint64_t t_cap_us);
/* The current offset (receive time minus capture time, minimum over the window), or INT64_MIN with no sample. */
int64_t link_clock_offset(const link_clock_t *c);

#ifdef __cplusplus
}
#endif
#endif
