/* See link_clock.h. */
#include "link_clock.h"

#include <string.h>

void link_clock_init(link_clock_t *c)
{
    memset(c, 0, sizeof *c);
    c->last_tcap_us = -1;
}

void link_clock_reset(link_clock_t *c)
{
    c->head = 0;
    c->count = 0;
    c->last_tcap_us = -1;
    c->resets++;
}

static uint16_t idx(const link_clock_t *c, uint16_t i) { return (uint16_t)((c->head + i) % LINK_CLOCK_CAP); }

int64_t link_clock_add(link_clock_t *c, int64_t rx_us, uint64_t t_cap_us)
{
    const int64_t tcap = (int64_t)(t_cap_us & 0x7fffffffffffffffULL);
    if (c->last_tcap_us >= 0 && tcap < c->last_tcap_us - LINK_CLOCK_BACKSTEP_US) link_clock_reset(c);
    c->last_tcap_us = tcap;
    const int64_t delay = rx_us - tcap;
    /* samples older than the window leave the front */
    while (c->count && rx_us - c->rx_us[c->head] > LINK_CLOCK_WINDOW_US) {
        c->head = (uint16_t)((c->head + 1) % LINK_CLOCK_CAP);
        c->count--;
    }
    /* samples with a delay at least as large as the new one can never be the minimum again */
    while (c->count && c->delay_us[idx(c, (uint16_t)(c->count - 1))] >= delay) c->count--;
    if (c->count == LINK_CLOCK_CAP) {   /* cannot happen with rising delays inside 10 s below ~51 fps; keep the newest */
        c->head = (uint16_t)((c->head + 1) % LINK_CLOCK_CAP);
        c->count--;
        c->overflows++;
    }
    const uint16_t at = idx(c, c->count);
    c->rx_us[at] = rx_us;
    c->delay_us[at] = delay;
    c->count++;
    return tcap + c->delay_us[c->head];
}

int64_t link_clock_offset(const link_clock_t *c) { return c->count ? c->delay_us[c->head] : INT64_MIN; }
