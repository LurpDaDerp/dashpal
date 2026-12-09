/* The pairing window's tick (pair_tick.h). */
#include "pair_tick.h"

#include <string.h>

#define SRC_NONE 0   /* ble_link.h BLE_WSRC_NONE / BLE_WSRC_BOOT (this file stays free of the link's header) */
#define SRC_BOOT 1

void pair_tick_init(pair_tick_t *p) { memset(p, 0, sizeof *p); }

int pair_tick_update(pair_tick_t *p, uint32_t now_ms, int open, int src, uint32_t gen, int hold, int busy)
{
    const int ticks = open && src != SRC_NONE && src != SRC_BOOT && !hold;
    if (!ticks) {
        p->active = 0;
        return 0;
    }
    if (!p->active || src != p->src || gen != p->gen) {   /* opened (or reopened): the first tick one period from now */
        p->active = 1;
        p->src = src;
        p->gen = gen;
        p->next_ms = now_ms + PAIR_TICK_PERIOD_MS;
        return 0;
    }
    if ((int32_t)(now_ms - p->next_ms) < 0) return 0;
    p->next_ms = now_ms + PAIR_TICK_PERIOD_MS;   /* due: played, or skipped when the buzzer is busy */
    return !busy;
}
