/* The pairing window's tick (PROD_SPEC section 7): while a pairing window that somebody opened on purpose is open (the
 * button's double press or 10-s hold, the console's "ble pair" / "ble unpair", a phone's "Add another phone"), the dashcam
 * plays SOUND_PAIR_TICK every PAIR_TICK_PERIOD_MS so that the person hears it is pairing.  No tick:
 *   - for the window that opens by itself at power-on because no phone is paired (source boot: LED only), and for a
 *     window reopened with that source after a setup was undone;
 *   - while a setup hold is live (a phone is being set up);
 *   - when the buzzer is busy at the tick's time (an alert, or another sound): that tick is skipped, the next one comes a
 *     period later.
 * The first tick comes one period after the window opens (its opening sound plays first); a reopen of a window already
 * open (src or the generation changes) starts the period again.
 *
 * Pure C99 (no ESP-IDF): main.cpp calls pair_tick_update from the engine task (and a halted boot's loop); tests/test_fw_pure.py
 * drives it on the host. */
#ifndef PAIR_TICK_H
#define PAIR_TICK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PAIR_TICK_PERIOD_MS 3000u

typedef struct {
    int active;          /* a window that ticks was open at the last call */
    int src;             /* its source (ble_link.h BLE_WSRC_*) */
    uint32_t gen;        /* its generation (the caller's count of window openings) */
    uint32_t next_ms;    /* the next tick */
} pair_tick_t;

void pair_tick_init(pair_tick_t *p);
/* now_ms: uptime (wrap-safe); open: the pairing window is open; src: its source (BLE_WSRC_*: 1 boot ticks never, 0 none);
 * gen: a number that changes at every opening of the window (a reopen restarts the period); hold: a setup hold is live;
 * busy: the buzzer is busy (alerts_sound_busy).  Returns 1 when the tick must play now. */
int pair_tick_update(pair_tick_t *p, uint32_t now_ms, int open, int src, uint32_t gen, int hold, int busy);

#ifdef __cplusplus
}
#endif
#endif
