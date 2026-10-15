/* BOOT button press sequences (button_seq.h). */
#include "button_seq.h"

#include <string.h>

void button_seq_init(button_seq_t *b) { memset(b, 0, sizeof *b); }

button_seq_event_t button_seq_update(button_seq_t *b, int pressed, uint32_t now_ms)
{
    pressed = pressed != 0;
    if (pressed && !b->pressed) {                   /* press */
        b->pressed = 1;
        if (!b->active) {
            b->active = 1;
            b->count = 0;
            b->pair_sent = 0;
            b->wipe_sent = 0;
            b->first_ms = now_ms;
        }
        b->press_ms = now_ms;
        b->long_sent = 0;
        return BUTTON_SEQ_NONE;
    }
    if (pressed) {                                   /* held */
        if (!b->long_sent && (uint32_t)(now_ms - b->press_ms) >= BUTTON_LONG_MS) {
            b->long_sent = 1;
            b->active = 0;                           /* a long hold ends the sequence */
            return BUTTON_SEQ_LONG;
        }
        return BUTTON_SEQ_NONE;
    }
    if (b->pressed) {                                /* release */
        b->pressed = 0;
        b->release_ms = now_ms;
        if (b->long_sent || !b->active) return BUTTON_SEQ_NONE;
        if ((uint32_t)(now_ms - b->press_ms) >= BUTTON_SHORT_MAX_MS) {
            b->active = 0;                           /* a 1-3 s press: ignored, and it ends the sequence */
            return BUTTON_SEQ_NONE;
        }
        b->count++;
        if (b->count >= BUTTON_SEQ_WIPE_PRESSES && !b->wipe_sent &&
            (uint32_t)(b->press_ms - b->first_ms) <= BUTTON_SEQ_WIPE_WINDOW_MS) {
            b->wipe_sent = 1;
            return BUTTON_SEQ_WIPE;
        }
        if (b->count >= BUTTON_SEQ_PAIR_PRESSES && !b->pair_sent &&
            (uint32_t)(b->press_ms - b->first_ms) <= BUTTON_SEQ_PAIR_WINDOW_MS) {
            b->pair_sent = 1;
            return BUTTON_SEQ_PAIR;
        }
        return BUTTON_SEQ_NONE;
    }
    if (b->active && (uint32_t)(now_ms - b->release_ms) >= BUTTON_SEQ_GAP_MS) {   /* released, quiet: the end */
        b->active = 0;
        if (b->count == 1) return BUTTON_SEQ_SHORT;
    }
    return BUTTON_SEQ_NONE;
}
