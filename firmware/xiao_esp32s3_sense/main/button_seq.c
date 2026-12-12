/* Button gestures (button_seq.h). */
#include "button_seq.h"

#include <string.h>

void button_seq_init(button_seq_t *b) { memset(b, 0, sizeof *b); }

button_seq_event_t button_seq_update(button_seq_t *b, int pressed, uint32_t now_ms)
{
    pressed = pressed != 0;
    if (!b->ready) {                                 /* down since the start: wait for the release */
        if (!pressed) {
            b->ready = 1;
            b->pressed = 0;
        }
        return BUTTON_SEQ_NONE;
    }
    if (pressed && !b->pressed) {                   /* press */
        b->pressed = 1;
        if (!b->active) {
            b->active = 1;
            b->count = 0;
        }
        b->press_ms = now_ms;
        b->armed = b->wiped = 0;
        return BUTTON_SEQ_NONE;
    }
    if (pressed) {                                   /* held */
        const uint32_t held = now_ms - b->press_ms;
        if (!b->wiped && held >= BUTTON_WIPE_HOLD_MS) {
            b->wiped = 1;
            b->armed = 0;                            /* its release no longer turns off */
            return BUTTON_SEQ_WIPE;
        }
        if (!b->armed && !b->wiped && held >= BUTTON_OFF_HOLD_MS) {
            b->armed = 1;
            b->active = 0;                           /* a hold ends the tap sequence */
            return BUTTON_SEQ_OFF_ARMED;
        }
        return BUTTON_SEQ_NONE;
    }
    if (b->pressed) {                                /* release */
        b->pressed = 0;
        b->release_ms = now_ms;
        if (b->armed) {
            b->armed = 0;
            return BUTTON_SEQ_OFF;
        }
        if (b->wiped) {
            b->wiped = 0;
            return BUTTON_SEQ_NONE;
        }
        if (!b->active) return BUTTON_SEQ_NONE;
        if ((uint32_t)(now_ms - b->press_ms) > BUTTON_TAP_MAX_MS) {
            b->active = 0;                           /* not a tap: it ends the sequence, and counts for nothing */
            return BUTTON_SEQ_NONE;
        }
        b->count++;
        return BUTTON_SEQ_NONE;
    }
    if (b->active && (uint32_t)(now_ms - b->release_ms) >= BUTTON_SEQ_GAP_MS) {   /* released, quiet: the end */
        b->active = 0;
        if (b->count >= BUTTON_TEST_TAPS) return BUTTON_SEQ_TEST;
        if (b->count >= 2) return BUTTON_SEQ_DOUBLE;
        if (b->count == 1) return BUTTON_SEQ_SINGLE;
    }
    return BUTTON_SEQ_NONE;
}

int button_shared_update(button_shared_t *s, int raw_pressed, int other_in_reset)
{
    if (other_in_reset) {
        s->masked = 1;
        return 0;
    }
    if (s->masked) {
        if (raw_pressed) return 0;   /* still low after the reset: the vision board has not let the line go yet */
        s->masked = 0;
    }
    return raw_pressed;
}
