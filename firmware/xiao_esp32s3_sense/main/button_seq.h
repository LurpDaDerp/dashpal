/* BOOT button press sequences (docs/BLE_PROTOCOL.md section 8), fed the debounced button level by the
 * 100 Hz alerts task.  Pure C99 (no ESP-IDF): tests/test_fw_pure.py drives it on the host.
 *
 *   - a sequence starts at the first press; presses at most BUTTON_SEQ_GAP_MS apart (release to the next
 *     press) belong to it; it ends BUTTON_SEQ_GAP_MS after the last release;
 *   - a press counts when it is released within BUTTON_SHORT_MAX_MS; a press released between that and
 *     BUTTON_LONG_MS ends the sequence (ignored);
 *   - 1 press: BUTTON_SEQ_SHORT (tag the last alert), reported when the sequence ends;
 *   - 5 or more presses, the 5th pressed within BUTTON_SEQ_PAIR_WINDOW_MS of the first: BUTTON_SEQ_PAIR
 *     (open the pairing window), reported at the 5th release, once per sequence;
 *   - 10 or more presses, the 10th pressed within BUTTON_SEQ_WIPE_WINDOW_MS of the first: BUTTON_SEQ_WIPE
 *     (forget every phone, then open the pairing window), reported at the 10th release, once per sequence
 *     (a quick sequence has reported BUTTON_SEQ_PAIR at its 5th release before);
 *   - 2-4 presses (or 5+ too slowly): nothing;
 *   - a hold reaching BUTTON_LONG_MS: BUTTON_SEQ_LONG (recalibrate), reported while still held; it ends
 *     the sequence (its release and the presses before it count for nothing). */
#ifndef BUTTON_SEQ_H
#define BUTTON_SEQ_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BUTTON_SEQ_GAP_MS 700u
#define BUTTON_SHORT_MAX_MS 1000u
#define BUTTON_LONG_MS 3000u
#define BUTTON_SEQ_PAIR_PRESSES 5
#define BUTTON_SEQ_PAIR_WINDOW_MS 3000u
#define BUTTON_SEQ_WIPE_PRESSES 10
#define BUTTON_SEQ_WIPE_WINDOW_MS 6000u

typedef enum { BUTTON_SEQ_NONE = 0, BUTTON_SEQ_SHORT, BUTTON_SEQ_LONG, BUTTON_SEQ_PAIR, BUTTON_SEQ_WIPE } button_seq_event_t;

typedef struct {
    int pressed;          /* the debounced level last seen */
    int active;           /* a sequence is running */
    int count;            /* presses counted in it */
    int long_sent, pair_sent, wipe_sent;
    uint32_t first_ms;    /* the sequence's first press */
    uint32_t press_ms;    /* the current / last press */
    uint32_t release_ms;  /* the last release */
} button_seq_t;

void button_seq_init(button_seq_t *b);
/* The debounced level (1 = pressed) at now_ms (every tick): the event this tick produced, if any. */
button_seq_event_t button_seq_update(button_seq_t *b, int pressed, uint32_t now_ms);

#ifdef __cplusplus
}
#endif
#endif
