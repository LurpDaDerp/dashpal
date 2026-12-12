/* Button gestures (PROD_SPEC section 7), fed the debounced button level by the 100 Hz alerts task.  Pure C99 (no ESP-IDF):
 * tests/test_fw_pure.py drives it on the host.
 *
 *   - nothing counts until the button has been seen released once: a press that is already down when the dashcam starts
 *     (the press that woke it, a stuck or held button) is ignored until it is let go;
 *   - a tap is a press released within BUTTON_TAP_MAX_MS; taps at most BUTTON_SEQ_GAP_MS apart (release to the next press)
 *     form one sequence, which ends BUTTON_SEQ_GAP_MS after its last release;
 *   - 2 to 4 taps: BUTTON_SEQ_DOUBLE (open the pairing window), reported when the sequence ends;
 *   - BUTTON_TEST_TAPS (5) or more taps: BUTTON_SEQ_TEST (test mode: monitor until the dashcam is turned off), reported
 *     when the sequence ends;
 *   - exactly 1 tap: BUTTON_SEQ_SINGLE (close an open pairing window), reported when the sequence ends; a press released
 *     between BUTTON_TAP_MAX_MS and BUTTON_OFF_HOLD_MS: nothing, and it ends the sequence (the taps before it count for
 *     nothing);
 *   - a hold reaching BUTTON_OFF_HOLD_MS: BUTTON_SEQ_OFF_ARMED, reported while still held (the taps before it count for
 *     nothing); its release before BUTTON_WIPE_HOLD_MS: BUTTON_SEQ_OFF (turn off);
 *   - a hold reaching BUTTON_WIPE_HOLD_MS: BUTTON_SEQ_WIPE (forget every phone, open the pairing window), reported while
 *     still held; its release then reports nothing. */
#ifndef BUTTON_SEQ_H
#define BUTTON_SEQ_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BUTTON_SEQ_GAP_MS 500u
#define BUTTON_TAP_MAX_MS 800u
#define BUTTON_OFF_HOLD_MS 3000u
#define BUTTON_WIPE_HOLD_MS 10000u
#define BUTTON_TEST_TAPS 5

typedef enum {
    BUTTON_SEQ_NONE = 0,
    BUTTON_SEQ_DOUBLE,      /* 2-4 taps: the pairing window */
    BUTTON_SEQ_OFF_ARMED,   /* held 3 s: release now to turn off */
    BUTTON_SEQ_OFF,         /* released after 3 s and before 10 s: turn off */
    BUTTON_SEQ_WIPE,        /* held 10 s: forget every phone and open the pairing window */
    BUTTON_SEQ_SINGLE,      /* exactly 1 tap: close an open pairing window */
    BUTTON_SEQ_TEST,        /* 5+ taps: test mode (monitor until turned off, whatever the drive and the phones) */
} button_seq_event_t;

typedef struct {
    int ready;            /* the button has been seen released since init */
    int pressed;          /* the debounced level last seen */
    int active;           /* a tap sequence is running */
    int count;            /* taps counted in it */
    int armed, wiped;     /* the current hold reached 3 s / 10 s */
    uint32_t press_ms;    /* the current / last press */
    uint32_t release_ms;  /* the last release */
} button_seq_t;

/* The D1 button shares its line with the vision board's PB11, and that pin reads low for as long as the vision board is in
 * reset (measured on the board: pressed on 501 of 501 reads while RESETN was low; a reset pulse was taken for a single
 * press and closed the pairing window).  So while the vision board is in reset (RESETN reads low: the XIAO's pulse, the
 * vision board's own reset button or its USB serial adapter), and after it until the line has read released once, D1 counts
 * as released.  A press that begins during a reset is not seen until it is let go and pressed again. */
typedef struct {
    int masked;           /* a reset was seen and the line has not read released since */
} button_shared_t;
/* raw_pressed: the D1 level now (1 = low); other_in_reset: RESETN reads low.  Returns the level to use (1 = pressed). */
int button_shared_update(button_shared_t *s, int raw_pressed, int other_in_reset);

void button_seq_init(button_seq_t *b);
/* The debounced level (1 = pressed) at now_ms (every tick): the event this tick produced, if any. */
button_seq_event_t button_seq_update(button_seq_t *b, int pressed, uint32_t now_ms);

#ifdef __cplusplus
}
#endif
#endif
