/* Tones of the PASSIVE buzzer (device.buzzer_type 1, the default), one per sound_t.  A passive
 * buzzer has no oscillator of its own: the firmware drives it with a 50 % square wave at the tone's
 * frequency (LEDC PWM, alerts.c), so every sound has its pitches and a contour on top of the on/off
 * rhythm an active buzzer plays (buzzer_pattern.c, device.buzzer_type 0).  The tones keep those
 * rhythms' timing exactly (tests/test_fw_pure.py checks the on/off envelope against the active
 * player); the pitch says what the alert is about and rises with urgency and with how long the alert
 * lasts.
 *
 * Pure C (no ESP-IDF), data in flash (const): the host tests drive the same player the alerts task
 * runs.  The player state is the active player's buzzer_player_t. */
#ifndef BUZZER_TONES_H
#define BUZZER_TONES_H
#include <stdint.h>

#include "alerts.h"
#include "buzzer_pattern.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One note: a linear glide from f0_hz to f1_hz over ms (f0 == f1: a steady tone; both 0: a rest).
 * Durations are multiples of the alerts task's 10-ms tick. */
typedef struct {
    uint16_t f0_hz, f1_hz, ms;
} tone_note_t;

/* The frequencies a sound may use: 2.0-4.0 kHz, the hardware spec (docs/rewrite/ARCHITECTURE.md section 9); the LEDC timer
 * is set up for this range. */
#define BUZZER_TONE_MIN_HZ 2000u
#define BUZZER_TONE_MAX_HZ 4000u

/* The tier-2 typed warnings (looking away, drowsy, no face, unsafe behaviour) step up in pitch
 * every BUZZER_WARNING_STEP_MS while they last (3 levels; their rhythm is unchanged); the tier-3
 * sounds escalate every BUZZER_CRITICAL_STEP_MS (buzzer_pattern.h), 4 levels. */
#define BUZZER_WARNING_STEP_MS 4000u

/* Start with buzzer_player_start (buzzer_pattern.h).  The tone frequency for the next dt_ms in Hz
 * (0 = silent), then advance by dt_ms.  A finished one-shot returns 0 and sets p->sound to SOUND_NONE. */
uint32_t buzzer_tone_tick(buzzer_player_t *p, uint32_t dt_ms);
/* Length of one pass of a sound in ms (an escalating sound at its first level). */
uint32_t buzzer_tone_ms(sound_t s);
/* Escalation levels of a sound (1 = none) and the time per level in ms (0 = none). */
uint32_t buzzer_tone_levels(sound_t s);
uint32_t buzzer_tone_level_ms(sound_t s);
/* The notes of one pass of a sound at an escalation level (the host tests read the tables):
 * copies at most max notes into out, returns the pass's note count. */
uint32_t buzzer_tone_notes(sound_t s, uint32_t level, tone_note_t *out, uint32_t max);

#ifdef __cplusplus
}
#endif
#endif
