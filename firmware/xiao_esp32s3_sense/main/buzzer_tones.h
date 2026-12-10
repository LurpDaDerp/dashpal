/* Tones of the PASSIVE buzzer (device.buzzer_type 1, the default), one per sound_t.  A passive
 * buzzer has no oscillator of its own: the firmware drives it with a square wave at the tone's
 * frequency (LEDC PWM, alerts.c), so every sound has its pitches and a contour on top of the on/off
 * rhythm an active buzzer plays (buzzer_pattern.c, device.buzzer_type 0).  The tones keep those
 * rhythms' timing exactly (tests/test_fw_pure.py checks the on/off envelope against the active
 * player); the pitch says what the alert is about and rises with urgency and with how long the alert
 * lasts.
 *
 * Loudness (docs/SOUNDS.md): every note has a drive level in dB relative to the full drive (a 50 % square wave, the
 * loudest the pin makes).  It is the sound's own level (its loudness class: quiet system sounds, advisories, warnings
 * rising with their escalation level, critical alerts), moved by the volume setting (device.buzzer_volume, 0-100) and
 * never below the class's floor (critical alerts reach the full drive by their third level whatever the volume), with
 * a short fade in and out on non-critical notes.  alerts.c turns the level into the PWM duty (buzzer_duty_q16).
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

/* The tier-2 warnings (looking away, drowsy, unsafe behaviour, the tier warning) step up every BUZZER_WARNING_STEP_MS
 * while they last (3 levels: pitch and drive level; their rhythm is unchanged); the tier-3 sounds escalate every
 * BUZZER_CRITICAL_STEP_MS (buzzer_pattern.h), 4 levels. */
#define BUZZER_WARNING_STEP_MS 4000u

/* ---- loudness ----------------------------------------------------------------------------------------------------
 * device.buzzer_volume: 0-100, BUZZER_VOLUME_DEFAULT when not set.  The volume moves every sound by
 * buzzer_volume_db(volume) = -(100 - volume) / 5 dB (100: 0 dB, the default 70: -6 dB, 0: -20 dB). */
#define BUZZER_VOLUME_MIN 0
#define BUZZER_VOLUME_MAX 100
#define BUZZER_VOLUME_DEFAULT 70
/* The quietest drive level (dB re the full drive) a note is played at; a fade step may go lower. */
#define BUZZER_DB_MIN (-30)
/* Levels between 0 and -6 dB are not used: a duty between 1/6 and 1/2 raises the square wave's 2nd harmonic, which on a
 * piezo resonating above the tone can make it LOUDER than the 50 % wave.  A level above -3 dB plays at 0 dB (50 %), one
 * from -3 to -6 dB at -6 dB (duty 1/6). */
#define BUZZER_DB_GAP (-6)
/* No floor (buzzer_tone_floor_db): the volume may take the sound down to BUZZER_DB_MIN. */
#define BUZZER_NO_FLOOR (-99)

int buzzer_volume_db(int volume);
/* The PWM duty for a drive level, as a fraction of the period x 65536 (0 dB = 32768, a 50 % square wave; -6 dB = 1/6;
 * below that the duty whose fundamental is db below the 50 % wave's: asin(10^(db/20)) / pi).  db is rounded into the
 * usable levels (BUZZER_DB_GAP); below -40 dB the duty of -40 dB. */
uint32_t buzzer_duty_q16(int db);
/* The drive level of a steady note of sound s at escalation level `level` (dB re the full drive) at a volume:
 * max(own level + buzzer_volume_db(volume), floor), at least BUZZER_DB_MIN, rounded into the usable levels.  For a
 * sound made of other sounds' parts (the "beep" tests) the level of its first part. */
int buzzer_tone_db(sound_t s, uint32_t level, int volume);
/* The sound's own level at volume 100 (dB re the full drive) and its floor (BUZZER_NO_FLOOR: none), at an escalation
 * level; 1 if its notes fade in and out (all but the critical alerts). */
int buzzer_tone_gain_db(sound_t s, uint32_t level);
int buzzer_tone_floor_db(sound_t s, uint32_t level);
int buzzer_tone_soft(sound_t s, uint32_t level);

/* Start with buzzer_player_start (buzzer_pattern.h).  The tone frequency for the next dt_ms in Hz
 * (0 = silent), then advance by dt_ms.  A finished one-shot returns 0 and sets p->sound to SOUND_NONE. */
uint32_t buzzer_tone_tick(buzzer_player_t *p, uint32_t dt_ms);
/* The same, and *db = the drive level of that tick at the volume (buzzer_tone_db with the fade in and out of a soft
 * note: its first 10-20 ms and its last 10-20 ms a step lower when silence is on that side); *db is 0 while silent. */
uint32_t buzzer_tone_tick_vol(buzzer_player_t *p, uint32_t dt_ms, int volume, int *db);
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
