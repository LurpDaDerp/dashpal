/* On/off rhythms, one per sound_t: the timing of every sound.  The passive buzzer (the default)
 * plays them with pitches (buzzer_tones.c); an active buzzer such as the KY-012 (device.buzzer_type 0)
 * sounds its own fixed tone (~2.3 kHz) whenever its signal pin is driven, so it plays the rhythm
 * alone: the alert tiers differ in rhythm, and tier 3 escalates by beeping faster.  Pure C (no ESP-IDF):
 * the host tests (tests/test_fw_pure.py) drive the same player the alerts task runs. */
#ifndef BUZZER_PATTERN_H
#define BUZZER_PATTERN_H
#include <stdint.h>

#include "alerts.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int sound;           /* sound_t; SOUND_NONE = idle */
    int loop;            /* continuous tier: restart the rhythm when it ends */
    uint32_t step;       /* index into the rhythm (even = on, odd = off) */
    uint32_t step_ms;    /* time spent in the current step */
    uint32_t total_ms;   /* time since start (tier-3 escalation) */
    uint32_t level;      /* tier-3 escalation level of the current cycle, 0-3 */
    uint32_t level_ms;   /* the time per escalation level of this playback (0 = the sound's own; set at the start of a
                            tier-3 sound from buzzer_critical_step_ms) */
} buzzer_player_t;

/* Tier-3 escalation: the critical rhythm steps faster every BUZZER_CRITICAL_STEP_MS, 4 levels; a critical alert that the
 * engine started from the no-return escalation (UNRESPONSIVE detail no_return) every BUZZER_CRITICAL_STEP_NO_RETURN_MS
 * (the engine's adapter.critical_step_s / critical_step_no_return_s). */
#define BUZZER_CRITICAL_STEP_MS 2000u
#define BUZZER_CRITICAL_STEP_NO_RETURN_MS 1500u

/* The level step the next tier-3 playback takes (latched by buzzer_player_start): alert_sounds_select sets it when a
 * critical alert starts; 0 = BUZZER_CRITICAL_STEP_MS. */
void buzzer_critical_step_set(uint32_t ms);
uint32_t buzzer_critical_step_ms(void);

void buzzer_player_start(buzzer_player_t *p, sound_t s, int loop);
/* The buzzer level for the next dt_ms (1 = on), then advance by dt_ms.  A finished one-shot
 * returns 0 and sets p->sound to SOUND_NONE. */
int buzzer_player_tick(buzzer_player_t *p, uint32_t dt_ms);
/* Length of one pass of a sound's rhythm in ms (the critical pass at its first level). */
uint32_t buzzer_pattern_ms(sound_t s);

/* The header pin the buzzer's signal wire may use: D0 (GPIO1). Refused: D1 (GPIO2, the button), D2 (GPIO3, the status
 * LED), D6 / D7 (GPIO43 / 44,
 * the UART link to the vision board; the ROM also prints its boot text on GPIO43), D4 / D5 (GPIO5 / 6, I2C), D3 (GPIO4, the
 * vision board's RESETN) and D8-D10 (GPIO7-9, SPI). Every other GPIO belongs to the PSRAM, USB, LED or BOOT button. */
int buzzer_gpio_ok(int gpio);

#ifdef __cplusplus
}
#endif
#endif
