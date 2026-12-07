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
} buzzer_player_t;

/* Tier-3 escalation: the critical rhythm steps faster every BUZZER_CRITICAL_STEP_MS, 4 levels. */
#define BUZZER_CRITICAL_STEP_MS 2000u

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
