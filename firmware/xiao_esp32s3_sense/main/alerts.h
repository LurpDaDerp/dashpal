/* Driver-facing outputs: the KY-012 active buzzer (four alert tiers + system sounds), the built-in
 * LED patterns and the BOOT button, all run by one 100 Hz task on core 0.  Every call here is
 * non-blocking and safe from any task. */
#ifndef ALERTS_H
#define ALERTS_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Rhythms in buzzer_pattern.c; the KY-012 has one fixed tone, so only the rhythm differs. */
typedef enum {
    SOUND_NONE = 0,
    SOUND_CHIME,      /* tier 1 advisory: one 150-ms beep */
    SOUND_WARNING,    /* tier 2, continuous: double beep every 1 s */
    SOUND_CRITICAL,   /* tier 3, continuous: fast beeping, faster every 2 s (2.5 -> 10 beeps/s) */
    SOUND_SYSTEM,     /* one 400-ms beep: calibration done */
    SOUND_BOOT,       /* three blips: monitoring started */
    SOUND_TAG_ACK,    /* two clicks: a button press was registered */
    SOUND_TEST,       /* "beep" console command: tiers 1, 2 and 3 in turn (~4.7 s); plays even when muted */
    SOUND_COUNT
} sound_t;

typedef enum {
    LED_BOOT = 0,     /* solid on */
    LED_NO_FACE,      /* fast blink, 4 Hz */
    LED_CALIBRATING,  /* double blink every 1 s */
    LED_MONITORING,   /* heartbeat: one short blink every 2 s */
    LED_LIMITED,      /* monitoring limited: on 0.8 s / off 0.2 s */
    LED_OVERHEAT,     /* triple blink every 2 s */
    LED_ALERT,        /* solid on */
    LED_SLEEP,        /* off */
    LED_ERROR,        /* slow blink, 1 s on / 1 s off: halted at boot, or the camera is failing */
    LED_MODE_COUNT
} led_mode_t;

typedef enum { BUTTON_NONE = 0, BUTTON_SHORT, BUTTON_LONG } button_event_t;

/* Built-in LED (GPIO21), BOOT button (GPIO0) and the buzzer signal pin (buzzer_gpio, -1 = no
 * buzzer, otherwise a pin buzzer_gpio_ok() accepts; active_low for a module that sounds when its
 * pin is LOW).  Returns 0, or -1 when the task could not start. */
int alerts_init(int buzzer_gpio, bool buzzer_active_low);
int alerts_buzzer_gpio(void);   /* -1 = none */

/* Continuous tier sounds (SOUND_WARNING / SOUND_CRITICAL; SOUND_NONE stops).  Idempotent: calling
 * it every frame with the same sound keeps the rhythm running without restarting it.  While
 * either plays the LED is solid (unless muted). */
void alerts_set_continuous(sound_t s);
/* One-shot sounds (CHIME / SYSTEM / BOOT / TAG_ACK / TEST): queued (up to 4) behind the current
 * one-shot, held while a WARNING plays (dropped if still waiting after 5 s), never played during
 * CRITICAL.  Also holds the LED on for APP_ALERT_LED_HOLD_MS. */
void alerts_play_once(sound_t s);
/* Dispatch: WARNING / CRITICAL / NONE -> alerts_set_continuous, the rest -> alerts_play_once. */
void alerts_play(sound_t s);
sound_t alerts_continuous(void);
/* Shadow mode: the engine keeps running (and the caller keeps logging) but the buzzer stays
 * silent and the LED shows no alert override. */
void alerts_set_muted(bool muted);
bool alerts_muted(void);

void alerts_set_led(led_mode_t mode);

/* Next button event (debounced 30 ms, sampled at 100 Hz by the task, queued up to 4): SHORT =
 * released within 1 s, LONG = held 3 s (reported once, at the 3-s mark, while still held); a press
 * released between 1 and 3 s is ignored.  Poll from the pipeline loop between frames. */
button_event_t alerts_button_poll(void);

/* Silence the buzzer, turn the LED off, and hold both pins in that state through deep sleep. */
void alerts_prepare_sleep(void);

#ifdef __cplusplus
}
#endif
#endif
