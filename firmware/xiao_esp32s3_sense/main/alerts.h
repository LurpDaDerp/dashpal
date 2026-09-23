/* Driver-facing outputs: the piezo sound engine (four alert tiers + system sounds), the status LED
 * patterns and the BOOT button, all run by one 100 Hz task on core 0.  Every call here is
 * non-blocking and safe from any task. */
#ifndef ALERTS_H
#define ALERTS_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SOUND_NONE = 0,
    SOUND_CHIME,      /* tier 1 advisory: one soft two-note chime (880 -> 1320 Hz, ~0.45 s, low duty) */
    SOUND_WARNING,    /* tier 2, continuous: two-tone beep 1760 / 1320 Hz x 150 ms, repeating every 1 s */
    SOUND_CRITICAL,   /* tier 3, continuous: rising sweep 1500 -> 3000 Hz, louder every 2 s (duty 25 -> 50 %, 4 steps) */
    SOUND_SYSTEM,     /* single low beep 660 Hz, 0.3 s (monitoring limited, calibration done, ...) */
    SOUND_BOOT,       /* short ascending triad */
    SOUND_TAG_ACK,    /* two quick high clicks: a button press was registered */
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
    LED_MODE_COUNT
} led_mode_t;

typedef enum { BUTTON_NONE = 0, BUTTON_SHORT, BUTTON_LONG } button_event_t;

/* LEDC timer 1 / channel 1 on APP_BUZZER_GPIO (the camera uses timer 0 / channel 0), the status
 * LED on APP_STATUS_LED_GPIO, mirrored on the on-board LED while no microSD owns GPIO21, the BOOT
 * button.  Returns 0, or -1 when the task could not start. */
int alerts_init(void);

/* Continuous tier sounds (SOUND_WARNING / SOUND_CRITICAL; SOUND_NONE stops).  Idempotent: calling
 * it every frame with the same sound keeps the pattern running without restarting it.  CRITICAL
 * outranks WARNING; while either plays the status LED is solid (unless muted). */
void alerts_set_continuous(sound_t s);
/* One-shot sounds (CHIME / SYSTEM / BOOT / TAG_ACK): queued (up to 4) behind the current one-shot,
 * held while a WARNING plays (dropped if still waiting after 5 s), never played during CRITICAL. */
void alerts_play_once(sound_t s);
/* Dispatch: WARNING / CRITICAL / NONE -> alerts_set_continuous, the rest -> alerts_play_once. */
void alerts_play(sound_t s);
sound_t alerts_continuous(void);
/* Shadow mode: the engine keeps running (and the caller keeps logging) but the buzzer stays silent
 * and the LED shows no alert override. */
void alerts_set_muted(bool muted);
bool alerts_muted(void);

void alerts_set_led(led_mode_t mode);

/* Next button event (debounced 30 ms, sampled at 100 Hz by the task, queued up to 4): SHORT =
 * released within 1 s, LONG = held 3 s (reported once, at the 3-s mark, while still held); a press
 * released between 1 and 3 s is ignored.  Poll from the pipeline loop between frames. */
button_event_t alerts_button_poll(void);

/* Silence, LEDs off and the buzzer / status-LED pins held low through deep sleep. */
void alerts_prepare_sleep(void);

#ifdef __cplusplus
}
#endif
#endif
