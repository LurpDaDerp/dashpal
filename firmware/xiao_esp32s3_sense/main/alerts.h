/* Built-in LED patterns and BOOT button, driven by a 100 Hz task on core 0.
 * Sound names retain the core's severity vocabulary; this device has no audio output. */
#ifndef ALERTS_H
#define ALERTS_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SOUND_NONE = 0,
    SOUND_CHIME,      /* tier 1 advisory */
    SOUND_WARNING,    /* tier 2 warning */
    SOUND_CRITICAL,   /* tier 3 critical */
    SOUND_SYSTEM,     /* calibration / system notice */
    SOUND_BOOT,
    SOUND_TAG_ACK,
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

/* Configure only GPIO21 (LED) and GPIO0 (BOOT). Returns 0 or -1 on task failure. */
int alerts_init(void);

/* WARNING / CRITICAL hold the LED on; NONE restores the current status pattern. */
void alerts_set_continuous(sound_t s);
/* One-shot advisory / system indication: hold the LED on for 1.5 s. */
void alerts_play_once(sound_t s);
/* Dispatch a logical severity to its continuous or one-shot LED indication. */
void alerts_play(sound_t s);
sound_t alerts_continuous(void);
/* Shadow mode: engine and logging continue; suppress the LED alert override. */
void alerts_set_muted(bool muted);
bool alerts_muted(void);

void alerts_set_led(led_mode_t mode);

/* Next button event (debounced 30 ms, sampled at 100 Hz by the task, queued up to 4): SHORT =
 * released within 1 s, LONG = held 3 s (reported once, at the 3-s mark, while still held); a press
 * released between 1 and 3 s is ignored.  Poll from the pipeline loop between frames. */
button_event_t alerts_button_poll(void);

/* Turn the built-in LED off and hold it off through deep sleep. */
void alerts_prepare_sleep(void);

#ifdef __cplusplus
}
#endif
#endif
