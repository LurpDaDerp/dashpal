/* The status LED's patterns as brightness over time (alerts.h led_mode_t).  Pure C99 (no ESP-IDF): the alerts task asks for
 * the level every 10 ms and status_led.c turns it into PWM; tests/test_fw_pure.py reads the same function on the host.
 *
 * Levels are per mille of full brightness, three steps a person tells apart: dim (on and monitoring well), medium
 * (starting up, the no-face flash, overheat, aiming) and bright (alerts, errors, pairing, the button's feedback). */
#ifndef LED_PATTERN_H
#define LED_PATTERN_H
#include <stdint.h>

#include "alerts.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LED_LVL_OFF 0u
#define LED_LVL_DIM 25u
#define LED_LVL_MED 250u
#define LED_LVL_BRIGHT 1000u

#define LED_PAIRED_MS 640u      /* LED_PAIRED: four 80-ms bright blinks */
#define LED_POWER_OFF_MS 800u   /* LED_POWER_OFF: the fade from bright to dark */
#define LED_BREATHE_MS 2000u    /* LED_PAIRING: dim -> bright -> dim */

/* The level of mode at now_ms; left_ms = the time an override has left (LED_PAIRED, LED_POWER_OFF count down from it;
 * the other modes ignore it). */
uint32_t led_level(led_mode_t mode, int64_t now_ms, int64_t left_ms);

#ifdef __cplusplus
}
#endif
#endif
