/* Power: reset / wake reasons (brownouts from engine cranking), the chip's internal temperature (reported in "stats" only:
 * only the vision board's HX6538 temperature pauses monitoring, through its HEALTH), and "off": deep sleep with wake on
 * either button (the external one on D1 or the built-in BOOT button; ext1, any low). */
#ifndef POWER_H
#define POWER_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Log the reset and wake-up reasons and start the temperature sensor; after a wake from deep sleep, let the vision board out
 * of reset (power_release_we2).  Call first thing at boot. */
void power_init(void);
/* Wait (at most APP_WAKE_RELEASE_WAIT_MS) until neither button is pressed, then release the vision board's RESETN. */
void power_release_we2(void);
const char *power_reset_reason_str(void);
const char *power_wakeup_cause_str(void);
bool power_was_brownout(void);
/* true when this boot is a wake from power_deep_sleep() */
bool power_woke_from_sleep(void);
/* Chip temperature in deg C (NaN when the sensor is unavailable).  Rate-limited: at most one
 * reading per second, the cached value otherwise. */
float power_temperature_c(void);
/* Flush storage, turn the buzzer and the LEDs off, and sleep until either button is pressed (active low; a button that
 * already reads pressed is left out of the wake).  Does not return. USB disconnects while asleep. */
void power_deep_sleep(void);
/* A timer wake for the next power_deep_sleep, besides the buttons (the console's "sleep <seconds>"); 0 = none. */
void power_set_wake_timer(uint32_t seconds);
/* true when this boot is a deep-sleep wake by that timer (no press: no power-on sound) */
bool power_woke_by_timer(void);

#ifdef __cplusplus
}
#endif
#endif
