/* Power: reset / wake reasons (brownouts from engine cranking), the chip's internal temperature (reported in "stats" only:
 * only the vision board's HX6538 temperature pauses monitoring, through its HEALTH), and explicit deep sleep with wake on the built-in BOOT button (ext0). */
#ifndef POWER_H
#define POWER_H
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Log the reset and wake-up reasons and start the temperature sensor.  Call first thing at boot. */
void power_init(void);
const char *power_reset_reason_str(void);
const char *power_wakeup_cause_str(void);
bool power_was_brownout(void);
/* true when this boot is a wake from power_deep_sleep() */
bool power_woke_from_sleep(void);
/* Chip temperature in deg C (NaN when the sensor is unavailable).  Rate-limited: at most one
 * reading per second, the cached value otherwise. */
float power_temperature_c(void);
/* Flush storage, turn the on-board LED off, and sleep until BOOT (active low).
 * Does not return. USB disconnects while asleep. */
void power_deep_sleep(int wake_button_gpio);

#ifdef __cplusplus
}
#endif
#endif
