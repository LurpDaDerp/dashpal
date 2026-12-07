/* The status LEDs' hardware: the external LED on D2 (GPIO3, active high, LEDC PWM for its brightness) and the XIAO's on-board
 * LED (GPIO21, active low, on / off: on whenever the external one is lit).  Only the alerts task calls these. */
#ifndef STATUS_LED_H
#define STATUS_LED_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Both LEDs off; the PWM timer / channel on D2.  0, or -1 when the PWM could not be set up (the external LED is then on /
 * off only). */
int status_led_init(void);
/* The brightness, per mille (led_pattern.h levels). */
void status_led_set(uint32_t permille);
/* Both LEDs off, and held off through deep sleep. */
void status_led_prepare_sleep(void);

#ifdef __cplusplus
}
#endif
#endif
