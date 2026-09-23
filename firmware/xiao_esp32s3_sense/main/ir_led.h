/* 850 nm IR illuminator gate (logic-level MOSFET, active high) switched on the face / frame
 * brightness with hysteresis and a minimum dwell, so the OV2640's auto-exposure and the LEDs'
 * own light cannot make it oscillate. */
#ifndef IR_LED_H
#define IR_LED_H
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum { IR_AUTO = -1, IR_FORCE_OFF = 0, IR_FORCE_ON = 1 } ir_mode_t;

/* gpio < 0 disables the module (every call a no-op).  Starts OFF in IR_AUTO. */
int ir_led_init(int gpio);
/* Feed the mean luma (0..255, e.g. iq_luma_stats_rgb565 over the face box, or the frame when no
 * face) once per frame; returns the new state.  On below on_below (45), off above off_above (80). */
bool ir_led_update(float mean_luma);
bool ir_led_is_on(void);
void ir_led_set_thresholds(float on_below, float off_above);
void ir_led_set_mode(ir_mode_t mode);
/* Drive the gate low and hold it through deep sleep (a floating gate could light the LEDs). */
void ir_led_prepare_sleep(void);

#ifdef __cplusplus
}
#endif
#endif
