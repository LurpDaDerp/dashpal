/* LED, buzzer and the acknowledge button. */
#ifndef ALERTS_H
#define ALERTS_H
#include <stdint.h>
#include "dms_config_gen.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { LED_NO_FACE = 0, LED_TRACKING = 1 } led_mode_t;
int alerts_init(void);
void alerts_set_led_mode(led_mode_t mode);
/* Voice an alert: solid LED for APP_ALERT_LED_HOLD_MS and the sound pattern of the event type. */
void alerts_voice(dms_event_type_t type);
/* 1 once per BOOT-button press (cleared on read). */
int alerts_button_pressed(void);
#ifdef __cplusplus
}
#endif
#endif
