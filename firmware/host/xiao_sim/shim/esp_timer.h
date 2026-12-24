/* Host shim (xiao_sim): esp_timer_get_time() is the simulation clock (firmware/host/xiao_sim/xiao_sim_ble.c). */
#ifndef XSIM_ESP_TIMER_H
#define XSIM_ESP_TIMER_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int64_t xsim_now_us(void);
static inline int64_t esp_timer_get_time(void) { return xsim_now_us(); }
#ifdef __cplusplus
}
#endif
#endif
