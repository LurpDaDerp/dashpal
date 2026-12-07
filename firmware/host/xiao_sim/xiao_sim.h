/* xiao_sim: the XIAO app on the host (firmware/host/xiao_sim/README.md). Shared between the Bluetooth side
 * (xiao_sim_ble.c, over firmware/host/ble_sim.c) and the platform side (xiao_sim_app.c). */
#ifndef XIAO_SIM_H
#define XIAO_SIM_H
#include <stddef.h>
#include <stdint.h>

#include "alerts.h"
#ifdef __cplusplus
extern "C" {
#endif
extern int xsim_trace;            /* --trace: one ENG line per engine call */
int64_t xsim_now_us(void);        /* the simulation clock (XIAO uptime) */
void xsim_engine_service(void);   /* run the engine task until it waits again */
int64_t xsim_engine_deadline(void);
void xsim_link_rx(const uint8_t *data, size_t n);
void xsim_link_tick(void);
void xsim_link_query(void);
void xsim_button(button_event_t e);   /* alerts.h: what button_seq would report */
void app_main(void);              /* main.cpp */
#ifdef __cplusplus
}
#endif
#endif
