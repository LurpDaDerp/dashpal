/* The WE2 link on the XIAO (ESP-IDF glue around we2_link.h): UART1 at 921600 8N1 on D6 / D7 (TX GPIO43, RX GPIO44)
 * with the IDF UART driver, one link task that owns every piece of link state (decoder, CONTROL sender, clock filter,
 * liveness, view reassembler), the WE2 RESETN pulse on D3 (GPIO4, an input at all other times), the mount orientation
 * in NVS, and a snapshot of the link state for the rest of the firmware.
 *
 * Frames go to the engine task through a queue (app_link_take_frame), with their capture time mapped to XIAO uptime.
 * Other tasks never touch the link state: they post requests (pause, orientation, reset, view test) to the link task. */
#ifndef APP_LINK_H
#define APP_LINK_H

#include <stddef.h>
#include <stdint.h>

#include "app_settings.h"
#include "dp_link.h"
#include "we2_link.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    dp_frame_t f;
    int64_t t_us;     /* capture time in XIAO uptime microseconds */
} app_frame_t;

/* UART, RESETN pin (input), the stored orientation, the link task. settings: device.overheat_*, device.lens_*, and the
 * engine's aim.* / vehicle.camera_mirrored for the AIM records (kept by pointer: they stay valid). 0, or -1. */
int app_link_start(const app_settings_t *settings);
/* The next FRAME for the engine, waiting at most wait_ms: 1, or 0 when none came. */
int app_link_take_frame(app_frame_t *out, uint32_t wait_ms);
/* A copy of the link state (we2_link_status_t; safe from any task). */
void app_link_status(we2_link_status_t *st);
/* Requests to the link task (non-blocking; 0, or -1 when its queue is full) */
int app_link_pause(uint8_t reason, int on);       /* WE2_PAUSE_* */
int app_link_reset_we2(void);                     /* console "we2 reset": pulse RESETN now */
int app_link_set_orient(uint8_t k);               /* console "we2 orient": 0-3 or 255 auto; stored in NVS and sent */
int app_link_view_test(int on);                   /* console "we2 view test": pictures counted, never sent or kept */
/* Turning off: RESETN low and held through deep sleep (the vision board stays in reset until a button wakes the XIAO); no
 * reset pulse after it.  Waits up to wait_ms for the link task.  -1 with device.we2_reset_pulse 0 (RESETN is never driven:
 * the caller pauses the vision board instead). */
int app_link_hold_we2_reset(uint32_t wait_ms);
/* The console's "we2 health" object (one JSON object, no newline). */
void app_link_health_json(char *buf, size_t cap);
/* Work the link task leaves to the engine task: the NVS write of a locked or console-set mount orientation (an NVS commit
 * must not stall the UART drain). Called once per engine-task loop. */
void app_link_service(void);
/* Frames the engine queue dropped because the engine task fell behind. */
uint32_t app_link_frames_dropped(void);
/* Aiming frames (DP_FF_AIM) received and kept from the engine (they feed the phone's AIM records only). */
uint32_t app_link_aim_frames(void);
/* The FRAME receive window (console "dbg rx"): FRAMEs received, the first and last frame_id, the ids skipped between
 * consecutive FRAMEs (the vision board numbers every FRAME it sends) and the times an id went backwards (a vision board
 * reboot), since app_link_rx_window_reset (or boot). */
typedef struct { uint32_t frames, first_id, last_id, id_missing, id_back; } app_link_rx_window_t;
void app_link_rx_window(app_link_rx_window_t *w);
void app_link_rx_window_reset(void);

#ifdef __cplusplus
}
#endif
#endif
