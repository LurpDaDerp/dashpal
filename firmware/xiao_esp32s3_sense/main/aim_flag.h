/* The camera's re-aim flag (STATUS bit 7, BLE_SF_REAIM): the camera needs re-aiming.  Set when the engine's aim watch
 * turns 2 (CAMERA_AIM), cleared when it turns 1 (placed well enough for aim.watch_clear_s) or when an aiming stream that
 * was on stops (the driver has looked at the picture; the recalibration that follows restarts the watch).  The caller
 * keeps `needed` in NVS across power cycles - it is about the camera, not the driver - and writes it only when
 * aim_flag_update says it changed.  Pure C99. */
#ifndef AIM_FLAG_H
#define AIM_FLAG_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t needed;        /* the flag */
    int8_t last_state;     /* the engine's aim_state on the last monitored frame (0 after a boot) */
} aim_flag_t;

/* stored: the flag read from NVS at boot */
void aim_flag_init(aim_flag_t *f, int stored);
/* One frame: engine_state the engine's aim_state (-1: a frame the engine does not monitor - HIL, replay, camcheck - which
 * moves nothing), stream_ended an aiming stream that was on stopped since the last call.  Returns 1 when `needed`
 * changed (store it). */
int aim_flag_update(aim_flag_t *f, int engine_state, int stream_ended);

#ifdef __cplusplus
}
#endif
#endif
