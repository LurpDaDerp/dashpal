/* The camera's re-aim flag (STATUS bit 7, BLE_SF_REAIM): the camera needs re-aiming.  Set when the engine's aim watch
 * turns 2 (CAMERA_AIM), cleared when it turns 1 (placed well enough for aim.watch_clear_s) or when an aiming stream that
 * was on stops (the driver has looked at the picture; the recalibration that follows restarts the watch).  With the flag
 * goes its severity, `level` (STATUS aim_level, ble_link.h BLE_AIM_LEVEL_*): 1 slight (the face clipped a little at the
 * frame's edge), 2 clipped (past the gaze cut-off, or placement that is not about clipping), 3 off (mostly or wholly out of
 * the frame), taken from the engine's aim_level on every monitored frame while the watch is raised; 0 while the flag is
 * clear.  The caller keeps both in NVS across power cycles - they are about the camera, not the driver - as one byte
 * (aim_flag_stored) and writes it only when aim_flag_update says it changed.  Pure C99. */
#ifndef AIM_FLAG_H
#define AIM_FLAG_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t needed;        /* the flag */
    int8_t last_state;     /* the engine's aim_state on the last monitored frame (0 after a boot) */
    uint8_t level;         /* the severity 1-3 while needed, 0 when clear */
} aim_flag_t;

/* The stored byte: 0 clear; 1 set by firmware before the severity levels (read as level AIM_FLAG_LEVEL_UNKNOWN);
 * AIM_FLAG_STORED_LEVEL | level (0x11-0x13) set with level 1-3.  Firmware before the levels reads any non-zero byte as set. */
#define AIM_FLAG_STORED_LEVEL 0x10
#define AIM_FLAG_LEVEL_UNKNOWN 2

/* stored: the byte read from NVS at boot (0 when none) */
void aim_flag_init(aim_flag_t *f, int stored);
/* the byte to keep in NVS for the flag and its level */
uint8_t aim_flag_stored(const aim_flag_t *f);
/* One frame: engine_state the engine's aim_state and engine_level its aim_level (-1: a frame the engine does not monitor -
 * HIL, replay, camcheck - which moves nothing), stream_ended an aiming stream that was on stopped since the last call.
 * Returns 1 when `needed` or `level` changed (store aim_flag_stored). */
int aim_flag_update(aim_flag_t *f, int engine_state, int engine_level, int stream_ended);

#ifdef __cplusplus
}
#endif
#endif
