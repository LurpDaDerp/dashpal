/* USB-Serial-JTAG console: one JSON line per frame and per event out, text commands in. */
#ifndef SERIAL_IO_H
#define SERIAL_IO_H

#include "dms_core.h"
#include "pipeline.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CMD_NONE = 0,
    CMD_RESET,      /* "reset": a new trip (everything cleared, profiles kept) */
    CMD_CALIB,      /* "calib": restart the road-centre calibration (= button long press) */
    CMD_TAG,        /* "tag": the last alert was wrong (= button short press when parked) */
    CMD_STATS,      /* "stats": memory, card, GPS / IMU state */
    CMD_SPEED,      /* "speed <km/h>": bench override of the vehicle speed; "speed -1" = back to GPS */
    CMD_MUTE,       /* "mute" / "unmute": shadow mode (alerts computed and logged, never sounded) */
    CMD_UNMUTE,
    CMD_SLEEP,      /* "sleep": end the trip and deep-sleep now */
    CMD_SUMMARY,    /* "summary": print the trip summary */
} serial_cmd_t;

typedef struct {       /* the device-side numbers printed next to the engine output */
    float cap_ms, det_ms, crop_ms, mesh_ms, gaze_ms, core_ms;
    int gaze_ran, tracked;
    float presence;
    float temp_c;
    int ir_on;
    int gps_fix, imu;
    double yaw_rate;
} serial_frame_extra_t;

int serial_io_init(void);
/* Non-blocking: the next pending command (CMD_NONE when none); *value = the number of CMD_SPEED. */
serial_cmd_t serial_io_poll(float *value);
void serial_io_print_frame(const dms_output_t *out, const dms_config_t *cfg, const serial_frame_extra_t *x);
void serial_io_print_event(const dms_event_t *e);
void serial_io_print_summary(const dms_summary_t *s);

#ifdef __cplusplus
}
#endif
#endif
