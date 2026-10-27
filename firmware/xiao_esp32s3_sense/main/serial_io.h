/* USB-Serial-JTAG console: one JSON line per frame and per event out, text commands in - the
 * engine commands below plus the file / settings commands of console_fs.h (ls, get, put, rm,
 * config, set, unset, defaults), "log" (replay the retained ESP_LOG lines since power-up,
 * status_log.h), "stream ..." (the PC viewer's live camera stream, stream.h), "beep" (play every buzzer tier once: a wiring check) and "reboot"
 * (flush the logs, restart: applies config.json edits),
 * "ble [pair|unpair|on|off|selftest]" (the Bluetooth link: status, pairing window, forget every phone, device.ble, the
 * cryptography self-test),
 * all served by the console task itself, so they work even while the pipeline is halted. */
#ifndef SERIAL_IO_H
#define SERIAL_IO_H

#include "dms_core.h"
#include "pipeline.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CMD_NONE = 0,
    CMD_RESET,      /* "reset": a new trip (everything cleared: a fresh calibration) */
    CMD_CALIB,      /* "calib": restart the road-centre calibration (= button long press) */
    CMD_TAG,        /* "tag": the last alert was wrong (= button short press) */
    CMD_STATS,      /* "stats": memory, flash storage, camera-only mode */
    CMD_MUTE,       /* "mute" / "unmute": shadow mode (alerts computed and logged; buzzer silent) */
    CMD_UNMUTE,
    CMD_SLEEP,      /* "sleep": end the trip and deep-sleep now */
    CMD_SUMMARY,    /* "summary": print the trip summary */
    CMD_BENCH,      /* "bench [clkrc]": per-operator model profile, gaze / crop / camera timings (one JSON line each) */
} serial_cmd_t;

typedef struct {       /* the device-side numbers printed next to the engine output */
    float cap_ms, det_ms, crop_ms, face_ms, eye_ms, gaze_ms, core_ms;   /* gaze_ms: core 0, concurrent with the next frame's landmarks */
    int gaze_ran, tracked;
    float presence;
    float temp_c;
    float iris_x, iris_y;   /* the pupils in the head's own frame (the front end; NaN: not read) */
    float aim_place;        /* the camera's placement score (NaN: no face) */
    int aim_needed;         /* the camera's re-aim flag (STATUS bit 7) */
} serial_frame_extra_t;

int serial_io_init(void);
/* the boot line: {"ready":1,"storage":1,"trip":7,"commands":[...]} */
void serial_io_print_ready(int storage_ok, int trip);
/* Non-blocking: the next pending command (CMD_NONE when none). */
serial_cmd_t serial_io_poll(void);
/* Queue an engine command as if typed on the console (the Bluetooth link's COMMAND 2 recalibrate): served
 * by the back end in order with the console's.  Non-blocking; 0, or -1 when the queue is full. */
int serial_io_inject(serial_cmd_t cmd);
/* The optional number after "bench" (-1 = none): an OV2640 CLKRC value to try in the camera timing. */
int serial_io_bench_arg(void);
/* "replay on|off": 1 while the pipeline should process the stored test frame instead of the camera image. */
int serial_io_replay(void);
void serial_io_print_frame(const dms_output_t *out, const dms_config_t *cfg, const serial_frame_extra_t *x);
void serial_io_print_event(const dms_event_t *e);
void serial_io_print_summary(const dms_summary_t *s);

#ifdef __cplusplus
}
#endif
#endif
