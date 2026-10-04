/* Hardware-in-the-loop dataset replay over the USB console (tools/hil_replay.py on the PC).
 *
 * The PC streams dataset frames - already shaped like this camera's (VGA RGB565, the face at the
 * mount's size) - with the dataset's timestamps; while a replay is active the pipeline takes these
 * frames instead of the camera's, the engine runs on the dataset's clock, and the back end writes
 * one result line per frame (hil_proto.h: protocol, codecs, the result line's keys).  Everything
 * else - the face / eye models, the gaze network, the front end, the engine, the buzzer, the
 * per-frame JSON and event lines - is the unmodified firmware.
 *
 * Resources: the receive buffer and one decoded-frame slot (~1.25 MB) are PSRAM, allocated by
 * "hil start" and freed by "hil stop"; the receive and the decode run inside the console task (no
 * new task); a few hundred bytes of internal RAM for the state and two semaphores.
 *
 * Integration (HIL_INTEGRATION.md has the exact code):
 *   console task  serial_io.c reader_task:  if (hil_console_line(line)) continue;
 *   pipeline task while hil_active(): hil_take_frame() instead of the camera capture, the frame's
 *                 time = info.t, pipeline_reset() when info.first
 *   back end      on info.first: dms_core_reset + dms_frontend_reset before the frame; after the
 *                 engine step: hil_report_frame() */
#ifndef HIL_H
#define HIL_H

#include <stdbool.h>
#include <stdint.h>

#include "dms_core.h"
#include "esp_camera.h"
#include "pipeline.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t seq;      /* the PC's frame number: echoed in the result line */
    double t;          /* dataset time (s): the engine's clock for this frame */
    int first;         /* 1 on a replay's first frame: reset the tracking (pipeline_reset) and the engine */
    float rx_ms;       /* receiving its payload (console task) */
    float dec_ms;      /* decoding it into the slot */
} hil_frame_info_t;

/* Console task: handles "hil start|stop|status" and "hilf ..." (+ its binary payload, read here
 * straight from the USB-serial-JTAG driver).  1 = the line was a HIL command (its reply is
 * written), 0 = not ours.  The line may be modified. */
int hil_console_line(char *line);

/* A replay is running: the pipeline must not use the camera image. */
bool hil_active(void);

/* Pipeline task: wait up to timeout_ms for the next replay frame and copy it into dst->buf
 * (APP_FRAME_W x APP_FRAME_H RGB565, high byte first; dst->len / width / height / format /
 * timestamp are set).  0 = a frame (info filled), -1 = none (timeout, or no replay). */
int hil_take_frame(camera_fb_t *dst, hil_frame_info_t *info, int timeout_ms);

/* The dataset time of the last frame handed out while a replay runs (for console commands that
 * need "now" between frames), else fallback. */
double hil_clock(double fallback);

/* Back end, after dms_core_step on a replay frame: the result line ({"hil":"r",...}).  res: the
 * pipeline's landmarks / presence / timings; gaze: the network's unit gaze when gaze_ran. */
void hil_report_frame(const hil_frame_info_t *info, const pipeline_result_t *res, const dms_output_t *out, const dms_config_t *cfg,
                      int gaze_ran, const float *gaze, float luma, float sharp, float gaze_ms, float core_ms, int bhv_ran, int bhv_margin,
                      int bhv_fired);

#ifdef __cplusplus
}
#endif
#endif
