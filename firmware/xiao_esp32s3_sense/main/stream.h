/* Live camera stream over the USB console, for the PC viewer (tools/dms_device.py view).
 *
 * "stream on" sends every frame the pipeline processes, with what the pipeline saw in it (face
 * landmarks, gaze, head, eyes, calibration); "stream preview" pauses monitoring and sends the bare
 * camera as fast as the encoder and the USB port allow (aiming the mount).  A frame is one line:
 *   {"frame":{"seq":12,"t":3.38,"mode":"on","w":320,"h":240,"bytes":14211,"ov":{...}},"jpeg":"<base64>"}
 * ("ov" only in "on" mode; its "lm" is the 478 landmarks as base64 little-endian uint16 x, y pairs
 * in 1/65535 of the image size).  The JPEG encode and the USB write run in a task on core 0; the
 * pipeline only copies the frame (and skips the offer while the previous frame is still going out).
 *
 * The viewer repeats its command every few seconds: the stream stops by itself APP_STREAM_KEEPALIVE_S
 * after the last one, so a closed or crashed viewer never leaves the board paused in preview. */
#ifndef STREAM_H
#define STREAM_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "esp_camera.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum { STREAM_OFF = 0, STREAM_ON, STREAM_PREVIEW } stream_mode_t;

typedef struct {                 /* what the pipeline made of the frame ("on" mode) */
    double t;
    int face, tracked;
    float presence;
    const float *landmarks;      /* 478 x 3, x / y normalised to the image; NULL = none */
    double gaze_yaw, gaze_pitch; /* camera frame, deg (+ = image right / up); NaN = none */
    double head_yaw, head_pitch, head_roll;
    double openness;
    int eyes_closed;
    const char *quality, *calibration, *zone, *sound;
    double calib_progress, fps, frame_ms;
} stream_overlay_t;

/* Console command "stream [on|preview|off] [full|half]": switches the mode, refreshes the keepalive
 * and prints the JSON reply.  Called by the console task. */
void stream_command(const char *args);
/* Boot is done (the pipeline and back-end tasks hold their stacks): the next stream command may
 * create the stream task.  Until then a command only sets the mode. */
void stream_boot_done(void);
/* The current mode (OFF once the keepalive has expired). */
stream_mode_t stream_mode(void);
/* Offer the camera frame (before esp_camera_fb_return).  Non-blocking: copies the frame (halved
 * for "half") and returns true, or false while the previous frame is still being sent / when off.
 * ov = NULL sends the bare frame. */
bool stream_offer(const camera_fb_t *fb, const stream_overlay_t *ov);
bool stream_busy(void);

#ifdef __cplusplus
}
#endif
#endif
