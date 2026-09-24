/* Dashcam event clips: a PSRAM ring of recent 320x240 JPEG frames of the driver; on request the
 * frames from t_event - pre_s to t_event + post_s are written to the trip directory as
 * clip_<seq>_<tag>.mjpg (concatenated JPEGs: `ffplay -f mjpeg`, VLC) plus clip_<seq>_<tag>.json
 * (per-frame timestamps and sizes, the merged event tags), on the on-board flash (<= 256 KB per clip;
 * the oldest clips are deleted when space runs low).  Everything is a no-op without storage. */
#ifndef CLIPS_H
#define CLIPS_H
#include <stddef.h>
#include <stdint.h>

#include "esp_camera.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t frames_pushed, frames_dropped_busy, frames_dropped_ring, frames_encoded;
    uint32_t clips_written, requests_merged, requests_rate_limited;
    uint32_t ring_frames, ring_bytes;
    float ring_span_s;           /* time covered by the frames in the ring */
    float last_encode_ms;
} clips_stats_t;

/* capacity_bytes = 0 -> 384 KB; pre_s / post_s <= 0 -> 10 / 5 s.  Allocates the ring (PSRAM) and
 * starts the encoder task on core 0.  Returns -1 (and stays disabled) without mounted storage:
 * call after storage_init(). */
int clips_init(size_t capacity_bytes, float pre_s, float post_s);
/* Offer the current camera frame (RGB565 640x480 or 320x240, or an esp32-camera JPEG) taken at
 * t seconds (the pipeline clock).  Called from the pipeline loop BEFORE esp_camera_fb_return():
 * it downsamples into a staging buffer (~5 ms for VGA) and returns; the JPEG encode runs on core 0.
 * The frame is dropped when the encoder is still busy with the previous one or when it arrives
 * less than 1 / max_fps after the last accepted frame. */
void clips_push_frame(const camera_fb_t *fb, double t);
/* Mark an event at t_event (same clock).  Returns 0 when a clip was started or the request was
 * merged into the clip being recorded (overlapping windows merge, up to 60 s per clip), -1 when
 * disabled or rate-limited (one new clip per 20 s).  Never blocks on the flash. */
int clips_request(const char *tag, double t_event);
/* JPEG quality 1..100 (60) and the frame-rate cap of the ring (1 fps). */
void clips_set_quality(int quality);
void clips_set_max_fps(float fps);
void clips_get_stats(clips_stats_t *out);

#ifdef __cplusplus
}
#endif
#endif
