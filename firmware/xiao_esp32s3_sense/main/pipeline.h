/* Per-frame face pipeline: RGB565 frame -> 478 MediaPipe-format landmarks with the compact models
 * (dms/compact_pipeline.py is the reference): the tracking ROI from the previous frame's landmarks
 * (the BlazeFace detector only to acquire a face) -> the 128 x 128 face crop -> the compact face
 * model -> the two eye crops placed from its landmarks -> the compact eye model, whose lid and iris
 * points replace the face model's. */
#ifndef PIPELINE_H
#define PIPELINE_H

#include <stdint.h>
#include "esp_camera.h"
#include "mp_glue.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float capture_ms, detect_ms, crop_ms, face_ms, eye_ms;
} pipeline_times_t;

typedef struct {
    int face;                  /* 1 when a face with presence >= 0.5 was found */
    float presence;
    int tracked;               /* ROI came from the previous landmarks */
    int ran_detector;
    mp_roi_t roi;
    float landmarks[MP_NUM_LANDMARKS * 3];   /* MediaPipe normalized (x/W, y/H, z/W) */
    pipeline_times_t times;
} pipeline_result_t;

int pipeline_init(void);
void pipeline_reset(void);
/* Detector cadence: 0 = only when there is no face (MediaPipe VIDEO policy, the default),
 * N > 0 = also after N tracked frames (1 = every frame). */
void pipeline_set_redetect_every(int n);
/* Process one captured frame (the frame buffer is not returned here). */
int pipeline_process(const camera_fb_t *fb, pipeline_result_t *out);

#ifdef __cplusplus
}
#endif
#endif
