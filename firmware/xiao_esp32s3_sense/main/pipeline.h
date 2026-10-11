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
    float crop_core0_ms;   /* the helper's share of the face / detector crop on core 0 (crop_ms is core 1's wall time) */
} pipeline_times_t;

/* the eye model's int8 input tensor: 64 x 32 RGB, space-to-depth (tflm_eye_s2d), pixel - 128 */
#define PIPELINE_EYE_INPUT_BYTES (MP_EYE_W * MP_EYE_H * 3)

typedef struct {
    int face;                  /* 1 when a face with presence >= 0.5 was found */
    float presence;
    int tracked;               /* ROI came from the previous landmarks */
    int ran_detector;
    mp_roi_t roi;
    float landmarks[MP_NUM_LANDMARKS * 3];   /* MediaPipe normalized (x/W, y/H, z/W) */
    /* when face: the two eye crops exactly as the eye model got them ([0] right eye, mirrored; [1]
     * left eye) - the input of the int8 gaze model the back end runs on this frame */
    int8_t eye_input[2][PIPELINE_EYE_INPUT_BYTES];
    mp_rect_t eye_rect[2];     /* the rectangles those crops were taken with (mp_eye_rects) */
    float closed_p[2];         /* P(eye closed) of the eye model's eye-state head, [0] right / [1] left eye; NaN = unknown
                                  (no face, or a model without the head).  Never 0 for unknown. */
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
