/* Per-frame face pipeline: RGB565 frame -> 478 MediaPipe landmarks (line-by-line port of
 * dms/mcu_pipeline.py::McuFacePipeline.process with the int8 models in TFLM). */
#ifndef PIPELINE_H
#define PIPELINE_H

#include <stdint.h>
#include "esp_camera.h"
#include "mp_glue.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float capture_ms, detect_ms, crop_ms, mesh_ms;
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
/* Detector cadence: 1 = every frame (MediaPipe IMAGE mode), N > 1 = landmark tracking with a re-detection every N frames, 0 = never. */
void pipeline_set_redetect_every(int n);
/* Process one captured frame (the frame buffer is not returned here). */
int pipeline_process(const camera_fb_t *fb, pipeline_result_t *out);

#ifdef __cplusplus
}
#endif
#endif
