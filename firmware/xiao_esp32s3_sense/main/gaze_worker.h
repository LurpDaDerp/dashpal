/* The gaze model (egaze, replaces the float gazec network) for the back-end task on core 0 (main.cpp):
 * it runs frame k's gaze, front end and engine while core 1 runs frame k+1's face and eye models.
 *
 * egaze = an int8 eye CNN (egaze_eye_int8.tflite, TFLM: tflm_gaze_*) on each of the two 64 x 32 eye
 * crops the pipeline already made for the eye model (pipeline_result_t eye_input / eye_rect), plus a
 * small float head and the geometry (egaze.c, egaze_head.bin): eye-crop appearance + eye rays + head
 * rotation from the face model's non-eye landmarks -> a unit gaze vector (stored convention, as gazec). */
#ifndef GAZE_WORKER_H
#define GAZE_WORKER_H

#include <stddef.h>

#include "pipeline.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Load egaze_head.bin from the models store and check it against the TFLM eye CNN's output
 * (tflm_models_init first).  Returns 0 or -1. */
int gaze_worker_init(void);
/* NULL: the front end's subject statistic is no longer a gaze input (it keeps its default). */
const float *gaze_worker_training_mean(void);
/* One pass on the calling task for a frame with a face: the two eye CNN invokes and the head ->
 * 1 and the unit gaze (stored convention) and the milliseconds it took, or 0. */
int gaze_worker_compute(const pipeline_result_t *r, int width, int height, float focal_scale, float gaze[3], float *run_ms);

#ifdef __cplusplus
}
#endif
#endif
