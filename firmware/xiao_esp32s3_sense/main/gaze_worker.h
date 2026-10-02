/* The compact gaze network (dms_core gazec.h) for the back-end task on core 0 (main.cpp): it runs
 * frame k's gaze, front end and engine while core 1 runs frame k+1's face and eye models. */
#ifndef GAZE_WORKER_H
#define GAZE_WORKER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Take the workspace's internal RAM at the start of the boot, before the other components fragment
 * the heap (gaze_worker_init uses it when the network fits, frees it otherwise). */
void gaze_worker_reserve(size_t bytes);
/* Load gazec_weights.bin from the models store (weights copied to PSRAM, workspace in internal RAM
 * when it fits).  Returns 0 or -1. */
int gaze_worker_init(void);
/* The network's subject-statistic training mean (the front end's value before its median exists). */
const float *gaze_worker_training_mean(void);
/* One pass on the calling task: the network inputs from the landmarks (normalized, the frame size,
 * the focal scale, the four subject-statistic medians) -> 1 and the unit gaze (stored convention) and
 * the milliseconds it took, or 0. */
int gaze_worker_compute(const float *landmarks, int width, int height, float focal_scale, const float stat_median[4], float gaze[3],
                        float *run_ms);
/* "bench": one timed pass on a synthetic cloud; returns the milliseconds. */
float gaze_worker_bench(void);

#ifdef __cplusplus
}
#endif
#endif
