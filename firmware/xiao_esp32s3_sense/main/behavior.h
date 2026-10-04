/* The behaviour model on the back end (core 0): a handheld phone at the ear (esp-behavior:
 * behavior_int8.tflite, bhv_preproc.c, bhv_rule.c; its INTEGRATION.md / REPORT.md).
 *
 * At most once per BHV_RUN_PERIOD_MS of engine time (1.25 Hz, the rate its temporal rule was tuned
 * at), on the back end's frame: with a face, the 96 x 96 face-anchored crop of that frame around
 * its tracking ROI (mp_landmarks_to_roi of the frame's own landmarks) -> the int8 model (PSRAM
 * arena) -> "hit" when q[phone_ear] - max(other q) >= device.behavior_margin_q (strict 32 by
 * default) -> the k-of-n rule; a scheduled run without a face clears the rule's window.  The rule's
 * firing is the engine's phone_handheld input (dms_input_t: 1 on that frame, 0 otherwise; NaN when
 * the model is off or missing), which raises PHONE_HANDHELD (tier 1).
 *
 * Deterministic in engine time (the HIL host twin reproduces the device's runs frame for frame).
 * Cost (board): see the status line's "phone model" figures; ~45 ms on one frame in ~14. */
#ifndef BEHAVIOR_H
#define BEHAVIOR_H

#include "esp_camera.h"
#include "pipeline.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int ran;          /* the model ran on this frame */
    int margin;       /* its phone_ear margin in int8 output steps (valid when ran) */
    int fired;        /* the temporal rule fired on this frame */
    float pre_ms, run_ms;   /* crop / invoke time of this frame's run */
} behavior_frame_t;

/* After tflm_models_init.  enabled: device.behavior; margin_q: device.behavior_margin_q.
 * 0 = active, -1 = off (disabled, or the model is not in the partition). */
int behavior_init(int enabled, int margin_q);
int behavior_active(void);
/* A new trip / a dataset replay starts or ends / DRIVER_CHANGE / CAMERA_BUMP: the rule and the
 * schedule start afresh. */
void behavior_reset(void);
/* The back end, per frame before the engine step: runs the model when due.  Returns the engine's
 * phone_handheld input (1.0 fired, 0.0 not, NAN when inactive).  fb: the frame the pipeline
 * processed (valid until the back end releases it), r: its result, t: its engine time. */
double behavior_frame(const camera_fb_t *fb, const pipeline_result_t *r, double t, behavior_frame_t *info);

typedef struct {
    unsigned runs, fired;
    double sum_pre_ms, sum_run_ms, max_ms;
    int last_margin;
} behavior_stats_t;
/* totals since the last call (the status line's window), then cleared */
void behavior_take_stats(behavior_stats_t *s);

#ifdef __cplusplus
}
#endif
#endif
