/* Per-frame front end: 478 MediaPipe landmarks -> the dms-core input record (the C twin of
 * dms/features.py extract() plus the gaze-network call and the subject statistic of
 * dms/monitor.py).  The gaze network may be skipped on some frames (the ESP32 runs it at a lower
 * rate than the mesh): the last gaze is then reused and reported with its age. */
#ifndef DMS_FRONTEND_H
#define DMS_FRONTEND_H

#include "dms_core.h"
#include "gaze_inputs.h"
#include "gazenet.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DMS_STAT_HIST_CAP 1024

typedef struct {        /* exponentially forgetting 1-D histogram (dms/util.py DecayingHistogram1D) */
    float lo, hi, bin, tau;
    int n;
    float scale;
    double t_last;
    int has_t;
    float counts[DMS_STAT_HIST_CAP];
} dms_hist1d_t;

typedef struct {
    gazenet_t *net;                 /* NULL: no network (gaze supplied by the caller) */
    dms_config_t cfg;
    float training_mean[4];
    dms_hist1d_t stat[4];
    int stat_count;
    double openness;                /* the engine's last openness (subject statistic admission) */
    int has_gaze;
    float gaze[3];
    double t_gaze;
    gaze_inputs_t gi;               /* scratch: the network inputs of the current frame */
} dms_frontend_t;

/* net may be NULL; the training mean then comes from ``training_mean`` (NULL: the bundle's). */
int dms_frontend_init(dms_frontend_t *fe, gazenet_t *net, const dms_config_t *cfg, const float *training_mean);
void dms_frontend_reset(dms_frontend_t *fe);            /* a new trip / driver: the subject statistic restarts */
/* One frame.  ``landmarks`` = 478 x 3 MediaPipe-normalized (x/W, y/H, z/W), NULL when no face.
 * run_gaze 0 reuses the last gaze (its age goes into gaze_age).  ``gaze_override`` (3 floats,
 * stored convention) replaces the network (replays / tests).  Context fields (speed, yaw rate,
 * local time, brightness, sharpness) are the caller's: they are copied from ``context``.
 * Returns 1 when the network ran this frame, 0 otherwise. */
int dms_frontend_process(dms_frontend_t *fe, double t, const float *landmarks, int width, int height, double det_score,
                         int run_gaze, const float *gaze_override, const dms_input_t *context, dms_input_t *out);
/* After dms_core_step: the eyes' openness gates the subject statistic of later frames. */
void dms_frontend_set_openness(dms_frontend_t *fe, double openness);
/* The four subject-statistic medians the gaze network's context takes (the training mean until
 * stat_warmup_frames open-eye frames have been seen): for a network run outside the front end. */
void dms_frontend_stat_median(const dms_frontend_t *fe, float out[4]);
size_t dms_frontend_sizeof(void);

#ifdef __cplusplus
}
#endif
#endif /* DMS_FRONTEND_H */
