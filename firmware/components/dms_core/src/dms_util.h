/* Private helpers of the C rule engine: line-for-line twins of dms/util.py (decaying
 * histograms, time windows, event counters, angle helpers) with bounded storage.
 * Time is kept in double (a float loses ~4 ms of resolution after four hours), every
 * other quantity is float32. */
#ifndef DMS_UTIL_H
#define DMS_UTIL_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "dms_config_gen.h"
#include "dms_math.h"
#include "dms_monitor.h"

/* --- storage capacities (fixed at compile time; init checks the configured sizes fit) --- */
#define DMS_HIST1D_CAP 1024                 /* bins of one 1-D histogram (4 KB) */
#define DMS_HIST2D_CAP 16384                /* bins of one 2-D histogram (64 KB): 140 x 100 at 1 deg = 14,000 */
#define DMS_BLUR_KERNEL_CAP 64              /* taps of the separable Gaussian (2 * ceil(2.5 sigma) + 1) */
#define DMS_RING_FPS 60.0f                  /* ring buffers are sized for this frame rate x their window */

/* --- angles (float32; angular distance via atan2(|a x b|, a . b)) --- */
void dms_unit3(const float v[3], float out[3]);
float dms_angular_distance_deg(const float a[3], const float b[3]);
/* (dyaw, dpitch) of ``gaze`` seen from ``reference`` (Rodrigues minimal rotation, util.relative_angles) */
void dms_relative_angles(const float gaze[3], const float reference[3], float *dyaw, float *dpitch);

/* --- exponentially forgetting 1-D histogram (util.DecayingHistogram1D) --- */
typedef struct {
    float lo, hi, bin, tau;
    int n;
    float scale;
    double t_last;
    int has_t;
    float counts[DMS_HIST1D_CAP];
} dms_hist1d_t;

int dms_hist1d_init(dms_hist1d_t *h, float lo, float hi, float bin, float tau_s);   /* 0 ok, -1 too many bins */
void dms_hist1d_reset(dms_hist1d_t *h);
void dms_hist1d_add(dms_hist1d_t *h, float x, double t, float w);
float dms_hist1d_mass(const dms_hist1d_t *h);
int dms_hist1d_quantile(const dms_hist1d_t *h, float q, float *out);            /* 1 when a value exists */
static inline int dms_hist1d_median(const dms_hist1d_t *h, float *out) { return dms_hist1d_quantile(h, 0.5f, out); }

/* --- 2-D counterpart (util.DecayingHistogram2D) --- */
typedef struct {
    float x0, x1, y0, y1, bin, tau;
    int nx, ny;
    float scale;
    double t_last;
    int has_t;
    float counts[DMS_HIST2D_CAP];   /* row-major [i * ny + j] */
} dms_hist2d_t;

int dms_hist2d_init(dms_hist2d_t *h, float x0, float x1, float y0, float y1, float bin, float tau_s);
void dms_hist2d_reset(dms_hist2d_t *h);
void dms_hist2d_copy_from(dms_hist2d_t *h, const dms_hist2d_t *other);
void dms_hist2d_add(dms_hist2d_t *h, float x, float y, double t, float w);
float dms_hist2d_mass(const dms_hist2d_t *h);
/* util.DecayingHistogram2D.mode: 5 x 5 blur (sigma in bins), 3 x 3 centroid of the SMOOTHED block,
 * share = raw mass of the block / total.  ``scratch`` holds 2 x nx * ny floats.  1 when found. */
int dms_hist2d_mode(const dms_hist2d_t *h, float sigma_bins, float *scratch, float *x, float *y, float *share);
/* calibration.robust_mode: wide Gaussian blur argmax refined by the raw-count centroid within a radius */
int dms_hist2d_robust_mode(const dms_hist2d_t *h, float search_sigma_deg, float refine_radius_deg, float *scratch, float *x, float *y, float *share);
float dms_hist2d_mass_within(const dms_hist2d_t *h, float x, float y, float radius);

/* --- decayed seconds of a condition (calibration._DecayingScalar) --- */
typedef struct { float tau, value; double t_last; int has_t; } dms_dscalar_t;
void dms_dscalar_init(dms_dscalar_t *s, float tau_s);
void dms_dscalar_add(dms_dscalar_t *s, double t, float amount);

/* --- sliding time window of K values per sample (util.TimeWindowSum, K windows sharing timestamps) --- */
#define DMS_TWIN_MAX_K 6
typedef struct {
    float window;
    int k, cap, head, count;
    int pushes;          /* the running sums are recomputed from the ring every 256 pushes (float32 drift) */
    float sum[DMS_TWIN_MAX_K];
    double *ts;          /* cap */
    float *vals;         /* cap * k */
} dms_twin_t;

void dms_twin_init(dms_twin_t *w, float window_s, int k, double *ts, float *vals, int cap);
void dms_twin_reset(dms_twin_t *w);
void dms_twin_push(dms_twin_t *w, double t, const float *values, float dt);   /* value * dt per channel */
void dms_twin_expire(dms_twin_t *w, double t);
float dms_twin_total(const dms_twin_t *w, int channel);                        /* max(0, sum) */
float dms_twin_sum(const dms_twin_t *w, int channel);                          /* the signed sum (TimeWindowSum.total(clamp=False)) */

/* --- timestamps inside a sliding window (util.EventCounter) --- */
typedef struct { float window; int cap, head, count; double *times; } dms_ecount_t;
void dms_ecount_init(dms_ecount_t *c, float window_s, double *times, int cap);
void dms_ecount_reset(dms_ecount_t *c);
void dms_ecount_push(dms_ecount_t *c, double t);
int dms_ecount_count(dms_ecount_t *c, double t);
double dms_ecount_first(const dms_ecount_t *c);

/* --- two sums over a long window in fixed-width time buckets (util.BucketWindowSum) ---
 * a ring of ceil(window / bucket) + 1 buckets keyed by floor(t / bucket); a bucket leaves the
 * window once its start is older than t - window.  Bounded memory whatever the frame rate. */
#define DMS_BUCKET_CAP 256
typedef struct {
    float window, bucket;
    int n;
    long long key[DMS_BUCKET_CAP];
    unsigned char valid[DMS_BUCKET_CAP];
    double a[DMS_BUCKET_CAP], b[DMS_BUCKET_CAP];
} dms_bucket_t;

int dms_bucket_init(dms_bucket_t *s, float window_s, float bucket_s);   /* 0 ok, -1 too many buckets (clamped) */
void dms_bucket_reset(dms_bucket_t *s);
void dms_bucket_push(dms_bucket_t *s, double t, double a, double b);
void dms_bucket_totals(const dms_bucket_t *s, double t, double *a, double *b);

/* --- the rule-level event list of one frame --- */
typedef struct {
    dms_event_type_t type;
    double t, t_start;
    float value;
    int eligible;         /* the rule marks it audible (Event.extra["audible"], default 1) */
    char detail[16];
} dms_revent_t;

typedef struct {
    int n, dropped;
    dms_revent_t items[DMS_MAX_EVENTS_PER_FRAME];
} dms_events_t;

void dms_events_clear(dms_events_t *e);
void dms_events_push(dms_events_t *e, dms_event_type_t type, double t, double t_start, float value, const char *detail, int eligible);

#endif /* DMS_UTIL_H */
