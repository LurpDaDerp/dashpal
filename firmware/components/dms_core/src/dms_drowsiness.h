/* Drowsiness rules: the C twin of dms/drowsiness.py (DrowsinessTracker). */
#ifndef DMS_DROWSINESS_H
#define DMS_DROWSINESS_H

#include "dms_features.h"
#include "dms_monitor.h"
#include "dms_util.h"

#define DMS_DR_PERCLOS_CAP ((int)DMS_DROWSINESS_PERCLOS_WINDOW_S * (int)DMS_RING_FPS + 8)
#define DMS_DR_BLINK_CAP 256      /* blinks inside the 60-s statistics window */
#define DMS_DR_PITCH_CAP 256      /* head-pitch samples inside max(nod_drop_s, nod_recover_s) */
#define DMS_DR_COUNT_CAP 64
#define DMS_DR_CLOSURE_READS_CAP 64   /* EAR reads of the running closure (only a closure that ends as a blink feeds the closed level) */

typedef struct {
    float max_dt;                 /* set by the monitor every frame */
    int has_t_prev;
    double t_prev;
    int has_t_first;
    double t_first;
    int has_dt_typical;
    float dt_typical;
    dms_hist1d_t ear_hist, closed_hist, pitch_hist;
    float ear_seen_s;
    /* closure state machine */
    int closure_active;
    double closure_start;
    int closure_ignored;
    int closure_prolonged_sent, closure_alert_sent, closure_microsleep_sent, closure_sleep_sent, closure_eyes_closed_sent;
    float closure_next_repeat;
    int closure_frames;
    int closure_deep_frames;      /* frames of the closure >= 80 % closed (openness < perclos_closed) */
    int closure_nreads;
    float closure_reads[DMS_DR_CLOSURE_READS_CAP];
    dms_ecount_t microsleeps;
    double microsleep_times[DMS_DR_COUNT_CAP];
    /* blinks: ring of (t_end, duration) */
    int blink_head, blink_count;
    double blink_t[DMS_DR_BLINK_CAP];
    float blink_dur[DMS_DR_BLINK_CAP];
    double slow_blink_last;
    /* PERCLOS: channels closed, usable */
    dms_twin_t perclos;
    double perclos_ts[DMS_DR_PERCLOS_CAP];
    float perclos_vals[DMS_DR_PERCLOS_CAP * 2];
    dms_bucket_t perclos_long_sum;   /* (closed, usable) seconds over perclos_long_window_s in 1-s buckets */
    /* yawns */
    int yawn_active;
    double yawn_start;
    int yawn_sent;
    dms_ecount_t yawns, yawns_score;
    double yawn_times[DMS_DR_COUNT_CAP], yawn_score_times[DMS_DR_COUNT_CAP];
    double frequent_yawn_last;
    /* head nods: ring of (t, pitch) */
    int pitch_head, pitch_count;
    double pitch_t[DMS_DR_PITCH_CAP];
    float pitch_v[DMS_DR_PITCH_CAP];
    int nod_drop_active;
    double nod_drop_t;
    double nod_closed_s;          /* closed-eye time since the running dip started */
    dms_ecount_t nods;
    double nod_times[DMS_DR_COUNT_CAP];
    /* level (hysteresis) */
    dms_drowsy_level_t level;
    double level_last_event;
    int level_calm_active;        /* the current level's entry condition false since level_calm_since */
    double level_calm_since;
    double episode_start;         /* the level left ALERT at this time */
} dms_drowsy_t;

typedef struct {
    float openness;               /* NaN when the eyes are not measurable */
    int eyes_open;
    int has_baselines;
    float ear_open, ear_closed;
    int closure_active;
    float closure_duration_s;
    float blink_rate_per_min, blink_mean_duration_s;
    int long_blink_count;
    int perclos_valid;
    float perclos;                /* only meaningful when perclos_valid */
    int yawn_active;
    int yawn_count_window;
    int nod_count_window;
    float score;
    dms_drowsy_level_t level;
    int perclos_long_valid;       /* perclos_long_min_usable_s of usable time inside the 180-s window */
    float perclos_long;           /* PERCLOS over perclos_long_window_s; -1 when not valid */
} dms_drowsy_state_t;

void dms_drowsy_init(dms_drowsy_t *d);
void dms_drowsy_reset(dms_drowsy_t *d);
/* head_turn / head_pitch_dev: THIS frame's head deviation from the resting pose learned so far
 * (+ up); NULL when unknown */
void dms_drowsy_update(dms_drowsy_t *d, double t, const dms_features_t *feat, const float *head_turn_deg,
                       const float *head_pitch_dev, dms_events_t *events, dms_drowsy_state_t *st);

#endif /* DMS_DROWSINESS_H */
