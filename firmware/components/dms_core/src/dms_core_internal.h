/* Private state and helpers of dms-core (the C twin of dms/engine.py and its rule modules).
 *
 * Parity rules shared by every dms_core_*.c file:
 *  - every engine quantity is a double; sums run sequentially in the Python list order;
 *  - Python's min / max keep the FIRST argument unless the second compares smaller / larger
 *    (dms_py_min / dms_py_max: NaN handling differs from fmin / fmax);
 *  - ``x ** 2`` is CPython's float_pow, i.e. libm pow(|x|, 2.0), which is not always x * x
 *    (dms_py_sq); math.degrees / radians multiply by the constants CPython uses;
 *  - Python lists with capped_append / del [0] are rings that drop their oldest entry. */
#ifndef DMS_CORE_INTERNAL_H
#define DMS_CORE_INTERNAL_H

#include <math.h>
#include <string.h>

#include "dms_core.h"

/* ------------------------------------------------------------------ Python numeric semantics */
static inline double dms_py_min(double a, double b) { return b < a ? b : a; }
static inline double dms_py_max(double a, double b) { return b > a ? b : a; }
static inline double dms_py_sq(double x)
{
    volatile double two = 2.0;   /* keeps the compiler from folding pow(x, 2) into x * x */
    return pow(fabs(x), two);
}
static inline double dms_degrees(double x) { return x * (180.0 / 3.14159265358979323846); }
static inline double dms_radians(double x) { return x * (3.14159265358979323846 / 180.0); }
static inline long long dms_py_mod(long long a, long long n) { long long r = a % n; return r < 0 ? r + n : r; }

/* ascending total order (NaN last) for qsort */
int dms_cmp_double(const void *a, const void *b);
void dms_sort(double *v, int n);
/* calibration.percentile on an ascending array (NaN when empty) and calibration.median
 * (sorts ``v`` in place) */
double dms_percentile(const double *sorted_vals, int n, double q);
double dms_median(double *v, int n);

/* ------------------------------------------------------------------ rings */
typedef struct { int head, n, cap; } dms_ring_t;

static inline void dms_ring_init(dms_ring_t *r, int cap) { r->head = 0; r->n = 0; r->cap = cap; }
static inline void dms_ring_clear(dms_ring_t *r) { r->head = 0; r->n = 0; }
static inline int dms_ring_at(const dms_ring_t *r, int i) { int k = r->head + i; return k >= r->cap ? k - r->cap : k; }
static inline int dms_ring_last(const dms_ring_t *r) { return dms_ring_at(r, r->n - 1); }
static inline void dms_ring_pop(dms_ring_t *r)
{
    if (r->n <= 0) return;
    r->head = r->head + 1 >= r->cap ? 0 : r->head + 1;
    r->n--;
}
/* slot for a new newest entry; the oldest one is dropped when full (capped_append) */
static inline int dms_ring_push(dms_ring_t *r)
{
    if (r->n == r->cap) dms_ring_pop(r);
    r->n++;
    return dms_ring_at(r, r->n - 1);
}

/* ------------------------------------------------------------------ events */
typedef struct {
    int n;
    dms_event_t ev[DMS_MAX_EVENTS];
} dms_evlist_t;

/* Appends an event (Event(...)): tier from DMS_EVENT_TIER, detail truncated at 23 characters.
 * Returns NULL when the frame's list is full (the event is then dropped). */
dms_event_t *dms_ev_push(dms_evlist_t *l, int type, double t, double t_start, double value, const char *detail,
                         int audible, int clip);

/* ------------------------------------------------------------------ windows.py */
typedef struct {            /* BucketWindow */
    int n;
    double width;
    int has_cur;
    long long cur;
    double a[DMS_CAP_BUCKETS], b[DMS_CAP_BUCKETS];
} dms_bucketwin_t;

void dms_bucketwin_init(dms_bucketwin_t *w, int n, double width);
void dms_bucketwin_reset(dms_bucketwin_t *w);
void dms_bucketwin_add(dms_bucketwin_t *w, double t, double a, double b);
void dms_bucketwin_sums(dms_bucketwin_t *w, double t, double *sa, double *sb);

typedef struct {            /* SegmentWindow */
    double window;
    dms_ring_t r;
    double a[DMS_CAP_SEGMENTS], b[DMS_CAP_SEGMENTS];
} dms_segwin_t;

void dms_segwin_init(dms_segwin_t *w, double window);
void dms_segwin_add(dms_segwin_t *w, double a, double b);
double dms_segwin_total(dms_segwin_t *w, double t);

typedef struct {            /* SampleRing */
    double spacing, last_t;
    dms_ring_t r;
    double t[DMS_CAP_SAMPLE_RING], x[DMS_CAP_SAMPLE_RING], y[DMS_CAP_SAMPLE_RING];
} dms_samplering_t;

void dms_samplering_init(dms_samplering_t *s, int cap, double spacing);
void dms_samplering_reset(dms_samplering_t *s);
void dms_samplering_push(dms_samplering_t *s, double t, double x, double y);
double dms_samplering_dispersion(const dms_samplering_t *s, double t, double window, int min_count);

/* ------------------------------------------------------------------ context.py */
typedef struct {
    double speed_kmh;
    int speed_known;
    double yaw_rate_dps;
    int alert_ok, critical_ok, highway, stationary, calib_ok, straight;
    int stopped;               /* a known speed < stationary_kmh for stop_hold_s */
    double ext_left_deg, ext_right_deg, last_pulse_t, drive_s, trip_s, local_min;
    int night;
    double steady_s, curve_s, turn_until, turn_dir, turn_ext;
    double alert_low_s;        /* alert_ok on, the speed below alert_off_kmh for this long (hysteresis) */
    double stop_s;             /* a known speed below stationary_kmh for this long */
} dms_context_t;

void dms_context_reset(dms_context_t *c);
void dms_context_update(dms_context_t *c, const dms_config_t *cfg, double t, double dt, double speed_kmh,
                        double yaw_rate_dps, double local_min);

/* ------------------------------------------------------------------ calibration.py */
typedef struct {            /* CalibFrame */
    double t, dt;
    int face, tracking, gaze_valid;
    double gaze_yaw, gaze_pitch, head_yaw, head_pitch;
    int frontal;
    double ear, mar, mouth_w;
    const double *signature;   /* NULL = None */
    double iod, box_x, box_y;
    int calib_ok, straight, stationary, speed_known;
    double period;
    double lid;                /* lower-lid offset (mean of readable eyes, frontal) */
    double iris_x, iris_y;     /* the pupils' place in the head's own frame (the eye-centred cue) */
} dms_calib_frame_t;

enum { DMS_HIST_CELLS = 16384, DMS_HIST_TAPS = 65, DMS_HIST_ROWS = 1024, DMS_CAP_POSE = 64, DMS_CAP_HEADS = 120 };

typedef struct {
    /* CalibState */
    int status, source, has_centre;
    double yaw, pitch, radius, qual_s, fraction;
    double head_yaw, head_pitch, ear_open, mar_neutral, mouth_w_neutral, lower_lid;
    int unsettled;             /* a camera bump / seat slide is being re-locked: on-road zones widened */
    int tentative;             /* ready on a forced (unconfirmed) centre: conservative detection */
    double confidence;         /* 0 while tentative, then up to 1 over confidence_ramp_s */
    /* baselines (1 Hz on-road frontal rings) */
    double base_t, base_update_t;
    int base_cap;
    dms_ring_t ear_r, mar_r, mw_r, lid_r;
    double ear_v[DMS_CAP_BASELINE], mar_v[DMS_CAP_BASELINE], mw_v[DMS_CAP_BASELINE], lid_v[DMS_CAP_BASELINE];
    /* face-shape signature ring */
    dms_ring_t sig_r;
    double sig_time[DMS_CAP_SIGNATURE];
    double sig_v[DMS_CAP_SIGNATURE][DMS_SIGNATURE_LEN];
    double sig_t;
    /* camera bump: (t, head yaw, head pitch, box x, box y, iod) at 2 Hz */
    dms_ring_t motion_r;
    double motion[DMS_CAP_MOTION][6];
    double motion_t, bump_since;
    /* Stage 1: (qual_s, yaw, pitch, head yaw, head pitch, EAR, iris x, iris y) */
    dms_ring_t samples_r;
    double samples[DMS_CAP_STAGE1][8];
    int samples_dirty;         /* the cached resting-head medians need recomputing */
    double samples_head_yaw, samples_head_pitch;
    double sample_t, last_check_qs;
    int low_conf_emitted;
    double last_ema_t;
    /* re-anchoring window: (qual_s, yaw, pitch, head yaw, head pitch, EAR, iris x, iris y) while calibrated */
    dms_ring_t win_r;
    double win[DMS_CAP_STAGE1][8];
    double win_start_qs, last_recheck_qs;
    /* posture: (t, iod, box x, box y) of on-road frames at 2 Hz, the reference of the last anchor */
    dms_ring_t pose_r;
    double pose[DMS_CAP_POSE][4];
    double pose_t, posture_since, posture_t;
    int has_pose_ref;
    int refine;                /* the next check follows a re-anchor: the finer threshold */
    double pose_ref[3];
    int has_far;               /* a far window mode seen by the last check (re-lock candidate) */
    double far_y, far_p;
    /* readiness, early-pass confirmation, gliding re-anchors */
    double face_t0;            /* the face's first frame of this epoch (the readiness deadline) */
    int ready;                 /* CALIBRATED emitted in this epoch */
    int confirming;            /* an early Stage-1 pass waits for the full collection */
    double centre_ear;         /* median EAR of the samples the centre was learned from */
    int has_glide;
    double glide_y, glide_p;
    dms_ring_t heads_r;        /* head poses of face frames (2 Hz): the no-gaze readiness fallback */
    double heads[DMS_CAP_HEADS][2];
    double heads_t;
    /* driver change */
    int change_pending;
    double gap_start_t, last_face_t;
    int has_pre_gap, pre_has_sig;
    double pre_iod, pre_bx, pre_by, pre_sig[DMS_SIGNATURE_LEN];
    double post_gap_s;
    dms_ring_t post_r, post_sig_r;
    double post_iod[DMS_CAP_POST_GAP], post_bx[DMS_CAP_POST_GAP], post_by[DMS_CAP_POST_GAP];
    double post_sig[DMS_CAP_POST_GAP][DMS_SIGNATURE_LEN];
    int gap_stationary, gap_known_stop;
    double recent_iod, recent_bx, recent_by;
    /* scratch of histogram_mode / medians (not state) */
    double scratch[DMS_CAP_STAGE1 > DMS_CAP_POST_GAP ? DMS_CAP_STAGE1 : DMS_CAP_POST_GAP];
    unsigned short hist[DMS_HIST_CELLS];
    unsigned short hist_c[DMS_HIST_CELLS];   /* road_mode: the eyes-centred samples' counts */
    double col_tmp[DMS_HIST_ROWS];
    int idx_all[DMS_CAP_STAGE1], idx_cand[DMS_CAP_STAGE1], idx_sub[DMS_CAP_STAGE1];   /* sample subsets (scratch) */
    int idx_eye[DMS_CAP_STAGE1];               /* road_mode: the eyes-centred subset ... */
    unsigned char eye_flag[DMS_CAP_STAGE1];    /* ... and each sample's mark, by its position in the index list */
} dms_calib_t;

void dms_calib_reset(dms_calib_t *c, const dms_config_t *cfg);
void dms_calib_force_restart(dms_calib_t *c, const dms_config_t *cfg);
/* 1 and sig filled when the ring holds a trusted signature (Calibration.signature) */
int dms_calib_signature(const dms_calib_t *c, const dms_config_t *cfg, double sig[DMS_SIGNATURE_LEN]);
void dms_calib_update(dms_calib_t *c, const dms_config_t *cfg, const dms_calib_frame_t *f, dms_evlist_t *ev);
/* the engine's other-face test accepted a new face: compare it with the driver's (Calibration.begin_compare) */
void dms_calib_begin_compare(dms_calib_t *c, const dms_config_t *cfg);
/* 0 on success, -1 when the configured histogram exceeds the fixed grid */
int dms_calib_check_config(const dms_config_t *cfg);

/* ------------------------------------------------------------------ zones.py */
typedef struct {
    int n;                                  /* zone count; n = OTHER */
    dms_zone_def_t base[DMS_MAX_ZONES];     /* the configured table */
    dms_zone_def_t zones[DMS_MAX_ZONES];    /* the table with learned mirror ellipses */
} dms_zonemap_t;

void dms_zones_init(dms_zonemap_t *z, const dms_config_t *cfg);
void dms_zones_reset_learned(dms_zonemap_t *z);
int dms_zones_index_of(const dms_zonemap_t *z, const char *name);
void dms_zones_set_learned(dms_zonemap_t *z, int index, double yaw_c, double pitch_c, double yaw_r, double pitch_r);
int dms_zones_classify(const dms_zonemap_t *z, const dms_config_t *cfg, double yaw, double pitch, double radius,
                       double widen, double ext_pos, double ext_neg, int current);
void dms_zones_anchor(const dms_zonemap_t *z, int index, double *yaw, double *pitch);
/* ZoneMap.info: category / drain of an index (n or beyond = OTHER) and its name */
int dms_zones_category(const dms_zonemap_t *z, int index);
int dms_zones_drain(const dms_zonemap_t *z, int index);
const char *dms_zones_name(const dms_zonemap_t *z, int index);
double dms_driver_frame_sign(const dms_config_t *cfg);
double dms_vehicle_left_sign(const dms_config_t *cfg);

/* ------------------------------------------------------------------ distraction.py */
typedef struct {            /* GazeView */
    double t, dt;
    int mode;               /* dms_gaze_mode_t */
    int zone;               /* -1 none */
    int category, drain;    /* -1 / DMS_DRAIN_NONE when zone < 0 */
    double yaw, pitch, head_speed;
    int calibrated, gap_reset;
    double budget_scale;    /* > 1 while the calibration is tentative */
    int confident;          /* 0 while tentative: VATS / phone pattern silent */
} dms_gaze_view_t;

typedef struct {
    /* DistractionState */
    double buffer_s, buffer_max_s;
    int glance_active;
    double glance_s;
    int glance_zone;        /* -1 = "" */
    double vats_s;
    int shoulder_state;
    double prc;
    int on_road;
    /* DistractionStats (the trip's; kept across driver changes) */
    double valid_s, offroad_s, nondriving_s;
    int glances_over_2s;
    double longest_glance_s;
    int longest_glance_zone;   /* -1 = "" */
    int mirror_checks;
    double zone_s[DMS_MAX_ZONES + 1];
    /* rule state */
    int n_names;            /* zones + OTHER */
    int road_centre;
    int initialised, armed, vats_armed;
    dms_segwin_t vats;
    double onroad_run;
    int prev_offroad;
    int zone;
    double zone_time;
    int shoulder;
    double glance_start;
    double glance_zone_s[DMS_MAX_ZONES + 1];
    double lap_time;
    int lap_counted;
    dms_ring_t lap_r;
    double lap_times[DMS_CAP_SHORT];
    double last_phone_t, last_mirror_end;
    dms_bucketwin_t prc_w;
    dms_bucketwin_t road_w;    /* on-road share (the tentative D1 gate) */
    dms_samplering_t disp;
    double last_concentration_t, last_scan_t;
    int no_scan_emitted;
} dms_distraction_t;

void dms_distraction_init(dms_distraction_t *d, const dms_config_t *cfg);   /* reset + zeroed stats */
void dms_distraction_reset(dms_distraction_t *d, const dms_config_t *cfg);
void dms_distraction_update(dms_distraction_t *d, const dms_config_t *cfg, const dms_zonemap_t *zm,
                            const dms_gaze_view_t *g, const dms_context_t *ctx, dms_evlist_t *ev);

/* ------------------------------------------------------------------ drowsiness.py */
typedef struct {            /* EyeView */
    double t, dt;
    int quality;
    double ear_r, ear_l, eye_w_r, eye_w_l, vis_r, vis_l, head_yaw, ear_open;
    int look_down;                  /* look-down evidence on this frame */
    double period;
    int gap_reset;
    double closed_p;                /* eye-closure probability, NaN = absent */
    int baseline;                   /* the open-eye baseline is established (closure alerts may fire) */
} dms_eye_view_t;

enum { DMS_EP_NONE = 0, DMS_EP_PENDING = 1, DMS_EP_CLOSED = 2, DMS_EP_LOWERED = 3 };

typedef struct {
    /* EyeState */
    int readable;
    double openness;
    int closed;
    double closure_s, counted_s;
    int look_down;
    int lowered;                    /* lids lowered by a downward look (not a closure) */
    double last_p;
    int ep_kind, ep_frames, ep_ld_frames;
    double ep_t0, ep_ld_last;
    /* DrowsinessState */
    double perclos, blink_rate_pm, blink_mean_s, yawns_15min;
    int nods_10min, yawn_active;
    double mouth_ratio;
    /* closure episode */
    double closed_frac;
    dms_ring_t closed_mins_r;
    double closed_mins[DMS_CAP_CLOSED_MINS];
    int closed_frames, ep_look_down, deep_frames;
    double ep_min_ratio, ep_start;
    int fired[3];
    /* blinks (t_end, duration), the new ones of this frame, microsleeps */
    dms_ring_t blinks_r, new_blinks_r, micro_r;
    double blinks[DMS_CAP_BLINKS][2], new_blinks[DMS_CAP_SHORT][2], microsleeps[DMS_CAP_SHORT];
    double last_microsleep_t, last_repeat_t;
    dms_bucketwin_t perclos_w;
    dms_ring_t yawns_r, nods_r;
    double yawns[DMS_CAP_EVENTS_LIST][2], nods[DMS_CAP_EVENTS_LIST];
    double new_yawn;
    int new_nod;
    /* yawn detector */
    int y_phase;
    double y_open_t, y_high_first, y_high_last, y_run, y_best;
    int y_smile, y_rev, y_dir;
    double y_ext;
    double half_s;
    int half_done;
    /* head nod */
    dms_ring_t pitch_r;
    double pitch_hist[DMS_CAP_PITCH][2];
    double nod_t, nod_depth, nod_low, nod_closure;
} dms_drowsiness_t;

void dms_drowsiness_reset(dms_drowsiness_t *d, const dms_config_t *cfg);
void dms_drowsiness_eyes(dms_drowsiness_t *d, const dms_config_t *cfg, const dms_eye_view_t *v,
                         const dms_context_t *ctx, dms_evlist_t *ev);
void dms_drowsiness_rules(dms_drowsiness_t *d, const dms_config_t *cfg, double t, double dt, int quality, double mar,
                          double mouth_w, double mar_neutral, double mouth_w_neutral, double head_pitch_rel,
                          double period, int gap_reset, const dms_context_t *ctx, dms_evlist_t *ev);

/* ------------------------------------------------------------------ fatigue.py */
typedef struct {
    int active;
    double score;
    int level;
    double learn_progress;
    dms_ring_t blinks_r, nods_r, yawns_r;
    double blinks[DMS_CAP_BLINKS][2], nods[DMS_CAP_EVENTS_LIST], yawns[DMS_CAP_EVENTS_LIST][2];
    dms_samplering_t disp;
    int learning;
    dms_ring_t learn_perclos_r;
    double learn_perclos[DMS_CAP_LEARN_PERCLOS];
    int learn_long, learn_bd_n, learn_nods, learn_n;
    double learn_bd_sum, learn_yawns, learn_sx, learn_sy, learn_sxx, learn_syy;
    double base_perclos, base_long_blinks, base_blink_s, base_nods, base_yawns, base_dispersion;
    double last_update_t, last_early_t, last_drowsy_t, last_severe_t;
} dms_fatigue_t;

void dms_fatigue_reset(dms_fatigue_t *f, const dms_config_t *cfg);
void dms_fatigue_update(dms_fatigue_t *f, const dms_config_t *cfg, double t, const dms_context_t *ctx, double perclos,
                        const dms_drowsiness_t *drw, int has_gaze, double gaze_yaw, double gaze_pitch, double fps,
                        int ready, dms_evlist_t *ev);

/* ------------------------------------------------------------------ alert_manager.py */
typedef struct {
    int critical;
    double critical_start, clear_run, critical_pending;
    int critical_seen_ok, distraction_warning;
    double warning_start;      /* the distraction warning's sound started (alerts.warning_max_s) */
    double d4_deadline, fatigue_until;
    double d4_return;          /* on the road this long since D4 armed (distraction.unresponsive_return_s) */
    double last_glance_t;      /* the last LONG_GLANCE that sounded (re-alert / VATS dedupe) */
    int has_advisory[DMS_EVENT_COUNT];
    double last_advisory[DMS_EVENT_COUNT];
    dms_ring_t repeat_r;
    double repeat_times[DMS_CAP_SHORT];
    int has_last_voiced, last_voiced_type;
    double last_voiced_t;
    int nf_on;                 /* the no-face sound is on ... */
    double nf_quiet_until;     /* ... and once it stops, cannot start again before this */
} dms_alerts_t;

typedef struct { int sound, critical_level, chime; } dms_alert_out_t;

void dms_alerts_reset(dms_alerts_t *a);
/* voices the frame's events (ev[0..n) at call time) and appends D4 / F3 / repeat / stand-down events;
 * face_gone_s: the face gone this long with no known speed >= stationary_kmh meanwhile (0: face in view);
 * in_view: the driver's face in view on this frame; no_face: the armed no-face rule (the face out of view
 * >= quality.face_lost_s, held through an unconfirmed return); nf_moving: "moving" for the no-face rule and at the
 * warnings' speed gate (alert_ok);
 * absent_s: the face gone this long, whatever the speed meanwhile (0: face in view) */
void dms_alerts_update(dms_alerts_t *a, const dms_config_t *cfg, double t, double dt, dms_evlist_t *ev, int forward_ok,
                       int eyes_open, int warmup, int ready, double face_gone_s, int in_view, int no_face, int nf_moving,
                       double absent_s, const dms_context_t *ctx, dms_alert_out_t *out);

/* ------------------------------------------------------------------ zone_learning.py */
typedef struct {
    dms_ring_t fix_r;
    double fix[DMS_CAP_FIXATIONS][4];   /* yaw, pitch, dur, start time */
    int c_n;
    double c_y, c_p, c_start, c_dur;
    int c_road;
    double last_run_t;
    int labels[DMS_CAP_FIXATIONS], queue[DMS_CAP_FIXATIONS], members[DMS_CAP_FIXATIONS];
    double durs[DMS_CAP_FIXATIONS];
} dms_learner_t;

void dms_learner_clear(dms_learner_t *l);           /* fixations = [] */
void dms_learner_reset_candidate(dms_learner_t *l);
void dms_learner_add_fixation(dms_learner_t *l, const dms_config_t *cfg, double yaw, double pitch, double dur, double t);
void dms_learner_observe(dms_learner_t *l, const dms_config_t *cfg, double t, double dt, int has_gaze, double yaw,
                         double pitch, int in_road_centre);
void dms_learner_run(dms_learner_t *l, const dms_config_t *cfg, double t, dms_zonemap_t *zm, dms_evlist_t *ev);

/* ------------------------------------------------------------------ engine.py */
/* ------------------------------------------------------------------ aim_watch.py */
#define DMS_AIMWATCH_PARTS 5   /* frame, size, angle, roll, no_face */
typedef struct {
    double bad_s, good_s;      /* the leaky buckets (seconds) */
    int state;                 /* 0 undecided, 1 placed well enough, 2 needs re-aiming */
    double since;              /* when bad_s last rose from 0 */
    double part_s[DMS_AIMWATCH_PARTS];   /* bad seconds by limiting part since then */
} dms_aimwatch_t;

void dms_aimwatch_reset(dms_aimwatch_t *w);
/* one engine step: observed (the face in view facing the road, learning allowed), place / limit (the input's aim_place
 * / aim_limit), no_face_moving (the armed no-face state with the no-face sound's gate open); CAMERA_AIM into ev */
void dms_aimwatch_step(dms_aimwatch_t *w, const dms_config_t *cfg, double t, double dt, int observed, double place, double limit,
                       int no_face_moving, dms_evlist_t *ev);

struct dms_core {
    dms_config_t cfg;
    double sign, left_sign;
    int road_centre;
    dms_zonemap_t zm;
    dms_context_t ctx;
    dms_calib_t cal;
    dms_distraction_t dis;
    dms_drowsiness_t drw;
    dms_fatigue_t fat;
    dms_alerts_t al;
    dms_learner_t lrn;
    dms_aimwatch_t aw;
    /* TripStats */
    int counts[DMS_EVENT_COUNT], audible[DMS_EVENT_COUNT], tags[DMS_EVENT_COUNT];
    double first_calibrated_t;
    int critical, warnings;
    /* timing */
    double t_prev, period;
    dms_evlist_t pending, frame;   /* events queued for the next step / of the running step */
    /* gaze pipeline */
    dms_ring_t med_r;
    double med[DMS_CAP_MEDIAN][3];
    int has_held, held_zone;
    double held_yaw, held_pitch;
    int zone;
    double look_back_until;
    int look_back_zone;
    double last_rel_pitch, last_rel_t;
    double last_face_t, last_face_head_yaw, last_face_head_pitch;
    double yaw_ema;              /* the driver's usual head yaw (off-axis mounts) ... */
    double pitch_ema;            /* ... and pitch (the no-face rule's usual pose before a centre) */
    double ref_face[4];          /* the driver's face: box x, box y, IOD, head yaw (other-face test) */
    double other_since;
    dms_ring_t head_r;
    double head_hist[DMS_CAP_HEAD_SPEED][2];
    int has_prev_head;
    double prev_head[3];
    double unmonitored_s, monitored_run;
    int limited_emitted;
    double face_seen_s, face_gone_s;   /* the no-face rule: the face in view this long / the absence clock (the counted time
                                        * out of view, less the drain of return frames) */
    double face_back_s;                /* back facing the road since, in a row (the absence ends at quality.face_back_s) */
    int lost_prev;                     /* the last frame was a counted out-of-view frame (the next is not a run's first) */
    int face_lost_armed;               /* kept until the reset */
    int face_lost_logged, face_lost_logged_audible;   /* FACE_LOST logged in this absence / an audible one */
    int slump, slump_logged;           /* the absence began right after closed eyes or a head dropped down / escalated */
    int nf_judged;                     /* this absence can be judged in a picture too dark or too bright (a cause was seen) */
    double last_face_closure_s;        /* the running closure on the last frame with the face in view (0: eyes not closed) */
    double last_view_t, last_view_run_s;   /* the last frame with the face in view: its time, the face in view this long ... */
    int last_view_lit, last_view_cue;  /* ... its picture inside the brightness limits, a sign of the driver leaving on it ... */
    int last_view_slump;               /* ... of them a dropped head or a closure (a slump's sign, never bounded in the dark) */
    int nf_turn_only;                  /* this absence was judged by a turn alone (no slump sign, no face rejected) ... */
    double nf_dark_s;                  /* ... and has had no face found in a picture too dark or too bright this long in a row */
    int nf_moving;                     /* "moving" for the no-face rules (the phone's known speed) ... */
    double speed_unknown_s;            /* ... the speed unknown this long in a row ... */
    double moving_s;                   /* ... and moving this long in total since the reset */
    double move_start_t;               /* the start hold: a known speed >= stationary_kmh since then (NaN: no hold runs) ... */
    int move_readings;                 /* ... with this many different values ... */
    double move_last_kmh;              /* ... and the last frame's speed input */
    double absent_s;                   /* the face gone this long ... */
    int absent_moving;                 /* ... and a known speed >= stationary_kmh seen meanwhile (no critical stand-down) */
    double last_handheld_t;            /* the last PHONE_HANDHELD */
};

#endif /* DMS_CORE_INTERNAL_H */
