/* Internal state of the DashPal 4.0 engine (C twin of dms/). Every struct is plain data: fixed arrays, indices, no
 * pointers, so dms_engine_t can be copied with memcpy. Optional values carry a has_* flag (Python None). */
#ifndef DMS_INTERNAL_H
#define DMS_INTERNAL_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "dms_engine.h"

/* events queued between two steps by dms_engine_recalibrate and dms_engine_tag_last_alert (the glue makes at most a few such
 * calls per frame: button hold, app command, tag). More are counted in events_lost, not stored. */
#define DMS_CAP_PENDING 16

#ifndef DMS_ENGINE_FAST_GEOMETRY
#define DMS_ENGINE_FAST_GEOMETRY 0
#endif
#ifndef DMS_ENGINE_NP_ROUNDING
#define DMS_ENGINE_NP_ROUNDING 0
#endif
#ifndef DMS_ENGINE_COUNT_OPS
#define DMS_ENGINE_COUNT_OPS 0
#endif

/* operation counters for the CPU estimate (host diagnostic build only: DMS_ENGINE_COUNT_OPS=1) */
enum { OP_SMEDIAN = 0, OP_REFINE_W, OP_REFINE_SEL, OP_SORT, OP_BLUR_F, OP_BLUR_EXACT, OP_HIST_ADD, OP_HIST_MAP, OP_QSORT, OP_MEANROT, OP_COUNT };
#if DMS_ENGINE_COUNT_OPS
extern double dms_ops[OP_COUNT];
#define OPS(k, n) (dms_ops[(k)] += (double)(n))
#else
#define OPS(k, n) ((void)0)
#endif

#define DMS_RAD2DEG (180.0 / 3.14159265358979323846)
#define DMS_DEG2RAD (3.14159265358979323846 / 180.0)
#define DMS_HN DMS_CAP_HIST_N
#define DMS_HN2 (DMS_CAP_HIST_N * DMS_CAP_HIST_N)
#define DMS_BLUR_TAPS_MAX 64

typedef struct { double v[3]; } v3_t;
typedef struct { double m[9]; } m3_t;

/* ------------------------------------------------------------------ geometry (dms_geom.c) */
double g_dot(const double *a, const double *b);
double g_norm_axis(const double *a);            /* numpy norm(axis=-1): sqrt((x0^2 + x1^2) + x2^2) */
void g_unit(const double *a, double *out);
void g_cross(const double *a, const double *b, double *out);
void g_mv(const double *M, const double *v, double *out);      /* M v */
void g_mtv(const double *M, const double *v, double *out);     /* M^T v */
void g_ray_rotation(const double *a, double *R, int rt);
void g_q_of(const double *c, double *Q, int rt);
double g_ang_deg(const double *a, const double *b);
void g_smedian(const double *X, int n, int stride, const double *init, double *out);
void g_mean_rotation(const double *M, double *R);                /* nearest rotation to M (SVD projection) */
double g_roll_of(const double *Q, const double *down);
void g_deviation(const double *Q, const double *g, double phi, double *yaw, double *pitch);
double g_np_sum(const double *a, int n);       /* numpy add.reduce on a 1-D array (pairwise summation) */
double g_quantile_sorted(const double *s, int n, double q);     /* numpy quantile 'linear' on sorted values */
void g_sort(double *a, int n);
void g_argsort_stable(const double *x, int n, int *idx, int *tmp);
double g_hypot(double x, double y);
double g_py_hypot(double x, double y);
double g_rowdot(const double *x, const double *c);
void g_mv012(const double *M, const double *v, double *out);

/* ------------------------------------------------------------------ calibrator (dms_calib.c) */
typedef struct { double tau, s[3], m, t; uint8_t has_t; } decvec_t;

typedef struct {
    uint8_t live;              /* the histogram exists (Python: not None) */
    int8_t slot;               /* counts storage in the engine's pool; -1 = bounds only (the head calibrator's short memory) */
    uint8_t any;               /* some count is above zero (Python: c.sum() > 0) */
    uint8_t has_t;
    double tau, scale, t;
    double r0[3], Q[9];
} hist_t;

typedef struct {
    double face_s;
    double face_dec, t_face_dec;     /* face time decayed with tau_s (dms Calibrator.recent_face_s) */
    uint8_t has_face_dec;
    uint8_t calibrated, has_centre, has_short, has_t_last_face, has_shift_since, has_mount_since, has_young_from, has_fresh;
    double centre[3], short_est[3];
    double t_sample, t_update, t_face_cnt, t_last_face;
    int hh_head, hh_n;
    double hh_t[DMS_CAP_HEAD_HIST], hh_v[DMS_CAP_HEAD_HIST][3];
    decvec_t ray_L, ray_S, head_L, head_S, gaze_L, gaze_S, mass_S, out_S;
    double shift_since, mount_since, young_from, fresh_since, fresh_face_s, fresh_collect;
    hist_t hL, hS, hF;
    int8_t slot_L, slot_S, slot_F;   /* pool slots owned by this calibrator (-1 none) */
    int s_head, s_n;                 /* samples ring (median refinement) */
    double s_t[DMS_CAP_CAL_SAMPLES], s_g[DMS_CAP_CAL_SAMPLES][3], s_w[DMS_CAP_CAL_SAMPLES];
    uint8_t s_adm[DMS_CAP_CAL_SAMPLES];
    double long_since;
    uint32_t n_still_rejected;
    /* this calibrator's configuration (the head calibrator overrides shift, young_s and gap_check) */
    int32_t shift;
    double young_s;
    uint8_t gap_check;
    /* events of the current step: kind (CE_*), t, value */
    int n_ev, ev_lost;              /* ev_lost: events beyond the 4 slots in this step (counted, never expected) */
    int ev_kind[4];
    double ev_t[4], ev_v[4];
} calib_t;

enum { CE_CALIBRATED = 1, CE_MOUNT, CE_SHIFT, CE_YOUNG, CE_GAP };

/* ------------------------------------------------------------------ runtime (dms_runtime.c) */
enum { RT_DATA_NONE = 0, RT_DATA_FACE, RT_DATA_FACE_LOST };
enum { RE_CALIBRATED = 1, RE_CALIBRATED_HEAD, RE_HEAD_FB_END, RE_FACE_LOST_START, RE_FACE_LOST_END };

typedef struct {
    int b_head, b_n;
    double b_t[DMS_CAP_RT_BUF], b_g[DMS_CAP_RT_BUF][3];
    int h_head, h_n;
    double h_t[DMS_CAP_RT_BUF], h_g[DMS_CAP_RT_BUF][3], h_R[DMS_CAP_RT_BUF][9];
    int l_head, l_n;
    double l_t[DMS_CAP_RT_BUF], l_v[DMS_CAP_RT_BUF][2];
    uint8_t has_centre, has_hcentre, has_R_rest, has_lid_level;
    double centre[3], Qc[9], hcentre[3], Qh[9], R_rest[9];
    double phi_g, phi_h, lid_level[2];
    double t_update, t_sample, data_time;
    double t_due;                       /* next sample due on the sample_dt_s grid (runtime.sample_grid) */
    uint8_t calibrated;
    uint8_t has_t_last, has_t_data, has_prev_face, has_off_on, has_lost_on, lost_alert, lost_off, lost_done, has_lost_tl, has_t_face;
    double t_last, t_data, prev_face, off_on, lost_on, lost_tl, t_face;
    uint8_t prev_has[3];       /* channels g, d, h */
    double prev_t[3], prev_v[3];
    int m_head, m_n;
    double m_t[DMS_CAP_MOTION], m_v[DMS_CAP_MOTION];
    double m_ray[DMS_CAP_MOTION][3];   /* the camera-to-face ray of each motion sample (the face-lost ray test) */
    uint8_t m_has_ray[DMS_CAP_MOTION];
    uint8_t has_ray;
    double ray[3];
    calib_t cal;
    /* head-pose calibration fallback */
    uint8_t head_fb;
    double fb_face0, fb_Rs[9], fb_Rm, fb_Rt;
    uint8_t has_fb_Rt;
    calib_t hcal;
    /* per-step events: kind (RE_*), t, onset, duration */
    int n_ev, ev_lost;
    int ev_kind[6];
    double ev_t[6], ev_on[6], ev_d[6];
} runtime_t;

typedef struct {
    double t;
    int data;                  /* RT_DATA_* */
    uint8_t calibrated, offroad, lost_off, gaze_ok, has_centre;
    int level;                 /* DMS_LEVEL_* */
    double dev_yaw, dev_pitch, dev_total, head_yaw, head_pitch, head_total;
    double centre[3];
} rt_out_t;

/* ------------------------------------------------------------------ decision (dms_decision.c) */
enum { DE_START_LONG = 1, DE_START_VATS, DE_END_LONG, DE_END_VATS, DE_GLANCE };

typedef struct {
    uint8_t has_t_prev, prev_off, prev_vats, has_t_data, off, has_glance_on, has_count_from, glance_alert;
    double t_prev, t_data, glance_on, glance_count_from, glance_I;
    int glance_zone;
    uint8_t has_on_since;
    double on_since;
    int last_zone, last_dir;
    uint8_t last_face_off;
    int v_head, v_n;
    double v_a[DMS_CAP_VATS_IV], v_b[DMS_CAP_VATS_IV];
    uint8_t vats_alert, has_vats_on, has_t_unk;
    double vats_on, t_unk, last_u;
    int prev_cat;
    uint8_t gate_open, has_t_gate;
    double gate_low_s, t_gate;
    double tan_sector;
    double frame_T;            /* the current off-road frame's single-glance limit (NaN: not an off-road frame) */
    uint8_t away, has_t_any;   /* the away latch (decision.away_latch): the running glance holds a face loss attributed to a turn */
    double away_on, t_any;     /* on-road time gathered inside the latch (leaky); the last frame through the state step */
} decision_t;

typedef struct {
    double t;
    int offroad;               /* -1 unknown, 0, 1 */
    int zone, category;
    double glance_s, single_limit_s, vats_s;
    uint8_t gate_open, active_long, active_vats;
    int n_ev, ev_lost;
    int ev_kind[6], ev_zone[6];
    double ev_t[6], ev_on[6], ev_detail[6];
} dec_out_t;

typedef struct {
    double t;
    int data;
    uint8_t calibrated;
    int level;
    double dy, dp, hy, hp;
    uint8_t lost_off;
    double speed_kmh;
    uint8_t force_down;
    uint8_t no_credit;         /* a clipped face with no gaze reading: an on-road head channel gives no credit (unknown) */
    double down_deg;           /* fused degrees below the resting pose (decision.down_fused); NaN = none */
} dec_in_t;

/* the fused down channel's lid window: decision.down_lid_min_s (0.4 s) at up to 30 fps holds 13 frames */
#define DMS_CAP_DOWN_LID 16

/* ------------------------------------------------------------------ drowsiness (dms_drowsy.c) */
enum { DR_BLINK = 1, DR_MICROSLEEP, DR_SLEEP, DR_UNRESPONSIVE, DR_CLOSURE_END, DR_CLOSURE_RESET };

/* running quantile on the open level's window and grid: time ring plus the same values kept sorted (dms RunningQuantile) */
typedef struct {
    int head, n;
    double t[DMS_CAP_DROWSY_LEVEL], v[DMS_CAP_DROWSY_LEVEL], sorted[DMS_CAP_DROWSY_LEVEL];
    double t_last;
    double t_due;                       /* next sample due on the sample_dt_s grid (drowsy.sample_grid) */
} dr_quant_t;

typedef struct {
    dr_quant_t lv;             /* the open level (quantile drowsy.q of the raw openness) */
    dr_quant_t pq;             /* the median raw head pitch against the camera on frames with eye data (drowsy.pitch_comp_*) */
    double k;                  /* the low-camera compensation: thresholds x k, z_of = z / k */
    uint8_t closed;
    double onset, t_prev, prev_closed_t;
    uint8_t flags;             /* bit 0 microsleep, 1 sleep, 2 unresponsive */
    int bl_head, bl_n;
    double bl_t[DMS_CAP_BLINKS];
    uint8_t has_pending, pend_use;
    double pend_t, pend_c;
    /* PERCLOS: one frame ring shared by the windows (dms keeps one deque per window holding the same frames); frame k of the
     * stream sits at k % DMS_CAP_PERCLOS, each window remembers the first frame it still holds, and its two sums */
    int64_t p_total;
    int64_t w_first[DMS_CAP_PERCLOS_WINDOWS];
    double p_tf[DMS_CAP_PERCLOS], p_dt[DMS_CAP_PERCLOS], p_c[DMS_CAP_PERCLOS];
    uint8_t p_use[DMS_CAP_PERCLOS];
    double w_use[DMS_CAP_PERCLOS_WINDOWS], w_clo[DMS_CAP_PERCLOS_WINDOWS];
    double t_first;
    double susp_s, last_t_ep;
    uint8_t ep_lookdown;
    uint8_t ep_headdown;       /* the head was down past the down boundary at the episode's onset */
    double t_face;             /* last frame with a face (the re-learning gap) */
    /* the calibration-free head-drop cue (dms HeadDrop): raw head pitch samples on the head_drop_sample_s grid over the
     * last head_drop_hist_s, and the run with its reference */
    int hd_head, hd_n;
    double hd_t[DMS_CAP_HEAD_DROP], hd_v[DMS_CAP_HEAD_DROP];
    double hd_t_due, hd_ref, hd_t_run, hd_t_last;
    uint8_t hd_run;
} drowsy_t;

typedef struct {
    double z, level, blink_rate, counted_s;
    double k;                  /* the low-camera compensation of this frame (drowsy.pitch_comp_*) */
    uint8_t closed, suspended, lookdown_closure, armed;
    double perclos[DMS_CAP_PERCLOS_WINDOWS];
    int n_ev, ev_lost;
    int ev_kind[8];
    double ev_t[8], ev_on[8], ev_d[8];
} dr_out_t;

/* ------------------------------------------------------------------ alerts, advisory, yawn, aim (dms_alerts.c) */
typedef struct {
    int state;
    uint8_t until_has[DMS_ALERT_COUNT];
    double until[DMS_ALERT_COUNT];
    int closure_stage;          /* -1 none */
    uint8_t face_lost, has_dist_on, returned, has_head_since, has_on_since;
    uint8_t long_last;            /* the long-glance cause was active on the previous step (no_return_restart) */
    double dist_on, head_since, on_since;
    uint8_t has_t_last, off_last;       /* previous step's time and off-road state (half-way return start) */
    double t_last;
    double rate_last;                   /* the no-return rate of the last off-road frame with a limit (no_return_ref_s) */
    double nr_acc, nr_t0, nr_rate;      /* the no-return timer: nr_acc + (t - nr_t0) x nr_rate */
} alerts_t;

typedef struct {
    int state, urgency;
    uint8_t degraded, distraction_unresponsive;
    int n_ev;                   /* 'enter' events */
} al_out_t;

typedef struct { uint8_t armed; } advisory_t;

typedef struct {
    uint8_t has_on, has_t_last, has_t_above, logged;
    double on, t_last, t_above;
    int y_head, y_n;
    double y_t[DMS_CAP_YAWNS];
} yawn_t;

typedef struct {
    double bad_s, good_s, since;
    int state;
    double part_s[5];
    double lvl_s[4];            /* bad seconds of level b or worse in bad_s (b = 1 gray, 2 yellow, 3 red; [0] unused) */
    int level;                  /* aim_level while state is 2, else 0 */
    /* the clip band (dms ClipBand) */
    int band, worse_n, worse_min, better_max, raw;
    double better_t, size_ref, size_t;
} aim_t;

/* ------------------------------------------------------------------ adapter (dms_adapter.c) */
typedef struct {
    uint8_t has_t_prev;
    double t_prev;
    uint8_t alert_ok, stopped, nf_moving;   /* nf_moving: the no-face 'moving' rule (the aim watch's face-out-of-view input) */
    double alert_low_s, stop_s, speed_unknown_s, move_start_t, move_last_kmh;
    int move_readings;
    uint8_t critical, distraction_warning, dist_unresp_prev, absent_moving, has_last_voiced;
    double critical_start, clear_run, critical_pending, warning_start, last_glance_t, absent_s;
    double critical_step;               /* the running critical's level step (critical_step_no_return_s after a no-return start) */
    uint8_t ok_prev;                    /* previous step's 'ok' (half-way critical clear) */
    uint8_t adv_has[DMS_EV_COUNT];
    double adv_t[DMS_EV_COUNT];
    dms_event_t last_voiced;
} adapter_t;

/* ------------------------------------------------------------------ the engine */
struct dms_engine {
    dms_config_t c;
    /* guard */
    int gd_head, gd_n;
    double gd_t[DMS_CAP_GUARD], gd_g[DMS_CAP_GUARD][3];
    runtime_t rt;
    decision_t dec;
    drowsy_t dr;
    alerts_t al;
    advisory_t adv;
    yawn_t yawn;
    aim_t aim;
    adapter_t ad;
    /* engine-level state */
    uint8_t has_t_prev, has_t_frame, has_t_last_in, has_t_start, has_t_paused, has_gaze_hold, limited, has_onroad_since, has_last_out,
        last_in_view;
    double t_prev, t_frame, t_last_in, t_start, t_paused, gaze_hold_t, gaze_hold[3], good_run, onroad_since;
    double last_gaze_t, last_gaze_p;
    double last_gaze_open_t, last_gaze_open_p;   /* the same from a frame with open eyes (drowsy.look_down_open_z) */
    uint8_t down_run, off_prev, has_t_run_prev; /* unreadable-eye downward run; previous frame off-road (half-way return) */
    double t_run_prev;
    /* (t, z) of the frames of the last decision.down_lid_min_s: the fused down channel's lid term (dms Engine.zq) */
    int zq_head, zq_n;
    double zq_t[DMS_CAP_DOWN_LID], zq_z[DMS_CAP_DOWN_LID];
    /* learning gate (runtime.learn_gate_*), mount quarter-turn, off-road hold through a closure (dms Engine) */
    uint8_t learn_open, has_t_learn, has_orient_k, orient_k, has_last_gaze_off, ds_closed_prev, has_closure_hold;
    double learn_low_s, t_learn, last_gaze_off_t, last_gaze_off_y, last_gaze_off_p, closure_hold_y, closure_hold_p;
    int n_pending;
    dms_event_t pending[DMS_CAP_PENDING];
    uint32_t pend_lost;              /* queued events that did not fit, since the last step */
    uint32_t step_lost;              /* events lost in the current step */
    uint32_t n_events_lost;          /* all events lost since init (diagnostics; 0 in every test) */
    dms_out_t last_out;
    uint32_t n_dropped, n_overflow;
    /* histogram counts pool (slots) and the blur work buffers */
    double hist_pool[DMS_CAP_HIST_SLOTS][DMS_HN2];
    float blur_tmp[DMS_HN2], blur_bl[DMS_HN2];
    /* sort scratch for the median refinement and the runtime quantiles */
    int sc_idx[DMS_CAP_CAL_SAMPLES], sc_tmp[DMS_CAP_CAL_SAMPLES];
    double sc_x[DMS_CAP_CAL_SAMPLES], sc_y[DMS_CAP_CAL_SAMPLES], sc_w[DMS_CAP_CAL_SAMPLES], sc_d[DMS_CAP_CAL_SAMPLES];
    double sc_v[DMS_CAP_RT_BUF];
};

/* module entry points */
void calib_init(dms_engine_t *e, calib_t *k, int slot_L, int slot_S, int slot_F, int32_t shift, double young_s, uint8_t gap_check);
void calib_reset(dms_engine_t *e, calib_t *k);
/* learn 0: the face is noted for the gap check, nothing is learned (dms Calibrator.step learn=False) */
void calib_step(dms_engine_t *e, calib_t *k, double t, const double *gaze, const double *head, const double *ray, int learn);
double calib_recent_face_s(const dms_engine_t *e, const calib_t *k, double t);
int dv_dir_pub(const decvec_t *d, double *out);   /* the decayed vector's direction (0 when none) */

void rt_reset(dms_engine_t *e);
void rt_step(dms_engine_t *e, double t, int detected, const double *gaze, const double *head_R, const double *lid, const uint8_t *eye_ok,
             const double *resid, const double *ray, int learn, rt_out_t *o);

void dec_reset(dms_engine_t *e);
void dec_gaze_bounds(const dms_engine_t *e, double *b);
void dec_step(dms_engine_t *e, const dec_in_t *f, dec_out_t *o);
/* one channel's single-glance limit before the speed term (dms DecisionLayer.channel_limit_s) */
double dec_channel_limit_s(const dms_engine_t *e, double r, double u, double v, const double *b_true);

void dr_reset(dms_engine_t *e);
void dr_step(dms_engine_t *e, double t, double r, int look_down, int head_down, int non_frontal, int face, double head_pitch,
             dr_out_t *o);
void dr_reset_head(dms_engine_t *e);
double dr_z_of(const dms_engine_t *e, double r);   /* relative closure of r against the open level so far (NaN unknown) */             /* forget the head-drop cue (the mount quarter-turn changed the camera frame) */
void dr_relearn(dms_engine_t *e, dr_out_t *o);   /* forget the open level (o may be NULL: its events are dropped) */

void al_reset(dms_engine_t *e);
/* dist_active: the active distraction causes, AL_CAUSE_* bits (0 = none) */
#define AL_CAUSE_LONG 1
#define AL_CAUSE_VATS 2
void al_step(dms_engine_t *e, double t, int calibrated, int dist_active, int offroad, const dr_out_t *ds, int closed, const int *face_ev,
             int n_face_ev, int level, double perclos, double limit_s, al_out_t *o);   /* face_ev[k]: 1 face_lost_start, 0 face_lost_end;
                                                                                       limit_s: the frame's own off-road limit, else NaN */
void adv_reset(dms_engine_t *e);
int adv_step(dms_engine_t *e, double t, double perclos, int n_yawns, double *lim);
void yawn_reset(dms_engine_t *e);
int yawn_recent(dms_engine_t *e, double t);
int yawn_step(dms_engine_t *e, double t, double mar, double *onset, double *dur);
void aim_reset(dms_engine_t *e);
/* with_frame 0: without the frame part (the aim watch), limit 1-3 */
void aim_placement(const dms_engine_t *e, const dms_frame_t *f, int with_frame, double *place, int *limit);
/* the clip band (dms ClipBand.step): f NULL for a frame without a face; returns the held band, -1 when this frame has no usable
 * landmark box */
int aim_clip_step(dms_engine_t *e, double t, const dms_frame_t *f);
int aim_step(dms_engine_t *e, double t, double dt, int observed, double place, int limit, int no_face_moving, int clip_band, int clip_observed,
             double *since, double *bad_s, int *part);

void ad_reset(dms_engine_t *e);
void ad_context(dms_engine_t *e, double t, double dt, double speed_kmh, double phone_live);
/* the aim watch's 'no_face' input (after ad_context): the runtime's face-lost condition while the car is known to be moving,
 * the speed gate open, the engine ready and not stalled */
int ad_face_out_moving(const dms_engine_t *e, int lost_alert, int ready, int stalled);
double ad_critical_level_at(const dms_engine_t *e, double t);
typedef struct {
    int ready, in_view, eyes_open, forward_ok, decision_gate_open, muted, stalled, has_sustained, forward_sustained;
    double speed_kmh;
} ad_in_t;
/* events: in/out list (raw events in, raw + extra out); returns the count */
int ad_step(dms_engine_t *e, double t, double dt, const ad_in_t *in, dms_event_t *evs, int n, int cap, int *sound, int *chime,
            int *critical_level, uint8_t *lost);

int ev_tier(int id);
int ev_detail_code(int id, int detail);
void ev_make(dms_event_t *ev, int id, double t, double t_start, double value, int detail, int audible);
void ring_overflow(dms_engine_t *e);

#endif
