/* The engine pipeline (dms/engine.py): FRAME checks, gaze outlier guard and gaze hold, runtime, drowsiness, decision,
 * alert machine, advisory and yawns, monitoring limited / restored, aim watch, output adapter, STATUS. */
#include "dms_internal.h"

#define UNIT_TOL 0.05
#define ROT_TOL 0.05

static const char *EVENT_NAMES[DMS_EV_COUNT] = {
    "MICROSLEEP", "SLEEP", "UNRESPONSIVE", "LONG_GLANCE", "VATS", "FACE_LOST", "FATIGUE_DROWSY", "FATIGUE_SEVERE", "FATIGUE_EARLY",
    "PHONE_PATTERN", "REPEATED_DISTRACTION", "MONITORING_LIMITED", "GLANCE", "LOOK_BACK", "YAWN", "HEAD_NOD", "REPEAT_MICROSLEEP",
    "GAZE_CONCENTRATION", "NO_SCANNING", "FATIGUE_LEVEL", "CALIBRATED", "CALIBRATION_LOW_CONFIDENCE", "CALIBRATION_RESET", "CAMERA_BUMP",
    "DRIVER_CHANGE", "RECENTRED", "POSTURE_CHANGE", "ZONE_LEARNED", "NUISANCE_TAG", "MONITORING_RESTORED", "PHONE_HANDHELD",
    "CRITICAL_STAND_DOWN", "CAMERA_AIM"};
static const char *DETAIL_NAMES[DMS_DETAIL_COUNT] = {"", "left", "right", "up", "down", "no_return", "eyes_closed", "no_return_critical",
                                                     "head_only", "face_gone", "bump", "gap", "young", "shift", "frame", "size", "angle",
                                                     "roll", "no_face"};

const char *dms_event_name(int id) { return (id >= 0 && id < DMS_EV_COUNT) ? EVENT_NAMES[id] : "?"; }
const char *dms_detail_name(int d)
{
    if (d >= DMS_DETAIL_EVENT_BASE) return dms_event_name(d - DMS_DETAIL_EVENT_BASE);
    return (d >= 0 && d < DMS_DETAIL_COUNT) ? DETAIL_NAMES[d] : "?";
}

size_t dms_engine_size(void) { return sizeof(dms_engine_t); }
size_t dms_config_size(void) { return sizeof(dms_config_t); }
size_t dms_out_size(void) { return sizeof(dms_out_t); }
size_t dms_frame_size(void) { return sizeof(dms_frame_t); }
uint32_t dms_engine_overflows(const dms_engine_t *e) { return e->n_overflow; }
uint32_t dms_engine_events_lost(const dms_engine_t *e) { return e->n_events_lost; }
uint32_t dms_engine_dropped(const dms_engine_t *e) { return e->n_dropped; }
void ring_overflow(dms_engine_t *e) { e->n_overflow++; }

void dms_engine_probe(const dms_engine_t *e, dms_probe_t *p)
{
    p->calibrated = e->rt.calibrated;
    p->head_only_mode = e->rt.head_fb;
    p->aim_state = (uint8_t)e->aim.state;
    p->limited = e->limited;
    p->cal_face_s = e->rt.cal.face_s;
    p->head_cal_face_s = e->rt.hcal.face_s;
    p->data_time = e->rt.data_time;
    p->t_last_in = e->has_t_last_in ? e->t_last_in : NAN;
}

/* ------------------------------------------------------------------ configuration check */
static int check_config(const dms_config_t *c)
{
    const dms_cfg_calibration_t *k = &c->calibration;
    const dms_cfg_runtime_t *r = &c->runtime;
    if (k->estimator != DMS_CALIBRATION_ESTIMATOR_HIST || k->prior != DMS_CALIBRATION_PRIOR_NONE) return DMS_ERR_CONFIG;
    if (r->fusion != DMS_RUNTIME_FUSION_RULE || r->lost_motion_mode != DMS_RUNTIME_LOST_MOTION_MODE_EXTRAP ||
        r->extrap_to != DMS_RUNTIME_EXTRAP_TO_FIRST_LOST || !r->ladder || !r->face_lost_rule || !r->roll_comp)
        return DMS_ERR_CONFIG;
    if ((int)lround(2 * k->half_range_deg / k->bin_deg) != DMS_CAP_HIST_N) return DMS_ERR_CAPACITY;
    if (floor(r->window_s / (r->sample_dt_s - 1e-6)) + 2 > DMS_CAP_RT_BUF) return DMS_ERR_CAPACITY;
    if (floor(k->refine_keep_s / (k->sample_dt_s - 1e-6)) + 2 > DMS_CAP_CAL_SAMPLES) return DMS_ERR_CAPACITY;
    if (floor(c->drowsy.window_s / (c->drowsy.sample_dt_s - 1e-9)) + 2 > DMS_CAP_DROWSY_LEVEL) return DMS_ERR_CAPACITY;
    if (isfinite(c->drowsy.head_drop_deg) &&
        (!(c->drowsy.head_drop_sample_s > 0.0) || ceil(c->drowsy.head_drop_hist_s / c->drowsy.head_drop_sample_s) + 2 > DMS_CAP_HEAD_DROP))
        return DMS_ERR_CAPACITY;
    for (int w = 0; w < DMS_CAP_PERCLOS_WINDOWS; w++)
        if (ceil(c->drowsy.perclos_windows_s[w] * DMS_MAX_FPS) + 2 > DMS_CAP_PERCLOS) return DMS_ERR_CAPACITY;
    if (ceil(c->decision.vats_window_s * DMS_MAX_FPS) + 4 > DMS_CAP_VATS_IV) return DMS_ERR_CAPACITY;
    if (ceil(c->guard.median_window_s * DMS_MAX_FPS) + 2 > DMS_CAP_GUARD) return DMS_ERR_CAPACITY;
    if (2 * ceil(2.5 * k->search_sigma_deg / k->bin_deg) + 1 > DMS_BLUR_TAPS_MAX) return DMS_ERR_CAPACITY;
    double rr = 2 * ceil(k->refine_radius_hist_deg / k->bin_deg) + 1;
    if (rr * rr > DMS_CAP_CAL_SAMPLES) return DMS_ERR_CAPACITY;
    return DMS_OK;
}

/* ------------------------------------------------------------------ life cycle */
void dms_engine_reset(dms_engine_t *e)
{
    e->gd_head = e->gd_n = 0;
    rt_reset(e);
    dec_reset(e);
    dr_reset(e);
    al_reset(e);
    adv_reset(e);
    yawn_reset(e);
    aim_reset(e);
    ad_reset(e);
    e->has_t_prev = e->has_t_frame = e->has_t_last_in = e->has_t_start = e->has_t_paused = e->has_gaze_hold = 0;
    e->limited = e->has_onroad_since = e->has_last_out = e->last_in_view = 0;
    e->good_run = 0.0;
    e->last_gaze_t = e->last_gaze_p = NAN;
    e->last_gaze_open_t = e->last_gaze_open_p = NAN;
    e->down_run = e->off_prev = e->has_t_run_prev = 0;
    e->zq_head = e->zq_n = 0;
    e->t_run_prev = 0.0;
    e->learn_open = e->has_t_learn = e->has_orient_k = e->orient_k = e->has_last_gaze_off = e->ds_closed_prev = e->has_closure_hold = 0;
    e->learn_low_s = 0.0;
    e->n_pending = 0;
    e->pend_lost = e->step_lost = 0;
    e->n_dropped = 0;
    memset(&e->last_out, 0, sizeof e->last_out);
}

int dms_engine_init(dms_engine_t *e, const dms_config_t *cfg)
{
    int rc = check_config(cfg);
    if (rc != DMS_OK) return rc;
    memset(e, 0, sizeof *e);
    e->c = *cfg;
    calib_init(e, &e->rt.cal, 0, 1, 2, e->c.calibration.shift, e->c.calibration.young_s, e->c.calibration.gap_check);
    calib_init(e, &e->rt.hcal, 3, -1, -1, DMS_CALIBRATION_SHIFT_OFF, 0.0, 0);
    dms_engine_reset(e);
    return DMS_OK;
}

static void pend(dms_engine_t *e, const dms_event_t *ev)
{
    if (e->n_pending < DMS_CAP_PENDING)
        e->pending[e->n_pending++] = *ev;
    else
        e->pend_lost++;      /* reported in the next output's events_lost */
}

void dms_engine_recalibrate(dms_engine_t *e, double t)
{
    rt_reset(e);
    if (e->c.drowsy.relearn_on_recalibration) dr_relearn(e, NULL);
    dec_reset(e);
    al_reset(e);
    aim_reset(e);
    e->down_run = 0;
    e->zq_head = e->zq_n = 0;
    dms_event_t ev;
    ev_make(&ev, DMS_EV_CALIBRATION_RESET, t, t, 0.0, DMS_DETAIL_NONE, 0);
    pend(e, &ev);
}

/* the mount quarter-turn changed (dms Engine._frame_changed): the centres, the guard and the decision timers are learned
 * again; the drowsiness state and the alert machine are kept */
static void frame_changed(dms_engine_t *e, double t)
{
    rt_reset(e);
    e->gd_head = e->gd_n = 0;
    e->has_gaze_hold = 0;
    dec_reset(e);
    aim_reset(e);
    e->last_gaze_t = e->last_gaze_p = NAN;
    e->last_gaze_open_t = e->last_gaze_open_p = NAN;
    e->has_last_gaze_off = 0;
    e->has_closure_hold = 0;
    e->down_run = 0;
    e->zq_head = e->zq_n = 0;
    dr_reset_head(e);
    dms_event_t ev;
    ev_make(&ev, DMS_EV_CALIBRATION_RESET, t, t, 0.0, DMS_DETAIL_NONE, 0);
    pend(e, &ev);
}

/* the calibration's speed gate (dms Engine._learn_gate): unknown speed or no gate = learn */
static int learn_gate(dms_engine_t *e, double t, double v)
{
    const dms_cfg_runtime_t *rc = &e->c.runtime;
    double dt = 0.0;
    if (e->has_t_learn) {
        dt = t - e->t_learn;
        if (dt < 0.0) dt = 0.0;
    }
    e->t_learn = t;
    e->has_t_learn = 1;
    if (!isfinite(rc->learn_gate_on_kmh) || !isfinite(v)) {
        e->learn_open = 1;
        e->learn_low_s = 0.0;
        return 1;
    }
    if (v >= rc->learn_gate_on_kmh) {
        e->learn_open = 1;
        e->learn_low_s = 0.0;
    } else if (e->learn_open) {
        e->learn_low_s = v < rc->learn_gate_off_kmh ? e->learn_low_s + dt : 0.0;
        if (e->learn_low_s >= rc->learn_gate_off_hold_s - 1e-9) {
            e->learn_open = 0;
            e->learn_low_s = 0.0;
        }
    }
    return e->learn_open;
}

int dms_engine_tag_last_alert(dms_engine_t *e, double t, dms_event_t *out)
{
    if (!e->ad.has_last_voiced) return 0;
    const dms_event_t *lv = &e->ad.last_voiced;
    dms_event_t ev;
    ev_make(&ev, DMS_EV_NUISANCE_TAG, t, lv->t, t - lv->t, DMS_DETAIL_EVENT_BASE + lv->id, 0);
    pend(e, &ev);
    if (out) *out = ev;
    return 1;
}

/* ------------------------------------------------------------------ FRAME views (dms/frame.py) */
static int unit_or_none(const float *v, double *out)
{
    double a[3] = {v[0], v[1], v[2]};
    if (!(isfinite(a[0]) && isfinite(a[1]) && isfinite(a[2]))) return 0;
    double n = sqrt(g_dot(a, a));
    if (!(fabs(n - 1.0) <= UNIT_TOL)) return 0;
    memcpy(out, a, sizeof a);
    return 1;
}

static int head_mat(const dms_frame_t *f, double *R)
{
    if (!(f->flags & DMS_F_HEAD_R)) return 0;
    for (int k = 0; k < 9; k++) {
        R[k] = f->head_R[k];
        if (!isfinite(R[k])) return 0;
    }
    double mx = 0.0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = R[i] * R[j] + R[3 + i] * R[3 + j] + R[6 + i] * R[6 + j] - (i == j ? 1.0 : 0.0);
            if (fabs(s) > mx) mx = fabs(s);
        }
    double det = R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6]);
    if (mx > ROT_TOL || fabs(det - 1.0) > ROT_TOL) return 0;
    return 1;
}

/* head yaw against the camera's optical axis from head_R (dms Frame.head_yaw_cam): the yaw drowsy.non_frontal_yaw_deg was
 * measured on; never head_ypr_deg (the AIM angles against the camera-to-face line of sight) */
static double head_yaw_cam(const dms_frame_t *f)
{
    double R[9];
    if (!head_mat(f, R)) return NAN;
    double fx = -R[2], fz = -R[8];
    return atan2(-fx, -fz) * DMS_RAD2DEG;
}

/* head pitch against the camera's optical axis from head_R (dms Frame.head_pitch_cam): asin(-f_y) of the head-forward vector
 * f = -R[:, 2] (+ = up), the raw pitch the drowsiness head-drop cue compares with its own recent values */
static double head_pitch_cam(const dms_frame_t *f)
{
    double R[9];
    if (!head_mat(f, R)) return NAN;
    double s = R[5];
    if (s > 1.0) s = 1.0;
    if (s < -1.0) s = -1.0;
    return asin(s) * DMS_RAD2DEG;
}

static int lid_pair(const dms_frame_t *f, double *lv)
{
    if (!(f->flags & DMS_F_LID)) return 0;
    for (int k = 0; k < 2; k++) lv[k] = (isfinite(f->lid[k]) && f->lid[k] > 0) ? (double)f->lid[k] : NAN;
    return isfinite(lv[0]) || isfinite(lv[1]);
}

static int gaze_skipped(const dms_frame_t *f)
{
    return (f->flags & DMS_F_FACE) && !(f->flags & DMS_F_GAZE_RAN) && !(f->flags & DMS_F_GAZE);
}

/* ------------------------------------------------------------------ guard */
static void guard_clear(dms_engine_t *e) { e->gd_n = 0; }

static void guard(dms_engine_t *e, double t, const double *g, double *out)
{
    double w = e->c.guard.median_window_s;
    memcpy(out, g, 3 * sizeof(double));
    if (w <= 0) {
        guard_clear(e);
        return;
    }
    if (e->gd_n >= DMS_CAP_GUARD) {
        e->gd_head = (e->gd_head + 1) % DMS_CAP_GUARD;
        e->gd_n--;
        ring_overflow(e);
    }
    int q = (e->gd_head + e->gd_n) % DMS_CAP_GUARD;
    e->gd_t[q] = t;
    memcpy(e->gd_g[q], g, 3 * sizeof(double));
    e->gd_n++;
    while (e->gd_n && e->gd_t[e->gd_head] < t - w - 1e-9) {
        e->gd_head = (e->gd_head + 1) % DMS_CAP_GUARD;
        e->gd_n--;
    }
    int nf = e->c.guard.median_frames > 0 ? (int)e->c.guard.median_frames : 0;   /* dms MedianGuard: the last nf frames, counted */
    if (nf > 0)
        while (e->gd_n > nf) {
            e->gd_head = (e->gd_head + 1) % DMS_CAP_GUARD;
            e->gd_n--;
        }
    if (e->gd_n < (nf > 3 ? nf : 3)) return;
    double m[3];
    for (int k = 0; k < 3; k++) {
        double v[DMS_CAP_GUARD];
        for (int a = 0; a < e->gd_n; a++) v[a] = e->gd_g[(e->gd_head + a) % DMS_CAP_GUARD][k];
        g_sort(v, e->gd_n);
        int n = e->gd_n;
        m[k] = (n % 2) ? v[n / 2] / 1.0 : (v[n / 2 - 1] + v[n / 2]) / 2.0;
    }
    double nm = sqrt(g_dot(m, m));
    if (nm > 0) {
        out[0] = m[0] / nm;
        out[1] = m[1] / nm;
        out[2] = m[2] / nm;
    }
}

/* ------------------------------------------------------------------ outputs */
/* dms Engine._down_deg: degrees below the learned resting head pose plus a lid term from the relative closure's minimum over the
 * last down_lid_min_s (NaN if any frame in it has none; 0 in head-only calibration) */
static double down_deg_of(dms_engine_t *e, double t, int face, double z, double head_pitch)
{
    const dms_cfg_decision_t *c = &e->c.decision;
    if (!c->down_fused) return NAN;
    if (!face) {
        e->zq_head = e->zq_n = 0;
        return NAN;
    }
    while (e->zq_n && !(e->zq_t[e->zq_head] > t - c->down_lid_min_s + 1e-9)) {
        e->zq_head = (e->zq_head + 1) % DMS_CAP_DOWN_LID;
        e->zq_n--;
    }
    if (e->zq_n >= DMS_CAP_DOWN_LID) {
        e->zq_head = (e->zq_head + 1) % DMS_CAP_DOWN_LID;
        e->zq_n--;
        ring_overflow(e);
    }
    int q = (e->zq_head + e->zq_n) % DMS_CAP_DOWN_LID;
    e->zq_t[q] = t;
    e->zq_z[q] = z;
    e->zq_n++;
    double zmin = INFINITY;
    for (int a = 0; a < e->zq_n; a++) {
        double v = e->zq_z[(e->zq_head + a) % DMS_CAP_DOWN_LID];
        if (!isfinite(v)) {
            zmin = NAN;
            break;
        }
        if (v < zmin) zmin = v;
    }
    double lid = 0.0;
    if (isfinite(zmin) && !e->rt.head_fb) {
        double x = zmin - c->down_lid_z0;
        if (x < 0.0) x = 0.0;
        if (x > c->down_lid_zcap) x = c->down_lid_zcap;
        lid = c->down_lid_gain_deg * x;
    }
    return isfinite(head_pitch) ? -head_pitch + lid : NAN;
}

static int status_of(const dms_engine_t *e, const dms_ctx_t *ctx, int stalled, int face)
{
    if (!ctx->link_up) return DMS_ST_BOOTING;
    if (ctx->paused) return DMS_ST_PAUSED;
    if (stalled) return DMS_ST_CAMERA_ERROR;
    if (!face) return DMS_ST_NO_FACE;
    if (!e->rt.calibrated) return DMS_ST_CALIBRATING;
    if (e->aim.state == e->c.status.limited_aim_state) return DMS_ST_LIMITED;
    return DMS_ST_MONITORING;
}

static void out_default(dms_out_t *o, double t)
{
    memset(o, 0, sizeof *o);
    o->t = t;
    o->dev_yaw = o->dev_pitch = o->head_yaw = o->head_pitch = NAN;
    o->single_limit_s = o->eye_openness = o->perclos = o->perclos_long = o->blink_rate_per_min = NAN;
    o->centre[0] = o->centre[1] = o->centre[2] = NAN;
    o->offroad = -1;
    o->eyes_closed = -1;
    o->clip_band = -1;
    o->camera_ok = 1;
    o->quality = DMS_QUALITY_LOST;
    o->level = DMS_LEVEL_NONE;
    o->alert = DMS_ALERT_STARTUP;
}

static void hold(dms_engine_t *e, double t, const dms_ctx_t *ctx, dms_out_t *o)
{
    if (!e->has_last_out) {
        out_default(o, t);
        o->status = (uint8_t)status_of(e, ctx, 0, 0);
        o->aim_state = (uint8_t)e->aim.state;
        o->aim_level = (uint8_t)e->aim.level;
        return;
    }
    *o = e->last_out;
    o->t = t;
    o->n_events = 0;
    o->events_lost = 0;
    o->chime = 0;
    o->dropped = 0;
    o->critical_level = (uint8_t)ad_critical_level_at(e, t);
    if (o->sound == DMS_SOUND_WARNING && t - e->ad.warning_start >= e->c.adapter.warning_max_s) o->sound = DMS_SOUND_NONE;
    o->status = (uint8_t)status_of(e, ctx, !e->last_out.camera_ok, e->last_in_view);
}

static int time_ok(const dms_engine_t *e, double t) { return isfinite(t) && (!e->has_t_last_in || t > e->t_last_in); }

static void note_call(dms_engine_t *e, double t, const dms_ctx_t *ctx)
{
    if (!e->has_t_start && isfinite(t)) {
        e->t_start = t;
        e->has_t_start = 1;
    }
    if (ctx->paused && isfinite(t)) {
        if (!e->has_t_paused || t > e->t_paused) e->t_paused = t;
        e->has_t_paused = 1;
    }
}

static void dropped(dms_engine_t *e, const dms_ctx_t *ctx, dms_out_t *o)
{
    e->n_dropped++;
    hold(e, e->has_t_last_in ? e->t_last_in : 0.0, ctx, o);
    o->dropped = 1;
}

/* starts the step's event list: the queued events, and the step's count of lost events */
static int take_pending(dms_engine_t *e, dms_event_t *evs, int cap)
{
    int n = e->n_pending < cap ? e->n_pending : cap;
    for (int k = 0; k < n; k++) evs[k] = e->pending[k];
    e->step_lost = e->pend_lost + (uint32_t)(e->n_pending - n);
    e->pend_lost = 0;
    e->n_pending = 0;
    return n;
}

static void finish_lost(dms_engine_t *e, dms_out_t *out, uint32_t more)
{
    uint32_t lost = e->step_lost + more;
    e->n_events_lost += lost;
    e->step_lost = 0;
    out->events_lost = (uint8_t)(lost > 255 ? 255 : lost);
}

static int add_ev(dms_engine_t *e, dms_event_t *evs, int n, int id, double t, double t0, double value, int detail, int audible)
{
    if (n >= DMS_CAP_EVENTS) {
        e->step_lost++;
        return n;
    }
    ev_make(&evs[n], id, t, t0, value, detail, audible);
    return n + 1;
}

static int zone_detail(int z)
{
    switch (z) {
    case DMS_ZONE_LEFT: return DMS_DETAIL_LEFT;
    case DMS_ZONE_RIGHT: return DMS_DETAIL_RIGHT;
    case DMS_ZONE_UP: return DMS_DETAIL_UP;
    case DMS_ZONE_DOWN: return DMS_DETAIL_DOWN;
    default: return DMS_DETAIL_NONE;
    }
}

static double perclos_at(const dms_engine_t *e, const dr_out_t *ds, double window)
{
    for (int w = 0; w < DMS_CAP_PERCLOS_WINDOWS; w++)
        if (e->c.drowsy.perclos_windows_s[w] == window) return ds->perclos[w];
    return NAN;
}

/* detected: -1 no observation, 0 no face, 1 face */
static void run(dms_engine_t *e, double t, int detected, const dms_frame_t *f, const dms_ctx_t *ctx, dms_out_t *out)
{
    const dms_config_t *c = &e->c;
    double dt = 0.0;
    if (e->has_t_prev) {
        dt = t - e->t_prev;
        if (dt < 0.0) dt = 0.0;
    }
    e->t_prev = t;
    e->has_t_prev = 1;
    double speed = ctx->speed_kmh;
    /* 0. the speed context first */
    ad_context(e, t, dt, speed, ctx->phone_live);
    int learn = learn_gate(e, t, speed);
    /* 1. guard + runtime */
    rt_out_t o;
    uint8_t eok[2] = {0, 0};
    int face = detected == 1;
    if (detected < 0) {
        rt_step(e, t, -1, NULL, NULL, NULL, NULL, NULL, NULL, 1, &o);
    } else if (!face) {
        guard_clear(e);
        e->has_gaze_hold = 0;
        rt_step(e, t, 0, NULL, NULL, NULL, NULL, NULL, NULL, learn, &o);
    } else {
        eok[0] = (f->flags & DMS_F_EYE_OK_R) ? 1 : 0;
        eok[1] = (f->flags & DMS_F_EYE_OK_L) ? 1 : 0;
        int any_eok = eok[0] || eok[1];
        double g[3], graw[3];
        const double *gp = NULL;
        if (gaze_skipped(f)) {
            int ok_hold = e->has_gaze_hold && t - e->gaze_hold_t <= c->guard.gaze_hold_max_s + 1e-9 && any_eok;
            if (ok_hold) {
                memcpy(g, e->gaze_hold, sizeof g);
                gp = g;
            }
        } else {
            int has_raw = (f->flags & DMS_F_GAZE) && unit_or_none(f->gaze, graw);
            if (has_raw && any_eok) {
                guard(e, t, graw, g);
                e->has_gaze_hold = 1;
                e->gaze_hold_t = t;
                memcpy(e->gaze_hold, g, sizeof g);
                gp = g;
            } else {
                guard_clear(e);
                e->has_gaze_hold = 0;
                if (has_raw) {
                    memcpy(g, graw, sizeof g);
                    gp = g;
                }
            }
        }
        double R[9], lv[2], ray[3], resid = f->resid;
        int hasR = head_mat(f, R), hasL = lid_pair(f, lv), hasRay = unit_or_none(f->ray, ray);
        rt_step(e, t, 1, gp, hasR ? R : NULL, hasL ? lv : NULL, eok, isfinite(resid) ? &resid : NULL, hasRay ? ray : NULL, learn, &o);
    }
    runtime_t *rt = &e->rt;
    /* the face-clipping band from the landmark box (dms ClipBand: a few float operations, no new input) */
    const int clip_band = aim_clip_step(e, t, face ? f : NULL);
    /* a clipped face (some side past aim.clip_none_box on this frame) with no gaze reading gets no on-road credit */
    const uint8_t no_credit = (uint8_t)(face && e->aim.raw >= 1 && !o.gaze_ok);
    /* 2. drowsiness with the suspension cues */
    double rd = NAN;
    int has_rd = 0;
    if (face && (f->flags & DMS_F_R_DROWSY) && isfinite(f->r_drowsy) && f->r_drowsy > 0.0f) {
        rd = f->r_drowsy;
        has_rd = 1;
    }
    if (o.gaze_ok && isfinite(o.dev_pitch)) {
        e->last_gaze_t = t;
        e->last_gaze_p = o.dev_pitch;
        /* drowsy.look_down_open_z: the closure cue takes its gaze only from frames whose eyes were open (a gaze read through
         * closing lids reads low) */
        const double oz = c->drowsy.look_down_open_z;
        double zp = isnan(oz) ? NAN : dr_z_of(e, rd);
        if (isnan(oz) || !(isfinite(zp) && zp >= oz)) {
            e->last_gaze_open_t = t;
            e->last_gaze_open_p = o.dev_pitch;
        }
    }
    double b[4];
    dec_gaze_bounds(e, b);
    const double b_down = isnan(c->drowsy.look_down_deg) ? b[3] : c->drowsy.look_down_deg;   /* the look-down cue's own limit (NaN = the gaze down boundary) */
    const double age = c->drowsy.look_down_max_age_s + 1e-9;
    int look_down = isfinite(e->last_gaze_t) && t - e->last_gaze_t <= age && e->last_gaze_p < -b_down;
    int look_down_open = isfinite(e->last_gaze_open_t) && t - e->last_gaze_open_t <= age && e->last_gaze_open_p < -b_down;
    /* unreadable-eye downward fallback: a readable gaze or a frame without a face ends the run; a closure that begins inside
     * the run is a look-down closure */
    if (o.gaze_ok || o.level != DMS_LEVEL_HEAD) e->down_run = 0;
    int look_cue = look_down_open || e->down_run;
    const double b_head = isnan(c->drowsy.head_down_deg) ? c->decision.head_deg[3] : c->drowsy.head_down_deg;   /* the head-down cue's own limit (NaN = the head down boundary) */
    int head_down = isfinite(o.head_pitch) && o.head_pitch < -b_head;
    double yaw_cam = face ? head_yaw_cam(f) : NAN;
    int non_frontal = face && isfinite(yaw_cam) && fabs(yaw_cam) > c->drowsy.non_frontal_yaw_deg;
    dr_out_t ds;
    dr_step(e, t, rd, look_cue, head_down, non_frontal, face, face ? head_pitch_cam(f) : NAN, &ds);
    /* the run starts on a face frame with no readable eye and no closure episode open (blinks and closures belong to the
     * closure path), within look_down_max_age_s of a readable gaze below the down boundary */
    if (c->drowsy.look_down_unreadable && !e->down_run && o.level == DMS_LEVEL_HEAD && !ds.closed && look_down) e->down_run = 1;
    double pc = perclos_at(e, &ds, c->alerts.perclos_window_s);
    /* the fused down estimate (decision.down_fused): only the decision layer's third channel uses it */
    double down_deg = down_deg_of(e, t, face, isfinite(ds.z) ? ds.z / ds.k : NAN, o.head_pitch);
    /* 3. decision (a closure after a downward look is 'down'; one after another off-road gaze keeps that gaze) */
    if (ds.closed && !e->ds_closed_prev) {
        int fresh = e->has_last_gaze_off && t - e->last_gaze_off_t <= c->drowsy.look_down_max_age_s + 1e-9;
        e->has_closure_hold = (uint8_t)(fresh && c->decision.closure_holds_offroad);
        if (e->has_closure_hold) {
            e->closure_hold_y = e->last_gaze_off_y;
            e->closure_hold_p = e->last_gaze_off_p;
        }
    } else if (!ds.closed) {
        e->has_closure_hold = 0;
    }
    e->ds_closed_prev = ds.closed ? 1 : 0;
    uint8_t force_down = (uint8_t)((ds.lookdown_closure || e->down_run) && o.level == DMS_LEVEL_HEAD);
    int lvl = o.level;
    double dyv = o.dev_yaw, dpv = o.dev_pitch;
    if (!force_down && e->has_closure_hold && o.level == DMS_LEVEL_HEAD) {
        lvl = DMS_LEVEL_BOTH;
        dyv = e->closure_hold_y;
        dpv = e->closure_hold_p;
    }
    dec_in_t di = {o.t, o.data, o.calibrated, lvl, dyv, dpv, o.head_yaw, o.head_pitch, o.lost_off, speed, force_down, no_credit, down_deg};
    dec_out_t d;
    dec_step(e, &di, &d);
    if (o.gaze_ok && isfinite(o.dev_yaw) && isfinite(o.dev_pitch)) {
        e->has_last_gaze_off = (uint8_t)(d.offroad == 1);
        e->last_gaze_off_t = t;
        e->last_gaze_off_y = o.dev_yaw;
        e->last_gaze_off_p = o.dev_pitch;
    }
    /* 4. alert machine */
    int fev[6], nfev = 0;
    for (int k = 0; k < rt->n_ev; k++)
        if (rt->ev_kind[k] == RE_FACE_LOST_START || rt->ev_kind[k] == RE_FACE_LOST_END) fev[nfev++] = rt->ev_kind[k] == RE_FACE_LOST_START;
    al_out_t a;
    al_step(e, t, o.calibrated, (d.active_long ? AL_CAUSE_LONG : 0) | (d.active_vats ? AL_CAUSE_VATS : 0), d.offroad, &ds, ds.closed, fev, nfev, o.level, pc, d.offroad == 1 ? d.single_limit_s : NAN, &a);
    /* 5. advisory and yawns */
    dms_event_t *evs = out->events;
    dms_event_t raw[DMS_CAP_EVENTS];
    int n = take_pending(e, raw, DMS_CAP_EVENTS);
    double yon, ydur;
    if (yawn_step(e, t, face ? (double)f->mar : NAN, &yon, &ydur)) n = add_ev(e, raw, n, DMS_EV_YAWN, t, yon, ydur, DMS_DETAIL_NONE, 0);
    if (c->advisory.perclos_advisory) {
        double lim;
        double pcv = perclos_at(e, &ds, c->advisory.perclos_advisory_window_s);
        if (adv_step(e, t, pcv, yawn_recent(e, t), &lim))
            n = add_ev(e, raw, n, DMS_EV_FATIGUE_DROWSY, t, t - c->advisory.perclos_advisory_window_s, 100.0 * pcv, DMS_DETAIL_NONE, e->ad.alert_ok);
    }
    /* 6. raw BLE events from the core */
    for (int k = 0; k < rt->n_ev; k++) {
        if (rt->ev_kind[k] == RE_CALIBRATED) n = add_ev(e, raw, n, DMS_EV_CALIBRATED, rt->ev_t[k], rt->ev_on[k], rt->ev_d[k], DMS_DETAIL_NONE, 0);
        if (rt->ev_kind[k] == RE_CALIBRATED_HEAD) n = add_ev(e, raw, n, DMS_EV_CALIBRATED, rt->ev_t[k], rt->ev_on[k], rt->ev_d[k], DMS_DETAIL_HEAD_ONLY, 0);
    }
    for (int k = 0; k < rt->cal.n_ev; k++) {
        int kind = rt->cal.ev_kind[k];
        double te = rt->cal.ev_t[k], v = rt->cal.ev_v[k];
        if (kind == CE_MOUNT) {
            n = add_ev(e, raw, n, DMS_EV_CAMERA_BUMP, te, te, v, DMS_DETAIL_NONE, 0);
            n = add_ev(e, raw, n, DMS_EV_RECENTRED, te, te, v, DMS_DETAIL_BUMP, 0);
        } else if (kind == CE_GAP) {
            n = add_ev(e, raw, n, DMS_EV_RECENTRED, te, te, v, DMS_DETAIL_GAP, 0);
        } else if (kind == CE_YOUNG) {
            n = add_ev(e, raw, n, DMS_EV_RECENTRED, te, te, v, DMS_DETAIL_YOUNG, 0);
        } else if (kind == CE_SHIFT) {
            n = add_ev(e, raw, n, DMS_EV_RECENTRED, te, te, v, DMS_DETAIL_SHIFT, 0);
        }
    }
    for (int k = 0; k < d.n_ev; k++) {
        int kind = d.ev_kind[k];
        if (kind == DE_START_LONG)
            n = add_ev(e, raw, n, DMS_EV_LONG_GLANCE, d.ev_t[k], d.ev_on[k], d.ev_detail[k], zone_detail(d.zone), e->ad.alert_ok);
        else if (kind == DE_START_VATS)
            n = add_ev(e, raw, n, DMS_EV_VATS, d.ev_t[k], d.ev_on[k], d.ev_detail[k], DMS_DETAIL_NONE, e->ad.alert_ok);
        else if (kind == DE_GLANCE)
            n = add_ev(e, raw, n, DMS_EV_GLANCE, d.ev_t[k], d.ev_on[k], d.ev_detail[k], zone_detail(d.ev_zone[k]), 0);
    }
    for (int k = 0; k < ds.n_ev; k++) {
        int kind = ds.ev_kind[k];
        if (kind == DR_MICROSLEEP) n = add_ev(e, raw, n, DMS_EV_MICROSLEEP, ds.ev_t[k], ds.ev_on[k], ds.ev_d[k], DMS_DETAIL_NONE, e->ad.alert_ok);
        if (kind == DR_SLEEP) n = add_ev(e, raw, n, DMS_EV_SLEEP, ds.ev_t[k], ds.ev_on[k], ds.ev_d[k], DMS_DETAIL_NONE, 1);
        if (kind == DR_UNRESPONSIVE) n = add_ev(e, raw, n, DMS_EV_UNRESPONSIVE, ds.ev_t[k], ds.ev_on[k], ds.ev_d[k], DMS_DETAIL_EYES_CLOSED, 1);
    }
    if (a.distraction_unresponsive && !e->ad.dist_unresp_prev) {
        double t0 = e->al.has_dist_on ? e->al.dist_on : t;
        n = add_ev(e, raw, n, DMS_EV_UNRESPONSIVE, t, t0, t - t0, DMS_DETAIL_NO_RETURN, 1);
    }
    e->ad.dist_unresp_prev = a.distraction_unresponsive;
    /* monitoring limited / restored (head-only view, or the head-only calibration fallback) */
    int skipped = face && gaze_skipped(f) && e->has_gaze_hold && t - e->gaze_hold_t <= c->guard.gaze_hold_max_s + 1e-9;
    int head_fb = rt->head_fb;
    if ((a.degraded || head_fb) && !e->limited && !ds.closed && !skipped) {
        e->limited = 1;
        double hs = e->al.has_head_since ? e->al.head_since : t;
        n = add_ev(e, raw, n, DMS_EV_MONITORING_LIMITED, t, hs, t - hs, DMS_DETAIL_HEAD_ONLY, e->ad.alert_ok);
        e->good_run = 0.0;
    } else if (e->limited) {
        e->good_run = ((o.level == DMS_LEVEL_BOTH || o.level == DMS_LEVEL_ONE) && !head_fb) ? e->good_run + dt : 0.0;
        if (e->good_run >= c->adapter.restored_hold_s - 1e-9) {
            e->limited = 0;
            n = add_ev(e, raw, n, DMS_EV_MONITORING_RESTORED, t, t - e->good_run, 0.0, DMS_DETAIL_NONE, 0);
        }
    }
    /* 7. aim watch */
    int in_view = o.data == RT_DATA_FACE;
    int observed = in_view && (!isfinite(speed) || speed >= c->aim.observe_min_kmh);
    if (observed && isfinite(o.head_yaw) && isfinite(o.head_pitch))
        observed = fabs(o.head_yaw) <= c->aim.watch_head_deg && fabs(o.head_pitch) <= c->aim.watch_head_deg;
    double place = NAN;
    int limit = -1;
    if (face) aim_placement(e, f, 0, &place, &limit);
    /* the face out of view while the car is known to be moving counts as bad placement (part 'no_face') */
    int face_out = ad_face_out_moving(e, rt->lost_alert, o.calibrated, 0);
    /* a clipped face counts by its band while the speed allows observing (no head-pose gate, no need to be tracked) */
    int clip_observed = face && clip_band >= 0 && (!isfinite(speed) || speed >= c->aim.observe_min_kmh);
    double since, bad_s;
    int part;
    if (aim_step(e, t, dt, observed, place, limit, face_out, clip_band, clip_observed, &since, &bad_s, &part))
        n = add_ev(e, raw, n, DMS_EV_CAMERA_AIM, t, since, bad_s, DMS_DETAIL_FRAME + part, 1);
    /* 8. adapter */
    if (d.offroad == 0) {
        if (!e->has_onroad_since) {
            /* the return starts half-way between the last off-road frame and this one (no frame-rate bias) */
            e->onroad_since = (e->off_prev && e->has_t_run_prev) ? 0.5 * (e->t_run_prev + t) : t;
            e->has_onroad_since = 1;
        }
    } else if (d.offroad == 1 || detected >= 0) {
        e->has_onroad_since = 0;
    }
    e->t_run_prev = t;
    e->has_t_run_prev = 1;
    e->off_prev = (uint8_t)(d.offroad == 1);
    double rmin = c->alerts.return_min_s;
    int sustained = e->has_onroad_since && t - e->onroad_since >= rmin - 1e-9;
    int eyes_open = face && !ds.closed;
    ad_in_t ai = {o.calibrated, in_view, eyes_open, d.offroad == 0, d.gate_open, ctx->muted, 0, 1, sustained, speed};
    out_default(out, t);
    memcpy(evs, raw, (size_t)n * sizeof(dms_event_t));
    int sound, chime, clevel;
    uint8_t lost = 0;
    n = ad_step(e, t, dt, &ai, evs, n, DMS_CAP_EVENTS, &sound, &chime, &clevel, &lost);
    e->last_in_view = (uint8_t)in_view;
    out->n_events = (uint8_t)n;
    finish_lost(e, out, (uint32_t)lost + (uint32_t)(rt->ev_lost + rt->cal.ev_lost + d.ev_lost + ds.ev_lost));
    out->status = (uint8_t)status_of(e, ctx, 0, in_view);
    out->camera_ok = 1;
    out->calibrated = o.calibrated;
    out->quality = (o.level == DMS_LEVEL_LOST || o.level == DMS_LEVEL_NONE) ? DMS_QUALITY_LOST
                   : o.level == DMS_LEVEL_HEAD                              ? DMS_QUALITY_HEAD_ONLY
                                                                            : DMS_QUALITY_TRACKING;
    out->level = (uint8_t)o.level;
    out->offroad = (int8_t)d.offroad;
    out->zone = (uint8_t)d.zone;
    out->category = (uint8_t)d.category;
    out->dev_yaw = o.dev_yaw;
    out->dev_pitch = o.dev_pitch;
    out->head_yaw = o.head_yaw;
    out->head_pitch = o.head_pitch;
    out->glance_s = d.glance_s;
    out->single_limit_s = d.single_limit_s;
    out->vats_s = d.vats_s;
    out->eye_openness = isfinite(ds.z) ? 1.0 - ds.z : NAN;
    out->eyes_closed = (int8_t)(!face ? -1 : ds.closed ? 1 : has_rd ? 0 : -1);
    out->closure_s = ds.counted_s;
    out->perclos = pc;
    out->perclos_long = DMS_CAP_PERCLOS_WINDOWS > 1 ? ds.perclos[1] : NAN;
    out->blink_rate_per_min = ds.blink_rate;
    out->closed = ds.closed;
    out->drowsy_armed = ds.armed;
    for (int k = 0; k < 3; k++) out->centre[k] = o.centre[k];
    out->alert = (uint8_t)a.state;
    out->urgency = (uint8_t)a.urgency;
    out->degraded = a.degraded;
    out->sound = (uint8_t)sound;
    out->chime = (uint8_t)chime;
    out->critical_level = (uint8_t)clevel;
    out->aim_state = (uint8_t)e->aim.state;
    out->aim_level = (uint8_t)e->aim.level;
    out->clip_band = (int8_t)clip_band;
    out->head_only_mode = rt->head_fb;
    e->last_out = *out;
    e->has_last_out = 1;
}

/* FRAME bit 11 (dms Frame.unmirrored): a mirrored picture's measurements back to the documented frame */
static void unmirror(dms_frame_t *u)
{
    uint16_t fl = (uint16_t)(u->flags & ~(DMS_F_MIRRORED | DMS_F_EYE_OK_R | DMS_F_EYE_OK_L));
    if (u->flags & DMS_F_EYE_OK_R) fl |= DMS_F_EYE_OK_L;
    if (u->flags & DMS_F_EYE_OK_L) fl |= DMS_F_EYE_OK_R;
    u->flags = fl;
    u->gaze[0] = -u->gaze[0];
    u->ray[0] = -u->ray[0];
    u->head_R[1] = -u->head_R[1];
    u->head_R[2] = -u->head_R[2];
    u->head_R[3] = -u->head_R[3];
    u->head_R[6] = -u->head_R[6];
    float a = u->lid[0];
    u->lid[0] = u->lid[1];
    u->lid[1] = a;
    const float W1 = (float)u->img_w - 1.0f;   /* pixel index i sits at coordinate i: x -> (img_w - 1) - x */
    const float n1 = W1 / (float)u->img_w;
    a = u->face_box[0];
    u->face_box[0] = W1 - u->face_box[2];
    u->face_box[2] = W1 - a;
    u->eye_px[0] = W1 - u->eye_px[0];
    a = u->lm_box[0];
    u->lm_box[0] = n1 - u->lm_box[2];
    u->lm_box[2] = n1 - a;
    u->head_ypr_deg[0] = -u->head_ypr_deg[0];
    u->head_ypr_deg[2] = -u->head_ypr_deg[2];
}

int dms_engine_step(dms_engine_t *e, const dms_frame_t *f, const dms_ctx_t *ctx, dms_out_t *out)
{
    dms_frame_t um;
    if (f->flags & DMS_F_MIRRORED) {
        um = *f;
        unmirror(&um);
        f = &um;
    }
    double t = f->t;
    if (!time_ok(e, t)) {
        dropped(e, ctx, out);
        return 1;
    }
    note_call(e, t, ctx);
    e->t_last_in = t;
    e->has_t_last_in = 1;
    e->t_frame = t;
    e->has_t_frame = 1;
    if (e->has_orient_k && f->orient_k != e->orient_k) frame_changed(e, t);
    e->orient_k = f->orient_k;
    e->has_orient_k = 1;
    run(e, t, (f->flags & DMS_F_FACE) ? 1 : 0, f, ctx, out);
    return 0;
}

int dms_engine_no_data(dms_engine_t *e, double t, const dms_ctx_t *ctx, dms_out_t *out)
{
    if (!time_ok(e, t)) {
        dropped(e, ctx, out);
        return 1;
    }
    note_call(e, t, ctx);
    e->t_last_in = t;
    e->has_t_last_in = 1;
    run(e, t, -1, NULL, ctx, out);
    return 0;
}

void dms_engine_tick(dms_engine_t *e, double t, const dms_ctx_t *ctx, dms_out_t *out)
{
    if (!isfinite(t)) {
        hold(e, e->has_t_prev ? e->t_prev : 0.0, ctx, out);
        return;
    }
    note_call(e, t, ctx);
    double ref = e->t_start;
    if (e->has_t_frame && e->t_frame > ref) ref = e->t_frame;
    if (e->has_t_paused && e->t_paused > ref) ref = e->t_paused;
    int stalled = !ctx->paused && t - ref >= e->c.status.camera_stall_s - 1e-9;
    if (!stalled && !ctx->paused) {
        hold(e, t, ctx, out);
        return;
    }
    double dt = 0.0;
    if (e->has_t_prev) {
        dt = t - e->t_prev;
        if (dt < 0.0) dt = 0.0;
        if (t > e->t_prev) e->t_prev = t;
    } else {
        e->t_prev = t;
        e->has_t_prev = 1;
    }
    ad_context(e, t, dt, ctx->speed_kmh, ctx->phone_live);
    ad_in_t ai = {e->rt.calibrated, 0, 0, 0, 1, ctx->muted, 1, 0, 0, ctx->speed_kmh};
    out_default(out, t);
    int n = take_pending(e, out->events, DMS_CAP_EVENTS);
    int sound, chime, clevel;
    uint8_t lost = 0;
    n = ad_step(e, t, dt, &ai, out->events, n, DMS_CAP_EVENTS, &sound, &chime, &clevel, &lost);
    out->n_events = (uint8_t)n;
    finish_lost(e, out, lost);
    out->status = (uint8_t)status_of(e, ctx, stalled, 0);
    out->camera_ok = (uint8_t)!stalled;
    out->calibrated = e->rt.calibrated;
    out->sound = (uint8_t)sound;
    out->chime = (uint8_t)chime;
    out->critical_level = (uint8_t)clevel;
    out->aim_state = (uint8_t)e->aim.state;
    out->aim_level = (uint8_t)e->aim.level;
    out->eyes_closed = -1;
    out->alert = (uint8_t)e->al.state;
    e->last_in_view = 0;
    e->last_out = *out;
    e->has_last_out = 1;
}
