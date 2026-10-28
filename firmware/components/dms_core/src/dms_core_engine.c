/* dms-core: the decision engine (dms_core.h) - the twin of dms/engine.py.
 *
 * Per frame: timing (frame period, dt clip, stream gaps) -> vehicle context -> quality state ->
 * eye closure -> gaze pipeline (median filter, blink hold, head-pose fallback, look-back) ->
 * calibration (Stage 1, EMA, re-anchoring, posture changes, camera bump, driver change) -> driver-relative
 * gaze and zone -> distraction -> drowsiness -> fatigue -> monitoring-limited notice -> alert
 * manager -> zone learning -> trip statistics. */
#include <stdio.h>

#include "dms_core_internal.h"
#include "dms_geometry.h"

#define HEAD_SPEED_WINDOW_S 0.5
#define OTHER_FACE_MAX_PERIOD_S 0.5   /* the other-face test needs >= 2 fps */

size_t dms_core_sizeof(void) { return sizeof(dms_core_t); }
size_t dms_input_sizeof(void) { return sizeof(dms_input_t); }
size_t dms_output_sizeof(void) { return sizeof(dms_output_t); }
size_t dms_summary_sizeof(void) { return sizeof(dms_summary_t); }
size_t dms_config_sizeof(void) { return sizeof(dms_config_t); }

const dms_config_t *dms_core_config(const dms_core_t *core) { return &core->cfg; }

/* ------------------------------------------------------------------ trip control */
static void reset_gaze(dms_core_t *c)
{
    dms_ring_init(&c->med_r, DMS_CAP_MEDIAN);
    c->has_held = 0;
    c->held_yaw = c->held_pitch = NAN;
    c->held_zone = -1;
    c->zone = -1;
    c->look_back_until = NAN;
    c->look_back_zone = -1;
    c->last_rel_pitch = NAN;
    c->last_rel_t = NAN;
}

void dms_core_reset(dms_core_t *c)
{
    const dms_config_t *cfg = &c->cfg;
    dms_context_reset(&c->ctx);
    dms_calib_reset(&c->cal, cfg);
    dms_aimwatch_reset(&c->aw);
    dms_distraction_init(&c->dis, cfg);      /* a new trip: the trip statistics too */
    dms_drowsiness_reset(&c->drw, cfg);
    dms_fatigue_reset(&c->fat, cfg);
    dms_alerts_reset(&c->al);
    dms_zones_reset_learned(&c->zm);
    memset(c->counts, 0, sizeof c->counts);
    memset(c->audible, 0, sizeof c->audible);
    memset(c->tags, 0, sizeof c->tags);
    c->first_calibrated_t = NAN;
    c->critical = c->warnings = 0;
    c->t_prev = NAN;
    c->period = 0.0;
    c->pending.n = 0;
    c->frame.n = 0;
    reset_gaze(c);
    c->last_face_t = NAN;
    c->last_face_head_yaw = c->last_face_head_pitch = NAN;
    c->yaw_ema = c->pitch_ema = NAN;
    for (int k = 0; k < 4; ++k) c->ref_face[k] = NAN;
    c->other_since = NAN;
    dms_ring_init(&c->head_r, DMS_CAP_HEAD_SPEED);
    c->has_prev_head = 0;
    c->unmonitored_s = 0.0;
    c->limited_emitted = 0;
    c->monitored_run = 0.0;
    c->face_seen_s = c->face_gone_s = c->face_back_s = 0.0;
    c->lost_prev = 0;
    c->face_lost_armed = 0;
    c->face_lost_logged = c->face_lost_logged_audible = 0;
    c->slump = c->slump_logged = 0;
    c->nf_judged = 0;
    c->last_face_closure_s = 0.0;
    c->last_view_t = NAN;
    c->last_view_run_s = 0.0;
    c->last_view_lit = c->last_view_cue = c->last_view_slump = 0;
    c->nf_turn_only = 0;
    c->nf_dark_s = 0.0;
    c->nf_moving = 0;
    c->speed_unknown_s = 0.0;
    c->moving_s = 0.0;
    c->move_start_t = NAN;
    c->move_readings = 0;
    c->move_last_kmh = NAN;
    c->absent_s = 0.0;
    c->absent_moving = 0;
    c->last_handheld_t = -1e9;
    dms_learner_clear(&c->lrn);
    dms_learner_reset_candidate(&c->lrn);
    c->lrn.last_run_t = NAN;
}

int dms_core_init(dms_core_t *c, const dms_config_t *cfg)
{
    if (dms_config_validate(cfg) != 0 || dms_calib_check_config(cfg) != 0) return -1;
    memset(c, 0, sizeof *c);
    c->cfg = *cfg;
    c->sign = dms_driver_frame_sign(cfg);
    c->left_sign = dms_vehicle_left_sign(cfg);
    c->road_centre = 0;
    for (int i = cfg->n_zones - 1; i >= 0; --i)
        if (cfg->zones[i].shape == DMS_SHAPE_CIRCLE) c->road_centre = i;
    dms_zones_init(&c->zm, cfg);
    dms_core_reset(c);
    return 0;
}

void dms_core_force_recalibration(dms_core_t *c, double t)
{
    dms_calib_force_restart(&c->cal, &c->cfg);
    dms_aimwatch_reset(&c->aw);
    dms_ev_push(&c->pending, DMS_EV_CALIBRATION_RESET, t, t, 0.0, "", 0, 0);
}

int dms_core_tag_last_alert(dms_core_t *c, double t)
{
    if (!c->al.has_last_voiced) return 0;
    dms_ev_push(&c->pending, DMS_EV_NUISANCE_TAG, t, c->al.last_voiced_t, t - c->al.last_voiced_t,
                DMS_EVENT_NAMES[c->al.last_voiced_type], 0, 0);
    return 1;
}

static void copy_events(const dms_evlist_t *ev, dms_output_t *out)
{
    out->n_events = ev->n;
    memcpy(out->events, ev->ev, (size_t)ev->n * sizeof ev->ev[0]);
}

int dms_core_end_trip(dms_core_t *c, double t, dms_output_t *out)
{
    memset(out, 0, sizeof *out);
    out->t = t;
    c->frame.n = 0;
    dms_learner_run(&c->lrn, &c->cfg, t, &c->zm, &c->frame);
    copy_events(&c->frame, out);
    return out->n_events;
}

void dms_core_aim_watch(const dms_core_t *c, double *bad_s, double *good_s, int *state)
{
    *bad_s = c->aw.bad_s;
    *good_s = c->aw.good_s;
    *state = c->aw.state;
}

void dms_core_summary(const dms_core_t *c, dms_summary_t *out)
{
    const dms_distraction_t *ds = &c->dis;
    memset(out, 0, sizeof *out);
    double hours = dms_py_max(c->ctx.drive_s, 1.0) / 3600.0;
    double minutes = dms_py_max(c->ctx.drive_s, 1.0) / 60.0;
    int glances = ds->glances_over_2s;
    int warnings = c->audible[DMS_EV_LONG_GLANCE] + c->audible[DMS_EV_VATS];
    double score = 100.0 - (5.0 * warnings + 15.0 * c->critical + 2.0 * glances) / hours;
    out->trip_s = c->ctx.trip_s;
    out->drive_s = c->ctx.drive_s;
    out->calibrated_after_s = c->first_calibrated_t;
    memcpy(out->counts, c->counts, sizeof out->counts);
    memcpy(out->audible, c->audible, sizeof out->audible);
    memcpy(out->tags, c->tags, sizeof out->tags);
    out->longest_glance_s = ds->longest_glance_s;
    out->longest_glance_zone = ds->longest_glance_zone;
    out->glances_over_2s = glances;
    out->eyes_off_road_share = ds->valid_s > 0 ? ds->offroad_s / ds->valid_s : NAN;
    out->non_driving_share = ds->valid_s > 0 ? ds->nondriving_s / ds->valid_s : NAN;
    out->mirror_checks_per_min = ds->mirror_checks / minutes;
    memcpy(out->zone_s, ds->zone_s, sizeof out->zone_s);
    out->attention_score = dms_py_min(100.0, dms_py_max(0.0, score));
}

/* ------------------------------------------------------------------ helpers */
/* engine._end_absence: the no-face rule's absence ends (the clock and every absence flag) */
static void end_absence(dms_core_t *c)
{
    c->face_gone_s = c->face_back_s = 0.0;
    c->face_lost_logged = c->face_lost_logged_audible = c->slump = c->slump_logged = c->nf_judged = 0;
    c->nf_turn_only = 0;
    c->nf_dark_s = 0.0;
}

static void median_push(dms_core_t *c, double t, double yaw, double pitch, double *gy, double *gp)
{
    const double window = c->cfg.smoothing.median_window_s, max_n = c->cfg.smoothing.median_max_samples;
    double *m = c->med[dms_ring_push(&c->med_r)];
    m[0] = t;
    m[1] = yaw;
    m[2] = pitch;
    while (c->med_r.n > 0 && (c->med[c->med_r.head][0] < t - window || c->med_r.n > max_n)) dms_ring_pop(&c->med_r);
    double ys[DMS_CAP_MEDIAN], ps[DMS_CAP_MEDIAN];
    int n = c->med_r.n;
    for (int k = 0; k < n; ++k) {
        ys[k] = c->med[dms_ring_at(&c->med_r, k)][1];
        ps[k] = c->med[dms_ring_at(&c->med_r, k)][2];
    }
    dms_sort(ys, n);
    dms_sort(ps, n);
    if (n % 2) {
        *gy = ys[n / 2];
        *gp = ps[n / 2];
    } else {
        *gy = 0.5 * (ys[n / 2 - 1] + ys[n / 2]);
        *gp = 0.5 * (ps[n / 2 - 1] + ps[n / 2]);
    }
}

static double timing(dms_core_t *c, double t, int *gap)
{
    const double max_dt = c->cfg.timing.max_dt_s, clip_f = c->cfg.timing.dt_clip_period_factor;
    *gap = 0;
    if (!isfinite(c->t_prev)) {
        c->t_prev = t;
        return 0.0;
    }
    double raw = dms_py_max(0.0, t - c->t_prev);
    c->t_prev = t;
    if (raw > 0.0 && (c->period <= 0.0 || raw <= dms_py_max(1.0, c->cfg.timing.dt_gap_factor * c->period)))
        c->period = c->period <= 0.0 ? raw : 0.9 * c->period + 0.1 * raw;
    double clip = dms_py_max(max_dt, clip_f * c->period);
    *gap = raw > clip && raw >= c->cfg.timing.gap_reset_s;
    return dms_py_min(raw, clip);
}

static void driver_change(dms_core_t *c)
{
    dms_calib_reset(&c->cal, &c->cfg);
    dms_aimwatch_reset(&c->aw);
    dms_drowsiness_reset(&c->drw, &c->cfg);
    dms_fatigue_reset(&c->fat, &c->cfg);
    dms_distraction_reset(&c->dis, &c->cfg);
    dms_zones_reset_learned(&c->zm);
    dms_learner_clear(&c->lrn);
    reset_gaze(c);
}

static void stats_add(dms_core_t *c, const dms_event_t *e)
{
    c->counts[e->type]++;
    if (e->audible) {
        c->audible[e->type]++;
        if (e->tier == 3)
            c->critical++;
        else if (e->tier == 2)
            c->warnings++;
    }
    if (e->type == DMS_EV_NUISANCE_TAG)
        for (int i = 0; i < DMS_EVENT_COUNT; ++i)
            if (strcmp(DMS_EVENT_NAMES[i], e->detail) == 0) c->tags[i]++;
}

static void output_defaults(dms_output_t *out, double t)
{
    memset(out, 0, sizeof *out);
    out->t = t;
    out->quality = DMS_Q_LOST;
    out->gaze_mode = DMS_G_NONE;
    out->gaze_yaw = out->gaze_pitch = NAN;
    out->head_yaw = out->head_pitch = out->head_roll = NAN;
    out->head_rel_yaw = out->head_rel_pitch = NAN;
    out->rel_yaw = out->rel_pitch = NAN;
    out->zone = out->zone_category = -1;
    out->centre_yaw = out->centre_pitch = out->radius = NAN;
    out->warmup = 1;
    out->prc = out->openness = out->perclos = NAN;
}

/* engine._eye_reads: (lower lid, eye-closure probability) of the readable eyes, as the openness reads them */
static void eye_reads(const dms_core_t *c, const dms_input_t *x, double *lid, double *p)
{
    const double min_vis = c->cfg.quality.min_eye_visibility;
    int rr = isfinite(x->ear_r) && x->vis_r >= min_vis;
    int rl = isfinite(x->ear_l) && x->vis_l >= min_vis;
    if (isfinite(x->head_yaw) && fabs(x->head_yaw) > c->cfg.drowsiness.near_eye_yaw_deg) {
        if (x->eye_w_r >= x->eye_w_l)
            rl = 0;
        else
            rr = 0;
    }
    double lsum = 0.0;
    int ln = 0;
    if (rr && isfinite(x->lower_lid_r)) {
        lsum += x->lower_lid_r;
        ln++;
    }
    if (rl && isfinite(x->lower_lid_l)) {
        lsum += x->lower_lid_l;
        ln++;
    }
    *lid = ln ? lsum / ln : NAN;
    int pr = rr && isfinite(x->closed_p_r), pl = rl && isfinite(x->closed_p_l);
    *p = pr && pl ? dms_py_min(x->closed_p_r, x->closed_p_l) : pr ? x->closed_p_r : pl ? x->closed_p_l : NAN;
}

/* engine._other_face: this frame's face jumped across the image at another size / yaw (a passenger) */
static int other_face(dms_core_t *c, double t, const dms_input_t *x)
{
    const dms_config_t *cfg = &c->cfg;
    if (!(isfinite(x->box_x) && isfinite(x->box_y) && isfinite(x->iod) && x->iod > 0.0)) return 0;
    double *ref = c->ref_face;
    if (!isfinite(ref[2]) || (isfinite(c->last_face_t) && t - c->last_face_t > cfg->quality.other_face_accept_s) ||
        c->period > OTHER_FACE_MAX_PERIOD_S) {
        ref[0] = x->box_x;
        ref[1] = x->box_y;
        ref[2] = x->iod;
        ref[3] = x->head_yaw;
        c->other_since = NAN;
        return 0;
    }
    const double ratio = x->iod / ref[2];
    int jump = hypot(x->box_x - ref[0], x->box_y - ref[1]) > cfg->quality.other_face_box &&
               (ratio < 1.0 - cfg->quality.other_face_iod_ratio || ratio * (1.0 - cfg->quality.other_face_iod_ratio) > 1.0);
    if (!jump) {
        if (fabs(x->head_yaw) <= cfg->quality.max_head_yaw_deg) {
            ref[0] = x->box_x;
            ref[1] = x->box_y;
            ref[2] = x->iod;
            ref[3] = x->head_yaw;
        }
        c->other_since = NAN;
        return 0;
    }
    if (!isfinite(c->other_since)) c->other_since = t;
    double accept = x->iod > ref[2] ? cfg->quality.other_face_closer_s : cfg->quality.other_face_accept_s;
    if (t - c->other_since >= accept) {
        ref[0] = x->box_x;
        ref[1] = x->box_y;
        ref[2] = x->iod;
        ref[3] = x->head_yaw;
        c->other_since = NAN;
        dms_calib_begin_compare(&c->cal, cfg);
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ the step */
int dms_core_step(dms_core_t *c, const dms_input_t *x, dms_output_t *out)
{
    const dms_config_t *cfg = &c->cfg;
    double t = x->t;
    if (isfinite(c->t_prev) && t < c->t_prev - 1.0) dms_core_reset(c);   /* the clock went backwards: a new stream */
    int gap;
    double dt = timing(c, t, &gap);
    output_defaults(out, t);
    dms_evlist_t *ev = &c->frame;
    *ev = c->pending;
    c->pending.n = 0;
    dms_context_update(&c->ctx, cfg, t, dt, x->speed_kmh, x->yaw_rate_dps, x->local_min);
    const dms_context_t *ctx = &c->ctx;
    out->speed_kmh = ctx->speed_kmh;
    out->speed_known = ctx->speed_known;
    out->fps = c->period > 0.0 ? 1.0 / c->period : 0.0;
    dms_calib_t *cs = &c->cal;
    const double min_vis = cfg->quality.min_eye_visibility;

    /* --- quality state (another face - a passenger - is no face: the driver is not in view) */
    int face = x->face && isfinite(x->head_yaw);
    if (face && other_face(c, t, x)) {
        face = 0;
        out->other_face = 1;
    }
    if (face) {
        double a = dms_py_min(1.0, dt / 20.0);
        c->yaw_ema = !isfinite(c->yaw_ema) ? x->head_yaw : c->yaw_ema + a * (x->head_yaw - c->yaw_ema);
        c->pitch_ema = !isfinite(c->pitch_ema) ? x->head_pitch : c->pitch_ema + a * (x->head_pitch - c->pitch_ema);
    }
    int quality, yaw_ok = 0;
    if (!face || !(x->det_score >= cfg->quality.min_detector_score) || !(x->in_frame >= cfg->quality.lost_in_frame_fraction)) {
        quality = DMS_Q_LOST;
    } else {
        int eyes_ok = (isfinite(x->ear_r) && x->vis_r >= min_vis) || (isfinite(x->ear_l) && x->vis_l >= min_vis);
        int gaze_ok = isfinite(x->gaze_yaw) && isfinite(x->gaze_pitch) && x->gaze_age <= cfg->quality.gaze_max_age_s;
        int light_ok = !(x->brightness < cfg->quality.min_brightness) &&
                       !(cfg->quality.min_sharpness > 0.0 && x->sharpness < cfg->quality.min_sharpness);
        /* an off-axis mount (the driver's usual yaw past max - rel) tracks up to offaxis_head_yaw_deg */
        double usual = isfinite(cs->head_yaw) ? cs->head_yaw : c->yaw_ema;
        yaw_ok = fabs(x->head_yaw) <= cfg->quality.max_head_yaw_deg ||
                 (fabs(x->head_yaw) <= cfg->quality.offaxis_head_yaw_deg &&
                  fabs(usual) >= cfg->quality.offaxis_min_usual_deg &&
                  fabs(x->head_yaw - usual) <= cfg->quality.offaxis_rel_deg);
        quality = yaw_ok && eyes_ok && gaze_ok && light_ok && x->in_frame >= cfg->quality.min_in_frame_fraction ? DMS_Q_TRACKING
                                                                                                             : DMS_Q_HEAD_ONLY;
    }
    out->quality = quality;

    /* --- head pose: relative to the resting pose, angular speed */
    double head_rel_yaw = NAN, head_rel_pitch = NAN;
    if (face) {
        out->head_yaw = x->head_yaw;
        out->head_pitch = x->head_pitch;
        out->head_roll = x->head_roll;
        if (isfinite(cs->head_yaw)) {
            head_rel_yaw = c->sign * (x->head_yaw - cs->head_yaw);
            head_rel_pitch = x->head_pitch - cs->head_pitch;
        }
        if (c->has_prev_head && t - c->prev_head[0] > 1e-6) {
            double a[3], b[3];
            dms_angles_to_vector(x->head_yaw, x->head_pitch, a);
            dms_angles_to_vector(c->prev_head[1], c->prev_head[2], b);
            double dot = dms_py_min(1.0, dms_py_max(-1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
            double *h = c->head_hist[dms_ring_push(&c->head_r)];
            h[0] = t;
            h[1] = dms_degrees(acos(dot)) / (t - c->prev_head[0]);
        }
        c->has_prev_head = 1;
        c->prev_head[0] = t;
        c->prev_head[1] = x->head_yaw;
        c->prev_head[2] = x->head_pitch;
        c->last_face_t = t;
        c->last_face_head_yaw = head_rel_yaw;
        c->last_face_head_pitch = head_rel_pitch;
    } else {
        c->has_prev_head = 0;
    }
    while (c->head_r.n > 0 && c->head_hist[c->head_r.head][0] < t - HEAD_SPEED_WINDOW_S) dms_ring_pop(&c->head_r);
    double head_speed = 0.0;
    for (int k = 0; k < c->head_r.n; ++k) {
        double v = c->head_hist[dms_ring_at(&c->head_r, k)][1];
        if (v > head_speed) head_speed = v;
    }
    out->head_rel_yaw = head_rel_yaw;
    out->head_rel_pitch = head_rel_pitch;

    /* --- eyes (before the gaze: a closed eye holds or voids the gaze) */
    double lid, closed_p;
    eye_reads(c, x, &lid, &closed_p);
    /* look-down evidence: the lower lid dropped, or the head / the last open gaze is down - unless the
     * lower lid is clearly RAISED (the lids closing: a head that drops with closed eyes is nodding off) */
    const double ld = cfg->drowsiness.look_down_deg;
    const double lid_d = isfinite(lid) && isfinite(cs->lower_lid) ? lid - cs->lower_lid : NAN;
    int look_down = (isfinite(lid_d) && lid_d >= cfg->drowsiness.look_down_lid) ||
                    (((isfinite(head_rel_pitch) && head_rel_pitch <= -cfg->drowsiness.look_down_head_deg) ||
                      (isfinite(c->last_rel_pitch) && t - c->last_rel_t <= cfg->drowsiness.look_down_gaze_age_s &&
                       c->last_rel_pitch <= -ld)) &&
                     !(isfinite(lid_d) && lid_d <= -cfg->drowsiness.look_down_lid_veto));
    const dms_eye_view_t eview = {t, dt, quality, x->ear_r, x->ear_l, x->eye_w_r, x->eye_w_l, x->vis_r, x->vis_l,
                                  x->head_yaw, cs->ear_open, look_down, c->period, gap, closed_p, isfinite(cs->ear_open)};
    dms_drowsiness_eyes(&c->drw, cfg, &eview, ctx, ev);
    /* the engine keeps this frame's eye read even if a driver change resets the module below */
    const int eye_closed = c->drw.closed, eye_look_down = c->drw.look_down, eye_lowered = c->drw.lowered;
    const double eye_closure_s = c->drw.closure_s, eye_openness = c->drw.openness;
    out->openness = c->drw.openness;
    out->eyes_closed = eye_closed;
    out->closure_s = eye_closure_s;
    out->look_down = look_down;
    out->eyes_lowered = eye_lowered;
    /* the no-face rule's view of a frame with the face in view: a return frame (facing the road - the quality step's
     * camera-relative yaw test and under lost_turn_yaw_deg from the usual yaw - the eyes not closed, and not HEAD_ONLY
     * with the head nod_drop_deg below the usual pitch) and the cue of a driver leaving.  The usual pose is the head
     * centre, or before one the slow averages yaw_ema / pitch_ema. */
    int nf_return = 0, nf_cue = 0, nf_slump_cue = 0;
    if (quality != DMS_Q_LOST) {
        const double nf_ry = isfinite(head_rel_yaw) ? head_rel_yaw : x->head_yaw - c->yaw_ema;
        const double nf_rp = isfinite(head_rel_pitch) ? head_rel_pitch : x->head_pitch - c->pitch_ema;
        const int facing = yaw_ok && isfinite(nf_ry) && fabs(nf_ry) < cfg->quality.lost_turn_yaw_deg;
        const int dropped = isfinite(nf_rp) && nf_rp <= -cfg->drowsiness.nod_drop_deg;
        nf_return = facing && !eye_closed && !(quality == DMS_Q_HEAD_ONLY && dropped);
        nf_slump_cue = dropped || (quality == DMS_Q_TRACKING && eye_closed && eye_closure_s >= cfg->quality.slump_closure_s);
        nf_cue = !facing || head_speed >= cfg->quality.lost_turn_speed_dps || nf_slump_cue;
        c->last_face_closure_s = eye_closed ? eye_closure_s : 0.0;
    }

    /* --- gaze pipeline */
    int mode = DMS_G_NONE, fresh = 0;
    double gy = NAN, gp = NAN;
    if (gap) reset_gaze(c);
    if (quality == DMS_Q_TRACKING) {
        if (eye_closed) {
            dms_ring_clear(&c->med_r);
            if (eye_look_down && isfinite(head_rel_yaw) && cs->has_centre)
                mode = DMS_G_HEAD;   /* lids going down with the gaze: the head and the lids say where */
            else if (eye_closure_s < cfg->smoothing.blink_hold_s && c->has_held)
                mode = DMS_G_VALID;
        } else if (eye_lowered) {
            dms_ring_clear(&c->med_r);
            if (isfinite(head_rel_yaw) && cs->has_centre) mode = DMS_G_HEAD;   /* lids lowered by a downward look */
        } else {
            median_push(c, t, x->gaze_yaw, x->gaze_pitch, &gy, &gp);
            mode = DMS_G_VALID;
            fresh = 1;
        }
    } else {
        dms_ring_clear(&c->med_r);
        if (quality == DMS_Q_HEAD_ONLY && isfinite(head_rel_yaw) && cs->has_centre) {
            mode = DMS_G_HEAD;
        } else if (quality == DMS_Q_LOST) {
            if (isfinite(c->last_face_t) && t - c->last_face_t <= cfg->quality.lost_turn_window_s && !isfinite(c->look_back_until)) {
                double ly = c->last_face_head_yaw;
                if (head_speed >= cfg->quality.lost_turn_speed_dps || (isfinite(ly) && fabs(ly) >= cfg->quality.lost_turn_yaw_deg)) {
                    c->look_back_until = t + cfg->quality.lost_turn_max_s;
                    double side = isfinite(ly) ? ly : 0.0;
                    c->look_back_zone = dms_zones_index_of(&c->zm, side > 0.0 ? "FAR_LATERAL_PASSENGER" : "FAR_LATERAL_DRIVER");
                    dms_ev_push(ev, DMS_EV_LOOK_BACK, t, c->last_face_t, head_speed, "", 0, 0);
                }
            }
            if (isfinite(c->look_back_until) && t <= c->look_back_until && cs->has_centre) mode = DMS_G_LOOK_BACK;
        }
    }
    if (quality != DMS_Q_LOST) c->look_back_until = NAN;
    out->gaze_yaw = gy;
    out->gaze_pitch = gp;

    /* --- calibration */
    /* frontal: the head facing the camera - or, on an off-axis mount, near the driver's resting yaw */
    const double ref_yaw = isfinite(cs->head_yaw) && fabs(cs->head_yaw) > cfg->calibration.frontal_head_yaw_deg ? cs->head_yaw : 0.0;
    int frontal = isfinite(x->head_yaw) && fabs(x->head_yaw - ref_yaw) <= cfg->calibration.frontal_head_yaw_deg;
    double ear_read = NAN, lid_read = NAN;
    if (frontal) {
        double sum = 0.0, lsum = 0.0;
        int n = 0, ln = 0;
        if (isfinite(x->ear_r) && x->vis_r >= min_vis) {
            sum += x->ear_r;
            n++;
        }
        if (isfinite(x->ear_l) && x->vis_l >= min_vis) {
            sum += x->ear_l;
            n++;
        }
        if (n) ear_read = sum / n;
        if (isfinite(x->lower_lid_r) && x->vis_r >= min_vis) {
            lsum += x->lower_lid_r;
            ln++;
        }
        if (isfinite(x->lower_lid_l) && x->vis_l >= min_vis) {
            lsum += x->lower_lid_l;
            ln++;
        }
        if (ln) lid_read = lsum / ln;
    }
    int sig_ok = x->face;
    for (int k = 0; k < DMS_SIGNATURE_LEN && sig_ok; ++k) sig_ok = isfinite(x->sig[k]);
    const dms_calib_frame_t cf = {t, dt, face, quality == DMS_Q_TRACKING, fresh, gy, gp, x->head_yaw, x->head_pitch, frontal,
                                  ear_read, x->mar, x->mouth_w, sig_ok ? x->sig : NULL, x->iod, x->box_x, x->box_y,
                                  ctx->calib_ok, ctx->straight, ctx->stationary, ctx->speed_known, c->period, lid_read,
                                  x->iris_x, x->iris_y};
    int n0 = ev->n;
    dms_calib_update(cs, cfg, &cf, ev);
    for (int i = n0; i < ev->n; ++i) {
        int type = ev->ev[i].type;
        if (type == DMS_EV_DRIVER_CHANGE)
            driver_change(c);
        else if (type == DMS_EV_CAMERA_BUMP)
            reset_gaze(c);
        else if (type == DMS_EV_CALIBRATED && !isfinite(c->first_calibrated_t))
            c->first_calibrated_t = ctx->trip_s;
    }

    /* detection is ready once the initial calibration of this epoch passed (DMS_EV_CALIBRATED, once per
     * trip / driver / manual recalibration - never on a re-anchor, a camera bump or a posture change) */
    const int ready = cs->ready;

    /* --- driver-relative direction and zone */
    int calibrated = cs->status == DMS_CAL_CALIBRATED;
    int warmup = ctx->drive_s < cfg->alerts.warmup_s;
    out->calibrated = calibrated;
    out->warmup = warmup;
    out->ready = ready;
    double ry = NAN, rp = NAN;
    int zone = -1;
    if (cs->has_centre) {
        const double uw = cfg->calibration.uncalibrated_widen_deg;
        const int unconfirmed = cfg->calibration.widen_until_confirmed != 0.0 && cs->confirming;
        double widen = !calibrated || warmup || cs->unsettled || unconfirmed ? uw : 0.0;
        if (ready) widen += cfg->calibration.tentative_widen_deg * (1.0 - cs->confidence);   /* eases off as confirmed */
        if (mode == DMS_G_HEAD) widen += uw;
        double ext_pos = c->left_sign > 0 ? ctx->ext_left_deg : ctx->ext_right_deg;
        double ext_neg = c->left_sign > 0 ? ctx->ext_right_deg : ctx->ext_left_deg;
        if (mode == DMS_G_VALID && fresh) {
            double cv[3], gv[3], R[9], rel[3], a, b;
            dms_angles_to_vector(cs->yaw, cs->pitch, cv);
            dms_reference_rotation(cv, R);
            dms_angles_to_vector(gy, gp, gv);
            for (int i = 0; i < 3; ++i) rel[i] = R[0 * 3 + i] * gv[0] + R[1 * 3 + i] * gv[1] + R[2 * 3 + i] * gv[2];   /* R^T g */
            dms_vector_to_angles(rel, &a, &b);
            ry = c->sign * a;
            rp = b;
            c->last_rel_pitch = rp;
            c->last_rel_t = t;
            const double gain = cfg->distraction.head_pitch_gaze_gain;
            if (gain > 0.0 && isfinite(head_rel_pitch) && head_rel_pitch <= -cfg->distraction.head_pitch_fuse_deg &&
                rp <= -cfg->distraction.head_pitch_fuse_gaze_deg && gain * head_rel_pitch < rp)
                rp = gain * head_rel_pitch;
            zone = dms_zones_classify(&c->zm, cfg, ry, rp, cs->radius, widen, ext_pos, ext_neg, c->zone);
            c->has_held = 1;
            c->held_yaw = ry;
            c->held_pitch = rp;
            c->held_zone = zone;
        } else if (mode == DMS_G_VALID) {
            if (c->has_held) {
                ry = c->held_yaw;
                rp = c->held_pitch;
                zone = c->held_zone;
            } else {
                mode = DMS_G_NONE;   /* the held gaze was just dropped (camera bump): Python would raise here */
            }
        } else if (mode == DMS_G_HEAD) {
            ry = cfg->quality.head_only_gain * head_rel_yaw;
            rp = cfg->quality.head_only_gain * head_rel_pitch;
            if ((eye_lowered || (eye_closed && eye_look_down)) && isfinite(eye_openness)) {
                /* lids lowered by a downward look: the eyes look below the head by about as much as the lids dropped */
                double lid_pitch = head_rel_pitch - cfg->drowsiness.lid_pitch_gain_deg *
                                                        dms_py_max(0.0, 1.0 - eye_openness / cfg->drowsiness.lid_pitch_openness);
                if (lid_pitch < rp) rp = lid_pitch;
            }
            zone = dms_zones_classify(&c->zm, cfg, ry, rp, cs->radius, widen, ext_pos, ext_neg, c->zone);
        } else if (mode == DMS_G_LOOK_BACK) {
            zone = c->look_back_zone;
        }
    } else {
        mode = DMS_G_NONE;
    }
    if (mode == DMS_G_NONE) zone = -1;
    if (zone >= 0) c->zone = zone;
    int category = zone >= 0 ? dms_zones_category(&c->zm, zone) : -1;
    out->gaze_mode = mode;
    out->rel_yaw = ry;
    out->rel_pitch = rp;
    out->zone = zone;
    out->zone_category = category;
    out->calib_status = cs->status;
    out->calib_source = cs->source;
    out->centre_yaw = cs->has_centre ? cs->yaw : NAN;
    out->centre_pitch = cs->has_centre ? cs->pitch : NAN;
    out->radius = cs->radius;
    out->calib_progress = calibrated ? 1.0 : dms_py_min(1.0, cs->qual_s / cfg->calibration.collect_s);

    /* --- distraction */
    const dms_gaze_view_t gview = {t, dt, mode, zone, category, zone >= 0 ? dms_zones_drain(&c->zm, zone) : DMS_DRAIN_NONE,
                                   ry, rp, head_speed, calibrated, gap,
                                   1.0 + cfg->calibration.tentative_budget_gain * (1.0 - cs->confidence), !cs->tentative};
    dms_distraction_update(&c->dis, cfg, &c->zm, &gview, ctx, ev);
    /* a handheld phone at the ear: the device's behaviour model and its k-of-n rule (NaN: no model, never fires) */
    if (x->phone_handheld >= 0.5 && t - c->last_handheld_t >= cfg->distraction.handheld_repeat_s) {
        c->last_handheld_t = t;
        dms_ev_push(ev, DMS_EV_PHONE_HANDHELD, t, t, x->phone_handheld, "", ctx->alert_ok, 0);
    }
    out->buffer_s = c->dis.buffer_s;
    out->buffer_max_s = c->dis.buffer_max_s;
    out->glance_s = c->dis.glance_s;
    out->vats_s = c->dis.vats_s;
    out->prc = c->dis.prc;

    /* --- drowsiness (rest) and fatigue */
    dms_drowsiness_rules(&c->drw, cfg, t, dt, quality, x->mar, x->mouth_w, cs->mar_neutral, cs->mouth_w_neutral,
                         head_rel_pitch, c->period, gap, ctx, ev);
    out->perclos = c->drw.perclos;
    out->blink_rate_pm = c->drw.blink_rate_pm;
    out->yawns_15min = c->drw.yawns_15min;
    dms_fatigue_update(&c->fat, cfg, t, ctx, c->drw.perclos, &c->drw, mode == DMS_G_VALID && fresh && calibrated, ry, rp,
                       out->fps, ready, ev);
    dms_ring_clear(&c->drw.new_blinks_r);
    out->fatigue_score = c->fat.score;
    out->fatigue_level = c->fat.level;
    out->fatigue_active = c->fat.active;

    /* --- monitoring-limited notice (quality gate, Euro NCAP 10-s notice) */
    int unmonitored = quality == DMS_Q_HEAD_ONLY || (quality == DMS_Q_LOST && mode != DMS_G_LOOK_BACK);
    if (unmonitored && ctx->alert_ok) {
        c->unmonitored_s += dt;
        c->monitored_run = 0.0;
        if (c->unmonitored_s >= cfg->quality.occlusion_notice_s && !c->limited_emitted) {
            c->limited_emitted = 1;
            dms_ev_push(ev, DMS_EV_MONITORING_LIMITED, t, t - c->unmonitored_s, c->unmonitored_s,
                        quality == DMS_Q_HEAD_ONLY ? "HEAD_ONLY" : "LOST", 1, 0);
        }
    } else if (quality == DMS_Q_TRACKING) {
        c->monitored_run += dt;
        if (c->monitored_run >= 2.0) {
            if (c->limited_emitted) dms_ev_push(ev, DMS_EV_MONITORING_RESTORED, t, t - c->monitored_run, 0.0, "", 0, 0);
            c->unmonitored_s = 0.0;
            c->limited_emitted = 0;
        }
    }

    /* --- "moving" for the no-face rules: started once a known speed >= stationary_kmh has held
     * alerts.no_face_move_hold_s with alerts.no_face_move_readings different values, or no_face_move_hold_max_s
     * whatever the values (a GPS spike of one or two fixes, which the phone re-sends and the dashcam holds while the
     * STATE is fresh, never starts it); ended by a known stop (ctx->stopped) or the speed unknown for
     * alerts.no_face_unknown_s.  An assumed speed never starts it.  With no live phone (phone_live 0: none linked, a
     * disconnect, or the phone's STATE past its TTL) it ends at once and cannot start, whatever speed the context
     * still holds, so nothing out of view sounds after the phone is gone (the no-face alert, FACE_LOST's audible
     * flag, the slump escalation).  NaN: no phone link known, the speed alone decides.  Every path that ends it
     * also resets the start hold. */
    const int phone_gone = isfinite(x->phone_live) && x->phone_live < 0.5;
    if (gap || phone_gone) {
        c->nf_moving = 0;
        c->speed_unknown_s = 0.0;
        c->move_start_t = NAN;
        c->move_readings = 0;
    }
    if (phone_gone) {
        /* nothing: not moving */
    } else if (ctx->speed_known) {
        c->speed_unknown_s = 0.0;
        if (!ctx->stationary) {
            if (!c->nf_moving) {
                if (!isfinite(c->move_start_t)) {
                    c->move_start_t = t;
                    c->move_readings = 1;
                } else if (x->speed_kmh != c->move_last_kmh) {
                    c->move_readings++;   /* a new STATE value is a new reading */
                }
                const double held = t - c->move_start_t;
                if ((held >= cfg->alerts.no_face_move_hold_s && (double)c->move_readings >= cfg->alerts.no_face_move_readings) ||
                    held >= cfg->alerts.no_face_move_hold_max_s) {
                    c->nf_moving = 1;
                    c->move_start_t = NAN;
                    c->move_readings = 0;
                }
            }
        } else {
            c->move_start_t = NAN;
            c->move_readings = 0;
            if (ctx->stopped) c->nf_moving = 0;
        }
    } else {
        c->move_start_t = NAN;
        c->move_readings = 0;
        c->speed_unknown_s += dt;
        if (c->speed_unknown_s >= cfg->alerts.no_face_unknown_s) c->nf_moving = 0;
    }
    c->move_last_kmh = x->speed_kmh;
    if (c->nf_moving) c->moving_s += dt;
    const int moving = c->nf_moving;
    const int nf_sound = moving && ctx->alert_ok;   /* the no-face sound also needs the warnings' speed gate */

    /* --- no face: the driver's face out of view (turned around, slumped, left the seat, the camera knocked, covered
     * or aimed wrong).  It sounds only while moving (the phone's speed) at the warnings' speed gate (alert_ok).
     * The absence clock face_gone_s: a counted frame out of view adds its dt (the first of a run at most
     * timing.single_sample_s - a slow device cannot time a gap from one frame - also after a stream gap or a frame
     * that cannot be judged).  While it is under quality.face_drain_below_s (1 s) and face_lost_s, each return frame
     * takes off quality.face_drain_rate (0.5) x min(dt, single_sample_s), so short misses of a present driver do not
     * add up; from that clock on a return holds it, as any frame in view does.  The absence
     * ends when the clock is back at 0 or after quality.face_back_s of return frames in a row; any other frame with
     * the face in view (turned away, slumped, eyes closed) holds the clock and breaks a return.
     * A frame with no face found in a picture too dark or too bright (scene_luma outside blind_luma_lo..hi) cannot be
     * judged, unless the absence is judged: a face was found and rejected during it, or the last frame in view, at
     * most blind_onset_s before, showed the driver leaving (last_view_cue), or had the face in view
     * blind_cover_seen_s in a picture inside the limits (a covered or knocked camera).  A frame that cannot be judged
     * holds the clock and every absence flag and never ends an absence.  An absence judged by a turn alone (the last
     * view not facing the road or turning fast, with no dropped head or closure, and no face found and rejected
     * since) ends after quality.blind_turn_s in a row of frames with no face in such a picture: a driver who looked
     * back and faced the road again may not be found again in the dark.  The turn wins over a cover (a lit last
     * view after blind_cover_seen_s): a palm over the lens shows no turn on the last view, so it stays unbounded.  Arming survives FACE_LOST and stream
     * gaps. */
    const double ss = cfg->timing.single_sample_s;
    const double sl = x->scene_luma;
    const int out_of_range = isfinite(sl) && (sl < cfg->quality.blind_luma_lo || sl > cfg->quality.blind_luma_hi);
    if (gap) {
        c->face_seen_s = 0.0;
        c->lost_prev = 0;
        c->last_view_t = NAN;
        end_absence(c);
    }
    if (quality != DMS_Q_LOST) {
        c->lost_prev = 0;
        c->face_seen_s += dt;
        if (c->face_seen_s >= cfg->quality.face_lost_arm_s) c->face_lost_armed = 1;
        c->last_view_t = t;
        c->last_view_run_s = c->face_seen_s;
        c->last_view_lit = !out_of_range;
        c->last_view_cue = nf_cue;
        c->last_view_slump = nf_slump_cue;
        c->nf_dark_s = 0.0;
        if (c->face_gone_s > 0.0) {
            if (nf_return) {
                const double step = dms_py_min(dt, ss);
                c->face_back_s += c->face_back_s == 0.0 ? step : dt;
                if (c->face_gone_s < dms_py_min(cfg->quality.face_lost_s, cfg->quality.face_drain_below_s))
                    c->face_gone_s = dms_py_max(0.0, c->face_gone_s - cfg->quality.face_drain_rate * step);
                if (c->face_gone_s == 0.0 || c->face_back_s >= cfg->quality.face_back_s) end_absence(c);
            } else {
                c->face_back_s = 0.0;
            }
        } else {
            c->nf_judged = 0;   /* no absence runs */
        }
    } else {
        if (!c->nf_judged) {
            const double since = t - c->last_view_t;
            const int recent = isfinite(since) && 0.0 <= since && since <= cfg->quality.blind_onset_s;
            const int cover = recent && c->last_view_lit && c->last_view_run_s >= cfg->quality.blind_cover_seen_s;
            c->nf_judged = x->face || (recent && c->last_view_cue) || cover;
            c->nf_turn_only = c->nf_judged && !x->face && recent && c->last_view_cue && !c->last_view_slump;
        }
        if (x->face) c->nf_turn_only = 0;
        if (!x->face && out_of_range && c->nf_turn_only && !c->slump) {
            c->nf_dark_s += dt;
            if (c->nf_dark_s >= cfg->quality.blind_turn_s) end_absence(c);   /* judged by a turn alone, not found again in the dark */
        } else {
            c->nf_dark_s = 0.0;
        }
        if (!x->face && out_of_range && !c->nf_judged) {
            /* cannot be judged: the clock and every absence flag hold */
            c->face_seen_s = c->face_back_s = 0.0;
            c->lost_prev = 0;
        } else {
            if (c->face_gone_s == 0.0) {   /* a new absence: the slump signature, from the last in-view frame */
                const double ly = c->last_face_head_yaw, lp = c->last_face_head_pitch;
                c->slump = isfinite(c->last_face_t) && 0.0 <= t - c->last_face_t && t - c->last_face_t <= cfg->quality.lost_turn_window_s &&
                           (c->last_face_closure_s >= cfg->quality.slump_closure_s ||
                            (isfinite(lp) && lp <= -cfg->drowsiness.nod_drop_deg &&
                             !(isfinite(ly) && fabs(ly) >= cfg->quality.lost_turn_yaw_deg)));
            }
            const int first = !c->lost_prev;
            c->lost_prev = 1;
            c->face_seen_s = c->face_back_s = 0.0;
            c->face_gone_s += first ? dms_py_min(dt, ss) : dt;
            if (c->moving_s >= cfg->quality.face_unseen_arm_s) c->face_lost_armed = 1;
        }
        /* FACE_LOST and the slump escalation go by the clock as it stands (held on a frame that cannot be judged),
         * so the logged events follow the sound when the car starts moving in a picture too dark to judge */
        if (c->face_lost_armed && c->face_gone_s >= cfg->quality.face_lost_s &&
            (!c->face_lost_logged || (nf_sound && !c->face_lost_logged_audible))) {
            c->face_lost_logged = 1;
            c->face_lost_logged_audible = c->face_lost_logged_audible || nf_sound;
            dms_ev_push(ev, DMS_EV_FACE_LOST, t, t - c->face_gone_s, c->face_gone_s, "", nf_sound, 0);
        }
        if (c->slump && moving && c->face_lost_armed && !c->slump_logged && c->face_gone_s >= cfg->quality.slump_escalate_s) {
            /* a slump out of view at speed: the no-response critical, as D4 after a warning would give */
            c->slump_logged = 1;
            dms_ev_push(ev, DMS_EV_UNRESPONSIVE, t, t - c->face_gone_s, c->face_gone_s, "no_return", 1, 1);
        }
    }
    const int no_face = c->face_lost_armed && c->face_gone_s >= cfg->quality.face_lost_s;
    /* the critical stand-down clock: the face gone, the car never known to move meanwhile (the driver left) */
    if (quality == DMS_Q_LOST) {
        c->absent_s += dt;
        if (ctx->speed_known && !ctx->stationary) c->absent_moving = 1;
    } else {
        c->absent_s = 0.0;
        c->absent_moving = 0;
    }

    /* --- the aim watch: the camera's placement while the driver faces the road (the face in view, learning allowed, the
     * head near the resting pose once there is one), and the face out of view at speed */
    {
        int observed = quality != DMS_Q_LOST && (ctx->calib_ok || !ctx->speed_known);
        if (observed && isfinite(cs->head_yaw) && isfinite(cs->head_pitch))
            observed = fabs(x->head_yaw - cs->head_yaw) <= cfg->aim.watch_head_deg &&
                       fabs(x->head_pitch - cs->head_pitch) <= cfg->aim.watch_head_deg;
        dms_aimwatch_step(&c->aw, cfg, t, dt, observed, x->aim_place, x->aim_limit, no_face && nf_sound, ev);
        out->aim_state = c->aw.state;
    }

    /* --- alerts */
    int forward_ok = (mode == DMS_G_VALID || mode == DMS_G_HEAD) && zone >= 0 && category == DMS_CAT_ON_ROAD;
    int eyes_open = quality != DMS_Q_LOST && !eye_closed;
    dms_alert_out_t ao;
    dms_alerts_update(&c->al, cfg, t, dt, ev, forward_ok, eyes_open, warmup, ready, c->absent_moving ? 0.0 : c->absent_s,
                      quality != DMS_Q_LOST, no_face, nf_sound, c->absent_s, ctx, &ao);
    out->sound = ao.sound;
    out->chime = ao.chime;
    out->critical_level = ao.critical_level;

    /* --- zone learning (fresh tracked gaze only; with a known speed only at >= 20 km/h, calib_ok) */
    if (calibrated && cfg->zone_learning.enabled != 0.0) {
        if (mode == DMS_G_VALID && fresh && (ctx->calib_ok || !ctx->speed_known))
            dms_learner_observe(&c->lrn, cfg, t, dt, 1, ry, rp, zone == c->road_centre);
        else
            dms_learner_observe(&c->lrn, cfg, t, dt, 0, 0.0, 0.0, 0);
        if (!isfinite(c->lrn.last_run_t))
            c->lrn.last_run_t = t;
        else if (t - c->lrn.last_run_t >= cfg->zone_learning.run_interval_s)
            dms_learner_run(&c->lrn, cfg, t, &c->zm, ev);
    }

    for (int i = 0; i < ev->n; ++i) stats_add(c, &ev->ev[i]);
    copy_events(ev, out);
    return out->n_events;
}
