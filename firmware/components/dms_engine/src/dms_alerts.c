/* Alert state machine (dms/alerts.py), PERCLOS advisory and yawns (dms/advisory.py), camera placement and the aim watch
 * (dms/aim.py). */
#include "dms_internal.h"

static const int URGENCY[DMS_ALERT_COUNT] = {0, 0, 1, 2, 2, 3, 3, 3};

/* ------------------------------------------------------------------ alert machine */
void al_reset(dms_engine_t *e)
{
    alerts_t *a = &e->al;
    memset(a, 0, sizeof *a);
    a->state = DMS_ALERT_STARTUP;
    a->closure_stage = -1;
}

void al_step(dms_engine_t *e, double t, int calibrated, int dist_active, int offroad, const dr_out_t *ds, int closed, const int *face_ev,
             int n_face_ev, int level, double perclos, al_out_t *o)
{
    alerts_t *a = &e->al;
    const dms_cfg_alerts_t *c = &e->c.alerts;
    for (int k = 0; k < ds->n_ev; k++) {
        int kind = ds->ev_kind[k], st = -1;
        if (kind == DR_MICROSLEEP) st = DMS_ALERT_MICROSLEEP;
        if (kind == DR_SLEEP) st = DMS_ALERT_SLEEP;
        if (kind == DR_UNRESPONSIVE) st = DMS_ALERT_UNRESPONSIVE;
        if (st >= 0 && (a->closure_stage < 0 || st > a->closure_stage)) a->closure_stage = st;
    }
    if (!closed && a->closure_stage >= 0) {
        int s = a->closure_stage;
        double u = a->until_has[s] ? a->until[s] : -INFINITY;
        double v = t + c->min_state_s;
        a->until[s] = u >= v ? u : v;
        a->until_has[s] = 1;
        a->closure_stage = -1;
    }
    for (int k = 0; k < n_face_ev; k++) {
        if (face_ev[k]) {
            a->face_lost = 1;
        } else {
            a->face_lost = 0;
            a->until[DMS_ALERT_FACE_LOST] = t + c->min_state_s;
            a->until_has[DMS_ALERT_FACE_LOST] = 1;
        }
    }
    uint8_t active[DMS_ALERT_COUNT] = {0};
    if (a->closure_stage >= 0) active[a->closure_stage] = 1;
    int dist_unresp = 0;
    if (dist_active) {
        if (!a->has_dist_on) {
            a->dist_on = t;
            a->has_dist_on = 1;
            a->returned = 0;
            a->has_on_since = 0;
        }
        if (offroad == 0) {
            if (!a->has_on_since) {
                /* the return starts half-way between the last off-road frame and this one, never before the distraction */
                double half = (a->off_last && a->has_t_last) ? 0.5 * (a->t_last + t) : t;
                a->on_since = a->dist_on >= half ? a->dist_on : half;
                a->has_on_since = 1;
            }
            if (t - a->on_since >= c->return_min_s - 1e-9) a->returned = 1;
        } else if (offroad == 1) {
            a->has_on_since = 0;
        }
        active[DMS_ALERT_DISTRACTED] = 1;
        if (!a->returned && t - a->dist_on >= c->unresponsive_after_s - 1e-9) {
            active[DMS_ALERT_UNRESPONSIVE] = 1;
            dist_unresp = 1;
        }
    } else {
        if (a->has_dist_on) {
            a->until[DMS_ALERT_DISTRACTED] = t + c->min_state_s;
            a->until_has[DMS_ALERT_DISTRACTED] = 1;
        }
        a->has_dist_on = 0;
        a->has_on_since = 0;
    }
    if (c->perclos_alert && isfinite(perclos) && perclos >= c->perclos_limit) active[DMS_ALERT_DROWSY] = 1;
    if (a->face_lost) active[DMS_ALERT_FACE_LOST] = 1;
    for (int s = 0; s < DMS_ALERT_COUNT; s++) {
        if (!a->until_has[s]) continue;
        if (t <= a->until[s] + 1e-9)
            active[s] = 1;
        else
            a->until_has[s] = 0;
    }
    if (!calibrated) active[DMS_ALERT_STARTUP] = 1;
    int nact = 0, best = -1, best_ns = -1;
    for (int s = 0; s < DMS_ALERT_COUNT; s++)
        if (active[s]) {
            nact++;
            best = s;
            if (s != DMS_ALERT_STARTUP) best_ns = s;
        }
    int nw = nact ? best : DMS_ALERT_OK;
    if (active[DMS_ALERT_STARTUP] && nact > 1) nw = best_ns;
    o->n_ev = 0;
    if (nw != a->state) {
        o->n_ev = 1;
        a->state = nw;
    }
    if (level == DMS_LEVEL_HEAD) {
        if (!a->has_head_since) {
            a->head_since = t;
            a->has_head_since = 1;
        }
    } else if (level == DMS_LEVEL_BOTH || level == DMS_LEVEL_ONE) {
        a->has_head_since = 0;
    }
    o->state = nw;
    o->urgency = URGENCY[nw];
    o->degraded = a->has_head_since && t - a->head_since >= c->degraded_s - 1e-9;
    a->t_last = t;
    a->has_t_last = 1;
    a->off_last = (uint8_t)(offroad == 1);
    o->distraction_unresponsive = (uint8_t)dist_unresp;
}

/* ------------------------------------------------------------------ PERCLOS advisory */
void adv_reset(dms_engine_t *e) { e->adv.armed = 1; }

int adv_step(dms_engine_t *e, double t, double pc, int n_yawns, double *lim_out)
{
    const dms_cfg_advisory_t *c = &e->c.advisory;
    (void)t;
    double lim = c->perclos_advisory_limit;
    if (c->yawn_support_count > 0 && n_yawns >= c->yawn_support_count) lim = lim <= c->perclos_advisory_limit_yawn ? lim : c->perclos_advisory_limit_yawn;
    *lim_out = lim;
    if (!isfinite(pc)) return 0;
    if (e->adv.armed && pc >= lim - 1e-12) {
        e->adv.armed = 0;
        return 1;
    }
    if (!e->adv.armed && pc < lim) e->adv.armed = 1;
    return 0;
}

/* ------------------------------------------------------------------ yawns */
void yawn_reset(dms_engine_t *e) { memset(&e->yawn, 0, sizeof e->yawn); }

int yawn_recent(dms_engine_t *e, double t)
{
    yawn_t *y = &e->yawn;
    double w = e->c.advisory.yawn_support_window_s;
    while (y->y_n && y->y_t[y->y_head] < t - w) {
        y->y_head = (y->y_head + 1) % DMS_CAP_YAWNS;
        y->y_n--;
    }
    return y->y_n;
}

int yawn_step(dms_engine_t *e, double t, double mar, double *onset, double *dur)
{
    yawn_t *y = &e->yawn;
    const dms_cfg_advisory_t *c = &e->c.advisory;
    int out = 0;
    int ok = isfinite(mar);
    if (y->has_on && y->has_t_last && t - y->t_last > c->yawn_gap_s) {
        y->has_on = 0;
        y->logged = 0;
    }
    if (ok) {
        if (mar > c->yawn_mar) {
            if (!y->has_on) {
                int near = y->has_t_last && t - y->t_last <= c->yawn_gap_s;
                y->on = near ? 0.5 * (y->t_last + t) : t;
                y->has_on = 1;
                y->logged = 0;
            } else if (!y->logged && t - y->on >= c->yawn_max_s - 1e-9) {
                out = 1;
                *onset = y->on;
                *dur = t - y->on;
                y->logged = 1;
            }
            y->t_above = t;
            y->has_t_above = 1;
        } else {
            if (y->has_on && !y->logged) {
                double t_end = 0.5 * (y->t_above + t);
                if (t_end - y->on >= c->yawn_min_s - 1e-9) {
                    out = 1;
                    *onset = y->on;
                    *dur = t_end - y->on;
                }
            }
            y->has_on = 0;
            y->logged = 0;
        }
        y->t_last = t;
        y->has_t_last = 1;
    }
    if (out) {
        if (y->y_n >= DMS_CAP_YAWNS) {
            y->y_head = (y->y_head + 1) % DMS_CAP_YAWNS;
            y->y_n--;
            ring_overflow(e);
        }
        y->y_t[(y->y_head + y->y_n) % DMS_CAP_YAWNS] = t;
        y->y_n++;
    }
    return out;
}

/* ------------------------------------------------------------------ aim */
void aim_reset(dms_engine_t *e)
{
    memset(&e->aim, 0, sizeof e->aim);
    e->aim.since = NAN;
}

static double ramp(double v, double bad, double good)
{
    if (!isfinite(v)) return 0.0;
    double r = (v - bad) / (good - bad);
    return r < 0.0 ? 0.0 : r > 1.0 ? 1.0 : r;
}

void aim_placement(const dms_engine_t *e, const dms_frame_t *f, double *place, int *limit)
{
    const dms_cfg_aim_t *c = &e->c.aim;
    *place = NAN;
    *limit = -1;
    if (!f->img_w || !f->img_h) return;
    double x0 = f->lm_box[0], y0 = f->lm_box[1], x1 = f->lm_box[2], y1 = f->lm_box[3];
    double yaw = f->head_ypr_deg[0], pitch = f->head_ypr_deg[1], roll = f->head_ypr_deg[2];
    double aspect = (double)f->img_h / (double)f->img_w;
    double iod = (double)f->iod_px / (double)f->img_w;
    if (!(iod > 0.0) || !(isfinite(x0) && isfinite(x1) && isfinite(y0) && isfinite(y1) && isfinite(yaw) && isfinite(pitch))) return;
    y0 = y0 * aspect;
    y1 = y1 * aspect;
    double s_left = ramp(x0 / iod, c->side_bad_iod, c->side_good_iod);
    double s_right = ramp((1.0 - x1) / iod, c->side_bad_iod, c->side_good_iod);
    double s_top = ramp(y0 / iod, c->top_bad_iod, c->top_good_iod);
    double s_bottom = ramp((aspect - y1) / iod, c->bottom_bad_iod, c->bottom_good_iod);
    double s_frame = s_left;
    if (s_right < s_frame) s_frame = s_right;
    if (s_top < s_frame) s_frame = s_top;
    if (s_bottom < s_frame) s_frame = s_bottom;
    double s_size = ramp(iod, c->iod_bad_frac, c->iod_good_frac);
    double s_yaw = ramp(fabs(yaw), c->yaw_bad_deg, c->yaw_good_deg);
    double s_pitch;
    if (pitch > c->pitch_up_good_deg)
        s_pitch = ramp(pitch, c->pitch_up_bad_deg, c->pitch_up_good_deg);
    else if (pitch < c->pitch_down_good_deg)
        s_pitch = ramp(pitch, c->pitch_down_bad_deg, c->pitch_down_good_deg);
    else
        s_pitch = 1.0;
    double s_angle = s_yaw * s_pitch;
    double s_roll = isfinite(roll) ? ramp(fabs(roll), c->roll_bad_deg, c->roll_good_deg) : 1.0;
    double parts[4] = {s_frame, s_size, s_angle, s_roll};
    int lim = 0;
    for (int i = 1; i < 4; i++)
        if (parts[i] < parts[lim]) lim = i;
    *place = parts[lim];
    *limit = lim;
}

int aim_step(dms_engine_t *e, double t, double dt, int observed, double place, int limit, int no_face_moving, double *since, double *bad_s,
             int *part_out)
{
    aim_t *a = &e->aim;
    const dms_cfg_aim_t *c = &e->c.aim;
    int kind, part;
    if (no_face_moving) {
        kind = 2;
        part = 4;
    } else if (observed && isfinite(place)) {
        kind = place < c->watch_bad_score ? 2 : place >= c->watch_ok_score ? 1 : 0;
        part = (limit >= 0 && limit < 4) ? limit : 0;
    } else {
        return 0;
    }
    if (kind == 2) {
        if (a->bad_s == 0.0) {
            a->since = t;
            for (int i = 0; i < 5; i++) a->part_s[i] = 0.0;
        }
        double b = a->bad_s + dt;
        a->bad_s = c->watch_raise_s <= b ? c->watch_raise_s : b;
        double g = a->good_s - dt;
        a->good_s = 0.0 >= g ? 0.0 : g;
        a->part_s[part] += dt;
    } else if (kind == 1) {
        double g = a->good_s + dt;
        a->good_s = c->watch_clear_s <= g ? c->watch_clear_s : g;
        double b = a->bad_s - dt;
        a->bad_s = 0.0 >= b ? 0.0 : b;
    } else {
        double b = a->bad_s - dt;
        a->bad_s = 0.0 >= b ? 0.0 : b;
    }
    if (a->state != 2 && a->bad_s >= c->watch_raise_s) {
        a->state = 2;
        int best = 0;
        for (int i = 1; i < 5; i++)
            if (a->part_s[i] > a->part_s[best]) best = i;
        *since = a->since;
        *bad_s = a->bad_s;
        *part_out = best;
        return 1;
    }
    if (a->state != 1 && a->good_s >= c->watch_clear_s) a->state = 1;
    return 0;
}
