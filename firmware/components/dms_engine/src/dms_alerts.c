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
    a->rate_last = 1.0;
    a->nr_rate = 1.0;
}

void al_step(dms_engine_t *e, double t, int calibrated, int dist_active, int offroad, const dr_out_t *ds, int closed, const int *face_ev,
             int n_face_ev, int level, double perclos, double limit_s, al_out_t *o)
{
    alerts_t *a = &e->al;
    const dms_cfg_alerts_t *c = &e->c.alerts;
    /* the distance-dependent no-return rate (dms AlertMachine.step) */
    if (isfinite(c->no_return_ref_s) && isfinite(limit_s) && limit_s > 0.0) {
        double lo = 0.0;
        if (isfinite(c->unresponsive_after_max_s) && c->unresponsive_after_max_s > 0.0) lo = c->unresponsive_after_s / c->unresponsive_after_max_s;
        double r = c->no_return_ref_s / limit_s;
        if (r < lo) r = lo;
        a->rate_last = r < 1.0 ? r : 1.0;
    }
    const double rate = a->rate_last;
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
    const int long_now = (dist_active & AL_CAUSE_LONG) != 0;
    if (dist_active) {
        if (!a->has_dist_on) {
            a->dist_on = t;
            a->has_dist_on = 1;
            a->returned = 0;
            a->has_on_since = 0;
            a->nr_acc = 0.0;
            a->nr_t0 = t;
            a->nr_rate = rate;
        } else if (long_now && !a->long_last && a->returned && c->no_return_restart) {
            /* a new long glance while VATS keeps the distraction on, after a return: the no-return timing starts afresh */
            a->dist_on = t;
            a->returned = 0;
            a->has_on_since = 0;
            a->nr_acc = 0.0;
            a->nr_t0 = t;
            a->nr_rate = rate;
        } else if (rate != a->nr_rate) {
            /* a new piece of the no-return timer from the previous step (the current frame's rate covers (t_last, t]) */
            a->nr_acc += (a->t_last - a->nr_t0) * a->nr_rate;
            a->nr_t0 = a->t_last;
            a->nr_rate = rate;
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
        if (!a->returned && a->nr_acc + (t - a->nr_t0) * a->nr_rate >= c->unresponsive_after_s - 1e-9) {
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
    a->long_last = (uint8_t)long_now;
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
    } else if (level == DMS_LEVEL_BOTH || level == DMS_LEVEL_ONE || (level == DMS_LEVEL_LOST && c->degraded_reset_on_lost)) {
        a->has_head_since = 0;     /* (degraded_reset_on_lost) a lost face is no head-only view */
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
    e->aim.better_t = NAN;
    e->aim.size_ref = NAN;
    e->aim.size_t = NAN;
    e->aim.raw = -1;
}

static double ramp(double v, double bad, double good)
{
    if (!isfinite(v)) return 0.0;
    double r = (v - bad) / (good - bad);
    return r < 0.0 ? 0.0 : r > 1.0 ? 1.0 : r;
}

void aim_placement(const dms_engine_t *e, const dms_frame_t *f, int with_frame, double *place, int *limit)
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
    int lim = with_frame ? 0 : 1;
    for (int i = lim + 1; i < 4; i++)
        if (parts[i] < parts[lim]) lim = i;
    *place = parts[lim];
    *limit = lim;
}

/* the band one frame's overhangs o reach, every threshold lowered by margin (not below 0) (dms aim.raw_band) */
static int clip_past(const double *o, double lr, double top, double bottom, double margin)
{
    lr = lr - margin > 0.0 ? lr - margin : 0.0;
    top = top - margin > 0.0 ? top - margin : 0.0;
    bottom = bottom - margin > 0.0 ? bottom - margin : 0.0;
    return o[0] > lr || o[1] > lr || o[2] > top || o[3] > bottom;
}

static int clip_raw_band(const dms_cfg_aim_t *c, const double *o, int shrunk, double margin)
{
    if (clip_past(o, c->clip_off_side_box, c->clip_off_top_box, c->clip_off_bottom_box, margin)) return 3;
    if (shrunk || clip_past(o, c->clip_gaze_side_box, c->clip_gaze_top_box, c->clip_gaze_bottom_box, margin)) return 2;
    if (clip_past(o, c->clip_none_box, c->clip_none_box, c->clip_none_box, margin)) return 1;
    return 0;
}

int aim_clip_step(dms_engine_t *e, double t, const dms_frame_t *f)
{
    aim_t *a = &e->aim;
    const dms_cfg_aim_t *c = &e->c.aim;
    double x0 = NAN, y0 = NAN, x1 = NAN, y1 = NAN;
    if (f) {
        x0 = f->lm_box[0];
        y0 = f->lm_box[1];
        x1 = f->lm_box[2];
        y1 = f->lm_box[3];
    }
    const double w = x1 - x0, h = y1 - y0;
    if (!(isfinite(w) && isfinite(h) && w > 0.0 && h > 0.0)) {
        a->worse_n = 0;
        a->better_t = NAN;
        a->raw = -1;
        return -1;
    }
    /* per-side overhang in box widths / heights (<= 0 inside) */
    const double o[4] = {-x0 / w, (x1 - 1.0) / w, -y0 / h, (y1 - 1.0) / h};
    const double size = sqrt(w * h);
    const int held = isfinite(a->size_ref) && t - a->size_t <= c->clip_shrink_hold_s + 1e-9;
    const double omax = fmax(fmax(o[0], o[1]), fmax(o[2], o[3]));
    const int near = omax > -c->clip_shrink_edge_box;   /* the shrink test only near an edge (as the vision board's gate) */
    const int shrunk = held && near && size < c->clip_shrink_ratio * a->size_ref;
    if (!shrunk && o[0] <= 0.0 && o[1] <= 0.0 && o[2] <= 0.0 && o[3] <= 0.0) {
        if (held) {
            const double k = 1.0 - exp(-(t - a->size_t) / c->clip_shrink_tau_s);
            a->size_ref = a->size_ref + k * (size - a->size_ref);
        } else {
            a->size_ref = size;
        }
        a->size_t = t;
    }
    const int ev = clip_raw_band(c, o, shrunk, 0.0);
    a->raw = ev;
    if (ev > a->band) {
        a->worse_min = (a->worse_n == 0 || ev < a->worse_min) ? ev : a->worse_min;
        a->worse_n++;
        a->better_t = NAN;
        if (a->worse_n >= c->clip_worsen_frames) {
            a->band = a->worse_min;
            a->worse_n = 0;
        }
        return a->band;
    }
    a->worse_n = 0;
    const int sv = clip_raw_band(c, o, shrunk, c->clip_margin_box);
    if (sv < a->band) {
        if (!isfinite(a->better_t)) {
            a->better_t = t;
            a->better_max = sv;
        } else if (sv > a->better_max) {
            a->better_max = sv;
        }
        if (t - a->better_t >= c->clip_improve_s - 1e-9) {
            a->band = a->better_max;
            a->better_t = NAN;
        }
    } else {
        a->better_t = NAN;
    }
    return a->band;
}

/* the highest b with lvl_s[b] >= share x bad seconds; past the first, up only at share + m, the current level held down
 * to share - m (dms AimWatch._level) */
static int aim_level_of(const aim_t *a, double share, double m)
{
    const double tot = a->lvl_s[1];
    const int cur = a->level;
    if (cur == 0) return a->lvl_s[3] >= share * tot ? 3 : a->lvl_s[2] >= share * tot ? 2 : 1;
    for (int b = 3; b > cur; b--)
        if (a->lvl_s[b] >= (share + m) * tot) return b;
    if (a->lvl_s[cur] >= (share - m) * tot) return cur;
    for (int b = cur - 1; b >= 1; b--)
        if (a->lvl_s[b] >= share * tot) return b;
    return 1;
}

/* bad_s drains by dt; every level share scales with it (dms AimWatch._drain) */
static void aim_drain(aim_t *a, double dt)
{
    if (a->bad_s > 0.0) {
        double nb = a->bad_s - dt;
        if (nb < 0.0) nb = 0.0;
        const double f = nb / a->bad_s;
        for (int k = 1; k < 4; k++) a->lvl_s[k] = a->lvl_s[k] * f;
        a->bad_s = nb;
    }
}

int aim_step(dms_engine_t *e, double t, double dt, int observed, double place, int limit, int no_face_moving, int clip_band, int clip_observed,
             double *since, double *bad_s, int *part_out)
{
    aim_t *a = &e->aim;
    const dms_cfg_aim_t *c = &e->c.aim;
    int kind, part, lvl;
    if (clip_observed && clip_band >= 1) {
        kind = 2;
        part = 0;
        lvl = clip_band;
    } else if (no_face_moving) {
        kind = 2;
        part = 4;
        lvl = 3;
    } else if (observed && isfinite(place)) {
        kind = place < c->watch_bad_score ? 2 : place >= c->watch_ok_score ? 1 : 0;
        part = (limit >= 0 && limit < 4) ? limit : 0;
        lvl = 2;
    } else {
        return 0;
    }
    if (kind == 2) {
        if (a->bad_s == 0.0) {
            a->since = t;
            for (int i = 0; i < 5; i++) a->part_s[i] = 0.0;
            for (int k = 0; k < 4; k++) a->lvl_s[k] = 0.0;
        }
        const double cap = c->watch_raise_s;
        double b = a->bad_s + dt, f, add;
        if (b <= cap) {
            f = 1.0;
            add = dt;
        } else {
            const double keep = cap - dt > 0.0 ? cap - dt : 0.0;
            f = a->bad_s > 0.0 ? keep / a->bad_s : 0.0;
            add = cap - keep;
            b = cap;
        }
        for (int k = 1; k < 4; k++) a->lvl_s[k] = a->lvl_s[k] * f + (k <= lvl ? add : 0.0);
        a->bad_s = b;
        double g = a->good_s - dt;
        a->good_s = 0.0 >= g ? 0.0 : g;
        a->part_s[part] += dt;
    } else if (kind == 1) {
        double g = a->good_s + dt;
        a->good_s = c->watch_clear_s <= g ? c->watch_clear_s : g;
        aim_drain(a, dt);
    } else {
        aim_drain(a, dt);
    }
    int raised = 0;
    if (a->state != 2 && a->bad_s >= c->watch_raise_s) {
        a->state = 2;
        int best = 0;
        for (int i = 1; i < 5; i++)
            if (a->part_s[i] > a->part_s[best]) best = i;
        *since = a->since;
        *bad_s = a->bad_s;
        *part_out = best;
        raised = 1;
    } else if (a->state != 1 && a->good_s >= c->watch_clear_s) {
        a->state = 1;
    }
    if (a->state == 2) {
        if (a->lvl_s[1] > 0.0) a->level = aim_level_of(a, c->level_share, c->level_margin);
    } else {
        a->level = 0;
    }
    return raised;
}
