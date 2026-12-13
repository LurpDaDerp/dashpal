/* Inattention decision layer (dms/decision.py): elliptical per-direction boundary, zones, single long glance with a
 * deviation-dependent limit (glance_curve) or speed tiers, the speed gate, VATS with its radius rule (vats_min_r) and glance
 * logging. Timers count seconds from timestamps. */
#include "dms_internal.h"

#define EPS_T 1e-9

static const dms_cfg_decision_t *DC(const dms_engine_t *e) { return &e->c.decision; }

void dec_reset(dms_engine_t *e)
{
    decision_t *d = &e->dec;
    memset(d, 0, sizeof *d);
    d->tan_sector = tan(DC(e)->sector_deg * DMS_DEG2RAD);
    d->prev_cat = DMS_CAT_NONE;
}

void dec_gaze_bounds(const dms_engine_t *e, double *b)
{
    const dms_cfg_decision_t *c = DC(e);
    if (c->boundary == DMS_DECISION_BOUNDARY_TRUE) {
        double ny = c->noise_z * c->noise_deg[0], np_ = c->noise_z * c->noise_deg[1];
        double v0 = c->gain[0] * c->true_deg[0], v1 = c->gain[1] * c->true_deg[1], v2 = c->gain[2] * c->true_deg[2], v3 = c->gain[3] * c->true_deg[3];
        b[0] = v0 >= ny ? v0 : ny;
        b[1] = v1 >= ny ? v1 : ny;
        b[2] = v2 >= np_ ? v2 : np_;
        b[3] = v3 >= np_ ? v3 : np_;
        return;
    }
    for (int k = 0; k < 4; k++) b[k] = c->fixed_deg[k];
}

static double norm_r(double y, double p, const double *b, double *u, double *v)
{
    *u = y / (y > 0 ? b[0] : b[1]);
    *v = p / (p > 0 ? b[2] : b[3]);
    return g_py_hypot(*u, *v);
}

static int zone_of(const decision_t *d, double u, double v)
{
    if (fabs(v) <= fabs(u) * d->tan_sector) return u > 0 ? DMS_ZONE_LEFT : DMS_ZONE_RIGHT;
    return v > 0 ? DMS_ZONE_UP : DMS_ZONE_DOWN;
}

static int category(const dms_engine_t *e, int zone, double u)
{
    const dms_cfg_decision_t *c = DC(e);
    if (zone == DMS_ZONE_LEFT || zone == DMS_ZONE_RIGHT) return DMS_CAT_MIRROR;
    if (zone == DMS_ZONE_DOWN) return DMS_CAT_CABIN;
    if (zone == DMS_ZONE_UP) {
        if (c->drive_side == DMS_DECISION_DRIVE_SIDE_SYMMETRIC || !c->up_driver_side_cabin) return DMS_CAT_MIRROR;
        if (u == 0) return DMS_CAT_MIRROR;
        int towards_left = u > 0;
        int passenger_left = c->drive_side == DMS_DECISION_DRIVE_SIDE_RIGHT;
        return towards_left == passenger_left ? DMS_CAT_MIRROR : DMS_CAT_CABIN;
    }
    return DMS_CAT_CABIN;
}

static double limit_s(const dms_engine_t *e, int cat, double speed_kmh)
{
    const dms_cfg_decision_t *c = DC(e);
    if (c->single_glance_by_speed) {
        if (!isfinite(speed_kmh)) return c->single_glance_speed_unknown_s;
        return speed_kmh >= c->speed_tier_high_kmh ? c->single_glance_speed_ge50_s : c->single_glance_speed_20to50_s;
    }
    return cat == DMS_CAT_MIRROR ? c->single_mirror_s : c->single_cabin_s;
}

/* the deviation-dependent limit (dms DecisionLayer._curve / channel_limit_s / _speed_add) */
static double curve(const dms_cfg_decision_t *c, double x, double near_deg, double near_s, double far_deg, double far_s)
{
    double y = x <= near_deg ? near_s : near_s + (x - near_deg) * (far_s - near_s) / (far_deg - near_deg);
    return y >= c->curve_min_s ? y : c->curve_min_s;
}

double dec_channel_limit_s(const dms_engine_t *e, double r, double u, double v, const double *b_true)
{
    const dms_cfg_decision_t *c = DC(e);
    double t_lr = curve(c, r * (u > 0 ? b_true[0] : b_true[1]), c->curve_lr_near_deg, c->curve_lr_near_s, c->curve_lr_far_deg, c->curve_lr_far_s);
    if (v == 0.0 || !(r > 0.0)) return t_lr;
    double w = (v * v) / (r * r);
    if (w > 1.0) w = 1.0;
    double t_v = v < 0.0 ? curve(c, r * b_true[3], c->curve_down_near_deg, c->curve_down_near_s, c->curve_down_far_deg, c->curve_down_far_s)
                         : c->curve_up_s;
    return (1.0 - w) * t_lr + w * t_v;
}

static double speed_add(const dms_cfg_decision_t *c, double speed_kmh)
{
    return (isfinite(speed_kmh) && speed_kmh < c->speed_tier_high_kmh) ? c->curve_low_speed_add_s : 0.0;
}

static void update_gate(dms_engine_t *e, double t, double v)
{
    decision_t *d = &e->dec;
    const dms_cfg_decision_t *c = DC(e);
    double dt = 0.0;
    if (d->has_t_gate) {
        dt = t - d->t_gate;
        if (dt < 0.0) dt = 0.0;
    }
    d->t_gate = t;
    d->has_t_gate = 1;
    if (!isfinite(v)) {
        d->gate_open = 1;
        d->gate_low_s = 0.0;
        return;
    }
    if (v >= c->speed_gate_on_kmh) {
        d->gate_open = 1;
        d->gate_low_s = 0.0;
    } else if (d->gate_open) {
        d->gate_low_s = v < c->speed_gate_off_kmh ? d->gate_low_s + dt : 0.0;
        if (d->gate_low_s >= c->speed_gate_off_hold_s - EPS_T) {
            d->gate_open = 0;
            d->gate_low_s = 0.0;
        }
    }
}

static void dev_event(dec_out_t *o, int kind, int zone, double t, double on, double detail)
{
    if (o->n_ev >= 6) {
        o->ev_lost++;
        return;
    }
    {
        o->ev_kind[o->n_ev] = kind;
        o->ev_zone[o->n_ev] = zone;
        o->ev_t[o->n_ev] = t;
        o->ev_on[o->n_ev] = on;
        o->ev_detail[o->n_ev] = detail;
        o->n_ev++;
    }
}

static void end_glance(dms_engine_t *e, double t_end, dec_out_t *o)
{
    decision_t *d = &e->dec;
    if (d->has_glance_on) {
        if (d->glance_alert) dev_event(o, DE_END_LONG, DMS_ZONE_NONE, t_end, d->glance_on, t_end - d->glance_on);
        double du = t_end - d->glance_on;
        if (!isnan(DC(e)->glance_log_min_s) && du >= DC(e)->glance_log_min_s - 1e-9) dev_event(o, DE_GLANCE, d->glance_zone, t_end, d->glance_on, du);
    }
    d->has_glance_on = 0;
    d->glance_I = 0.0;
    d->glance_alert = 0;
    d->has_count_from = 0;
    d->prev_off = 0;
    d->prev_vats = 0;
    d->away = 0;
}

static void clear_all(dms_engine_t *e, double t, dec_out_t *o)
{
    decision_t *d = &e->dec;
    if (d->vats_alert) dev_event(o, DE_END_VATS, DMS_ZONE_NONE, t, d->vats_on, 0.0);
    d->v_n = 0;
    d->vats_alert = 0;
    d->off = 0;
}

static void gate_clear(dms_engine_t *e, double t, dec_out_t *o)
{
    decision_t *d = &e->dec;
    if (d->glance_alert && d->has_glance_on) dev_event(o, DE_END_LONG, DMS_ZONE_NONE, t, d->glance_on, t - d->glance_on);
    d->glance_alert = 0;
    d->glance_I = 0.0;
    if (d->has_glance_on) {
        d->glance_count_from = t;
        d->has_count_from = 1;
    }
    if (d->vats_alert) dev_event(o, DE_END_VATS, DMS_ZONE_NONE, t, d->vats_on, 0.0);
    d->vats_alert = 0;
    d->v_n = 0;
}

static void fill(dms_engine_t *e, dec_out_t *o, double speed_kmh)
{
    decision_t *d = &e->dec;
    o->glance_s = d->has_glance_on ? o->t - d->glance_on : 0.0;
    const dms_cfg_decision_t *c = DC(e);
    if (o->offroad == 1 && isfinite(d->frame_T))
        o->single_limit_s = d->frame_T;
    else if (c->glance_curve)
        o->single_limit_s = c->curve_lr_near_s + speed_add(c, speed_kmh);   /* a glance starting at the boundary */
    else
        o->single_limit_s = limit_s(e, o->category != DMS_CAT_NONE ? o->category : DMS_CAT_MIRROR, speed_kmh);
    o->gate_open = d->gate_open;
    o->active_long = d->glance_alert;
    o->active_vats = d->vats_alert;
}

static void vats_push(dms_engine_t *e, double a, double b)
{
    decision_t *d = &e->dec;
    if (d->v_n >= DMS_CAP_VATS_IV) {
        d->v_head = (d->v_head + 1) % DMS_CAP_VATS_IV;
        d->v_n--;
        ring_overflow(e);
    }
    int q = (d->v_head + d->v_n) % DMS_CAP_VATS_IV;
    d->v_a[q] = a;
    d->v_b[q] = b;
    d->v_n++;
}

void dec_step(dms_engine_t *e, const dec_in_t *f, dec_out_t *o)
{
    decision_t *d = &e->dec;
    const dms_cfg_decision_t *c = DC(e);
    double t = f->t;
    memset(o, 0, sizeof *o);
    o->t = t;
    o->offroad = -1;
    o->zone = DMS_ZONE_NONE;
    o->category = DMS_CAT_NONE;
    if (d->has_t_data && t - d->t_data > c->gap_reset_s + EPS_T) {
        end_glance(e, d->t_data, o);
        d->has_t_prev = 0;
    }
    if (f->data != RT_DATA_NONE) {
        d->t_data = t;
        d->has_t_data = 1;
    }
    int gated = 0;
    if (c->speed_gate == DMS_DECISION_SPEED_GATE_SIMPLE) {
        if (isfinite(f->speed_kmh) && f->speed_kmh < c->speed_gate_on_kmh) {
            end_glance(e, t, o);
            clear_all(e, t, o);
            d->has_t_prev = 0;
            d->gate_open = 0;
            fill(e, o, f->speed_kmh);
            return;
        }
        d->gate_open = 1;
    } else {
        update_gate(e, t, f->speed_kmh);
        gated = !d->gate_open;
    }
    if (f->data == RT_DATA_NONE) {
        fill(e, o, f->speed_kmh);
        return;
    }
    int state = -1, zone = DMS_ZONE_NONE;
    double u_dir = 0.0;
    const int use_curve = c->glance_curve;
    double t_lim = NAN;
    int vats_ok = 1;
    const int has_vmin = isfinite(c->vats_min_r) && c->vats_min_r > 1.0;
    const int latch = c->away_latch;
    if (f->calibrated && f->data == RT_DATA_FACE && f->force_down) {
        state = 1;
        zone = DMS_ZONE_DOWN;
        u_dir = 0.0;
        d->last_zone = DMS_ZONE_DOWN;
        d->last_dir = DMS_ZONE_DOWN;
        d->last_face_off = 1;
        d->last_u = 0.0;
        t_lim = c->curve_down_far_s;
    } else if (f->calibrated && f->data == RT_DATA_FACE) {
        double lv = d->off ? 1.0 - c->hyst_frac : 1.0;
        double rg = -1.0, rh = -1.0, ug = 0.0, vg = 0.0, uh = 0.0, vh = 0.0;
        if ((f->level == DMS_LEVEL_BOTH || f->level == DMS_LEVEL_ONE) && isfinite(f->dy) && isfinite(f->dp)) {
            double b[4];
            dec_gaze_bounds(e, b);
            rg = norm_r(f->dy, f->dp, b, &ug, &vg);
        }
        double hmin = c->head_deg[0];
        for (int k = 1; k < 4; k++)
            if (c->head_deg[k] < hmin) hmin = c->head_deg[k];
        if (isfinite(f->hy) && isfinite(f->hp) && isfinite(hmin)) rh = norm_r(f->hy, f->hp, c->head_deg, &uh, &vh);
        double rd = -1.0;
        if (c->down_fused && isfinite(f->down_deg)) rd = (f->down_deg > 0.0 ? f->down_deg : 0.0) / c->down_fused_deg;
        if ((rg >= 0 || rh >= 0) && f->no_credit && !(rg > lv || rh > lv || rd > lv)) {
            /* on the road by the head alone on a clipped, gaze-less frame: unknown (no on-road credit) */
        } else if (rg >= 0 || rh >= 0) {
            state = (rg > lv || rh > lv || rd > lv) ? 1 : 0;
            double u = rg >= rh ? ug : uh, v = rg >= rh ? vg : vh;
            if (rd > lv && rd >= (rg > rh ? rg : rh)) {
                u = 0.0;    /* the fused down channel leads: straight down */
                v = -rd;
            }
            if (u != 0.0 || v != 0.0) d->last_dir = zone_of(d, u, v);
            u_dir = u;
            if (state) {
                zone = zone_of(d, u, v);
                d->last_zone = zone;
                if (use_curve) {
                    t_lim = INFINITY;
                    if (rg > lv) {
                        double x = dec_channel_limit_s(e, rg, ug, vg, c->true_deg);
                        if (x < t_lim) t_lim = x;
                    }
                    if (rh > lv) {
                        double x = dec_channel_limit_s(e, rh, uh, vh, c->head_deg);
                        if (x < t_lim) t_lim = x;
                    }
                    if (rd > lv) {
                        double x = curve(c, f->down_deg, c->curve_down_near_deg, c->curve_down_near_s, c->curve_down_far_deg, c->curve_down_far_s);
                        if (x < t_lim) t_lim = x;
                    }
                }
                if (has_vmin) vats_ok = rg >= c->vats_min_r || rh > lv || rd > lv || zone == DMS_ZONE_DOWN;
            }
            d->last_face_off = (uint8_t)state;
            d->last_u = u;
        }
    } else if (f->calibrated && f->data == RT_DATA_FACE_LOST && (f->lost_off || (latch && d->away))) {
        state = 1;
        if (f->lost_off && latch && !d->away) {
            d->away = 1;
            d->away_on = 0.0;
        }
        zone = (d->last_face_off && d->last_zone != DMS_ZONE_NONE) ? d->last_zone : d->last_dir;
        if (zone == DMS_ZONE_NONE) zone = DMS_ZONE_DOWN;
        u_dir = d->last_u;
        t_lim = c->curve_lost_s;
    }
    {
        double dt_any = 0.0;
        if (d->has_t_any) {
            dt_any = t - d->t_any;
            if (dt_any < 0.0) dt_any = 0.0;
            if (dt_any > c->gap_reset_s) dt_any = c->gap_reset_s;
        }
        d->t_any = t;
        d->has_t_any = 1;
        if (latch && d->away) {
            if (state == 0) {
                d->away_on += dt_any;
            } else {
                d->away_on -= c->away_leak * dt_any;
                if (d->away_on < 0.0) d->away_on = 0.0;
            }
            if (d->away_on >= c->tolerance_s - EPS_T) {
                if (gated)
                    d->away = 0;
                else
                    end_glance(e, (d->has_on_since && !d->prev_off) ? d->on_since : t, o);
            }
        }
    }
    if (state < 0 && latch && d->away && f->calibrated && f->data == RT_DATA_FACE) {
        /* a face frame with no usable state inside a turn-away glance is still away */
        state = 1;
        zone = d->last_zone != DMS_ZONE_NONE ? d->last_zone : d->last_dir;
        if (zone == DMS_ZONE_NONE) zone = DMS_ZONE_DOWN;
        u_dir = d->last_u;
        t_lim = c->curve_lost_s;
    }
    o->offroad = state;
    if (state == 1)
        d->frame_T = use_curve ? t_lim + speed_add(c, f->speed_kmh) : limit_s(e, category(e, zone, u_dir), f->speed_kmh);
    else
        d->frame_T = NAN;
    if (state < 0) {
        if (d->has_t_prev) {
            d->t_unk = t;
            d->has_t_unk = 1;
        }
        if (gated) gate_clear(e, t, o);
        fill(e, o, f->speed_kmh);
        return;
    }
    int cat = state ? category(e, zone, u_dir) : DMS_CAT_NONE;
    o->zone = zone;
    o->category = cat;
    d->off = (uint8_t)state;
    int has_tp = d->has_t_prev;
    double tp = d->t_prev;
    int cont = has_tp && !d->has_t_unk;
    int has_ref = d->has_t_unk || has_tp;
    double t_ref = d->has_t_unk ? d->t_unk : tp;
    double t_lo = !has_ref ? t : 0.5 * (t_ref + t);
    d->has_t_unk = 0;
    if (state) {
        double seg0 = (cont && d->prev_off) ? tp : t_lo;
        double seg = t - seg0;
        if (!d->has_glance_on) {
            d->glance_on = seg0;
            d->has_glance_on = 1;
            d->has_count_from = 0;
            d->glance_I = 0.0;
            d->glance_zone = zone;
        }
        d->glance_I += seg / d->frame_T;
        d->has_on_since = 0;
        int vats_cat = c->vats && (c->vats_include_mirror || cat == DMS_CAT_CABIN);
        if (vats_ok) {
            /* a VATS stretch that begins inside a running glance starts half-way after its last non-counting frame */
            double v0 = (cont && d->prev_off && !d->prev_vats) ? 0.5 * (tp + t) : seg0;
            if (vats_cat && t > v0) vats_push(e, v0, t);
        } else if (cont && d->prev_off && d->prev_vats && c->vats && (c->vats_include_mirror || d->prev_cat == DMS_CAT_CABIN)) {
            vats_push(e, tp, 0.5 * (tp + t));   /* the counting stretch ends half-way */
        }
    } else {
        if (cont && d->prev_off && d->prev_vats && d->has_glance_on && t_lo > tp)
            if (c->vats && (c->vats_include_mirror || d->prev_cat == DMS_CAT_CABIN)) vats_push(e, tp, t_lo);
        if (d->prev_off || !d->has_on_since) {
            d->on_since = t_lo;
            d->has_on_since = 1;
        }
        if (d->has_glance_on && t - d->on_since >= c->tolerance_s - EPS_T) end_glance(e, d->on_since, o);
    }
    if (gated) {
        gate_clear(e, t, o);
    } else {
        if (c->single && d->has_glance_on && !d->glance_alert && d->glance_I >= 1.0 - 1e-9) {
            d->glance_alert = 1;
            double g0 = d->glance_on;
            if (d->has_count_from && d->glance_count_from > g0) g0 = d->glance_count_from;
            dev_event(o, DE_START_LONG, DMS_ZONE_NONE, t, g0, t - g0);
        }
        if (c->vats) {
            while (d->v_n && d->v_b[d->v_head] <= t - c->vats_window_s) {
                d->v_head = (d->v_head + 1) % DMS_CAP_VATS_IV;
                d->v_n--;
            }
            double acc = 0.0;
            for (int k = 0; k < d->v_n; k++) {
                int q = (d->v_head + k) % DMS_CAP_VATS_IV;
                double a = d->v_a[q], lo = t - c->vats_window_s;
                double mx = a >= lo ? a : lo;
                acc = (k == 0) ? (d->v_b[q] - mx) : acc + (d->v_b[q] - mx);
            }
            o->vats_s = acc;
            if (!d->vats_alert && acc >= c->vats_limit_s - 1e-9) {
                d->vats_alert = 1;
                d->vats_on = t;
                d->has_vats_on = 1;
                dev_event(o, DE_START_VATS, DMS_ZONE_NONE, t, t - c->vats_window_s, acc);
            } else if (d->vats_alert && acc < c->vats_limit_s - c->vats_clear_margin_s && !state && d->has_on_since &&
                       t - d->on_since >= c->vats_clear_onroad_s - EPS_T) {
                d->vats_alert = 0;
                dev_event(o, DE_END_VATS, DMS_ZONE_NONE, t, d->vats_on, acc);
            }
        }
    }
    d->t_prev = t;
    d->has_t_prev = 1;
    d->prev_off = (uint8_t)state;
    d->prev_vats = (uint8_t)(state && vats_ok);
    d->prev_cat = cat;
    fill(e, o, f->speed_kmh);
}
