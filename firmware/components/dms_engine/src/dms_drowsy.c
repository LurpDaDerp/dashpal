/* Drowsiness from eye openness (dms/drowsy.py): closure episodes with microsleep / sleep / unresponsive timers and the
 * look-down, head-down, head-drop and non-frontal suspension, blinks, blink rate, PERCLOS. The timers are armed only while
 * the open level's window holds ceil(arm_level_s / sample_dt_s) + 1 samples; a face after relearn_gap_s without one re-learns
 * the level. */
#include "dms_internal.h"

static const dms_cfg_drowsy_t *DR(const dms_engine_t *e) { return &e->c.drowsy; }

/* ---- the head-drop cue (dms HeadDrop) */
static void hd_clear(drowsy_t *d)
{
    d->hd_head = d->hd_n = 0;
    d->hd_t_due = -INFINITY;
}

static void hd_reset(drowsy_t *d)
{
    hd_clear(d);
    d->hd_run = 0;
    d->hd_ref = d->hd_t_run = d->hd_t_last = NAN;
}

void dr_reset_head(dms_engine_t *e) { hd_reset(&e->dr); }

/* median of the samples taken in [t - hist_s, t - lag_s] (NaN with fewer than min_samples) */
static double hd_reference(const dms_engine_t *e, double t)
{
    const drowsy_t *d = &e->dr;
    const dms_cfg_drowsy_t *c = DR(e);
    double v[DMS_CAP_HEAD_DROP];
    int n = 0;
    for (int k = 0; k < d->hd_n; k++) {
        int q = (d->hd_head + k) % DMS_CAP_HEAD_DROP;
        double ts = d->hd_t[q];
        if (ts >= t - c->head_drop_hist_s - 1e-9 && ts <= t - c->head_drop_lag_s + 1e-9) {
            double x = d->hd_v[q];
            int i = n++;
            while (i > 0 && v[i - 1] > x) {
                v[i] = v[i - 1];
                i--;
            }
            v[i] = x;
        }
    }
    if (n < c->head_drop_min_samples) return NAN;
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* one frame: hp = raw head pitch (NaN none); eligible = no closure episode open, or a young one. Returns the run state. */
static int hd_step(dms_engine_t *e, double t, double hp, int eligible)
{
    drowsy_t *d = &e->dr;
    const dms_cfg_drowsy_t *c = DR(e);
    if (!isfinite(c->head_drop_deg)) return 0;
    while (d->hd_n && d->hd_t[d->hd_head] < t - c->head_drop_hist_s - 1e-9) {
        d->hd_head = (d->hd_head + 1) % DMS_CAP_HEAD_DROP;
        d->hd_n--;
    }
    if (d->hd_run && ((isfinite(d->hd_t_last) && t - d->hd_t_last > c->head_drop_hist_s + 1e-9) ||
                      t - d->hd_t_run >= c->head_drop_max_s - 1e-9))
        d->hd_run = 0;
    if (isfinite(hp)) {
        if (d->hd_run && hp >= d->hd_ref - c->head_drop_exit_deg) d->hd_run = 0;
        if (!d->hd_run && eligible) {
            double ref = hd_reference(e, t);
            if (isfinite(ref) && ref - hp >= c->head_drop_deg - 1e-9) {
                d->hd_run = 1;
                d->hd_ref = ref;
                d->hd_t_run = t;
            }
        }
        if (t >= d->hd_t_due - 1e-9) {
            if (d->hd_n >= DMS_CAP_HEAD_DROP) {
                d->hd_head = (d->hd_head + 1) % DMS_CAP_HEAD_DROP;
                d->hd_n--;
                ring_overflow(e);
            }
            int q = (d->hd_head + d->hd_n) % DMS_CAP_HEAD_DROP;
            d->hd_t[q] = t;
            d->hd_v[q] = hp;
            d->hd_n++;
            double nxt = d->hd_t_due + c->head_drop_sample_s;
            d->hd_t_due = nxt > t + 1e-9 ? nxt : t + c->head_drop_sample_s;
        }
        d->hd_t_last = t;
    }
    return d->hd_run;
}

void dr_reset(dms_engine_t *e)
{
    drowsy_t *d = &e->dr;
    memset(d, 0, sizeof *d);
    d->q_t_last = d->q_t_due = -INFINITY;
    d->onset = d->t_prev = d->prev_closed_t = d->t_first = d->last_t_ep = d->t_face = NAN;
    hd_reset(d);
}

/* ---- running quantile of the open level */
static void q_add(dms_engine_t *e, double t, double v)
{
    drowsy_t *d = &e->dr;
    const dms_cfg_drowsy_t *c = DR(e);
    /* drowsy.sample_grid: due on a sample_dt_s grid; off (the reference): sample_dt_s since the last sample */
    int due = c->sample_grid ? (t >= d->q_t_due - 1e-9) : (t - d->q_t_last >= c->sample_dt_s - 1e-9);
    if (isfinite(v) && due) {
        if (d->q_n >= DMS_CAP_DROWSY_LEVEL) {
            /* drop the oldest (never expected with the generated capacity) */
            double old = d->q_v[d->q_head];
            int i = 0;
            while (i < d->q_n && d->q_sorted[i] != old) i++;
            if (i < d->q_n) memmove(&d->q_sorted[i], &d->q_sorted[i + 1], (size_t)(d->q_n - i - 1) * sizeof(double));
            d->q_head = (d->q_head + 1) % DMS_CAP_DROWSY_LEVEL;
            d->q_n--;
            ring_overflow(e);
        }
        int q = (d->q_head + d->q_n) % DMS_CAP_DROWSY_LEVEL;
        d->q_t[q] = t;
        d->q_v[q] = v;
        int i = d->q_n;
        while (i > 0 && d->q_sorted[i - 1] > v) {
            d->q_sorted[i] = d->q_sorted[i - 1];
            i--;
        }
        d->q_sorted[i] = v;
        d->q_n++;
        d->q_t_last = t;
        double nxt = d->q_t_due + c->sample_dt_s;
        d->q_t_due = nxt > t + 1e-9 ? nxt : t + c->sample_dt_s;
    }
    while (d->q_n && d->q_t[d->q_head] < t - c->window_s) {
        double old = d->q_v[d->q_head];
        int lo = 0, hi = d->q_n;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (d->q_sorted[mid] < old)
                lo = mid + 1;
            else
                hi = mid;
        }
        memmove(&d->q_sorted[lo], &d->q_sorted[lo + 1], (size_t)(d->q_n - lo - 1) * sizeof(double));
        d->q_head = (d->q_head + 1) % DMS_CAP_DROWSY_LEVEL;
        d->q_n--;
    }
}

static double q_value(const dms_engine_t *e)
{
    const drowsy_t *d = &e->dr;
    if (d->q_n < DR(e)->min_samples) return NAN;
    return g_quantile_sorted(d->q_sorted, d->q_n, DR(e)->q);
}

double dr_z_of(const dms_engine_t *e, double r)
{
    double lev = q_value(e);
    return (isfinite(r) && isfinite(lev) && lev > 0) ? 1.0 - r / lev : NAN;
}

/* closure alerts armed: the open level's window holds enough samples (always, when arming is off) */
static int armed(const dms_engine_t *e)
{
    double arm = DR(e)->arm_level_s;
    if (!isfinite(arm)) return 1;
    /* samples spanning arm_level_s: ceil(arm_level_s / sample_dt_s) intervals, one more sample than intervals */
    return e->dr.q_n >= (int)ceil(arm / DR(e)->sample_dt_s - 1e-9) + 1;
}

/* ---- episodes */
static double thr(const dms_engine_t *e, int k)
{
    const dms_cfg_drowsy_t *c = DR(e);
    return k == 0 ? c->microsleep_s : k == 1 ? c->sleep_s : c->unresponsive_s;
}

static double timer_s(const dms_engine_t *e, int k, double wall, double counted)
{
    return (k == 2 && !DR(e)->unresponsive_suspended) ? wall : counted;
}

static void dr_event(dr_out_t *o, int kind, double t, double on, double dur)
{
    if (o->n_ev >= 8) {
        o->ev_lost++;
        return;
    }
    {
        o->ev_kind[o->n_ev] = kind;
        o->ev_t[o->n_ev] = t;
        o->ev_on[o->n_ev] = on;
        o->ev_d[o->n_ev] = dur;
        o->n_ev++;
    }
}

static void end_episode(dms_engine_t *e, double t_end, dr_out_t *o, int kind)
{
    drowsy_t *d = &e->dr;
    const dms_cfg_drowsy_t *c = DR(e);
    double dur = t_end - d->onset;
    double cnt = dur - d->susp_s;
    if (kind == DR_CLOSURE_END && cnt < c->microsleep_s && dur < c->microsleep_s) {
        dr_event(o, DR_BLINK, t_end, d->onset, dur);
        if (d->bl_n >= DMS_CAP_BLINKS) {
            d->bl_head = (d->bl_head + 1) % DMS_CAP_BLINKS;
            d->bl_n--;
            ring_overflow(e);
        }
        d->bl_t[(d->bl_head + d->bl_n) % DMS_CAP_BLINKS] = t_end;
        d->bl_n++;
    } else if (kind == DR_CLOSURE_END && armed(e)) {
        for (int k = 0; k < 3; k++) {
            double dd = timer_s(e, k, dur, cnt);
            if (dd >= thr(e, k) && !(d->flags & (1u << k))) {
                d->flags |= (uint8_t)(1u << k);
                dr_event(o, DR_MICROSLEEP + k, t_end, d->onset, dd);
            }
        }
    }
    dr_event(o, kind, t_end, d->onset, dur);
    /* a closure that was no look-down: the head pitch taken during it (a nod) is no reference for the next one */
    if (isfinite(c->head_drop_deg) && !d->ep_lookdown && dur > c->head_drop_young_s + 1e-9) hd_clear(d);
    d->closed = 0;
    d->onset = NAN;
    d->flags = 0;
    d->susp_s = 0.0;
    d->ep_lookdown = 0;
    d->ep_headdown = 0;
    d->last_t_ep = NAN;
}

/* ---- PERCLOS frames */
static void frame(dms_engine_t *e, double t, int use, double clo)
{
    drowsy_t *d = &e->dr;
    const dms_cfg_drowsy_t *c = DR(e);
    const int W = DMS_CAP_PERCLOS_WINDOWS;
    if (d->has_pending) {
        double tf = d->pend_t, dt = t - tf;
        dt = dt > 0.0 ? dt : 0.0;
        dt = dt < c->max_frame_dt_s ? dt : c->max_frame_dt_s;
        int u0 = d->pend_use;
        double c0 = d->pend_c;
        /* the slot to write must not be held by any window */
        for (int w = 0; w < W; w++) {
            while (d->p_total - d->w_first[w] >= DMS_CAP_PERCLOS) {
                int q = (int)(d->w_first[w] % DMS_CAP_PERCLOS);
                if (d->p_use[q]) {
                    d->w_use[w] -= d->p_dt[q];
                    d->w_clo[w] -= d->p_dt[q] * d->p_c[q];
                }
                d->w_first[w]++;
                ring_overflow(e);
            }
        }
        int q = (int)(d->p_total % DMS_CAP_PERCLOS);
        d->p_tf[q] = tf;
        d->p_dt[q] = dt;
        d->p_use[q] = (uint8_t)u0;
        d->p_c[q] = c0;
        d->p_total++;
        if (u0)
            for (int w = 0; w < W; w++) {
                d->w_use[w] += dt;
                d->w_clo[w] += dt * c0;
            }
    }
    for (int w = 0; w < W; w++) {
        double win = c->perclos_windows_s[w];
        while (d->w_first[w] < d->p_total) {
            int q = (int)(d->w_first[w] % DMS_CAP_PERCLOS);
            if (!(d->p_tf[q] < t - win)) break;
            if (d->p_use[q]) {
                d->w_use[w] -= d->p_dt[q];
                d->w_clo[w] -= d->p_dt[q] * d->p_c[q];
            }
            d->w_first[w]++;
        }
    }
    d->has_pending = 1;
    d->pend_t = t;
    d->pend_use = (uint8_t)use;
    d->pend_c = clo;
}

static void perclos(const dms_engine_t *e, double *out)
{
    const drowsy_t *d = &e->dr;
    const dms_cfg_drowsy_t *c = DR(e);
    for (int w = 0; w < DMS_CAP_PERCLOS_WINDOWS; w++)
        out[w] = d->w_use[w] >= c->min_usable_frac * c->perclos_windows_s[w] ? d->w_clo[w] / d->w_use[w] : NAN;
}

void dr_relearn(dms_engine_t *e, dr_out_t *o)
{
    drowsy_t *d = &e->dr;
    dr_out_t scratch;
    if (!o) {
        memset(&scratch, 0, sizeof scratch);
        o = &scratch;
    }
    if (d->closed && isfinite(d->prev_closed_t)) end_episode(e, d->prev_closed_t, o, DR_CLOSURE_RESET);
    d->q_head = d->q_n = 0;
    d->q_t_last = d->q_t_due = -INFINITY;
    hd_reset(d);
}

void dr_step(dms_engine_t *e, double t, double r, int look_down, int head_down, int non_frontal, int face, double head_pitch,
             dr_out_t *o)
{
    drowsy_t *d = &e->dr;
    const dms_cfg_drowsy_t *c = DR(e);
    memset(o, 0, sizeof *o);
    o->z = NAN;
    o->level = NAN;
    o->blink_rate = NAN;
    int usable = isfinite(r);
    if (face) {
        double gap = c->relearn_gap_s;
        if (isfinite(gap) && isfinite(d->t_face) && t - d->t_face >= gap - 1e-9) dr_relearn(e, o);
        d->t_face = t;
    }
    while (d->bl_n && d->bl_t[d->bl_head] < t - c->rate_window_s) {
        d->bl_head = (d->bl_head + 1) % DMS_CAP_BLINKS;
        d->bl_n--;
    }
    if (!isfinite(d->t_first)) d->t_first = t;
    /* the head-drop cue: a run may start with no episode open or inside a young one (a later drop is a nod); a run that
     * starts while the episode is young makes it a look-down closure, suspended from its onset */
    int young = d->closed && t - d->onset <= c->head_drop_young_s + 1e-9;
    int hd_run = hd_step(e, t, head_pitch, !d->closed || young);
    if (hd_run && young && !d->ep_lookdown && c->suspend_look_down) {
        d->ep_lookdown = 1;
        double s = d->last_t_ep - d->onset;
        if (s > d->susp_s) d->susp_s = s;
    }
    /* dms DrowsyMonitor: the head-down suspension only for an episode that began with the head down (head_down_onset_only);
     * a gap without eye data inside an episode is bridged up to bridge_s when the eyes are still closed after it */
    int hd_ok = !c->head_down_onset_only || !d->closed || d->ep_headdown;
    int susp_now = (c->suspend_head_down && head_down && hd_ok) || (c->suspend_non_frontal && non_frontal);
    double bridge = (isfinite(c->gap_bridge_s) && c->gap_bridge_s > c->gap_reset_s) ? c->gap_bridge_s : c->gap_reset_s;
    if (!usable) {
        if (d->closed && isfinite(d->prev_closed_t) && t - d->prev_closed_t > bridge) end_episode(e, d->prev_closed_t, o, DR_CLOSURE_RESET);
        frame(e, t, 0, 0.0);
        q_add(e, t, NAN);   /* ages the window only (the level is unchanged), so 'armed' is current */
        o->armed = (uint8_t)armed(e);
        o->lookdown_closure = d->closed && d->ep_lookdown;
        o->closed = d->closed;
        perclos(e, o->perclos);
        return;
    }
    q_add(e, t, r);
    double lev = q_value(e);
    int arm = armed(e);
    double z = (isfinite(lev) && lev > 0) ? 1.0 - r / lev : NAN;
    if (isfinite(z)) {
        if (d->closed && isfinite(d->prev_closed_t) && t - d->prev_closed_t > c->gap_reset_s) {
            if (t - d->prev_closed_t > bridge || z < c->close_off) end_episode(e, d->prev_closed_t, o, DR_CLOSURE_RESET);
        }
        if (!d->closed && z >= c->close_on) {
            double tp = (isfinite(d->t_prev) && t - d->t_prev <= c->gap_reset_s) ? d->t_prev : t;
            d->closed = 1;
            d->onset = 0.5 * (tp + t);
            d->susp_s = 0.0;
            d->last_t_ep = d->onset;
            d->ep_lookdown = (uint8_t)(c->suspend_look_down && (look_down || hd_run));
            d->ep_headdown = (uint8_t)(head_down ? 1 : 0);
        } else if (d->closed && z < c->close_off) {
            end_episode(e, 0.5 * (d->prev_closed_t + t), o, DR_CLOSURE_END);
        }
        if (d->closed) {
            if (d->ep_lookdown || susp_now) {
                double a = t - d->last_t_ep;
                d->susp_s += a > 0.0 ? a : 0.0;
            }
            d->last_t_ep = t;
            d->prev_closed_t = t;
            double cnt = (t - d->onset) - d->susp_s, wall = t - d->onset;
            for (int k = 0; k < 3; k++) {
                double dd = timer_s(e, k, wall, cnt);
                if (arm && dd >= thr(e, k) && !(d->flags & (1u << k))) {
                    d->flags |= (uint8_t)(1u << k);
                    dr_event(o, DR_MICROSLEEP + k, t, d->onset, dd);
                }
            }
        }
        d->t_prev = t;
    }
    int pose_excluded = c->perclos_skip_suspended && (susp_now || (d->closed && d->ep_lookdown));
    frame(e, t, isfinite(z) && !pose_excluded, (isfinite(z) && z >= c->perclos_z) ? 1.0 : 0.0);
    o->z = z;
    o->closed = d->closed;
    o->armed = (uint8_t)arm;
    o->level = lev;
    o->lookdown_closure = d->closed && d->ep_lookdown;
    o->counted_s = d->closed ? (t - d->onset) - d->susp_s : 0.0;
    o->suspended = d->closed && (d->ep_lookdown || susp_now);
    double span = t - d->t_first;
    span = c->rate_window_s < span ? c->rate_window_s : span;
    o->blink_rate = span >= c->min_usable_frac * c->rate_window_s ? (double)d->bl_n / span * 60.0 : NAN;
    perclos(e, o->perclos);
}
