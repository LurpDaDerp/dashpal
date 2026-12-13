/* Runtime (dms/runtime.py): validity ladder, face-lost rule with the hand-over-lens guard, fused off-road signal and
 * roll-compensated driver axes; the gaze centre from the calibrator; the head-pose calibration fallback. */
#include "dms_internal.h"

#define EPS_T 1e-6



static const dms_cfg_runtime_t *RC(const dms_engine_t *e) { return &e->c.runtime; }

static void rt_event(runtime_t *r, int kind, double t, double on, double d)
{
    if (r->n_ev >= 6) {
        r->ev_lost++;
        return;
    }
    {
        r->ev_kind[r->n_ev] = kind;
        r->ev_t[r->n_ev] = t;
        r->ev_on[r->n_ev] = on;
        r->ev_d[r->n_ev] = d;
        r->n_ev++;
    }
}

void rt_reset(dms_engine_t *e)
{
    runtime_t *r = &e->rt;
    /* Zero every runtime field except the two calibrators, then reset the calibrators in place (calib_reset keeps their
     * pool slots and per-calibrator configuration). Copying a calib_t (about 125 KB) to the stack would overflow any
     * ESP32-S3 task stack, so nothing here takes more than a few bytes of stack. */
    memset(r, 0, offsetof(runtime_t, cal));
    memset((char *)r + offsetof(runtime_t, cal) + sizeof r->cal, 0,
           offsetof(runtime_t, hcal) - (offsetof(runtime_t, cal) + sizeof r->cal));
    memset((char *)r + offsetof(runtime_t, hcal) + sizeof r->hcal, 0,
           sizeof *r - (offsetof(runtime_t, hcal) + sizeof r->hcal));
    r->t_update = r->t_sample = r->t_due = -INFINITY;
    calib_reset(e, &r->cal);
    calib_reset(e, &r->hcal);
}

static void head_fwd(const double *R, double *h)
{
    h[0] = -R[2];
    h[1] = -R[5];
    h[2] = -R[8];
}

/* numpy nanquantile of one lid column */
static double lid_quantile(dms_engine_t *e, int eye, double q)
{
    runtime_t *r = &e->rt;
    double *v = e->sc_v;
    int m = 0;
    for (int a = 0; a < r->l_n; a++) {
        double x = r->l_v[(r->l_head + a) % DMS_CAP_RT_BUF][eye];
        if (!isnan(x)) v[m++] = x;
    }
    if (m == 0) return NAN;
    g_sort(v, m);
    return g_quantile_sorted(v, m, q);
}

static void rt_estimate(dms_engine_t *e, double t)
{
    runtime_t *r = &e->rt;
    const dms_cfg_runtime_t *c = RC(e);
    static const double DOWN[3] = {0.0, 1.0, 0.0};
    /* the runtime's own gaze median is overwritten by the calibrator's centre whenever the calibrator has one (dms computes
     * it anyway; it cannot change any output then, so it is skipped) */
    double *P = e->hist_pool[DMS_CAP_HIST_SLOTS - 1];      /* scratch slot: 14400 doubles >= 3 x DMS_CAP_RT_BUF */
    if (!r->cal.has_centre) {
        for (int a = 0; a < r->b_n; a++) {
            const double *g = r->b_g[(r->b_head + a) % DMS_CAP_RT_BUF];
            P[3 * a] = g[0];
            P[3 * a + 1] = g[1];
            P[3 * a + 2] = g[2];
        }
        double own[3];
        g_smedian(P, r->b_n, 3, r->has_centre ? r->centre : NULL, own);
        memcpy(r->centre, own, sizeof own);
        r->has_centre = 1;
        g_q_of(r->centre, r->Qc, 1);
    }
    if (r->h_n && !r->head_fb) {
        /* spherical median of the head-forward samples, in ring order */
        for (int a = 0; a < r->h_n; a++) {
            const double *g = r->h_g[(r->h_head + a) % DMS_CAP_RT_BUF];
            P[3 * a] = g[0];
            P[3 * a + 1] = g[1];
            P[3 * a + 2] = g[2];
        }
        double hc[3];
        g_smedian(P, r->h_n, 3, r->has_hcentre ? r->hcentre : NULL, hc);
        memcpy(r->hcentre, hc, sizeof hc);
        r->has_hcentre = 1;
        g_q_of(r->hcentre, r->Qh, 1);
        double M[9] = {0};
        for (int a = 0; a < r->h_n; a++) {
            const double *R = r->h_R[(r->h_head + a) % DMS_CAP_RT_BUF];
            for (int k = 0; k < 9; k++) M[k] += R[k];
        }
        for (int k = 0; k < 9; k++) M[k] /= (double)r->h_n;
        OPS(OP_MEANROT, r->h_n);
        g_mean_rotation(M, r->R_rest);
        r->has_R_rest = 1;
        double dn[3];
        g_mv(r->R_rest, DOWN, dn);
        r->phi_g = g_roll_of(r->Qc, dn);
        r->phi_h = g_roll_of(r->Qh, dn);
    }
    if (r->l_n >= c->lid_min_samples) {
        r->lid_level[0] = lid_quantile(e, 0, c->lid_q);
        r->lid_level[1] = lid_quantile(e, 1, c->lid_q);
        r->has_lid_level = 1;
    }
    r->t_update = t;
    if (r->cal.has_centre) {
        memcpy(r->centre, r->cal.centre, sizeof r->centre);
        r->has_centre = 1;
        g_q_of(r->centre, r->Qc, 1);
        if (r->has_R_rest) {
            double dn[3];
            g_mv(r->R_rest, DOWN, dn);
            r->phi_g = g_roll_of(r->Qc, dn);
        }
    }
}

static void ring_push3(dms_engine_t *e, int *head, int *n, int cap, double *ts, double (*vs)[3], double t, const double *v)
{
    if (*n >= cap) {
        *head = (*head + 1) % cap;
        (*n)--;
        ring_overflow(e);
    }
    int q = (*head + *n) % cap;
    ts[q] = t;
    vs[q][0] = v[0];
    vs[q][1] = v[1];
    vs[q][2] = v[2];
    (*n)++;
}

static void rt_feed(dms_engine_t *e, double t, const double *g, const double *R, const double *lid2)
{
    runtime_t *r = &e->rt;
    const dms_cfg_runtime_t *c = RC(e);
    double hv[3];
    if (R) head_fwd(R, hv);
    calib_step(e, &r->cal, t, g, R ? hv : NULL, r->has_ray ? r->ray : NULL, 1);
    double gate = isnan(c->centre_gate_deg) ? c->threshold_deg : c->centre_gate_deg;
    /* runtime.sample_grid: samples due on a sample_dt_s grid (restarted at the frame after a gap of a whole period or more);
     * off (the reference): sample_dt_s since the last sample */
    int due = c->sample_grid ? (t >= r->t_due - EPS_T) : (t - r->t_sample >= c->sample_dt_s - EPS_T);
    if (g && due && (!r->calibrated || !r->has_centre || g_ang_deg(g, r->centre) <= gate)) {
        ring_push3(e, &r->b_head, &r->b_n, DMS_CAP_RT_BUF, r->b_t, r->b_g, t, g);
        r->t_sample = t;
        {
            double nxt = r->t_due + c->sample_dt_s;
            r->t_due = nxt > t + EPS_T ? nxt : t + c->sample_dt_s;
        }
        if (R) {
            ring_push3(e, &r->h_head, &r->h_n, DMS_CAP_RT_BUF, r->h_t, r->h_g, t, hv);
            int q = (r->h_head + r->h_n - 1) % DMS_CAP_RT_BUF;
            memcpy(r->h_R[q], R, 9 * sizeof(double));
        }
        if (lid2) {
            if (r->l_n >= DMS_CAP_RT_BUF) {
                r->l_head = (r->l_head + 1) % DMS_CAP_RT_BUF;
                r->l_n--;
                ring_overflow(e);
            }
            int q = (r->l_head + r->l_n) % DMS_CAP_RT_BUF;
            r->l_t[q] = t;
            r->l_v[q][0] = lid2[0];
            r->l_v[q][1] = lid2[1];
            r->l_n++;
        }
    }
    while (r->b_n && r->b_t[r->b_head] < t - c->window_s) {
        r->b_head = (r->b_head + 1) % DMS_CAP_RT_BUF;
        r->b_n--;
    }
    while (r->h_n && r->h_t[r->h_head] < t - c->window_s) {
        r->h_head = (r->h_head + 1) % DMS_CAP_RT_BUF;
        r->h_n--;
    }
    while (r->l_n && r->l_t[r->l_head] < t - c->window_s) {
        r->l_head = (r->l_head + 1) % DMS_CAP_RT_BUF;
        r->l_n--;
    }
    if (r->b_n && t - r->t_update >= c->update_dt_s - EPS_T) rt_estimate(e, t);
}

/* ---- head-pose fallback */
static void rt_feed_head(dms_engine_t *e, double t, const double *R)
{
    runtime_t *r = &e->rt;
    if (!RC(e)->head_fallback || (r->calibrated && !r->head_fb) || !R) return;
    double h[3];
    head_fwd(R, h);
    calib_step(e, &r->hcal, t, h, h, r->has_ray ? r->ray : NULL, 1);
    if (r->hcal.t_sample == t) {
        if (r->has_fb_Rt) {
            double dt = t - r->fb_Rt;
            double f = exp(-(dt > 0.0 ? dt : 0.0) / e->c.calibration.tau_s);
            for (int k = 0; k < 9; k++) r->fb_Rs[k] = r->fb_Rs[k] * f;
            r->fb_Rm *= f;
        }
        r->fb_Rt = t;
        r->has_fb_Rt = 1;
        for (int k = 0; k < 9; k++) r->fb_Rs[k] = r->fb_Rs[k] + R[k];
        r->fb_Rm += 1.0;
    }
}

static void rt_fb_head_centre(dms_engine_t *e)
{
    runtime_t *r = &e->rt;
    static const double DOWN[3] = {0.0, 1.0, 0.0};
    memcpy(r->hcentre, r->hcal.centre, sizeof r->hcentre);
    r->has_hcentre = 1;
    g_q_of(r->hcentre, r->Qh, 1);
    if (r->fb_Rm > 0) {
        double M[9], Rm[9], dn[3];
        for (int k = 0; k < 9; k++) M[k] = (r->fb_Rs[k] / r->fb_Rm) / 1.0;
        g_mean_rotation(M, Rm);
        g_mv(Rm, DOWN, dn);
        r->phi_h = g_roll_of(r->Qh, dn);
    }
}

/* enough readable-eye data for the normal calibration (dms Runtime._eyes_ready): one sample in the window, and with the head
 * fallback on, startup_s of readable-eye face time in the gaze calibrator */
static int rt_eyes_ready(const dms_engine_t *e)
{
    const runtime_t *r = &e->rt;
    const dms_cfg_runtime_t *c = RC(e);
    if (r->b_n == 0) return 0;
    return !c->head_fallback || r->cal.face_s >= c->startup_s - EPS_T;
}

static void rt_fallback(dms_engine_t *e, double t)
{
    runtime_t *r = &e->rt;
    const dms_cfg_runtime_t *c = RC(e);
    if (!c->head_fallback) return;
    if (!r->calibrated) {
        if (r->data_time >= c->startup_s - EPS_T && !rt_eyes_ready(e) && r->hcal.calibrated && r->hcal.has_centre) {
            r->calibrated = 1;
            r->head_fb = 1;
            r->fb_face0 = r->cal.face_s;
            rt_fb_head_centre(e);
            rt_event(r, RE_CALIBRATED_HEAD, t, t, r->data_time);
        }
        return;
    }
    if (!r->head_fb) return;
    /* hand-over: readable-eye face time (decayed with tau_s, or in all) and the head on the gaze samples agrees with the
     * head-only centre (dms Runtime._fallback, _head_agrees) */
    double face_s = c->head_fallback_handover_recent ? calib_recent_face_s(e, &r->cal, t) : r->cal.face_s;
    int agrees = 1;
    if (c->head_fallback_handover_agree) {
        double hd[3];
        agrees = dv_dir_pub(&r->cal.head_L, hd) && r->has_hcentre &&
                 g_ang_deg(hd, r->hcentre) <= c->degraded_thr_deg - c->head_hysteresis_deg + 1e-9;
    }
    if (face_s >= c->head_fallback_handover_s - EPS_T && r->cal.has_centre && agrees) {
        r->head_fb = 0;
        rt_estimate(e, t);
        rt_event(r, RE_HEAD_FB_END, t, t, r->cal.face_s - r->fb_face0);
    } else if (r->hcal.t_update == t && r->hcal.has_centre) {
        rt_fb_head_centre(e);
    }
}

/* ---- run endings */
static void end_off(runtime_t *r) { r->has_off_on = 0; }

static void end_lost(runtime_t *r, double t)
{
    if (r->lost_alert) rt_event(r, RE_FACE_LOST_END, t, r->lost_on, t - r->lost_on);
    r->has_lost_on = 0;
    r->lost_alert = 0;
    r->lost_off = r->lost_done = 0;
    r->has_lost_tl = 0;
}

static void gap(dms_engine_t *e, double t)
{
    runtime_t *r = &e->rt;
    if (r->has_t_data && t - r->t_data > RC(e)->gap_reset_s) {
        end_off(r);
        end_lost(r, r->t_data);
        r->prev_has[0] = r->prev_has[1] = r->prev_has[2] = 0;
        r->has_prev_face = 0;
        r->m_n = 0;
    }
}

/* ---- face-lost rule */
static int motion_at_loss(dms_engine_t *e, double t1, double *rise, double *rate_out, double *m_l_out, double *ray_move_out,
                          double *head_move_out)
{
    runtime_t *r = &e->rt;
    const dms_cfg_runtime_t *c = RC(e);
    if (!r->has_t_face || r->m_n == 0 || t1 - r->t_face > c->lost_pre_s + EPS_T) return 0;
    double tf = r->t_face, tl = 0.5 * (tf + t1);
    int n = r->m_n;
    double T[DMS_CAP_MOTION] = {0}, M[DMS_CAP_MOTION] = {0};
    for (int a = 0; a < n; a++) {
        int q = (r->m_head + a) % DMS_CAP_MOTION;
        T[a] = r->m_t[q];
        M[a] = r->m_v[q];
    }
    uint8_t sel[DMS_CAP_MOTION];
    int ns = 0;
    for (int a = 0; a < n; a++) {
        sel[a] = T[a] >= tf - c->slope_win_s - EPS_T;
        ns += sel[a];
    }
    if (ns < 2) {
        for (int a = 0; a < n; a++) sel[a] = 0;
        for (int a = n - 2 < 0 ? 0 : n - 2; a < n; a++) sel[a] = 1;
        if (n < 2 || tf - T[n - 2] > 2.0 * c->slope_win_s + EPS_T)
            for (int a = 0; a < n; a++) sel[a] = 0;
        ns = 0;
        for (int a = 0; a < n; a++) ns += sel[a];
    }
    double rate = 0.0;
    if (ns >= 2) {
        double tt[DMS_CAP_MOTION], mm[DMS_CAP_MOTION], dt[DMS_CAP_MOTION], p[DMS_CAP_MOTION];
        int k = 0;
        for (int a = 0; a < n; a++)
            if (sel[a]) {
                tt[k] = T[a];
                mm[k] = M[a];
                k++;
            }
        double tmean = g_np_sum(tt, k) / k, mmean = g_np_sum(mm, k) / k;
        for (int a = 0; a < k; a++) dt[a] = tt[a] - tmean;
        for (int a = 0; a < k; a++) p[a] = dt[a] * dt[a];
        double den = g_np_sum(p, k);
        for (int a = 0; a < k; a++) p[a] = dt[a] * (mm[a] - mmean);
        rate = den > 0 ? g_np_sum(p, k) / den : 0.0;
    }
    double m_f = M[n - 1];
    double ex = t1 - tf < c->extrap_max_s ? t1 - tf : c->extrap_max_s;
    double m_l = m_f + (rate > 0.0 ? rate : 0.0) * ex;
    int any = 0, last = -1;
    double lo = m_f, hi = m_f;
    for (int a = 0; a < n; a++)
        if (T[a] >= tl - c->lost_pre_s - EPS_T) {
            if (!any || M[a] < lo) lo = M[a];
            if (!any || M[a] > hi) hi = M[a];
            any = 1;
            last = a;
        }
    if (!any) lo = hi = m_f;
    /* the camera-to-face ray's movement in the same window: the largest angle from the window's last ray */
    double ray_move = 0.0;
    if (last >= 0 && r->m_has_ray[(r->m_head + last) % DMS_CAP_MOTION]) {
        const double *rl = r->m_ray[(r->m_head + last) % DMS_CAP_MOTION];
        for (int a = 0; a < n; a++) {
            int q = (r->m_head + a) % DMS_CAP_MOTION;
            if (T[a] >= tl - c->lost_pre_s - EPS_T && r->m_has_ray[q]) {
                double x = g_ang_deg(r->m_ray[q], rl);
                if (x > ray_move) ray_move = x;
            }
        }
    }
    *rise = m_l - (lo < m_l ? lo : m_l);
    *rate_out = rate;
    *m_l_out = m_l;
    *ray_move_out = ray_move;
    *head_move_out = (hi > m_l ? hi : m_l) - (lo < m_l ? lo : m_l);
    return 1;
}

static int attribute_loss(dms_engine_t *e, double t1)
{
    runtime_t *r = &e->rt;
    const dms_cfg_runtime_t *c = RC(e);
    double rise = 0, rate = 0, m_l = 0, ray_move = 0, head_move = 0;
    int mo = motion_at_loss(e, t1, &rise, &rate, &m_l, &ray_move, &head_move);
    int ok;
    if (!isnan(c->lost_guard_deg) && !(mo && m_l >= c->lost_guard_deg - 1e-9))
        ok = 0;
    else if (r->has_off_on && c->lost_continue)
        ok = 1;
    else if (!mo)
        ok = 0;
    else if (!isnan(c->lost_far_deg) && m_l >= c->lost_far_deg - 1e-9)
        ok = 1;     /* the head was already past the head-zone boundary at the loss (extrapolated) */
    else
        ok = rise >= c->lost_motion_deg - 1e-9;
    /* the ray test (runtime.lost_ray_frac; NaN = off): no turn when the face moved in the picture as much as the head turned */
    if (ok && !isnan(c->lost_ray_frac) && mo) {
        double lim = c->lost_ray_frac * head_move;
        if (c->lost_ray_min_deg > lim) lim = c->lost_ray_min_deg;
        ok = ray_move <= lim + 1e-9;
    }
    return ok;
}

static double cross_t(double t0, double v0, double t1, double v1, double level)
{
    if (v1 == v0) return t1;
    double f = (level - v0) / (v1 - v0);
    f = f > 0.0 ? f : 0.0;
    f = f < 1.0 ? f : 1.0;
    return t0 + f * (t1 - t0);
}

/* detected: -1 none (no observation), 0 no face, 1 face. gaze, head_R, lid, eye_ok, resid, ray may be NULL. */
void rt_step(dms_engine_t *e, double t, int detected, const double *gaze, const double *head_R, const double *lid, const uint8_t *eye_ok,
             const double *resid, const double *ray, int learn, rt_out_t *o)
{
    runtime_t *r = &e->rt;
    const dms_cfg_runtime_t *c = RC(e);
    r->n_ev = r->ev_lost = 0;
    r->cal.n_ev = r->cal.ev_lost = 0;
    r->t_last = t;
    r->has_t_last = 1;
    int face = detected == 1;
    r->has_ray = 0;
    if (face && ray) {
        memcpy(r->ray, ray, sizeof r->ray);
        r->has_ray = 1;
    }
    gap(e, t);
    double g[3] = {NAN, NAN, NAN};
    int has_g = gaze != NULL;
    if (has_g) memcpy(g, gaze, sizeof g);
    int gfin = has_g && isfinite(g[0]) && isfinite(g[1]) && isfinite(g[2]);
    const double *R = NULL;
    if (head_R && face) {
        int fin = 1;
        for (int k = 0; k < 9; k++) fin &= isfinite(head_R[k]) ? 1 : 0;
        if (fin) R = head_R;
    }
    double lv[2];
    const double *lid2 = NULL;
    if (lid && face) {
        for (int k = 0; k < 2; k++) lv[k] = (isfinite(lid[k]) && lid[k] > 0) ? lid[k] : NAN;
        if (isfinite(lv[0]) || isfinite(lv[1])) lid2 = lv;
    }
    uint8_t eok[2] = {1, 1};
    if (eye_ok) {
        eok[0] = eye_ok[0];
        eok[1] = eye_ok[1];
    }
    double lre[2] = {NAN, NAN};
    if (lid2 && r->has_lid_level)
        for (int k = 0; k < 2; k++) lre[k] = lid2[k] / (r->lid_level[k] > 0 ? r->lid_level[k] : NAN);
    int level;
    if (!face)
        level = DMS_LEVEL_LOST;
    else if (resid && isfinite(*resid) && *resid > c->resid_max)
        level = DMS_LEVEL_LOST;
    else {
        int n_open = 0;
        if (gfin)
            for (int k = 0; k < 2; k++) n_open += (eok[k] && !(isfinite(lre[k]) && lre[k] < c->lid_closed_frac)) ? 1 : 0;
        level = n_open == 2 ? DMS_LEVEL_BOTH : n_open == 1 ? DMS_LEVEL_ONE : (R ? DMS_LEVEL_HEAD : DMS_LEVEL_LOST);
    }
    if (detected < 0) level = DMS_LEVEL_NONE;
    int gaze_ok = level == DMS_LEVEL_BOTH || (level == DMS_LEVEL_ONE && c->one_eye_policy == DMS_RUNTIME_ONE_EYE_POLICY_GAZE);
    int use_g = gaze_ok && !r->head_fb;
    double dy = NAN, dp = NAN, dt_ = NAN, hy = NAN, hp = NAN, ht = NAN;
    int data = detected < 0 ? RT_DATA_NONE
                            : ((level == DMS_LEVEL_BOTH || level == DMS_LEVEL_ONE || level == DMS_LEVEL_HEAD) ? RT_DATA_FACE : RT_DATA_FACE_LOST);
    if (data != RT_DATA_NONE) {
        if (data == RT_DATA_FACE) {
            if (gaze_ok) {
                double n = sqrt(g_dot(g, g));
                g[0] /= n;
                g[1] /= n;
                g[2] /= n;
            }
            end_lost(r, t);
            if (r->has_prev_face) r->data_time += t - r->prev_face;
            if (use_g && r->has_centre) {
                g_deviation(r->Qc, g, r->phi_g, &dy, &dp);
                dt_ = g_ang_deg(g, r->centre);
            }
            double h[3];
            if (R && r->has_hcentre) {
                head_fwd(R, h);
                g_deviation(r->Qh, h, r->phi_h, &hy, &hp);
                ht = g_ang_deg(h, r->hcentre);
            }
            if (r->calibrated) {
                int open_run = r->has_off_on;
                /* channels: 0 g, 1 d, 2 h */
                int ch_n = 0, ch_id[2];
                double ch_v[2], ch_en[2], ch_lv[2];
                if (use_g) {
                    ch_id[ch_n] = 0;
                    ch_v[ch_n] = dt_;
                    ch_en[ch_n] = c->threshold_deg;
                    ch_lv[ch_n] = c->threshold_deg - c->hysteresis_deg;
                    ch_n++;
                }
                if (!use_g && isfinite(ht)) {
                    ch_id[ch_n] = 1;
                    ch_v[ch_n] = ht;
                    ch_en[ch_n] = c->degraded_thr_deg;
                    ch_lv[ch_n] = c->degraded_thr_deg - c->head_hysteresis_deg;
                    ch_n++;
                } else if (isfinite(ht) && isfinite(c->head_thr_deg)) {
                    ch_id[ch_n] = 2;
                    ch_v[ch_n] = ht;
                    ch_en[ch_n] = c->head_thr_deg;
                    ch_lv[ch_n] = c->head_thr_deg - c->head_hysteresis_deg;
                    ch_n++;
                }
                int n_over = 0;
                double on_min = INFINITY;
                for (int k = 0; k < ch_n; k++) {
                    if (ch_v[k] > (open_run ? ch_lv[k] : ch_en[k])) {
                        n_over++;
                        if (!r->has_off_on) {
                            int id = ch_id[k];
                            double on = (r->prev_has[id] && r->prev_v[id] < ch_en[k]) ? cross_t(r->prev_t[id], r->prev_v[id], t, ch_v[k], ch_en[k]) : t;
                            if (on < on_min) on_min = on;
                        }
                    }
                }
                if (n_over) {
                    if (!r->has_off_on) {
                        r->off_on = on_min;
                        r->has_off_on = 1;
                    }
                } else if (open_run) {
                    end_off(r);
                }
                r->prev_has[0] = r->prev_has[1] = r->prev_has[2] = 0;
                for (int k = 0; k < ch_n; k++) {
                    r->prev_has[ch_id[k]] = 1;
                    r->prev_t[ch_id[k]] = t;
                    r->prev_v[ch_id[k]] = ch_v[k];
                }
            }
            if (learn) {
                rt_feed(e, t, gaze_ok ? g : NULL, gaze_ok ? R : NULL, gaze_ok ? lid2 : NULL);
                rt_feed_head(e, t, R);
            } else {
                calib_step(e, &r->cal, t, gaze_ok ? g : NULL, NULL, NULL, 0);   /* learning gate closed: the gap check's face note only */
            }
            if (!r->calibrated && r->data_time >= c->startup_s - EPS_T && rt_eyes_ready(e)) {
                r->calibrated = 1;
                rt_estimate(e, t);
                rt_event(r, RE_CALIBRATED, t, t, r->data_time);
            }
            rt_fallback(e, t);
            r->prev_face = t;
            r->has_prev_face = 1;
            double m = NAN;
            int has_m = 0;
            if (R) {
                m = ht;
                has_m = 1;
            } else if (!head_R && isfinite(dt_)) {
                m = dt_;
                has_m = 1;
            }
            if (!has_m || !isfinite(m)) {
                r->m_n = 0;
            } else {
                if (r->m_n >= DMS_CAP_MOTION) {
                    r->m_head = (r->m_head + 1) % DMS_CAP_MOTION;
                    r->m_n--;
                    ring_overflow(e);
                }
                int q = (r->m_head + r->m_n) % DMS_CAP_MOTION;
                r->m_t[q] = t;
                r->m_v[q] = m;
                r->m_has_ray[q] = r->has_ray;
                if (r->has_ray) memcpy(r->m_ray[q], r->ray, sizeof r->m_ray[q]);
                r->m_n++;
                while (r->m_n > 2 && r->m_t[(r->m_head + 1) % DMS_CAP_MOTION] < t - c->lost_pre_s - 1.0) {
                    r->m_head = (r->m_head + 1) % DMS_CAP_MOTION;
                    r->m_n--;
                }
            }
            r->t_face = t;
            r->has_t_face = 1;
        } else {
            if (!r->has_lost_on) {
                r->lost_on = t;
                r->has_lost_on = 1;
                if (r->calibrated && attribute_loss(e, t)) {
                    r->lost_off = 1;
                    double tf = r->t_face;
                    r->lost_tl = (r->has_t_face && t - tf <= c->lost_pre_s + EPS_T) ? 0.5 * (tf + t) : t;
                    r->has_lost_tl = 1;
                    if (!r->has_off_on) {
                        r->off_on = r->lost_tl;
                        r->has_off_on = 1;
                    }
                }
            }
            r->prev_has[0] = r->prev_has[1] = r->prev_has[2] = 0;
            r->has_prev_face = 0;
            r->m_n = 0;
            if (r->lost_off && t - r->lost_tl >= c->lost_max_s - EPS_T) {
                r->lost_off = 0;
                r->lost_done = 1;
                end_off(r);
            }
            if (!r->lost_off) end_off(r);
            if (!r->lost_alert && !r->lost_off) {
                double due = r->lost_done ? (r->lost_tl - r->lost_on + c->lost_max_s) : c->face_lost_s;
                if (t - r->lost_on >= due - EPS_T) {
                    r->lost_alert = 1;
                    rt_event(r, RE_FACE_LOST_START, t, r->lost_on, t - r->lost_on);
                }
            }
        }
        r->t_data = t;
        r->has_t_data = 1;
    }
    o->t = t;
    o->data = data;
    o->calibrated = r->calibrated;
    o->has_centre = r->has_centre;
    for (int k = 0; k < 3; k++) o->centre[k] = r->has_centre ? r->centre[k] : NAN;
    o->dev_yaw = dy;
    o->dev_pitch = dp;
    o->dev_total = dt_;
    o->offroad = r->has_off_on;
    o->level = level;
    o->head_yaw = hy;
    o->head_pitch = hp;
    o->head_total = ht;
    o->lost_off = r->lost_off && data == RT_DATA_FACE_LOST;
    o->gaze_ok = (uint8_t)gaze_ok;
}
