/* dms-core road-centre calibration: the twin of dms/calibration.py.
 *
 * Stage 1 (the smoothed-histogram MODE of straight-driving gaze, refined to the sample mean,
 * radius = clamped p85 of the main cluster), the staying-calibrated EMA, re-anchoring on the mode
 * of the recent window, posture changes (head distance / position), the camera bump, the driver
 * change after a stop, the driver baselines (open-eye EAR, neutral mouth, resting head pose) and
 * the face-shape signature ring.  Every drive starts fresh: there are no stored profiles.
 *
 * histogram_mode keeps numpy's arithmetic: the separable Gaussian is accumulated tap by tap in
 * the order k = -r..r into a zeroed accumulator, skipping taps outside the sub-grid, and the
 * argmax is the first maximum in row-major (pitch row, yaw column) order.  The smoothing is
 * evaluated one column at a time (every smoothed cell only depends on its own column of the
 * row-blurred grid), so only the integer count grid is stored. */
#include "dms_core_internal.h"
#include "dms_geometry.h"

#define C_ (cfg->calibration)

typedef struct {
    double yaw, pitch, fraction, radius;
    int n;
} mode_result_t;

enum { S_QUAL = 0, S_YAW = 1, S_PITCH = 2, S_HYAW = 3, S_HPITCH = 4 };

static void grid_dims(const dms_config_t *cfg, int *ny, int *npit, int *r)
{
    *ny = (int)floor((C_.yaw_hi - C_.yaw_lo) / C_.bin_deg + 0.5);
    *npit = (int)floor((C_.pitch_hi - C_.pitch_lo) / C_.bin_deg + 0.5);
    *r = (int)ceil(3.0 * C_.smooth_sigma_deg / C_.bin_deg);
}

int dms_calib_check_config(const dms_config_t *cfg)
{
    int ny, npit, r;
    if (!(C_.bin_deg > 0.0) || !(C_.smooth_sigma_deg > 0.0)) return -1;
    grid_dims(cfg, &ny, &npit, &r);
    if (ny < 1 || npit < 1 || npit > DMS_HIST_ROWS || (long)ny * npit > DMS_HIST_CELLS) return -1;
    if (2 * r + 1 > DMS_HIST_TAPS) return -1;
    return 0;
}

static int bin_of(const dms_config_t *cfg, double y, double p, int ny, int npit, int *bx, int *by)
{
    double fx = floor((y - C_.yaw_lo) / C_.bin_deg), fy = floor((p - C_.pitch_lo) / C_.bin_deg);
    if (!(fx >= 0.0 && fx < ny && fy >= 0.0 && fy < npit)) return 0;
    *bx = (int)fx;
    *by = (int)fy;
    return 1;
}

static int histogram_mode(dms_calib_t *c, const dms_config_t *cfg, const dms_ring_t *sr, double (*samples)[5], mode_result_t *m)
{
    int ny, npit, r;
    grid_dims(cfg, &ny, &npit, &r);
    int nb = 0, bx0 = 0, bx1 = 0, by0 = 0, by1 = 0;
    for (int k = 0; k < sr->n; ++k) {
        const double *s = samples[dms_ring_at(sr, k)];
        int bx, by;
        if (!bin_of(cfg, s[S_YAW], s[S_PITCH], ny, npit, &bx, &by)) continue;
        if (nb == 0 || bx < bx0) bx0 = bx;
        if (nb == 0 || bx > bx1) bx1 = bx;
        if (nb == 0 || by < by0) by0 = by;
        if (nb == 0 || by > by1) by1 = by;
        nb++;
    }
    if (nb == 0) return 0;
    int y0 = bx0 - r > 0 ? bx0 - r : 0, y1 = bx1 + r < ny - 1 ? bx1 + r : ny - 1;
    int p0 = by0 - r > 0 ? by0 - r : 0, p1 = by1 + r < npit - 1 ? by1 + r : npit - 1;
    int rows = p1 - p0 + 1, cols = y1 - y0 + 1;
    unsigned short *h = c->hist;
    memset(h, 0, (size_t)rows * cols * sizeof *h);
    for (int k = 0; k < sr->n; ++k) {
        const double *s = samples[dms_ring_at(sr, k)];
        int bx, by;
        if (bin_of(cfg, s[S_YAW], s[S_PITCH], ny, npit, &bx, &by)) h[(by - p0) * cols + (bx - y0)]++;
    }
    double w[DMS_HIST_TAPS];
    for (int k = -r; k <= r; ++k) w[k + r] = exp(-0.5 * dms_py_sq(k * C_.bin_deg / C_.smooth_sigma_deg));
    double best = 0.0;
    long best_flat = -1;
    double *tmp = c->col_tmp;
    for (int col = 0; col < cols; ++col) {
        for (int row = 0; row < rows; ++row) {      /* the row blur of this column */
            double acc = 0.0;
            for (int k = -r; k <= r; ++k) {
                int cc = col + k;
                if (cc >= 0 && cc < cols) acc += w[k + r] * (double)h[row * cols + cc];
            }
            tmp[row] = acc;
        }
        for (int row = 0; row < rows; ++row) {      /* then the column blur */
            double acc = 0.0;
            for (int k = -r; k <= r; ++k) {
                int rr = row + k;
                if (rr >= 0 && rr < rows) acc += w[k + r] * tmp[rr];
            }
            long flat = (long)row * cols + col;
            if (best_flat < 0 || acc > best || (acc == best && flat < best_flat)) {
                best = acc;
                best_flat = flat;
            }
        }
    }
    int row = (int)(best_flat / cols), col = (int)(best_flat % cols);
    double peak_y = C_.yaw_lo + ((double)(y0 + col) + 0.5) * C_.bin_deg;
    double peak_p = C_.pitch_lo + ((double)(p0 + row) + 0.5) * C_.bin_deg;
    double sy = 0.0, sp = 0.0;
    int n_in = 0;
    for (int k = 0; k < sr->n; ++k) {
        const double *s = samples[dms_ring_at(sr, k)];
        double dy = s[S_YAW] - peak_y, dp = s[S_PITCH] - peak_p;
        if (dy * dy + dp * dp <= C_.refine_deg * C_.refine_deg) {
            sy += s[S_YAW];
            sp += s[S_PITCH];
            n_in++;
        }
    }
    double my = n_in ? sy / n_in : peak_y, mp = n_in ? sp / n_in : peak_p;
    int nd = 0;
    for (int k = 0; k < sr->n; ++k) {
        const double *s = samples[dms_ring_at(sr, k)];
        double d = sqrt(dms_py_sq(s[S_YAW] - my) + dms_py_sq(s[S_PITCH] - mp));
        if (d <= C_.cluster_deg) c->scratch[nd++] = d;
    }
    double radius = C_.default_radius_deg;
    if (nd) {
        dms_sort(c->scratch, nd);
        radius = dms_percentile(c->scratch, nd, C_.radius_percentile);
    }
    m->yaw = my;
    m->pitch = mp;
    m->fraction = (double)nd / sr->n;
    m->radius = dms_py_min(C_.radius_max_deg, dms_py_max(C_.radius_min_deg, radius));
    m->n = sr->n;
    return 1;
}

/* ------------------------------------------------------------------ resets */
static void set_centre(dms_calib_t *c, double yaw, double pitch, double radius, int status, int source)
{
    c->yaw = yaw;
    c->pitch = pitch;
    c->radius = radius;
    c->status = status;
    c->source = source;
    c->has_centre = 1;
}

static void apply_seed(dms_calib_t *c, const dms_config_t *cfg)
{
    const double sy = cfg->vehicle.seed_yaw_deg, sp = cfg->vehicle.seed_pitch_deg;
    if (isfinite(sy) && isfinite(sp) && !c->has_centre)
        set_centre(c, sy, sp, C_.default_radius_deg, DMS_CAL_PROVISIONAL, DMS_SRC_SEED);
}

static void reset_baselines(dms_calib_t *c, const dms_config_t *cfg)
{
    double cap = cfg->drowsiness.ear_open_window;
    c->base_cap = cap < 1.0 ? 1 : (cap > DMS_CAP_BASELINE ? DMS_CAP_BASELINE : (int)cap);
    c->base_t = c->base_update_t = NAN;
    dms_ring_init(&c->ear_r, c->base_cap);
    dms_ring_init(&c->mar_r, c->base_cap);
    dms_ring_init(&c->mw_r, c->base_cap);
    c->ear_open = c->mar_neutral = c->mouth_w_neutral = NAN;
    c->head_yaw = c->head_pitch = NAN;
}

static void reset_signature(dms_calib_t *c)
{
    dms_ring_init(&c->sig_r, DMS_CAP_SIGNATURE);
    c->sig_t = NAN;
}

static void reset_motion(dms_calib_t *c)
{
    dms_ring_init(&c->motion_r, DMS_CAP_MOTION);
    c->motion_t = NAN;
    c->bump_since = NAN;
}

/* the re-anchoring window and the posture reference (fresh after every (re-)calibration) */
static void reset_anchor(dms_calib_t *c)
{
    dms_ring_init(&c->win_r, DMS_CAP_STAGE1);
    c->win_start_qs = c->qual_s;
    c->last_recheck_qs = c->qual_s;
    dms_ring_init(&c->pose_r, DMS_CAP_POSE);
    c->pose_t = NAN;
    c->has_pose_ref = 0;
    c->posture_since = NAN;
    c->posture_t = NAN;
    c->refine = 0;
}

static void restart_stage1(dms_calib_t *c)
{
    dms_ring_init(&c->samples_r, DMS_CAP_STAGE1);
    c->samples_dirty = 1;
    c->qual_s = 0.0;
    c->sample_t = NAN;
    c->last_check_qs = -1e9;
    c->low_conf_emitted = 0;
    c->fraction = 0.0;
    reset_anchor(c);
}

void dms_calib_reset(dms_calib_t *c, const dms_config_t *cfg)
{
    c->status = DMS_CAL_NONE;
    c->source = DMS_SRC_NONE;
    c->has_centre = 0;
    c->yaw = c->pitch = NAN;
    c->radius = C_.default_radius_deg;
    c->qual_s = c->fraction = 0.0;
    reset_baselines(c, cfg);
    reset_signature(c);
    reset_motion(c);
    restart_stage1(c);
    c->last_ema_t = NAN;
    c->change_pending = 0;
    c->gap_start_t = NAN;
    c->last_face_t = NAN;
    c->has_pre_gap = c->pre_has_sig = 0;
    c->post_gap_s = 0.0;
    dms_ring_init(&c->post_r, DMS_CAP_POST_GAP);
    dms_ring_init(&c->post_sig_r, DMS_CAP_POST_GAP);
    c->gap_stationary = c->gap_known_stop = 0;
    c->recent_iod = c->recent_bx = c->recent_by = NAN;
    apply_seed(c, cfg);
}

void dms_calib_force_restart(dms_calib_t *c, const dms_config_t *cfg)
{
    c->status = DMS_CAL_NONE;
    c->source = DMS_SRC_NONE;
    c->has_centre = 0;
    c->yaw = c->pitch = NAN;
    c->radius = C_.default_radius_deg;
    restart_stage1(c);
    reset_motion(c);
    apply_seed(c, cfg);
}

/* ------------------------------------------------------------------ signature / baselines */
int dms_calib_signature(const dms_calib_t *c, const dms_config_t *cfg, double sig[DMS_SIGNATURE_LEN])
{
    const dms_ring_t *r = &c->sig_r;
    if (r->n < 5 || c->sig_time[dms_ring_last(r)] - c->sig_time[r->head] < C_.signature_min_s) return 0;
    double v[DMS_CAP_SIGNATURE];
    for (int k = 0; k < DMS_SIGNATURE_LEN; ++k) {
        for (int i = 0; i < r->n; ++i) v[i] = c->sig_v[dms_ring_at(r, i)][k];
        sig[k] = dms_median(v, r->n);
    }
    return 1;
}

static double ring_percentile(dms_calib_t *c, const dms_ring_t *r, const double *v, double q)
{
    for (int i = 0; i < r->n; ++i) c->scratch[i] = v[dms_ring_at(r, i)];
    dms_sort(c->scratch, r->n);
    return dms_percentile(c->scratch, r->n, q);
}

static void update_baselines(dms_calib_t *c, const dms_config_t *cfg, const dms_calib_frame_t *f)
{
    if (f->tracking && f->frontal && f->gaze_valid &&
        (!isfinite(c->base_t) || f->t - c->base_t >= cfg->drowsiness.ear_open_sample_s)) {
        int on_road = 1;
        if (c->has_centre && isfinite(f->gaze_yaw)) {
            double dy = f->gaze_yaw - c->yaw, dp = f->gaze_pitch - c->pitch;
            on_road = dy * dy + dp * dp <= c->radius * c->radius;
        }
        if (on_road) {
            c->base_t = f->t;
            if (isfinite(f->ear)) c->ear_v[dms_ring_push(&c->ear_r)] = f->ear;
            if (isfinite(f->mar)) c->mar_v[dms_ring_push(&c->mar_r)] = f->mar;
            if (isfinite(f->mouth_w)) c->mw_v[dms_ring_push(&c->mw_r)] = f->mouth_w;
        }
    }
    if (c->ear_r.n >= 10 && (!isfinite(c->base_update_t) || f->t - c->base_update_t >= 10.0)) {
        c->base_update_t = f->t;
        c->ear_open = ring_percentile(c, &c->ear_r, c->ear_v, C_.ear_open_percentile);
        if (c->mar_r.n >= 10) c->mar_neutral = ring_percentile(c, &c->mar_r, c->mar_v, C_.mar_neutral_percentile);
        if (c->mw_r.n >= 10) c->mouth_w_neutral = ring_percentile(c, &c->mw_r, c->mw_v, 50.0);
    }
    if (f->tracking && f->frontal && f->signature && (!isfinite(c->sig_t) || f->t - c->sig_t >= 0.5)) {
        c->sig_t = f->t;
        int i = dms_ring_push(&c->sig_r);
        c->sig_time[i] = f->t;
        memcpy(c->sig_v[i], f->signature, sizeof c->sig_v[i]);
    }
}

/* ------------------------------------------------------------------ Stage 1 check, EMA */
static void check(dms_calib_t *c, const dms_config_t *cfg, double t, dms_evlist_t *ev)
{
    if (c->qual_s < C_.provisional_min_s || c->samples_r.n < 3) return;
    mode_result_t m;
    if (!histogram_mode(c, cfg, &c->samples_r, c->samples, &m)) return;
    c->fraction = m.fraction;
    if (c->qual_s >= C_.collect_s && m.fraction >= C_.confidence_fraction) {
        set_centre(c, m.yaw, m.pitch, m.radius, DMS_CAL_CALIBRATED, DMS_SRC_STAGE1);
        const dms_ring_t *sr = &c->samples_r;
        int n = 0;
        for (int k = 0; k < sr->n; ++k) {
            const double *s = c->samples[dms_ring_at(sr, k)];
            if (dms_py_sq(s[S_YAW] - m.yaw) + dms_py_sq(s[S_PITCH] - m.pitch) <= m.radius * m.radius) c->scratch[n++] = s[S_HYAW];
        }
        if (n) {
            double hy = dms_median(c->scratch, n);
            n = 0;
            for (int k = 0; k < sr->n; ++k) {
                const double *s = c->samples[dms_ring_at(sr, k)];
                if (dms_py_sq(s[S_YAW] - m.yaw) + dms_py_sq(s[S_PITCH] - m.pitch) <= m.radius * m.radius) c->scratch[n++] = s[S_HPITCH];
            }
            c->head_yaw = hy;
            c->head_pitch = dms_median(c->scratch, n);
        }
        dms_ring_clear(&c->samples_r);
        c->samples_dirty = 1;
        c->last_ema_t = t;
        reset_anchor(c);
        dms_ev_push(ev, DMS_EV_CALIBRATED, t, t, m.radius, "stage1", 0, 0);
        return;
    }
    if (c->qual_s >= C_.max_collect_s) {
        if (!c->low_conf_emitted) {
            c->low_conf_emitted = 1;
            dms_ev_push(ev, DMS_EV_CALIBRATION_LOW_CONFIDENCE, t, t, m.fraction, "", 0, 0);
        }
        if (c->source == DMS_SRC_SEED)
            c->status = DMS_CAL_LOW_CONFIDENCE;
        else
            set_centre(c, m.yaw, m.pitch, m.radius, DMS_CAL_LOW_CONFIDENCE, DMS_SRC_RUNNING);
    } else if (c->qual_s >= C_.provisional_min_s && (c->source == DMS_SRC_NONE || c->source == DMS_SRC_RUNNING)) {
        set_centre(c, m.yaw, m.pitch, C_.default_radius_deg, DMS_CAL_PROVISIONAL, DMS_SRC_RUNNING);
    }
}

static void ema(dms_calib_t *c, const dms_config_t *cfg, const dms_calib_frame_t *f)
{
    if (!f->straight) return;
    double dy = f->gaze_yaw - c->yaw, dp = f->gaze_pitch - c->pitch;
    if (dy * dy + dp * dp > c->radius * c->radius) return;
    double step = !isfinite(c->last_ema_t) ? 0.0 : dms_py_min(1.0, dms_py_max(0.0, f->t - c->last_ema_t));
    c->last_ema_t = f->t;
    if (step <= 0.0) return;
    double alpha = dms_py_min(1.0, step / C_.ema_tau_s);
    double cap = C_.max_drift_deg_per_min / 60.0 * step;
    for (int kind = 0; kind < 2; ++kind) {
        double ey, ep;
        if (kind == 0) {
            ey = alpha * dy;
            ep = alpha * dp;
        } else {
            if (!(isfinite(f->head_yaw) && isfinite(c->head_yaw))) continue;
            ey = alpha * (f->head_yaw - c->head_yaw);
            ep = alpha * (f->head_pitch - c->head_pitch);
        }
        double norm = sqrt(ey * ey + ep * ep);
        if (norm > cap) {
            ey = ey * cap / norm;
            ep = ep * cap / norm;
        }
        if (kind == 0) {
            c->yaw += ey;
            c->pitch += ep;
        } else {
            c->head_yaw += ey;
            c->head_pitch += ep;
        }
    }
}

/* ------------------------------------------------------------------ re-anchoring */
/* the median of column k of the window samples inside the circle (y, p, r) */
static double win_median_in(dms_calib_t *c, int k, double y, double p, double r, int *n_out)
{
    int n = 0;
    for (int i = 0; i < c->win_r.n; ++i) {
        const double *s = c->win[dms_ring_at(&c->win_r, i)];
        if (dms_py_sq(s[S_YAW] - y) + dms_py_sq(s[S_PITCH] - p) <= r * r) c->scratch[n++] = s[k];
    }
    *n_out = n;
    return dms_median(c->scratch, n);
}

static void recheck(dms_calib_t *c, const dms_config_t *cfg, double t, dms_evlist_t *ev)
{
    if (c->win_r.n < (int)C_.recentre_min_samples || c->qual_s - c->win_start_qs < C_.recentre_min_s) return;
    mode_result_t m;
    if (!histogram_mode(c, cfg, &c->win_r, c->win, &m) || m.fraction < C_.confidence_fraction) return;
    double dy = m.yaw - c->yaw, dp = m.pitch - c->pitch;
    double d = sqrt(dy * dy + dp * dp);
    int posture = isfinite(c->posture_t) && t - c->posture_t <= C_.posture_hold_s;
    double threshold = posture ? C_.recentre_posture_deg : C_.recentre_drift_deg;
    if (c->refine) {
        c->refine = 0;
        threshold = dms_py_min(threshold, C_.recentre_refine_deg);
    }
    if (d < threshold) return;
    if (d > c->radius && !posture) return;   /* a big unexplained jump is not drift */
    int large = d > c->radius;
    int n;
    double hy = win_median_in(c, S_HYAW, m.yaw, m.pitch, m.radius, &n);
    if (n) {
        c->head_yaw = hy;
        c->head_pitch = win_median_in(c, S_HPITCH, m.yaw, m.pitch, m.radius, &n);
    }
    const char *detail = posture ? "posture" : "drift";
    if (large) {
        /* the old road is off the road now: Stage 1 again, from the new mode */
        set_centre(c, m.yaw, m.pitch, m.radius, DMS_CAL_PROVISIONAL, DMS_SRC_RECENTRE);
        restart_stage1(c);
        detail = "posture_large";
    } else {
        set_centre(c, m.yaw, m.pitch, m.radius, DMS_CAL_CALIBRATED, DMS_SRC_RECENTRE);
        c->last_ema_t = t;
        reset_anchor(c);
        c->refine = 1;   /* one finer check on the clean window that follows */
    }
    dms_ev_push(ev, DMS_EV_RECENTRED, t, t, d, detail, 0, 0);
}

static double pose_median(dms_calib_t *c, int k, double lo)
{
    int n = 0;
    for (int i = 0; i < c->pose_r.n; ++i) {
        const double *p = c->pose[dms_ring_at(&c->pose_r, i)];
        if (p[0] > lo) c->scratch[n++] = p[k];
    }
    return dms_median(c->scratch, n);
}

static void posture(dms_calib_t *c, const dms_config_t *cfg, const dms_calib_frame_t *f, dms_evlist_t *ev)
{
    if (!(f->tracking && f->gaze_valid && isfinite(f->gaze_yaw) && isfinite(f->iod) && isfinite(f->box_x))) return;
    double dy = f->gaze_yaw - c->yaw, dp = f->gaze_pitch - c->pitch;
    if (dy * dy + dp * dp > c->radius * c->radius) return;   /* looking away: not the driving posture */
    if (isfinite(c->pose_t) && f->t - c->pose_t < 0.5) return;
    c->pose_t = f->t;
    double *slot = c->pose[dms_ring_push(&c->pose_r)];
    slot[0] = f->t;
    slot[1] = f->iod;
    slot[2] = f->box_x;
    slot[3] = f->box_y;
    double lo = f->t - dms_py_max(C_.posture_short_s, 3.0 * f->period);
    int n_short = 0;
    for (int i = 0; i < c->pose_r.n; ++i)
        if (c->pose[dms_ring_at(&c->pose_r, i)][0] > lo) n_short++;
    if (n_short < 3) return;
    double med[3] = {pose_median(c, 1, lo), pose_median(c, 2, lo), pose_median(c, 3, lo)};
    if (!c->has_pose_ref) {
        memcpy(c->pose_ref, med, sizeof med);
        c->has_pose_ref = 1;
        return;
    }
    double bx = med[1] - c->pose_ref[1], by = med[2] - c->pose_ref[2];
    int changed = fabs(med[0] / c->pose_ref[0] - 1.0) > C_.posture_iod_ratio || sqrt(bx * bx + by * by) > C_.posture_box_shift;
    if (!changed) {
        c->posture_since = NAN;
        return;
    }
    if (!isfinite(c->posture_since)) c->posture_since = f->t;
    if (f->t - c->posture_since < C_.posture_persist_s) return;
    /* a new posture: re-anchor on what comes after it, and re-learn the eye / mouth baselines */
    double ratio = med[0] / c->pose_ref[0];
    memcpy(c->pose_ref, med, sizeof med);
    c->posture_since = NAN;
    c->posture_t = f->t;
    dms_ring_clear(&c->win_r);
    c->win_start_qs = c->qual_s;
    dms_ring_clear(&c->ear_r);
    dms_ring_clear(&c->mar_r);
    dms_ring_clear(&c->mw_r);
    dms_ev_push(ev, DMS_EV_POSTURE_CHANGE, f->t, f->t - C_.posture_persist_s, ratio, "", 0, 0);
}

/* ------------------------------------------------------------------ camera bump */
static double motion_median(dms_calib_t *c, int k, double lo, double hi, int lo_open)
{
    /* median of motion[k] over lo < t (lo_open) or lo <= t <= hi */
    int n = 0;
    for (int i = 0; i < c->motion_r.n; ++i) {
        const double *m = c->motion[dms_ring_at(&c->motion_r, i)];
        if (lo_open ? m[0] > lo : (lo <= m[0] && m[0] <= hi)) c->scratch[n++] = m[k];
    }
    return dms_median(c->scratch, n);
}

static void bump(dms_calib_t *c, const dms_config_t *cfg, const dms_calib_frame_t *f, dms_evlist_t *ev)
{
    if (!(f->tracking && isfinite(f->head_yaw) && isfinite(f->box_x))) return;
    if (isfinite(c->motion_t) && f->t - c->motion_t < 0.5) return;
    c->motion_t = f->t;
    double *slot = c->motion[dms_ring_push(&c->motion_r)];
    slot[0] = f->t;
    slot[1] = f->head_yaw;
    slot[2] = f->head_pitch;
    slot[3] = f->box_x;
    slot[4] = f->box_y;
    while (c->motion_r.n > 0 && c->motion[c->motion_r.head][0] < f->t - C_.bump_long_s - C_.bump_short_s * 2.0)
        dms_ring_pop(&c->motion_r);
    double short_s = dms_py_max(C_.bump_short_s, 3.0 * f->period);
    double s_lo = f->t - short_s, l_lo = f->t - short_s - C_.bump_long_s, l_hi = f->t - short_s;
    int n_short = 0, n_long = 0;
    double long_first = 0.0, long_last = 0.0;
    for (int i = 0; i < c->motion_r.n; ++i) {
        double mt = c->motion[dms_ring_at(&c->motion_r, i)][0];
        if (mt > s_lo) n_short++;
        if (l_lo <= mt && mt <= l_hi) {
            if (n_long == 0) long_first = mt;
            long_last = mt;
            n_long++;
        }
    }
    if (n_short < 3 || n_long < 4 || long_last - long_first < C_.bump_min_long_s || !c->has_centre) {
        c->bump_since = NAN;
        return;
    }
    double d[4];
    for (int k = 1; k <= 4; ++k) {
        double ms = motion_median(c, k, s_lo, 0.0, 1);
        d[k - 1] = ms - motion_median(c, k, l_lo, l_hi, 0);
    }
    double dh = sqrt(d[0] * d[0] + d[1] * d[1]);
    double kk = cfg->front_end.focal_scale * 3.14159265358979323846 / 180.0;
    double px = kk * d[0], py = -kk * d[1];
    double pred = sqrt(px * px + py * py);
    double obs = sqrt(d[2] * d[2] + d[3] * d[3]);
    double cosv = pred > 0.0 && obs > 0.0 ? (px * d[2] + py * d[3]) / (pred * obs) : 0.0;
    if (dh >= C_.bump_head_deg && obs >= C_.bump_box_ratio * pred && cosv >= C_.bump_cos) {
        if (!isfinite(c->bump_since)) c->bump_since = f->t;
        if (f->t - c->bump_since >= C_.bump_persist_s) {
            /* a camera rotation moves the gaze read exactly as it moves the head read */
            double ny = c->yaw + d[0], np = c->pitch + d[1];
            if (isfinite(c->head_yaw)) {
                c->head_yaw += d[0];
                c->head_pitch += d[1];
            }
            set_centre(c, ny, np, c->radius, DMS_CAL_PROVISIONAL, DMS_SRC_BUMP);
            restart_stage1(c);
            reset_motion(c);
            dms_ev_push(ev, DMS_EV_CAMERA_BUMP, f->t, f->t - C_.bump_persist_s, dh, "", 0, 0);
        }
    } else {
        c->bump_since = NAN;
    }
}

/* ------------------------------------------------------------------ driver change */
static void recent_track(dms_calib_t *c, const dms_calib_frame_t *f)
{
    if (!isfinite(c->recent_iod)) {
        c->recent_iod = f->iod;
        c->recent_bx = f->box_x;
        c->recent_by = f->box_y;
        return;
    }
    double a = dms_py_min(1.0, f->dt / 10.0);
    c->recent_iod += a * (f->iod - c->recent_iod);
    c->recent_bx += a * (f->box_x - c->recent_bx);
    c->recent_by += a * (f->box_y - c->recent_by);
}

static double post_median(dms_calib_t *c, const double *v)
{
    for (int i = 0; i < c->post_r.n; ++i) c->scratch[i] = v[dms_ring_at(&c->post_r, i)];
    return dms_median(c->scratch, c->post_r.n);
}

static void driver_change(dms_calib_t *c, const dms_config_t *cfg, const dms_calib_frame_t *f, dms_evlist_t *ev)
{
    if (!f->face) {
        if (!isfinite(c->gap_start_t) && isfinite(c->last_face_t)) {
            c->gap_start_t = c->last_face_t;
            c->has_pre_gap = isfinite(c->recent_iod);
            if (c->has_pre_gap) {
                c->pre_iod = c->recent_iod;
                c->pre_bx = c->recent_bx;
                c->pre_by = c->recent_by;
                c->pre_has_sig = dms_calib_signature(c, cfg, c->pre_sig);
            }
            c->gap_stationary = f->stationary || !f->speed_known;
            c->gap_known_stop = f->stationary && f->speed_known;
        } else if (isfinite(c->gap_start_t) && (f->stationary || !f->speed_known)) {
            c->gap_stationary = 1;
            c->gap_known_stop = c->gap_known_stop || (f->stationary && f->speed_known);
        }
        return;
    }
    if (isfinite(c->gap_start_t)) {
        double gap = f->t - c->gap_start_t;
        c->gap_start_t = NAN;
        double need = c->gap_known_stop ? C_.change_gap_s : C_.change_gap_unknown_speed_s;
        if (gap >= need && c->gap_stationary && c->has_pre_gap) {
            c->change_pending = 1;
            c->post_gap_s = 0.0;
            dms_ring_clear(&c->post_r);
            dms_ring_clear(&c->post_sig_r);
        }
    }
    c->last_face_t = f->t;
    if (f->tracking && isfinite(f->iod)) recent_track(c, f);
    if (c->change_pending && f->tracking) {
        c->post_gap_s += f->dt;
        int i = dms_ring_push(&c->post_r);
        c->post_iod[i] = f->iod;
        c->post_bx[i] = f->box_x;
        c->post_by[i] = f->box_y;
        if (f->frontal && f->signature) memcpy(c->post_sig[dms_ring_push(&c->post_sig_r)], f->signature, sizeof c->post_sig[0]);
        if (c->post_gap_s >= C_.change_compare_s) {
            c->change_pending = 0;
            double iod1 = post_median(c, c->post_iod), bx1 = post_median(c, c->post_bx), by1 = post_median(c, c->post_by);
            char reasons[24] = "";
            if (fabs(iod1 / c->pre_iod - 1.0) > C_.change_iod_ratio) strcat(reasons, "seat");
            if (hypot(bx1 - c->pre_bx, by1 - c->pre_by) > C_.change_box_shift) strcat(reasons, reasons[0] ? "+position" : "position");
            double dist = NAN;
            if (c->pre_has_sig && c->post_sig_r.n >= 5) {
                double sig1[DMS_SIGNATURE_LEN];
                for (int k = 0; k < DMS_SIGNATURE_LEN; ++k) {
                    for (int j = 0; j < c->post_sig_r.n; ++j) c->scratch[j] = c->post_sig[dms_ring_at(&c->post_sig_r, j)][k];
                    sig1[k] = dms_median(c->scratch, c->post_sig_r.n);
                }
                dist = dms_signature_distance(c->pre_sig, sig1);
                if (dist > C_.change_signature) strcat(reasons, reasons[0] ? "+face" : "face");
            }
            if (reasons[0])
                dms_ev_push(ev, DMS_EV_DRIVER_CHANGE, f->t, f->t - c->post_gap_s, isfinite(dist) ? dist : 0.0, reasons, 0, 0);
        }
    }
}

/* ------------------------------------------------------------------ the step */
void dms_calib_update(dms_calib_t *c, const dms_config_t *cfg, const dms_calib_frame_t *f, dms_evlist_t *ev)
{
    update_baselines(c, cfg, f);
    driver_change(c, cfg, f, ev);
    if (c->change_pending) return;
    bump(c, cfg, f, ev);

    int qualifies = f->tracking && f->gaze_valid && f->calib_ok && isfinite(f->gaze_yaw);
    if (qualifies) {
        c->qual_s += f->dt;
        if (!isfinite(c->sample_t) || f->t - c->sample_t >= C_.sample_interval_s) {
            c->sample_t = f->t;
            if (c->status != DMS_CAL_CALIBRATED) {
                double *s = c->samples[dms_ring_push(&c->samples_r)];
                s[S_QUAL] = c->qual_s;
                s[S_YAW] = f->gaze_yaw;
                s[S_PITCH] = f->gaze_pitch;
                s[S_HYAW] = f->head_yaw;
                s[S_HPITCH] = f->head_pitch;
                while (c->samples_r.n > 0 && c->samples[c->samples_r.head][S_QUAL] < c->qual_s - C_.max_collect_s)
                    dms_ring_pop(&c->samples_r);
                c->samples_dirty = 1;
            } else {
                ema(c, cfg, f);
                if (f->straight) {
                    double *w = c->win[dms_ring_push(&c->win_r)];
                    w[S_QUAL] = c->qual_s;
                    w[S_YAW] = f->gaze_yaw;
                    w[S_PITCH] = f->gaze_pitch;
                    w[S_HYAW] = f->head_yaw;
                    w[S_HPITCH] = f->head_pitch;
                    while (c->win_r.n > 0 && c->win[c->win_r.head][S_QUAL] < c->qual_s - C_.recentre_window_s &&
                           c->win_r.n > (int)C_.recentre_min_samples)
                        dms_ring_pop(&c->win_r);
                }
            }
        }
    }
    if (c->status != DMS_CAL_CALIBRATED && qualifies && c->qual_s - c->last_check_qs >= C_.check_interval_s) {
        c->last_check_qs = c->qual_s;
        check(c, cfg, f->t, ev);
    }
    if (c->status == DMS_CAL_CALIBRATED) {
        posture(c, cfg, f, ev);
        if (qualifies && c->qual_s - c->last_recheck_qs >= C_.recentre_interval_s) {
            c->last_recheck_qs = c->qual_s;
            recheck(c, cfg, f->t, ev);
        }
    }
    /* resting head pose before calibration: median of the Stage-1 samples (cached per sample set) */
    if (c->status != DMS_CAL_CALIBRATED && c->samples_r.n >= 3 && c->qual_s >= 3.0) {
        if (c->samples_dirty) {
            const dms_ring_t *sr = &c->samples_r;
            for (int k = 0; k < sr->n; ++k) c->scratch[k] = c->samples[dms_ring_at(sr, k)][S_HYAW];
            c->samples_head_yaw = dms_median(c->scratch, sr->n);
            for (int k = 0; k < sr->n; ++k) c->scratch[k] = c->samples[dms_ring_at(sr, k)][S_HPITCH];
            c->samples_head_pitch = dms_median(c->scratch, sr->n);
            c->samples_dirty = 0;
        }
        c->head_yaw = c->samples_head_yaw;
        c->head_pitch = c->samples_head_pitch;
    }
}
