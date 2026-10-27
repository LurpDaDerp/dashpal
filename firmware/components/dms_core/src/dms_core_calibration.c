/* dms-core road-centre calibration: the twin of dms/calibration.py.
 *
 * Stage 1 (the smoothed-histogram MODE of straight-driving gaze, refined to the sample mean,
 * radius = clamped p85 of the main cluster) with its readiness rules (an early stable, confident
 * pass after min_collect_s, the spec's 1-minute pass, the deadline after the face appeared, the
 * plausibility test that never learns a phone / the lap as the road, and the confirmation by the
 * full collection), the staying-calibrated EMA, re-anchoring on the mode of the recent window
 * (gliding, re-locking a wrong centre, re-locking after a camera bump), posture changes, the camera
 * bump (an image step at an unchanged face size and pose), the driver change after a stop or a new
 * face, the driver baselines (open-eye EAR, lower lid, neutral mouth, resting head pose) and the
 * face-shape signature ring.  With a known speed the posture reference and the eye / mouth baselines (once
 * the open-eye EAR has a first estimate) learn only at >= 20 km/h (calib_ok), like Stage 1; with no speed
 * at any speed.  Every drive starts fresh: there are no stored profiles.
 *
 * histogram_mode keeps numpy's arithmetic: the separable Gaussian is accumulated tap by tap in
 * the order k = -r..r into a zeroed accumulator, skipping taps outside the sub-grid, and the
 * argmax is the first maximum in row-major (pitch row, yaw column) order.  The smoothing is
 * evaluated one column at a time (every smoothed cell only depends on its own column of the
 * row-blurred grid), so only the integer count grid is stored.  Sample subsets are index lists in
 * the Python list order (sums are order dependent). */
#include "dms_core_internal.h"
#include "dms_geometry.h"

#define C_ (cfg->calibration)

typedef struct {
    double yaw, pitch, fraction, radius;
    int n;
} mode_result_t;

enum { S_QUAL = 0, S_YAW = 1, S_PITCH = 2, S_HYAW = 3, S_HPITCH = 4, S_EAR = 5, S_IX = 6, S_IY = 7 };

typedef double row8_t[8];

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

/* spread: a mode at (my, mp) - the share of rows[idx] within cluster_deg and the clamped percentile radius */
static void spread(dms_calib_t *c, const dms_config_t *cfg, row8_t *rows, const int *idx, int n, double my, double mp,
                   mode_result_t *m)
{
    int nd = 0;
    for (int k = 0; k < n; ++k) {
        const double *s = rows[idx[k]];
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
    m->fraction = (double)nd / n;
    m->radius = dms_py_min(C_.radius_max_deg, dms_py_max(C_.radius_min_deg, radius));
    m->n = n;
}

/* histogram_mode over rows[idx[0..n)]; cen (NULL: none) marks the eyes-centred ones by position k, which count weight in
 * the grid (the others' counts plus weight x theirs) and in the refinement's weighted mean */
static int histogram_mode(dms_calib_t *c, const dms_config_t *cfg, row8_t *rows, const int *idx, int n,
                          const unsigned char *cen, double weight, mode_result_t *m)
{
    int ny, npit, r;
    grid_dims(cfg, &ny, &npit, &r);
    int nb = 0, bx0 = 0, bx1 = 0, by0 = 0, by1 = 0;
    for (int k = 0; k < n; ++k) {
        const double *s = rows[idx[k]];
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
    int rws = p1 - p0 + 1, cols = y1 - y0 + 1;
    unsigned short *h = c->hist, *hc = c->hist_c;
    memset(h, 0, (size_t)rws * cols * sizeof *h);
    if (cen) memset(hc, 0, (size_t)rws * cols * sizeof *hc);
    for (int k = 0; k < n; ++k) {
        const double *s = rows[idx[k]];
        int bx, by;
        if (bin_of(cfg, s[S_YAW], s[S_PITCH], ny, npit, &bx, &by)) {
            if (cen && cen[k]) hc[(by - p0) * cols + (bx - y0)]++;
            else h[(by - p0) * cols + (bx - y0)]++;
        }
    }
    double w[DMS_HIST_TAPS];
    for (int k = -r; k <= r; ++k) w[k + r] = exp(-0.5 * dms_py_sq(k * C_.bin_deg / C_.smooth_sigma_deg));
    double best = 0.0;
    long best_flat = -1;
    double *tmp = c->col_tmp;
    for (int col = 0; col < cols; ++col) {
        for (int row = 0; row < rws; ++row) {      /* the row blur of this column */
            double acc = 0.0;
            for (int k = -r; k <= r; ++k) {
                int cc = col + k;
                if (cc >= 0 && cc < cols) {
                    const double cell = cen ? (double)h[row * cols + cc] + weight * (double)hc[row * cols + cc] : (double)h[row * cols + cc];
                    acc += w[k + r] * cell;
                }
            }
            tmp[row] = acc;
        }
        for (int row = 0; row < rws; ++row) {      /* then the column blur */
            double acc = 0.0;
            for (int k = -r; k <= r; ++k) {
                int rr = row + k;
                if (rr >= 0 && rr < rws) acc += w[k + r] * tmp[rr];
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
    double sy = 0.0, sp = 0.0, sw = 0.0;
    for (int k = 0; k < n; ++k) {
        const double *s = rows[idx[k]];
        double dy = s[S_YAW] - peak_y, dp = s[S_PITCH] - peak_p;
        if (dy * dy + dp * dp <= C_.refine_deg * C_.refine_deg) {
            const double wk = cen && cen[k] ? weight : 1.0;
            sy += wk * s[S_YAW];
            sp += wk * s[S_PITCH];
            sw += wk;
        }
    }
    double my = sw > 0.0 ? sy / sw : peak_y, mp = sw > 0.0 ? sp / sw : peak_p;
    spread(c, cfg, rows, idx, n, my, mp, m);
    return 1;
}

/* Calibration.road_mode over rows[idx[0..n)]: the eyes-centred samples (the pupils near the population reference for the
 * head pose) count eyes_weight; a confident mode of enough of them alone that lies more than eyes_agree_deg from that
 * wins (*eyes = 1, its spread over all the rows).  eyes_weight 1 is the plain histogram_mode. */
static int road_mode(dms_calib_t *c, const dms_config_t *cfg, row8_t *rows, const int *idx, int n, mode_result_t *m, int *eyes)
{
    *eyes = 0;
    if (!(C_.eyes_weight > 1.0)) return histogram_mode(c, cfg, rows, idx, n, NULL, 1.0, m);
    int ne = 0;
    for (int k = 0; k < n; ++k) {
        const double *s = rows[idx[k]];
        const int cen = isfinite(s[S_IX]) && isfinite(s[S_IY]) && isfinite(s[S_HYAW]) && isfinite(s[S_HPITCH]) &&
                        fabs(s[S_IX] - (C_.eyes_ref_x + C_.eyes_ref_x_deg * s[S_HYAW])) <= C_.eyes_centred_x &&
                        fabs(s[S_IY] - (C_.eyes_ref_y + C_.eyes_ref_y_deg * s[S_HPITCH])) <= C_.eyes_centred_y;
        c->eye_flag[k] = (unsigned char)cen;
        if (cen) c->idx_eye[ne++] = idx[k];
    }
    if (!histogram_mode(c, cfg, rows, idx, n, c->eye_flag, C_.eyes_weight, m)) return 0;
    if (ne < C_.eyes_min_samples || ne < C_.eyes_min_share * n) return 1;
    mode_result_t me;
    if (!histogram_mode(c, cfg, rows, c->idx_eye, ne, NULL, 1.0, &me) || me.fraction < C_.confidence_fraction) return 1;
    if (sqrt(dms_py_sq(me.yaw - m->yaw) + dms_py_sq(me.pitch - m->pitch)) <= C_.eyes_agree_deg) return 1;
    spread(c, cfg, rows, idx, n, me.yaw, me.pitch, m);
    *eyes = 1;
    return 1;
}

/* the ring's slots in logical order */
static int ring_index(const dms_ring_t *r, int *idx)
{
    for (int k = 0; k < r->n; ++k) idx[k] = dms_ring_at(r, k);
    return r->n;
}

static int in_circle(const double *s, double y, double p, double r) { return dms_py_sq(s[S_YAW] - y) + dms_py_sq(s[S_PITCH] - p) <= r * r; }

/* the median of column k over rows[idx] inside the circle (y, p, r); finite_only skips NaN values */
static double median_in(dms_calib_t *c, row8_t *rows, const int *idx, int n, int k, double y, double p, double r, int finite_only,
                        int *n_out)
{
    int m = 0;
    for (int i = 0; i < n; ++i) {
        const double *s = rows[idx[i]];
        if (in_circle(s, y, p, r) && (!finite_only || isfinite(s[k]))) c->scratch[m++] = s[k];
    }
    *n_out = m;
    return m ? dms_median(c->scratch, m) : NAN;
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
    c->has_glide = 0;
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
    dms_ring_init(&c->lid_r, c->base_cap);
    c->ear_open = c->mar_neutral = c->mouth_w_neutral = c->lower_lid = NAN;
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
    c->has_far = 0;
    c->unsettled = 0;
}

static void restart_stage1(dms_calib_t *c)
{
    dms_ring_init(&c->samples_r, DMS_CAP_STAGE1);
    c->samples_dirty = 1;
    c->confirming = 0;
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
    c->unsettled = 0;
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
    c->face_t0 = NAN;
    c->has_glide = 0;
    c->glide_y = c->glide_p = NAN;
    c->centre_ear = NAN;
    c->confirming = 0;
    c->ready = 0;
    c->tentative = 0;
    c->confidence = 1.0;
    dms_ring_init(&c->heads_r, DMS_CAP_HEADS);
    c->heads_t = NAN;
    apply_seed(c, cfg);
}

void dms_calib_force_restart(dms_calib_t *c, const dms_config_t *cfg)
{
    c->status = DMS_CAL_NONE;
    c->source = DMS_SRC_NONE;
    c->has_centre = 0;
    c->yaw = c->pitch = NAN;
    c->radius = C_.default_radius_deg;
    c->has_glide = 0;
    c->face_t0 = NAN;
    c->centre_ear = NAN;
    c->ready = 0;
    c->confirming = 0;
    dms_ring_init(&c->heads_r, DMS_CAP_HEADS);
    c->heads_t = NAN;
    c->tentative = 0;
    c->confidence = 1.0;
    restart_stage1(c);
    reset_motion(c);
    apply_seed(c, cfg);
}

/* Calibration._glide_step: a re-anchored centre moves toward its target at glide_deg_per_s */
static void glide_step(dms_calib_t *c, const dms_config_t *cfg, double dt)
{
    if (!c->has_glide) return;
    double dy = c->glide_y - c->yaw, dp = c->glide_p - c->pitch;
    double d = sqrt(dy * dy + dp * dp);
    double step = C_.glide_deg_per_s * dt;
    if (d <= step) {
        c->yaw = c->glide_y;
        c->pitch = c->glide_p;
        c->has_glide = 0;
    } else if (step > 0.0) {
        c->yaw += dy * step / d;
        c->pitch += dp * step / d;
    }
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
    /* with a known speed only at >= 20 km/h (calib_ok); the first estimate at any speed (bootstrap) */
    const int learn = f->calib_ok || !f->speed_known || !isfinite(c->ear_open);
    if (learn && f->tracking && f->frontal && f->gaze_valid &&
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
            if (isfinite(f->lid)) c->lid_v[dms_ring_push(&c->lid_r)] = f->lid;
        }
    }
    if (c->ear_r.n >= 10 && (!isfinite(c->base_update_t) || f->t - c->base_update_t >= 10.0)) {
        c->base_update_t = f->t;
        c->ear_open = ring_percentile(c, &c->ear_r, c->ear_v, C_.ear_open_percentile);
        if (c->mar_r.n >= 10) c->mar_neutral = ring_percentile(c, &c->mar_r, c->mar_v, C_.mar_neutral_percentile);
        if (c->mw_r.n >= 10) c->mouth_w_neutral = ring_percentile(c, &c->mw_r, c->mw_v, 50.0);
        if (c->lid_r.n >= 10) c->lower_lid = ring_percentile(c, &c->lid_r, c->lid_v, 50.0);
    }
    if (f->tracking && f->frontal && f->signature && (!isfinite(c->sig_t) || f->t - c->sig_t >= 0.5)) {
        c->sig_t = f->t;
        int i = dms_ring_push(&c->sig_r);
        c->sig_time[i] = f->t;
        memcpy(c->sig_v[i], f->signature, sizeof c->sig_v[i]);
    }
}

/* ------------------------------------------------------------------ Stage 1 readiness */
/* Calibration._stable: the modes of the older and the newer half of the samples lie within stable_deg */
static int stable(dms_calib_t *c, const dms_config_t *cfg, const int *idx, int n, const mode_result_t *m)
{
    int h = n / 2;
    if (h < 3 || n - h < 3) return 0;
    for (int part = 0; part < 2; ++part) {
        int lo = part ? h : 0, cnt = part ? n - h : h;
        for (int k = 0; k < cnt; ++k) c->idx_sub[k] = idx[lo + k];
        mode_result_t p;
        int e;
        if (!road_mode(c, cfg, c->samples, c->idx_sub, cnt, &p, &e)) return 0;
        double dy = p.yaw - m->yaw, dp = p.pitch - m->pitch;
        if (dy * dy + dp * dp > C_.stable_deg * C_.stable_deg) return 0;
    }
    return 1;
}

/* Calibration._candidates: all samples, or the ones above a dominant phone / lap cluster.  Fills
 * c->idx_cand, returns its length and replaces *m by the candidates' mode. */
static int candidates(dms_calib_t *c, const dms_config_t *cfg, mode_result_t *m)
{
    int n = ring_index(&c->samples_r, c->idx_all);
    int nu = 0;
    for (int k = 0; k < n; ++k)
        if (c->samples[c->idx_all[k]][S_PITCH] >= m->pitch + C_.plausible_up_deg) c->idx_sub[nu++] = c->idx_all[k];
    memcpy(c->idx_cand, c->idx_all, (size_t)n * sizeof(int));
    if (nu < 3 || nu < C_.plausible_share * n) return n;
    mode_result_t mu;
    if (!histogram_mode(c, cfg, c->samples, c->idx_sub, nu, NULL, 1.0, &mu)) return n;
    int n_em, n_eu, n_hm, n_hu;
    double ear_m = median_in(c, c->samples, c->idx_all, n, S_EAR, m->yaw, m->pitch, m->radius, 1, &n_em);
    double ear_u = median_in(c, c->samples, c->idx_sub, nu, S_EAR, mu.yaw, mu.pitch, mu.radius, 1, &n_eu);
    double hp_m = median_in(c, c->samples, c->idx_all, n, S_HPITCH, m->yaw, m->pitch, m->radius, 1, &n_hm);
    double hp_u = median_in(c, c->samples, c->idx_sub, nu, S_HPITCH, mu.yaw, mu.pitch, mu.radius, 1, &n_hu);
    int more_open = n_em >= 3 && n_eu >= 3 && ear_u >= C_.plausible_ear_ratio * ear_m;
    int higher = n_hm >= 3 && n_hu >= 3 && hp_u >= hp_m + C_.plausible_head_deg;
    if (more_open || higher) {
        memcpy(c->idx_cand, c->idx_sub, (size_t)nu * sizeof(int));
        *m = mu;
        return nu;
    }
    return n;
}

/* the resting head pose and the centre's EAR from the candidates inside the mode's circle */
static void learn_from(dms_calib_t *c, const int *idx, int n, const mode_result_t *m)
{
    int k;
    double hy = median_in(c, c->samples, idx, n, S_HYAW, m->yaw, m->pitch, m->radius, 0, &k);
    if (k) {
        c->head_yaw = hy;
        c->head_pitch = median_in(c, c->samples, idx, n, S_HPITCH, m->yaw, m->pitch, m->radius, 0, &k);
    }
    c->centre_ear = median_in(c, c->samples, idx, n, S_EAR, m->yaw, m->pitch, m->radius, 1, &k);
}

static void check(dms_calib_t *c, const dms_config_t *cfg, double t, int force, dms_evlist_t *ev)
{
    if ((c->qual_s < C_.provisional_min_s && !force) || c->samples_r.n < 3) return;
    mode_result_t m;
    int n = ring_index(&c->samples_r, c->idx_all);
    if (!histogram_mode(c, cfg, c->samples, c->idx_all, n, NULL, 1.0, &m)) return;
    int nc = candidates(c, cfg, &m);
    int eyes;
    if (!road_mode(c, cfg, c->samples, c->idx_cand, nc, &m, &eyes)) return;
    c->fraction = m.fraction;
    int passed = 0, weak = 0;
    if (c->qual_s >= C_.collect_s && m.fraction >= C_.confidence_fraction) {
        passed = 1;
    } else if (c->qual_s >= C_.min_collect_s) {
        int deadline = isfinite(c->face_t0) && t - c->face_t0 >= C_.ready_deadline_s;
        /* an eyes-only mode that overrides the weighted one holds the early pass (the deadline still counts) */
        if ((m.fraction >= C_.early_fraction && !eyes) || (deadline && m.fraction >= C_.deadline_fraction)) {
            passed = stable(c, cfg, c->idx_cand, nc, &m);
            weak = passed && m.fraction < C_.early_fraction;   /* the looser deadline share: tentative too */
        }
    }
    const int tentative = (force && !passed) || weak;
    if (tentative) passed = 1;   /* the deadline: ready on the best estimate, conservatively */
    if (passed) {
        double moved = c->has_centre ? sqrt(dms_py_sq(m.yaw - c->yaw) + dms_py_sq(m.pitch - c->pitch)) : 0.0;
        set_centre(c, m.yaw, m.pitch, m.radius, DMS_CAL_CALIBRATED, DMS_SRC_STAGE1);
        learn_from(c, c->idx_cand, nc, &m);
        /* an early pass keeps collecting: at collect_s the full Stage 1 runs again */
        c->confirming = c->qual_s < C_.collect_s || tentative;
        if (!c->confirming) {
            dms_ring_clear(&c->samples_r);
            c->samples_dirty = 1;
        }
        c->last_ema_t = t;
        reset_anchor(c);
        c->tentative = tentative;
        c->confidence = tentative ? 0.0 : 1.0;
        c->last_check_qs = c->qual_s;
        if (!c->ready) {
            c->ready = 1;   /* the initial calibration of this epoch: detection is ready (once) */
            dms_ev_push(ev, DMS_EV_CALIBRATED, t, t, m.radius, tentative ? "tentative" : "stage1", 0, 0);
        } else {
            dms_ev_push(ev, DMS_EV_RECENTRED, t, t, moved, "stage1", 0, 0);
        }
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

/* Calibration._head_ready: no gaze sample by the deadline - ready on the head alone, tentatively */
static void head_ready(dms_calib_t *c, const dms_config_t *cfg, double t, dms_evlist_t *ev)
{
    int n = c->heads_r.n;
    for (int k = 0; k < n; ++k) c->scratch[k] = c->heads[dms_ring_at(&c->heads_r, k)][0];
    double hy = dms_median(c->scratch, n);
    for (int k = 0; k < n; ++k) c->scratch[k] = c->heads[dms_ring_at(&c->heads_r, k)][1];
    double hp = dms_median(c->scratch, n);
    set_centre(c, hy, hp, C_.default_radius_deg, DMS_CAL_CALIBRATED, DMS_SRC_STAGE1);
    c->head_yaw = hy;
    c->head_pitch = hp;
    c->confirming = 1;
    c->last_ema_t = t;
    reset_anchor(c);
    c->tentative = 1;
    c->confidence = 0.0;
    c->last_check_qs = c->qual_s;
    c->ready = 1;
    dms_ev_push(ev, DMS_EV_CALIBRATED, t, t, C_.default_radius_deg, "head", 0, 0);
}

/* Calibration._confirm: the full Stage 1 on the whole collection after an early pass */
static void confirm(dms_calib_t *c, const dms_config_t *cfg, double t, dms_evlist_t *ev)
{
    mode_result_t m;
    int n = ring_index(&c->samples_r, c->idx_all);
    if (n < 3 || !histogram_mode(c, cfg, c->samples, c->idx_all, n, NULL, 1.0, &m)) {
        c->confirming = 0;
        dms_ring_clear(&c->samples_r);
        c->samples_dirty = 1;
        return;
    }
    int nc = candidates(c, cfg, &m);
    int eyes;
    if (!road_mode(c, cfg, c->samples, c->idx_cand, nc, &m, &eyes)) return;
    if (m.fraction < C_.confidence_fraction) {
        if (c->qual_s >= C_.max_collect_s) {
            c->confirming = 0;
            dms_ring_clear(&c->samples_r);
            c->samples_dirty = 1;
            if (!c->low_conf_emitted) {
                c->low_conf_emitted = 1;
                dms_ev_push(ev, DMS_EV_CALIBRATION_LOW_CONFIDENCE, t, t, m.fraction, "", 0, 0);
            }
        }
        return;
    }
    c->tentative = 0;
    double dy = m.yaw - c->yaw, dp = m.pitch - c->pitch;
    double d = sqrt(dy * dy + dp * dp);
    set_centre(c, m.yaw, m.pitch, m.radius, DMS_CAL_CALIBRATED, DMS_SRC_STAGE1);
    int k;
    double hy = median_in(c, c->samples, c->idx_cand, nc, S_HYAW, m.yaw, m.pitch, m.radius, 0, &k);
    if (k) {
        c->head_yaw = hy;
        c->head_pitch = median_in(c, c->samples, c->idx_cand, nc, S_HPITCH, m.yaw, m.pitch, m.radius, 0, &k);
    }
    c->centre_ear = median_in(c, c->samples, c->idx_cand, nc, S_EAR, m.yaw, m.pitch, m.radius, 1, &k);
    c->confirming = 0;
    dms_ring_clear(&c->samples_r);
    c->samples_dirty = 1;
    c->last_ema_t = t;
    reset_anchor(c);
    dms_ev_push(ev, DMS_EV_RECENTRED, t, t, d, "confirm", 0, 0);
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
static void recheck(dms_calib_t *c, const dms_config_t *cfg, double t, dms_evlist_t *ev)
{
    int relock = c->unsettled;   /* after a camera bump / seat slide the post-bump window decides at any distance */
    double min_s = relock ? C_.bump_relock_s : C_.recentre_min_s;
    if (c->win_r.n < (int)C_.recentre_min_samples || c->qual_s - c->win_start_qs < min_s) return;
    mode_result_t m;
    int n = ring_index(&c->win_r, c->idx_all);
    int eyes;
    if (!road_mode(c, cfg, c->win, c->idx_all, n, &m, &eyes) || m.fraction < C_.confidence_fraction) return;
    double dy = m.yaw - c->yaw, dp = m.pitch - c->pitch;
    double d = sqrt(dy * dy + dp * dp);
    if (c->tentative && d <= c->radius) c->tentative = 0;   /* a confident window confirms the tentative centre */
    int k;
    double ear_w = median_in(c, c->win, c->idx_all, n, S_EAR, m.yaw, m.pitch, m.radius, 1, &k);
    int posture = isfinite(c->posture_t) && t - c->posture_t <= C_.posture_hold_s;
    const char *detail;
    if (relock) {
        c->unsettled = 0;
        if (d < C_.recentre_refine_deg) return;
        detail = "bump";
    } else {
        if (d <= c->radius) c->has_far = 0;
        double threshold = posture ? C_.recentre_posture_deg : C_.recentre_drift_deg;
        if (c->refine) {
            c->refine = 0;
            threshold = dms_py_min(threshold, C_.recentre_refine_deg);
        }
        if (d < threshold) return;
        detail = posture ? "posture" : "drift";
        if (d > c->radius && !posture) {
            /* a long look elsewhere was learned: re-lock when two checks agree; never DOWN to a phone / the lap */
            double hp_w = median_in(c, c->win, c->idx_all, n, S_HPITCH, m.yaw, m.pitch, m.radius, 1, &k);
            int lower_eyes = isfinite(ear_w) && isfinite(c->centre_ear) && ear_w * C_.plausible_ear_ratio <= c->centre_ear;
            int lower_head = isfinite(hp_w) && isfinite(c->head_pitch) && hp_w <= c->head_pitch - C_.plausible_head_deg;
            if (dp <= -C_.plausible_up_deg && (lower_eyes || lower_head)) {
                c->has_far = 0;
                return;
            }
            if (!c->has_far || dms_py_sq(m.yaw - c->far_y) + dms_py_sq(m.pitch - c->far_p) > C_.stable_deg * C_.stable_deg) {
                c->has_far = 1;
                c->far_y = m.yaw;
                c->far_p = m.pitch;
                return;
            }
            detail = "relock";
        }
    }
    double hy = median_in(c, c->win, c->idx_all, n, S_HYAW, m.yaw, m.pitch, m.radius, 0, &k);
    if (k) {
        c->head_yaw = hy;
        c->head_pitch = median_in(c, c->win, c->idx_all, n, S_HPITCH, m.yaw, m.pitch, m.radius, 0, &k);
    }
    if (isfinite(ear_w)) c->centre_ear = ear_w;
    if (strcmp(detail, "posture") == 0 && d > c->radius) {
        /* the old road is off the road now: Stage 1 again, from the new mode */
        set_centre(c, m.yaw, m.pitch, m.radius, DMS_CAL_PROVISIONAL, DMS_SRC_RECENTRE);
        restart_stage1(c);
        detail = "posture_large";
    } else if (strcmp(detail, "bump") == 0 || strcmp(detail, "relock") == 0) {
        c->tentative = 0;
        set_centre(c, m.yaw, m.pitch, m.radius, DMS_CAL_CALIBRATED, DMS_SRC_RECENTRE);   /* a wrong centre: at once */
        c->last_ema_t = t;
        reset_anchor(c);
        c->refine = 1;
    } else {
        /* drift / posture: the centre glides to the new mode */
        set_centre(c, c->yaw, c->pitch, m.radius, DMS_CAL_CALIBRATED, DMS_SRC_RECENTRE);
        c->has_glide = 1;
        c->glide_y = m.yaw;
        c->glide_p = m.pitch;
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
    if (!(f->calib_ok || !f->speed_known)) {
        c->posture_since = NAN;   /* a posture change must hold posture_persist_s at speed */
        return;
    }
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
    dms_ring_clear(&c->lid_r);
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
    if (!(f->tracking && isfinite(f->head_yaw) && isfinite(f->box_x) && isfinite(f->iod))) return;
    if (isfinite(c->motion_t) && f->t - c->motion_t < 0.5) return;
    c->motion_t = f->t;
    double *slot = c->motion[dms_ring_push(&c->motion_r)];
    slot[0] = f->t;
    slot[1] = f->head_yaw;
    slot[2] = f->head_pitch;
    slot[3] = f->box_x;
    slot[4] = f->box_y;
    slot[5] = f->iod;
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
    if (n_short < 3 || n_long < 4 || long_last - long_first < C_.bump_min_long_s) {
        c->bump_since = NAN;
        return;
    }
    double ms[5], ml[5];
    for (int k = 1; k <= 5; ++k) {
        ms[k - 1] = motion_median(c, k, s_lo, 0.0, 1);
        ml[k - 1] = motion_median(c, k, l_lo, l_hi, 0);
    }
    double hy = ms[0] - ml[0], hp = ms[1] - ml[1];
    double dh = sqrt(hy * hy + hp * hp);
    double bx = ms[2] - ml[2], by = ms[3] - ml[3];
    double shift = dms_degrees(sqrt(bx * bx + by * by) / cfg->front_end.focal_scale);
    int same_size = ml[4] > 0.0 && fabs(ms[4] / ml[4] - 1.0) <= C_.bump_iod_ratio;
    if (shift >= C_.bump_ray_deg && same_size && dh <= C_.bump_head_deg) {
        if (!isfinite(c->bump_since)) c->bump_since = f->t;
        if (f->t - c->bump_since >= C_.bump_persist_s) {
            reset_motion(c);
            if (c->status == DMS_CAL_CALIBRATED) {
                dms_ring_clear(&c->win_r);
                c->win_start_qs = c->qual_s;
                c->last_recheck_qs = c->qual_s;
                c->refine = 0;
                c->has_pose_ref = 0;
                c->posture_since = NAN;
                c->has_glide = 0;
            } else {
                restart_stage1(c);   /* Stage 1 learned from the old view: start again */
            }
            c->unsettled = 1;
            dms_ev_push(ev, DMS_EV_CAMERA_BUMP, f->t, f->t - C_.bump_persist_s, shift, "", 0, 0);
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

static void begin_pending(dms_calib_t *c)
{
    c->change_pending = 1;
    c->post_gap_s = 0.0;
    dms_ring_clear(&c->post_r);
    dms_ring_clear(&c->post_sig_r);
}

void dms_calib_begin_compare(dms_calib_t *c, const dms_config_t *cfg)
{
    if (c->change_pending || !isfinite(c->recent_iod)) return;
    c->has_pre_gap = 1;
    c->pre_iod = c->recent_iod;
    c->pre_bx = c->recent_bx;
    c->pre_by = c->recent_by;
    c->pre_has_sig = dms_calib_signature(c, cfg, c->pre_sig);
    c->gap_start_t = NAN;
    begin_pending(c);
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
        if (gap >= need && c->gap_stationary && c->has_pre_gap) begin_pending(c);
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
static void push_row(double *s, double qual_s, const dms_calib_frame_t *f)
{
    s[S_QUAL] = qual_s;
    s[S_YAW] = f->gaze_yaw;
    s[S_PITCH] = f->gaze_pitch;
    s[S_HYAW] = f->head_yaw;
    s[S_HPITCH] = f->head_pitch;
    s[S_EAR] = f->ear;
    s[S_IX] = f->iris_x;
    s[S_IY] = f->iris_y;
}

void dms_calib_update(dms_calib_t *c, const dms_config_t *cfg, const dms_calib_frame_t *f, dms_evlist_t *ev)
{
    /* the readiness deadlines count from the face's first frame - with a known speed, from its first frame the
     * calibration may learn on (a parked start: the clock starts when the car drives off, not while parked) */
    if (f->face && !isfinite(c->face_t0) && (f->calib_ok || !f->speed_known)) c->face_t0 = f->t;
    if (f->face && isfinite(f->head_yaw) && isfinite(f->head_pitch) && (!isfinite(c->heads_t) || f->t - c->heads_t >= 0.5)) {
        c->heads_t = f->t;
        double *h = c->heads[dms_ring_push(&c->heads_r)];
        h[0] = f->head_yaw;
        h[1] = f->head_pitch;
    }
    glide_step(c, cfg, f->dt);
    if (c->tentative)
        c->confidence = 0.0;
    else if (c->confidence < 1.0)
        c->confidence = C_.confidence_ramp_s > 0.0 ? dms_py_min(1.0, c->confidence + f->dt / C_.confidence_ramp_s) : 1.0;
    update_baselines(c, cfg, f);
    driver_change(c, cfg, f, ev);
    if (c->change_pending) return;
    bump(c, cfg, f, ev);

    int qualifies = f->tracking && f->gaze_valid && f->calib_ok && isfinite(f->gaze_yaw);
    if (qualifies) {
        c->qual_s += f->dt;
        if (!isfinite(c->sample_t) || f->t - c->sample_t >= C_.sample_interval_s) {
            c->sample_t = f->t;
            if (c->status != DMS_CAL_CALIBRATED || c->confirming) {
                push_row(c->samples[dms_ring_push(&c->samples_r)], c->qual_s, f);
                while (c->samples_r.n > 0 && c->samples[c->samples_r.head][S_QUAL] < c->qual_s - C_.max_collect_s)
                    dms_ring_pop(&c->samples_r);
                c->samples_dirty = 1;
            }
            if (c->status == DMS_CAL_CALIBRATED) {
                ema(c, cfg, f);
                if (f->straight) {
                    push_row(c->win[dms_ring_push(&c->win_r)], c->qual_s, f);
                    while (c->win_r.n > 0 && c->win[c->win_r.head][S_QUAL] < c->qual_s - C_.recentre_window_s &&
                           c->win_r.n > (int)C_.recentre_min_samples)
                        dms_ring_pop(&c->win_r);
                }
            }
        }
    }
    if (c->status != DMS_CAL_CALIBRATED && qualifies && c->qual_s - c->last_check_qs >= C_.check_interval_s) {
        c->last_check_qs = c->qual_s;
        check(c, cfg, f->t, 0, ev);
    }
    /* detection begins at the latest ready_force_s after the face appeared (on any frame) */
    if (!c->ready && isfinite(c->face_t0) && f->t - c->face_t0 >= C_.ready_force_s) {
        if (c->samples_r.n >= 3)
            check(c, cfg, f->t, 1, ev);
        else if (c->heads_r.n >= 6 && f->calib_ok)
            head_ready(c, cfg, f->t, ev);
    }
    if (c->status == DMS_CAL_CALIBRATED && c->confirming && qualifies && c->qual_s >= C_.collect_s &&
        c->qual_s - c->last_check_qs >= C_.check_interval_s) {
        c->last_check_qs = c->qual_s;
        confirm(c, cfg, f->t, ev);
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
