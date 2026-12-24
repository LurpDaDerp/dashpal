/* Attentive-centre calibrator (dms/calibration.py): mode of an exponentially forgetting 2-D histogram on the
 * azimuthal-equidistant tangent plane around a reference direction, refined by the weighted median of the recent samples
 * within refine_radius_deg of the peak; long and short memories, mount-shift detector, young-memory re-check, gap check.
 *
 * Histogram counts live in the engine's pool (e->hist_pool[slot]); a hist_t with slot -1 keeps only its reference frame
 * (the head calibrator's short memory, whose counts are never read). The blurred-peak search scans a float32 blur and
 * re-evaluates every bin within 1e-4 (relative) of the float maximum in double, in numpy's exact operation order, so the
 * chosen bin is the reference's (the float blur's relative error is below 3e-6: sums of at most 2 x 21 non-negative terms).
 */
#include "dms_internal.h"

#define EPS_T 1e-6

static const dms_cfg_calibration_t *CC(const dms_engine_t *e) { return &e->c.calibration; }
static double *counts(dms_engine_t *e, const hist_t *h) { return e->hist_pool[(int)h->slot]; }

/* ------------------------------------------------------------------ decayed vector */
static void dv_init(decvec_t *d, double tau)
{
    memset(d, 0, sizeof *d);
    d->tau = tau;
}

static void dv_add(decvec_t *d, double t, const double *v, double w)
{
    if (d->has_t && isfinite(d->tau)) {
        double dt = t - d->t;
        double f = exp(-(dt > 0.0 ? dt : 0.0) / d->tau);
        d->s[0] *= f;
        d->s[1] *= f;
        d->s[2] *= f;
        d->m *= f;
    }
    d->t = t;
    d->has_t = 1;
    d->s[0] = d->s[0] + w * v[0];
    d->s[1] = d->s[1] + w * v[1];
    d->s[2] = d->s[2] + w * v[2];
    d->m += w;
}

static int dv_dir(const decvec_t *d, double *out)
{
    double n = sqrt(g_dot(d->s, d->s));
    if (!(n > 1e-12)) return 0;
    out[0] = d->s[0] / n;
    out[1] = d->s[1] / n;
    out[2] = d->s[2] / n;
    return 1;
}

int dv_dir_pub(const decvec_t *d, double *out) { return dv_dir(d, out); }

/* ------------------------------------------------------------------ histogram */
static void h_set_ref(hist_t *h, const double *r0)
{
    double u[3];
    g_unit(r0, u);
    memcpy(h->r0, u, sizeof u);
    g_q_of(h->r0, h->Q, 0);
}

static void h_create(dms_engine_t *e, hist_t *h, int slot, double tau, const double *r0)
{
    memset(h, 0, sizeof *h);
    h->live = 1;
    h->slot = (int8_t)slot;
    h->tau = tau;
    h->scale = 1.0;
    if (slot >= 0) memset(e->hist_pool[slot], 0, sizeof e->hist_pool[slot]);
    h_set_ref(h, r0);
}

static void h_adv(dms_engine_t *e, hist_t *h, double t)
{
    if (h->has_t && isfinite(h->tau)) {
        double dt = t - h->t;
        h->scale *= exp(-(dt > 0.0 ? dt : 0.0) / h->tau);
        if (h->scale < 1e-6) {
            if (h->slot >= 0) {
                double *c = counts(e, h);
                for (int k = 0; k < DMS_HN2; k++) c[k] *= h->scale;
            }
            h->scale = 1.0;
        }
    }
    h->t = !h->has_t ? t : (h->t > t ? h->t : t);
    if (!h->has_t) h->t = t;
    h->has_t = 1;
}

static void h_xy_Q(const double *Q, const double *g, double *x, double *y)
{
    double d[3];
    g_mv(Q, g, d);
    double th = atan2(g_py_hypot(d[0], d[1]), -d[2]) * DMS_RAD2DEG;
    double ph = atan2(d[1], d[0]);
    *x = th * cos(ph);
    *y = th * sin(ph);
}

static void h_vec_Q(const double *Q, double x, double y, double *out)
{
    double th = g_py_hypot(x, y) * DMS_DEG2RAD;
    double ph = atan2(y, x);
    double d[3] = {sin(th) * cos(ph), sin(th) * sin(ph), -cos(th)};
    g_mtv(Q, d, out);
}

static int h_bin(const dms_engine_t *e, double x, double y, int *i, int *j)
{
    double h = CC(e)->half_range_deg, b = CC(e)->bin_deg;
    if (fabs(x) >= h || fabs(y) >= h) return 0;
    int ii = (int)((x + h) / b), jj = (int)((y + h) / b);
    if (ii >= DMS_HN || jj >= DMS_HN) return 0;
    *i = ii;
    *j = jj;
    return 1;
}

static int h_add(dms_engine_t *e, hist_t *h, double t, const double *g, double w)
{
    OPS(OP_HIST_ADD, 1);
    h_adv(e, h, t);
    double x, y;
    int i, j;
    h_xy_Q(h->Q, g, &x, &y);
    if (!h_bin(e, x, y, &i, &j)) return 0;
    if (h->slot >= 0) {
        counts(e, h)[i * DMS_HN + j] += w / h->scale;
        h->any = 1;
    }
    return 1;
}

static int h_mass_pos(dms_engine_t *e, hist_t *h, double t, int adv)
{
    if (adv) h_adv(e, h, t);
    return h->any && h->scale > 0.0;
}

/* blur kernel: k[d] = exp(-0.5 (d / sig)^2), d = -r..r */
static int h_kernel(const dms_engine_t *e, double *k)
{
    double sig = CC(e)->search_sigma_deg / CC(e)->bin_deg;
    int r = (int)ceil(2.5 * sig);
    if (r < 1) r = 1;
    if (2 * r + 1 > DMS_BLUR_TAPS_MAX) r = (DMS_BLUR_TAPS_MAX - 1) / 2;
    for (int d = -r; d <= r; d++) {
        double x = (double)d / sig;
        k[d + r] = exp(-0.5 * (x * x));
    }
    return r;
}

/* exact double value of the blurred histogram at (i, j), in numpy's order (rows first, then columns, taps d = -r..r) */
static double h_blur_at(const double *c, const double *k, int r, int i, int j)
{
    OPS(OP_BLUR_EXACT, (2 * r + 1) * (2 * r + 2));
    const int n = DMS_HN;
    double bl = 0.0;
    int first = 1;
    for (int d = -r; d <= r; d++) {
        int m = j - d;
        if (m < 0 || m >= n) continue;
        double tmp = 0.0;
        int f2 = 1;
        for (int d2 = -r; d2 <= r; d2++) {
            int ii = i - d2;
            if (ii < 0 || ii >= n) continue;
            double p = k[d2 + r] * c[ii * n + m];
            tmp = f2 ? 0.0 + p : tmp + p;
            f2 = 0;
        }
        double p2 = k[d + r] * tmp;
        bl = first ? 0.0 + p2 : bl + p2;
        first = 0;
    }
    return bl;
}

/* (i, j) of the maximum of the blurred histogram (numpy argmax: first in row-major order) */
static int h_peak(dms_engine_t *e, hist_t *h, int *pi, int *pj)
{
    if (h->slot < 0 || !h->any) return 0;
    const double *c = counts(e, h);
    const int n = DMS_HN;
    double k[DMS_BLUR_TAPS_MAX];
    float kf[DMS_BLUR_TAPS_MAX];
    int r = h_kernel(e, k);
    for (int q = 0; q < 2 * r + 1; q++) kf[q] = (float)k[q];
    float *tmp = e->blur_tmp, *bl = e->blur_bl;
    /* pass 1 (rows): tmp[i][:] = sum_d k[d] c[i - d][:]; rows of c that are all zero are skipped */
    uint8_t rownz[DMS_HN];
    for (int i = 0; i < n; i++) {
        rownz[i] = 0;
        const double *ci = c + i * n;
        for (int j = 0; j < n; j++)
            if (ci[j] != 0.0) {
                rownz[i] = 1;
                break;
            }
    }
    uint8_t tmpnz[DMS_HN];
    for (int i = 0; i < n; i++) {
        float *ti = tmp + i * n;
        for (int j = 0; j < n; j++) ti[j] = 0.0f;
        tmpnz[i] = 0;
        for (int d = -r; d <= r; d++) {
            int ii = i - d;
            if (ii < 0 || ii >= n || !rownz[ii]) continue;
            tmpnz[i] = 1;
            const double *ci = c + ii * n;
            float kv = kf[d + r];
            OPS(OP_BLUR_F, n);
            for (int j = 0; j < n; j++) ti[j] += kv * (float)ci[j];
        }
    }
    /* pass 2 (columns) and the float maximum */
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float *bi = bl + i * n;
        const float *ti = tmp + i * n;
        if (!tmpnz[i]) {
            for (int j = 0; j < n; j++) bi[j] = 0.0f;
            continue;
        }
        OPS(OP_BLUR_F, n * (2 * r + 1));
        for (int j = 0; j < n; j++) {
            float s = 0.0f;
            int lo = j - r < 0 ? 0 : j - r, hi = j + r >= n ? n - 1 : j + r;
            for (int m = lo; m <= hi; m++) s += kf[j - m + r] * ti[m];
            bi[j] = s;
            if (s > mx) mx = s;
        }
    }
    /* exact re-check of the candidates */
    float thr = mx * (1.0f - 1e-4f);
    int best = -1, ncand = 0;
    double bv = -1.0;
    for (int q = 0; q < n * n; q++) {
        if (bl[q] < thr) continue;
        if (++ncand > 256) break;
        double v = h_blur_at(c, k, r, q / n, q % n);
        if (best < 0 || v > bv) {
            best = q;
            bv = v;
        }
    }
    if (ncand > 256) {      /* a near-flat field: evaluate every bin exactly */
        best = -1;
        for (int q = 0; q < n * n; q++) {
            double v = h_blur_at(c, k, r, q / n, q % n);
            if (best < 0 || v > bv) {
                best = q;
                bv = v;
            }
        }
    }
    if (best < 0) return 0;
    *pi = best / n;
    *pj = best % n;
    return 1;
}

static int h_peak_vec(dms_engine_t *e, hist_t *h, double *out)
{
    int i, j;
    if (!h_peak(e, h, &i, &j)) return 0;
    double hr = CC(e)->half_range_deg, b = CC(e)->bin_deg;
    h_vec_Q(h->Q, -hr + (i + 0.5) * b, -hr + (j + 0.5) * b, out);
    return 1;
}

/* the reference estimate: blurred peak, then the mass centroid of raw counts within refine_radius_hist_deg */
static int h_mode(dms_engine_t *e, hist_t *h, double *out)
{
    int i, j;
    if (!h_peak(e, h, &i, &j)) return 0;
    const dms_cfg_calibration_t *c = CC(e);
    const double *cnt = counts(e, h);
    int n = DMS_HN;
    int rr = (int)ceil(c->refine_radius_hist_deg / c->bin_deg);
    int i0 = i - rr < 0 ? 0 : i - rr, i1 = i + rr + 1 > n ? n : i + rr + 1;
    int j0 = j - rr < 0 ? 0 : j - rr, j1 = j + rr + 1 > n ? n : j + rr + 1;
    /* the sample scratch arrays are free here (h_mode runs only when the refinement found no sample) */
    double *blk = e->sc_x, *bi = e->sc_y, *bj = e->sc_w;
    int m = 0;
    for (int a = i0; a < i1; a++)
        for (int b2 = j0; b2 < j1; b2++) {
            if (m >= DMS_CAP_CAL_SAMPLES) break;
            double in = ((double)((a - i) * (a - i) + (b2 - j) * (b2 - j)) * (c->bin_deg * c->bin_deg)) <= c->refine_radius_hist_deg * c->refine_radius_hist_deg;
            double v = cnt[a * n + b2] * in;
            blk[m] = v;
            bi[m] = v * a;
            bj[m] = v * b2;
            m++;
        }
    double ws = g_np_sum(blk, m);
    if (!(ws > 0)) return 0;
    double hr = c->half_range_deg, b = c->bin_deg;
    double x = -hr + (g_np_sum(bi, m) / ws + 0.5) * b;
    double y = -hr + (g_np_sum(bj, m) / ws + 0.5) * b;
    h_vec_Q(h->Q, x, y, out);
    return 1;
}

/* map the counts of src (frame Qsrc) into dst's grid (frame Qdst), adding raw counts in row-major order of src */
static void h_map_counts(dms_engine_t *e, const double *src, const double *Qsrc, double *dst, const double *Qdst, uint8_t *any)
{
    double hr = CC(e)->half_range_deg, b = CC(e)->bin_deg;
    *any = 0;
    for (int q = 0; q < DMS_HN2; q++) {
        double m = src[q];
        if (!(m > 0)) continue;
        OPS(OP_HIST_MAP, 1);
        double v[3], x, y;
        int i, j;
        h_vec_Q(Qsrc, -hr + ((q / DMS_HN) + 0.5) * b, -hr + ((q % DMS_HN) + 0.5) * b, v);
        h_xy_Q(Qdst, v, &x, &y);
        if (h_bin(e, x, y, &i, &j)) {
            dst[i * DMS_HN + j] += m;
            *any = 1;
        }
    }
}

static void h_recentre(dms_engine_t *e, hist_t *h, const double *r_new)
{
    double Qold[9];
    memcpy(Qold, h->Q, sizeof Qold);
    h_set_ref(h, r_new);
    if (h->slot < 0) return;
    double *scratch = e->hist_pool[DMS_CAP_HIST_SLOTS - 1];
    double *c = counts(e, h);
    memcpy(scratch, c, sizeof(double) * DMS_HN2);
    memset(c, 0, sizeof(double) * DMS_HN2);
    h_map_counts(e, scratch, Qold, c, h->Q, &h->any);
}

static int allclose3(const double *a, const double *b)
{
    for (int k = 0; k < 3; k++)
        if (!(fabs(a[k] - b[k]) <= 1e-8 + 1e-5 * fabs(b[k]))) return 0;
    return 1;
}

static void h_copy_from(dms_engine_t *e, hist_t *dst, const hist_t *src)
{
    double *dc = counts(e, dst);
    const double *sc = e->hist_pool[(int)src->slot];
    double f = src->scale / dst->scale;
    if (!allclose3(src->r0, dst->r0)) {
        /* src recentred onto dst's reference (Python: deepcopy + recentre(self.r0), whose set_ref re-normalises r0) */
        double ru[3], Qn[9];
        g_unit(dst->r0, ru);
        g_q_of(ru, Qn, 0);
        double *scratch = e->hist_pool[DMS_CAP_HIST_SLOTS - 1];
        memset(scratch, 0, sizeof(double) * DMS_HN2);
        uint8_t any;
        h_map_counts(e, sc, src->Q, scratch, Qn, &any);
        for (int q = 0; q < DMS_HN2; q++) dc[q] = scratch[q] * f;
        dst->any = any;
    } else {
        for (int q = 0; q < DMS_HN2; q++) dc[q] = sc[q] * f;
        dst->any = src->any;
    }
    if (src->has_t) {
        dst->t = src->t;
        dst->has_t = 1;
    }
}

/* ------------------------------------------------------------------ weighted median */
static double weighted_median(dms_engine_t *e, const double *x, const double *w, int n)
{
    int *idx = e->sc_idx, *tmp = e->sc_tmp;
    g_argsort_stable(x, n, idx, tmp);
    /* cumulative weights in sorted order, then the first index reaching half the total (searchsorted 'left') */
    double *cw = e->sc_d;
    double s = 0.0;
    for (int k = 0; k < n; k++) {
        s = (k == 0) ? w[idx[0]] : s + w[idx[k]];
        cw[k] = s;
    }
    double half = 0.5 * cw[n - 1];
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (cw[mid] < half)
            lo = mid + 1;
        else
            hi = mid;
    }
    int k = lo < n - 1 ? lo : n - 1;
    return x[idx[k]];
}

/* ------------------------------------------------------------------ calibrator */
void calib_init(dms_engine_t *e, calib_t *k, int slot_L, int slot_S, int slot_F, int32_t shift, double young_s, uint8_t gap_check)
{
    memset(k, 0, sizeof *k);
    k->slot_L = (int8_t)slot_L;
    k->slot_S = (int8_t)slot_S;
    k->slot_F = (int8_t)slot_F;
    k->shift = shift;
    k->young_s = young_s;
    k->gap_check = gap_check;
    calib_reset(e, k);
}

void calib_reset(dms_engine_t *e, calib_t *k)
{
    const dms_cfg_calibration_t *c = CC(e);
    int8_t sL = k->slot_L, sS = k->slot_S, sF = k->slot_F;
    int32_t shift = k->shift;
    double young_s = k->young_s;
    uint8_t gap_check = k->gap_check;
    memset(k, 0, sizeof *k);
    k->slot_L = sL;
    k->slot_S = sS;
    k->slot_F = sF;
    k->shift = shift;
    k->young_s = young_s;
    k->gap_check = gap_check;
    k->t_sample = k->t_update = k->t_face_cnt = -INFINITY;
    dv_init(&k->ray_L, c->tau_s);
    dv_init(&k->ray_S, c->tau_short_s);
    dv_init(&k->head_L, c->tau_s);
    dv_init(&k->head_S, c->tau_short_s);
    dv_init(&k->gaze_L, c->tau_s);
    dv_init(&k->gaze_S, c->tau_short_s);
    dv_init(&k->mass_S, c->tau_short_s);
    dv_init(&k->out_S, c->tau_short_s);
    k->fresh_collect = c->gap_collect_s;
    k->long_since = -INFINITY;
}

static void cal_event(calib_t *k, int kind, double t, double v)
{
    if (k->n_ev >= 4) {
        k->ev_lost++;
        return;
    }
    {
        k->ev_kind[k->n_ev] = kind;
        k->ev_t[k->n_ev] = t;
        k->ev_v[k->n_ev] = v;
        k->n_ev++;
    }
}

static const double FWD[3] = {0.0, 0.0, -1.0};

static void add_sample(dms_engine_t *e, calib_t *k, double t, const double *g, double wd)
{
    const dms_cfg_calibration_t *c = CC(e);
    int admit = !(c->gate == DMS_CALIBRATION_GATE_HARD && k->calibrated && k->has_centre && g_ang_deg(g, k->centre) > c->gate_deg);
    if (!k->hL.live) {
        h_create(e, &k->hL, k->slot_L, c->tau_s, g);
        h_create(e, &k->hS, k->slot_S, c->tau_short_s, g);
    }
    if (admit) h_add(e, &k->hL, t, g, wd);
    int inside = h_add(e, &k->hS, t, g, wd);
    dv_add(&k->out_S, t, FWD, inside ? 0.0 : wd);
    if (k->has_fresh) {
        if (!k->hF.live) h_create(e, &k->hF, k->slot_F, INFINITY, k->hL.r0);
        h_add(e, &k->hF, t, g, wd);
    }
    dv_add(&k->mass_S, t, FWD, wd);
    dv_add(&k->gaze_L, t, g, 1.0);
    dv_add(&k->gaze_S, t, g, 1.0);
    if (c->refine == DMS_CALIBRATION_REFINE_MEDIAN) {
        if (k->s_n >= DMS_CAP_CAL_SAMPLES) {
            k->s_head = (k->s_head + 1) % DMS_CAP_CAL_SAMPLES;
            k->s_n--;
            ring_overflow(e);
        }
        int q = (k->s_head + k->s_n) % DMS_CAP_CAL_SAMPLES;
        k->s_t[q] = t;
        memcpy(k->s_g[q], g, 3 * sizeof(double));
        k->s_w[q] = wd;
        k->s_adm[q] = (uint8_t)admit;
        k->s_n++;
        while (k->s_n && k->s_t[k->s_head] < t - c->refine_keep_s) {
            k->s_head = (k->s_head + 1) % DMS_CAP_CAL_SAMPLES;
            k->s_n--;
        }
    }
}

/* weighted median of the samples within refine_radius_deg of the peak of h; returns 0 (None) when h is empty */
static int refined(dms_engine_t *e, calib_t *k, hist_t *h, double t, double tau, int is_long, int has_since, double since, double *out)
{
    const dms_cfg_calibration_t *c = CC(e);
    double pv[3];
    if (!h_peak_vec(e, h, pv)) return 0;
    if (k->s_n == 0) return h_mode(e, h, out);
    double Q[9];
    g_q_of(pv, Q, 0);
    double *xs = e->sc_x, *ys = e->sc_y, *ws = e->sc_w;
    int m = 0;
#if DMS_ENGINE_FAST_GEOMETRY
    float Qf[9];
    for (int u = 0; u < 9; u++) Qf[u] = (float)Q[u];
#endif
    for (int a = 0; a < k->s_n; a++) {
        int q = (k->s_head + a) % DMS_CAP_CAL_SAMPLES;
        double T = k->s_t[q];
        int ok = 1;
        if (is_long) ok = k->s_adm[q] && (T >= k->long_since - EPS_T);
        if (has_since) ok = ok && (T >= since - EPS_T);
        if (!ok) continue;
        OPS(OP_REFINE_W, 1);
        double W = k->s_w[q];
#if DMS_ENGINE_FAST_GEOMETRY
        if (isfinite(tau)) {
            float age = (float)(t - T);
            W = (double)((float)W * expf(-(age > 0.0f ? age : 0.0f) / (float)tau));
        }
        if (!(W > 0)) continue;
        float g0 = (float)k->s_g[q][0], g1 = (float)k->s_g[q][1], g2 = (float)k->s_g[q][2];
        float D0 = Qf[0] * g0 + Qf[1] * g1 + Qf[2] * g2, D1 = Qf[3] * g0 + Qf[4] * g1 + Qf[5] * g2, D2 = Qf[6] * g0 + Qf[7] * g1 + Qf[8] * g2;
        float rho = sqrtf(D0 * D0 + D1 * D1);
        float ang = atan2f(rho, -D2) * (float)DMS_RAD2DEG;
        if (!(ang <= (float)c->refine_radius_deg)) continue;
        xs[m] = rho > 0.0f ? (double)(ang * (D0 / rho)) : (double)ang;
        ys[m] = rho > 0.0f ? (double)(ang * (D1 / rho)) : 0.0;
#else
        if (isfinite(tau)) {
            double age = t - T;
            W = W * exp(-(age > 0.0 ? age : 0.0) / tau);
        } else {
            W = W * 1.0;
        }
        W = W * 1.0;
        if (!(W > 0)) continue;
        double D[3];
        g_mv012(Q, k->s_g[q], D);
        double ang = atan2(g_hypot(D[0], D[1]), -D[2]) * DMS_RAD2DEG;
        if (!(ang <= c->refine_radius_deg)) continue;
        double ph = atan2(D[1], D[0]);
        xs[m] = ang * cos(ph);
        ys[m] = ang * sin(ph);
#endif
        OPS(OP_REFINE_SEL, 1);
        ws[m] = W;
        m++;
    }
    if (m == 0) return h_mode(e, h, out);
    double mx = weighted_median(e, xs, ws, m), my = weighted_median(e, ys, ws, m);
    double th = g_py_hypot(mx, my) * DMS_DEG2RAD;
    double p = atan2(my, mx);
    double d[3] = {sin(th) * cos(p), sin(th) * sin(p), -cos(th)};
    g_mtv(Q, d, out);
    return 1;
}

static int est(dms_engine_t *e, calib_t *k, hist_t *h, double t, int is_long, double *out)
{
    const dms_cfg_calibration_t *c = CC(e);
    if (c->refine == DMS_CALIBRATION_REFINE_MEDIAN) return refined(e, k, h, t, is_long ? c->tau_s : c->tau_short_s, is_long, 0, 0.0, out);
    return h_mode(e, h, out);
}

static void estimate(dms_engine_t *e, calib_t *k, double t)
{
    const dms_cfg_calibration_t *c = CC(e);
    if (!k->hL.live) return;
    double gS[3];
    int has_gS = dv_dir(&k->gaze_S, gS);
    if (k->out_S.m > 0.5 * k->mass_S.m && k->mass_S.m >= c->sample_dt_s * 5 && has_gS && g_ang_deg(gS, k->hL.r0) > c->recentre_deg) {
        h_recentre(e, &k->hL, gS);
        h_recentre(e, &k->hS, gS);
        if (k->hF.live) h_recentre(e, &k->hF, gS);
        k->out_S.s[0] = k->out_S.s[1] = k->out_S.s[2] = 0.0;
        k->out_S.m = 0.0;
    }
    h_adv(e, &k->hL, t);
    h_adv(e, &k->hS, t);
    double ev[3];
    int has_est = h_mass_pos(e, &k->hL, t, 0) ? est(e, k, &k->hL, t, 1, ev) : 0;
    k->has_short = 0;
    if ((k->shift != DMS_CALIBRATION_SHIFT_OFF || k->young_s > 0) && h_mass_pos(e, &k->hS, t, 0))
        k->has_short = (uint8_t)est(e, k, &k->hS, t, 0, k->short_est);
    if (has_est && g_ang_deg(ev, k->hL.r0) > c->recentre_deg) {
        h_recentre(e, &k->hL, ev);
        h_recentre(e, &k->hS, ev);
        if (k->hF.live) h_recentre(e, &k->hF, ev);
    }
    if (has_est) {
        memcpy(k->centre, ev, sizeof ev);
        k->has_centre = 1;
    }
    k->t_update = t;
}

static void replace_long(dms_engine_t *e, calib_t *k, double t, int from_short, double since)
{
    const dms_cfg_calibration_t *c = CC(e);
    if (from_short) {
        h_copy_from(e, &k->hL, &k->hS);
    } else if (k->hF.live) {
        int8_t slotL = k->hL.slot;
        k->hL = k->hF;
        k->hL.slot = slotL;
        k->hL.tau = c->tau_s;
        memcpy(e->hist_pool[(int)slotL], e->hist_pool[(int)k->hF.slot], sizeof(double) * DMS_HN2);
        h_copy_from(e, &k->hS, &k->hF);
    }
    k->long_since = since;
    double tmp[3];
    if (dv_dir(&k->ray_S, tmp)) {
        memcpy(k->ray_L.s, k->ray_S.s, sizeof tmp);
        k->ray_L.m = k->ray_S.m;
    }
    if (dv_dir(&k->head_S, tmp)) {
        memcpy(k->head_L.s, k->head_S.s, sizeof tmp);
        k->head_L.m = k->head_S.m;
    }
    if (dv_dir(&k->gaze_S, tmp)) {
        memcpy(k->gaze_L.s, k->gaze_S.s, sizeof tmp);
        k->gaze_L.m = k->gaze_S.m;
    }
    k->t_update = -INFINITY;
    estimate(e, k, t);
    k->has_shift_since = k->has_mount_since = 0;
    k->young_from = k->face_s;
    k->has_young_from = 1;
}

static void shift_check(dms_engine_t *e, calib_t *k, double t)
{
    const dms_cfg_calibration_t *c = CC(e);
    int young = k->young_s > 0 && k->has_young_from && k->face_s - k->young_from < k->young_s;
    int cond = ((k->shift != DMS_CALIBRATION_SHIFT_OFF || young) && k->has_short && k->has_centre && k->calibrated && k->mass_S.m >= c->short_min_s);
    double d = cond ? g_ang_deg(k->short_est, k->centre) : 0.0;
    if (!cond || d <= c->shift_deg) {
        k->has_shift_since = k->has_mount_since = 0;
        return;
    }
    if (!k->has_shift_since) {
        k->shift_since = t;
        k->has_shift_since = 1;
    }
    int mount = 0;
    int mount_mode = k->shift == DMS_CALIBRATION_SHIFT_MOUNT || k->shift == DMS_CALIBRATION_SHIFT_BOTH;
    int gaze_mode = k->shift == DMS_CALIBRATION_SHIFT_GAZE || k->shift == DMS_CALIBRATION_SHIFT_BOTH;
    if (mount_mode) {
        double rL[3], rS[3], gL[3], gS[3];
        int okL = dv_dir(&k->ray_L, rL), okS = dv_dir(&k->ray_S, rS);
        if (!okL || !okS) {
            okL = dv_dir(&k->head_L, rL);
            okS = dv_dir(&k->head_S, rS);
        }
        int okgL = dv_dir(&k->gaze_L, gL), okgS = dv_dir(&k->gaze_S, gS);
        if (okL && okS && okgL && okgS) {
            double a = c->ray_min_deg, b = c->ray_frac * g_ang_deg(gL, gS);
            mount = g_ang_deg(rL, rS) >= (a >= b ? a : b);
        }
    }
    if (mount) {
        if (!k->has_mount_since) {
            k->mount_since = t;
            k->has_mount_since = 1;
        }
    } else {
        k->has_mount_since = 0;
    }
    if (mount_mode && k->has_mount_since && t - k->mount_since >= c->mount_persist_s - EPS_T) {
        cal_event(k, CE_MOUNT, t, d);
        replace_long(e, k, t, 1, k->mount_since - 0.5 * c->tau_short_s);
    } else if (gaze_mode && t - k->shift_since >= c->shift_persist_s - EPS_T) {
        cal_event(k, CE_SHIFT, t, d);
        replace_long(e, k, t, 1, k->shift_since - 0.5 * c->tau_short_s);
    } else if (young && t - k->shift_since >= c->young_persist_s - EPS_T) {
        cal_event(k, CE_YOUNG, t, d);
        replace_long(e, k, t, 1, k->shift_since - 0.5 * c->tau_short_s);
    }
}

static void fresh_check(dms_engine_t *e, calib_t *k, double t)
{
    const dms_cfg_calibration_t *c = CC(e);
    if (!k->has_fresh || k->fresh_face_s < k->fresh_collect - EPS_T) return;
    double f[3];
    int has_f = 0;
    if (k->hF.live && h_mass_pos(e, &k->hF, t, 0)) {
        if (c->refine == DMS_CALIBRATION_REFINE_MEDIAN)
            has_f = refined(e, k, &k->hF, t, INFINITY, 0, 1, k->fresh_since, f);
        else
            has_f = h_mode(e, &k->hF, f);
    }
    if (has_f && k->has_centre && g_ang_deg(f, k->centre) > c->verify_deg) {
        cal_event(k, CE_GAP, t, g_ang_deg(f, k->centre));
        replace_long(e, k, t, 0, k->fresh_since);
    }
    k->has_fresh = 0;
    k->hF.live = 0;
}

static void start_fresh(calib_t *k, double t, double collect)
{
    k->fresh_since = t;
    k->has_fresh = 1;
    k->fresh_face_s = 0.0;
    k->fresh_collect = collect;
    k->hF.live = 0;
}

static int head_fast(dms_engine_t *e, calib_t *k, double t, const double *h)
{
    const dms_cfg_calibration_t *c = CC(e);
    if (!h || !c->still_gate) return 0;
    int found = -1;
    for (int a = k->hh_n - 1; a >= 0; a--) {
        int q = (k->hh_head + a) % DMS_CAP_HEAD_HIST;
        if (t - k->hh_t[q] >= c->sample_dt_s - EPS_T) {
            found = q;
            break;
        }
    }
    if (found < 0 || t - k->hh_t[found] > 2.5 * c->sample_dt_s) return 0;
    return g_ang_deg(h, k->hh_v[found]) / (t - k->hh_t[found]) > c->still_max_dps;
}

static int finite3(const double *v) { return v && isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]); }

double calib_recent_face_s(const dms_engine_t *e, const calib_t *k, double t)
{
    if (!k->has_face_dec) return 0.0;
    double a = t - k->t_face_dec;
    return k->face_dec * exp(-(a > 0.0 ? a : 0.0) / CC(e)->tau_s);
}

void calib_step(dms_engine_t *e, calib_t *k, double t, const double *gaze, const double *head, const double *ray, int learn)
{
    const dms_cfg_calibration_t *c = CC(e);
    k->n_ev = k->ev_lost = 0;
    if (!finite3(gaze)) return;
    double g[3], hv[3], rv[3];
    g_unit(gaze, g);
    if (k->gap_check && k->has_t_last_face && t - k->t_last_face >= c->gap_min_s && k->calibrated) start_fresh(k, t, c->gap_collect_s);
    k->t_last_face = t;
    k->has_t_last_face = 1;
    if (!learn) {   /* learning gate closed: no sample, no face time, the persistence clocks restart */
        k->has_shift_since = k->has_mount_since = 0;
        k->t_face_cnt = k->t_sample = -INFINITY;
        return;
    }
    const double *h = NULL, *r = NULL;
    if (finite3(head)) {
        g_unit(head, hv);
        h = hv;
    }
    if (finite3(ray)) {
        g_unit(ray, rv);
        r = rv;
    }
    int elapsed = c->sample_weight == DMS_CALIBRATION_SAMPLE_WEIGHT_ELAPSED;
    if (t - k->t_face_cnt >= c->sample_dt_s - EPS_T) {
        double fdt = c->sample_dt_s;
        if (elapsed && isfinite(k->t_face_cnt)) {
            double a = t - k->t_face_cnt;
            a = a >= c->sample_dt_s ? a : c->sample_dt_s;
            fdt = a <= c->max_sample_s ? a : c->max_sample_s;
        }
        k->face_s += fdt;
        k->face_dec = calib_recent_face_s(e, k, t) + fdt;
        k->t_face_dec = t;
        k->has_face_dec = 1;
        if (k->has_fresh) k->fresh_face_s += fdt;
        k->t_face_cnt = t;
    }
    if (t - k->t_sample >= c->sample_dt_s - EPS_T) {
        if (head_fast(e, k, t, h)) {
            k->n_still_rejected++;
        } else {
            double dts = c->sample_dt_s;
            if (elapsed && isfinite(k->t_sample)) {
                double a = t - k->t_sample;
                a = a >= c->sample_dt_s ? a : c->sample_dt_s;
                dts = a <= c->max_sample_s ? a : c->max_sample_s;
            }
            add_sample(e, k, t, g, dts);
            k->t_sample = t;
            if (r) {
                dv_add(&k->ray_L, t, r, 1.0);
                dv_add(&k->ray_S, t, r, 1.0);
            }
            if (h) {
                dv_add(&k->head_L, t, h, 1.0);
                dv_add(&k->head_S, t, h, 1.0);
            }
        }
    }
    if (h) {
        if (k->hh_n >= DMS_CAP_HEAD_HIST) {
            k->hh_head = (k->hh_head + 1) % DMS_CAP_HEAD_HIST;
            k->hh_n--;
            ring_overflow(e);
        }
        int q = (k->hh_head + k->hh_n) % DMS_CAP_HEAD_HIST;
        k->hh_t[q] = t;
        memcpy(k->hh_v[q], h, 3 * sizeof(double));
        k->hh_n++;
        while (k->hh_n && k->hh_t[k->hh_head] < t - 1.0) {
            k->hh_head = (k->hh_head + 1) % DMS_CAP_HEAD_HIST;
            k->hh_n--;
        }
    }
    if (t - k->t_update >= c->update_dt_s - EPS_T) {
        estimate(e, k, t);
        if (!k->calibrated && k->face_s >= c->startup_s - EPS_T && k->has_centre) {
            k->calibrated = 1;
            k->young_from = k->face_s;
            k->has_young_from = 1;
            cal_event(k, CE_CALIBRATED, t, k->face_s);
        }
        shift_check(e, k, t);
        fresh_check(e, k, t);
    }
}

/* test hook: the blurred-peak search on caller-supplied counts (DMS_HN x DMS_HN, row-major), using the scratch slot */
int dms_test_hist_peak(dms_engine_t *e, const double *c, int *pi, int *pj)
{
    hist_t h;
    memset(&h, 0, sizeof h);
    h.live = 1;
    h.slot = DMS_CAP_HIST_SLOTS - 1;
    h.scale = 1.0;
    memcpy(e->hist_pool[(int)h.slot], c, sizeof(double) * DMS_HN2);
    for (int q = 0; q < DMS_HN2; q++)
        if (c[q] > 0) h.any = 1;
    return h_peak(e, &h, pi, pj);
}
