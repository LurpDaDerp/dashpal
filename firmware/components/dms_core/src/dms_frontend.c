/* Landmarks -> dms_input_t: the C twin of dms/features.py extract() and of the network call /
 * subject statistic in dms/monitor.py.  The cloud is float32 here and float64 in Python, so the
 * features agree to ~1e-5 (tests/test_c_frontend_parity.py), not bit for bit; the engine parity
 * test feeds both engines the same records. */
#include "dms_frontend.h"

#include <math.h>
#include <string.h>

#include "dms_aim.h"
#include "dms_geometry.h"
#include "dms_math.h"

/* the training-population mean of the four subject statistics (models/gaze_direct.meta.json),
 * used when no network blob provides it */
static const float DEFAULT_TRAINING_MEAN[4] = {0.3148f, -0.0214f, -0.2120f, -0.9027f};

/* --- decaying 1-D histogram (dms/util.py DecayingHistogram1D) --------------------------- */
static void hist_init(dms_hist1d_t *h, float lo, float hi, float bin, float tau)
{
    h->lo = lo; h->hi = hi; h->bin = bin; h->tau = tau;
    int n = (int)floorf((hi - lo) / bin + 0.5f);
    h->n = n < 1 ? 1 : (n > DMS_STAT_HIST_CAP ? DMS_STAT_HIST_CAP : n);
    memset(h->counts, 0, sizeof h->counts);
    h->scale = 1.0f;
    h->has_t = 0;
    h->t_last = 0.0;
}

static void hist_add(dms_hist1d_t *h, float x, double t)
{
    if (h->has_t && h->tau > 0.0f) {
        double dt = t - h->t_last;
        if (dt < 0.0) dt = 0.0;
        h->scale *= expf(-(float)dt / h->tau);
        if (h->scale < 1e-3f) {
            for (int i = 0; i < h->n; ++i) h->counts[i] *= h->scale;
            h->scale = 1.0f;
        }
    }
    h->t_last = t;
    h->has_t = 1;
    if (!isfinite(x)) return;
    int i = (int)((x - h->lo) / h->bin);
    if (i < 0) i = 0;
    if (i > h->n - 1) i = h->n - 1;
    h->counts[i] += 1.0f / h->scale;
}

static int hist_median(const dms_hist1d_t *h, float *out)
{
    float total = 0.0f;
    for (int i = 0; i < h->n; ++i) total += h->counts[i];
    if (total <= 0.0f) return 0;
    float target = 0.5f * total, acc = 0.0f;
    for (int i = 0; i < h->n; ++i) {
        acc += h->counts[i];
        if (acc >= target) {
            float prev = acc - h->counts[i];
            float frac = h->counts[i] > 0.0f ? (target - prev) / h->counts[i] : 0.5f;
            *out = h->lo + ((float)i + frac) * h->bin;
            return 1;
        }
    }
    *out = h->hi;
    return 1;
}

/* --- front end -------------------------------------------------------------------------- */
size_t dms_frontend_sizeof(void) { return sizeof(dms_frontend_t); }

void dms_frontend_reset(dms_frontend_t *fe)
{
    const dms_config_t *c = &fe->cfg;
    for (int k = 0; k < 4; ++k)
        hist_init(&fe->stat[k], fe->training_mean[k] + (float)c->front_end.stat_hist_lo * 4.0f,
                  fe->training_mean[k] + (float)c->front_end.stat_hist_hi * 4.0f, (float)c->front_end.stat_hist_bin,
                  (float)c->front_end.stat_window_s);
    fe->stat_count = 0;
    fe->openness = 1.0;
    fe->has_gaze = 0;
    fe->t_gaze = 0.0;
}

int dms_frontend_init(dms_frontend_t *fe, gazenet_t *net, const dms_config_t *cfg, const float *training_mean)
{
    memset(fe, 0, sizeof *fe);
    fe->net = net;
    fe->cfg = *cfg;
    if (net) memcpy(fe->training_mean, net->stats_mean, sizeof fe->training_mean);
    else memcpy(fe->training_mean, training_mean ? training_mean : DEFAULT_TRAINING_MEAN, sizeof fe->training_mean);
    dms_frontend_reset(fe);
    return 0;
}

void dms_frontend_set_openness(dms_frontend_t *fe, double openness) { fe->openness = openness; }

void dms_frontend_stat_median(const dms_frontend_t *fe, float out[4])
{
    memcpy(out, fe->training_mean, sizeof(float) * 4);
    if (fe->stat_count < (int)fe->cfg.front_end.stat_warmup_frames) return;
    for (int k = 0; k < 4; ++k) {
        float m;
        if (hist_median(&fe->stat[k], &m)) out[k] = m;
    }
}

static double dist3(const float *c, int a, int b)
{
    double dx = (double)c[a * 3] - c[b * 3], dy = (double)c[a * 3 + 1] - c[b * 3 + 1], dz = (double)c[a * 3 + 2] - c[b * 3 + 2];
    return sqrt(dx * dx + dy * dy + dz * dz);
}

/* features.lower_lid_offsets: the lower lid's offset from the midpoint of the eye corners a (outer)
 * and b (inner), along the eye's normal, in eye widths, + = down in the face */
static double lower_lid(const float *c, int a, int b, int lower, double sign)
{
    double ux = (double)c[b * 3] - c[a * 3], uy = (double)c[b * 3 + 1] - c[a * 3 + 1];
    double w = sqrt(ux * ux + uy * uy);
    if (!(w > 1e-9)) return NAN;
    double mx = 0.5 * ((double)c[a * 3] + c[b * 3]), my = 0.5 * ((double)c[a * 3 + 1] + c[b * 3 + 1]);
    return sign * (((double)c[lower * 3] - mx) * (-uy) + ((double)c[lower * 3 + 1] - my) * ux) / (w * w);
}

/* gaze_inputs.iris_in_head: the pupils' place in the eyes in the head's own frame (R, cloud ~ R template, taken out),
 * each iris centre from its eye corners' midpoint along the corners' axis and its normal, in eye widths, the left eye's
 * signs flipped (+ = toward image right / down for both); the mean of the eyes with visibility >= 0.5, NaN with none */
static void iris_in_head(const float *c, const double R[9], double vis_r, double vis_l, double *x, double *y)
{
    static const int eyes[2][3] = {{MP_RIGHT_OUTER, MP_RIGHT_INNER, 468}, {MP_LEFT_OUTER, MP_LEFT_INNER, 473}};
    const double sign[2] = {1.0, -1.0}, vis[2] = {vis_r, vis_l};
    double sx = 0.0, sy = 0.0;
    int n = 0;
    for (int e = 0; e < 2; ++e) {
        if (!(vis[e] >= 0.5)) continue;
        const int a = eyes[e][0], b = eyes[e][1], i = eyes[e][2];
        double uc[3], dc[3], u[3], d[3];
        for (int k = 0; k < 3; ++k) {
            uc[k] = (double)c[b * 3 + k] - c[a * 3 + k];
            dc[k] = (double)c[i * 3 + k] - 0.5 * ((double)c[a * 3 + k] + c[b * 3 + k]);
        }
        for (int k = 0; k < 3; ++k) {   /* R^T v */
            u[k] = R[k] * uc[0] + R[3 + k] * uc[1] + R[6 + k] * uc[2];
            d[k] = R[k] * dc[0] + R[3 + k] * dc[1] + R[6 + k] * dc[2];
        }
        const double w2 = u[0] * u[0] + u[1] * u[1];
        if (!(w2 > 1e-16)) continue;
        sx += sign[e] * (d[0] * u[0] + d[1] * u[1]) / w2;
        sy += sign[e] * (d[1] * u[0] - d[0] * u[1]) / w2;
        n++;
    }
    *x = n ? sx / n : NAN;
    *y = n ? sy / n : NAN;
}

static void empty_input(double t, const dms_input_t *context, dms_input_t *out)
{
    if (context) *out = *context;
    else memset(out, 0, sizeof *out);
    out->t = t;
    out->face = 0;
    out->det_score = out->in_frame = NAN;
    out->gaze_yaw = out->gaze_pitch = NAN;
    out->gaze_age = 0.0;
    out->head_yaw = out->head_pitch = out->head_roll = NAN;
    out->ear_r = out->ear_l = out->eye_w_r = out->eye_w_l = out->vis_r = out->vis_l = NAN;
    out->mar = out->mouth_w = out->iod = out->box_x = out->box_y = NAN;
    for (int k = 0; k < DMS_SIGNATURE_LEN; ++k) out->sig[k] = NAN;
    out->lower_lid_r = out->lower_lid_l = NAN;
    /* the eye-closure probability is never copied from the context (a zeroed context would read
     * "certainly open"): the caller sets it after this call when an eye model provides it */
    out->closed_p_r = out->closed_p_l = NAN;
    out->phone_handheld = NAN;
    /* nor is the whole-frame luma: a zeroed context would read "dark" and hold every absence; NaN reads "unknown"
     * (the too-dark / too-bright test off) until the caller sets it after this call */
    out->scene_luma = NAN;
    /* the face's own: never the context's (aim_limit -1: the placement measured, no face) */
    out->iris_x = out->iris_y = out->aim_place = NAN;
    out->aim_limit = -1.0;
    if (!context) {
        out->brightness = out->sharpness = NAN;
        out->speed_kmh = out->yaw_rate_dps = out->local_min = NAN;
        out->phone_live = NAN;
    }
}

int dms_frontend_process(dms_frontend_t *fe, double t, const float *landmarks, int width, int height, double det_score,
                         int run_gaze, const float *gaze_override, const dms_input_t *context, dms_input_t *out)
{
    empty_input(t, context, out);
    if (!landmarks) return 0;
    gaze_inputs_t *gi = &fe->gi;
    if (gaze_inputs_compute(landmarks, width, height, (float)fe->cfg.front_end.focal_scale, gi) != 0) return 0;
    const float *c = gi->cloud;
    int ran = 0;
    out->face = 1;
    out->det_score = det_score;
    out->in_frame = (double)gi->in_frame_count / (double)MP_NUM_LANDMARKS;

    /* gaze: the network (or the override), else the last one with its age */
    if (gaze_override) {
        memcpy(fe->gaze, gaze_override, sizeof fe->gaze);
        fe->has_gaze = 1;
        fe->t_gaze = t;
    } else if (run_gaze && fe->net) {
        float ctx7[7], med[4], rot[9];
        dms_frontend_stat_median(fe, med);
        gaze_inputs_full_context(gi, med, ctx7);
        if (gazenet_run(fe->net, gi->cloud, ctx7, gi->validity, fe->gaze, rot) == GAZENET_OK) {
            fe->has_gaze = 1;
            fe->t_gaze = t;
            ran = 1;
        }
    }
    if (fe->has_gaze) {
        double v[3] = {fe->gaze[0], fe->gaze[1], fe->gaze[2]};
        dms_vector_to_angles(v, &out->gaze_yaw, &out->gaze_pitch);
        out->gaze_age = t - fe->t_gaze;
    }
    /* the subject statistic learns from open-eye frames only (dms/monitor.py) */
    if (!(fe->openness < fe->cfg.front_end.stat_min_openness)) {
        int ok = 1;
        for (int k = 0; k < 4; ++k) ok &= isfinite(gi->stats[k]) ? 1 : 0;
        if (ok) {
            for (int k = 0; k < 4; ++k) hist_add(&fe->stat[k], gi->stats[k], t);
            fe->stat_count++;
        }
    }

    double R[9];
    dms_head_rotation(c, R);
    dms_head_angles(R, &out->head_yaw, &out->head_pitch, &out->head_roll);
    out->ear_r = gi->ear_right;
    out->ear_l = gi->ear_left;
    out->eye_w_r = hypot((double)c[MP_RIGHT_OUTER * 3] - c[MP_RIGHT_INNER * 3], (double)c[MP_RIGHT_OUTER * 3 + 1] - c[MP_RIGHT_INNER * 3 + 1]);
    out->eye_w_l = hypot((double)c[MP_LEFT_OUTER * 3] - c[MP_LEFT_INNER * 3], (double)c[MP_LEFT_OUTER * 3 + 1] - c[MP_LEFT_INNER * 3 + 1]);
    out->vis_r = gi->vis_right;
    out->vis_l = gi->vis_left;
    double mouth = dist3(c, 61, 291), gap = dist3(c, 13, 14), eyes = dist3(c, 33, 263);
    out->mar = mouth > 1e-9 ? gap / mouth : NAN;
    out->mouth_w = eyes > 1e-9 ? mouth / eyes : NAN;
    out->iod = gi->iod;
    out->box_x = gi->eye_center_x;
    out->box_y = gi->eye_center_y;
    dms_signature(c, out->sig);
    out->lower_lid_r = lower_lid(c, MP_RIGHT_OUTER, MP_RIGHT_INNER, 145, 1.0);
    out->lower_lid_l = lower_lid(c, MP_LEFT_OUTER, MP_LEFT_INNER, 374, -1.0);
    iris_in_head(c, R, out->vis_r, out->vis_l, &out->iris_x, &out->iris_y);
    {   /* the camera's placement: the aim score without its light part (the engine's aim watch) */
        dms_aim_input_t ai;
        double box[4];
        dms_aim_box(landmarks, width, height, box);
        ai.face = 1;
        ai.x0 = box[0];
        ai.x1 = box[1];
        ai.y0 = box[2];
        ai.y1 = box[3];
        ai.aspect = (double)height / (double)width;
        ai.iod = out->iod;
        ai.yaw = out->head_yaw;
        ai.pitch = out->head_pitch;
        ai.roll = out->head_roll;
        ai.luma = NAN;
        ai.mirrored = 0;
        int limit;
        dms_aim_placement(&ai, &fe->cfg, &out->aim_place, &limit);
        out->aim_limit = (double)limit;   /* -1: no face (dms_aim_placement), as with no landmarks */
    }
    return ran;
}
