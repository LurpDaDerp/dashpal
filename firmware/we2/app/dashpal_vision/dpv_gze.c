/* Per-eye features of Track G's eye head: float32 port of tools/gaze_eval/arms/rt3_feats.features (see dpv_gze.h). */
#include "dpv_gze.h"

#include <math.h>

#include "mpgraph.h"

typedef struct {
    int outer, inner, upper[5], lower[5], iris[5], contour[16];
} eye_idx_t;

static const eye_idx_t k_eyes[2] = {
    {33, 133, {161, 160, 159, 158, 157}, {163, 144, 145, 153, 154}, {468, 469, 470, 471, 472},
     {33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246}},
    {263, 362, {388, 387, 386, 385, 384}, {390, 373, 374, 380, 381}, {473, 474, 475, 476, 477},
     {263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466}},
};
#define EYE_C 0.35f
#define EYE_RAD 0.40f

/* P = (q0 / q2, q1 / q2, z_lm / fx) with q = Rn d, d = ((u - cx) / fx, (v - cy) / fy, 1): the face-ray frame point */
static void ray_point(const float *lm, int i, int w, int h, const float K[4], const float Rn[9], float P[3])
{
    const float d0 = (lm[3 * i] * (float)w - K[2]) / K[0], d1 = (lm[3 * i + 1] * (float)h - K[3]) / K[1];
    const float q0 = Rn[0] * d0 + Rn[1] * d1 + Rn[2], q1 = Rn[3] * d0 + Rn[4] * d1 + Rn[5], q2 = Rn[6] * d0 + Rn[7] * d1 + Rn[8];
    P[0] = q0 / q2;
    P[1] = q1 / q2;
    P[2] = lm[3 * i + 2] * (float)w / K[0];
}

/* head frame: Ph = Hr^T (P - c) */
static void to_head(const float Hr[9], const float P[3], const float c[3], float Ph[3])
{
    const float a = P[0] - c[0], b = P[1] - c[1], d = P[2] - c[2];
    Ph[0] = Hr[0] * a + Hr[3] * b + Hr[6] * d;
    Ph[1] = Hr[1] * a + Hr[4] * b + Hr[7] * d;
    Ph[2] = Hr[2] * a + Hr[5] * b + Hr[8] * d;
}

int dpv_gze_ray(const float *lm, int img_w, int img_h, const float K[4], float ray[3])
{
    const float mu = 0.5f * (lm[3 * 33] + lm[3 * 263]) * (float)img_w, mv = 0.5f * (lm[3 * 33 + 1] + lm[3 * 263 + 1]) * (float)img_h;
    const float r0 = (mu - K[2]) / K[0], r1 = (mv - K[3]) / K[1];
    const float n = sqrtf(r0 * r0 + r1 * r1 + 1.0f);
    ray[0] = r0 / n;
    ray[1] = r1 / n;
    ray[2] = 1.0f / n;
    return isfinite(ray[0]) && isfinite(ray[1]) && isfinite(ray[2]);
}

int dpv_gze_features(const float *lm, int img_w, int img_h, const float K[4], const float ray[3], const float R_cam[9],
                     float x[2][DPV_GZE_NF], float vis[2])
{
    float Rn[9], Hr[9], c[3], Pa[3], Pb[3];
    int s, i, j, k;
    mpg_ray_rotation(ray, Rn);
    for (i = 0; i < 3; ++i)
        for (j = 0; j < 3; ++j) Hr[3 * i + j] = Rn[3 * i] * R_cam[j] + Rn[3 * i + 1] * R_cam[3 + j] + Rn[3 * i + 2] * R_cam[6 + j];
    ray_point(lm, 33, img_w, img_h, K, Rn, Pa);
    ray_point(lm, 263, img_w, img_h, K, Rn, Pb);
    for (k = 0; k < 3; ++k) c[k] = 0.5f * (Pa[k] + Pb[k]);
    for (s = 0; s < 2; ++s) {
        const eye_idx_t *e = &k_eyes[s];
        const float sgn = s ? -1.0f : 1.0f;
        float Po[3], Pi[3], Ho[3], Hi[3], o[3], oq[2], We, ip[5][2], iris[5][2], det, rel_o[3], rel_i[3], *xs = x[s];
        ray_point(lm, e->outer, img_w, img_h, K, Rn, Po);
        ray_point(lm, e->inner, img_w, img_h, K, Rn, Pi);
        to_head(Hr, Po, c, Ho);
        to_head(Hr, Pi, c, Hi);
        for (k = 0; k < 3; ++k) o[k] = 0.5f * (Ho[k] + Hi[k]);
        We = sqrtf((Ho[0] - Hi[0]) * (Ho[0] - Hi[0]) + (Ho[1] - Hi[1]) * (Ho[1] - Hi[1]) + (Ho[2] - Hi[2]) * (Ho[2] - Hi[2]));
        oq[0] = 0.5f * (Po[0] + Pi[0]);
        oq[1] = 0.5f * (Po[1] + Pi[1]);
        vis[s] = sqrtf((Po[0] - Pi[0]) * (Po[0] - Pi[0]) + (Po[1] - Pi[1]) * (Po[1] - Pi[1])) / We;
        /* iris: in-plane solve A2 ip = (iris - oq), A2 = Hr[:2, :2] */
        det = Hr[0] * Hr[4] - Hr[1] * Hr[3];
        for (j = 0; j < 5; ++j) {
            float P[3], d0, d1;
            ray_point(lm, e->iris[j], img_w, img_h, K, Rn, P);
            iris[j][0] = P[0];
            iris[j][1] = P[1];
            d0 = P[0] - oq[0];
            d1 = P[1] - oq[1];
            ip[j][0] = sgn * ((Hr[4] * d0 - Hr[1] * d1) / det) / We;
            ip[j][1] = ((-Hr[3] * d0 + Hr[0] * d1) / det) / We;
        }
        for (k = 0; k < 3; ++k) {
            rel_o[k] = (Ho[k] - o[k]) / We;
            rel_i[k] = (Hi[k] - o[k]) / We;
        }
        rel_o[0] *= sgn;
        rel_i[0] *= sgn;
        /* engineered: iris centre (2) */
        xs[0] = ip[0][0];
        xs[1] = ip[0][1];
        {   /* eyeball model: centre o + (0, 0, EYE_C W_e) in the head frame, iris on a sphere of radius EYE_RAD W_e */
            const float Ch[3] = {o[0], o[1], o[2] + EYE_C * We};
            float Cr[3], d0, d1, n, eb[3];
            for (k = 0; k < 3; ++k) Cr[k] = c[k] + Hr[3 * k] * Ch[0] + Hr[3 * k + 1] * Ch[1] + Hr[3 * k + 2] * Ch[2];
            d0 = (iris[0][0] - Cr[0]) / (EYE_RAD * We);
            d1 = (iris[0][1] - Cr[1]) / (EYE_RAD * We);
            n = sqrtf(d0 * d0 + d1 * d1);
            if (n > 0.99f) {
                d0 = d0 / n * 0.99f;
                d1 = d1 / n * 0.99f;
            }
            eb[0] = d0;
            eb[1] = d1;
            eb[2] = -sqrtf(1.0f - (d0 * d0 + d1 * d1));
            xs[2] = sgn * (Hr[0] * eb[0] + Hr[3] * eb[1] + Hr[6] * eb[2]);   /* Hr^T eb, x mirrored */
            xs[3] = Hr[1] * eb[0] + Hr[4] * eb[1] + Hr[7] * eb[2];
        }
        /* lid heights above the head-frame corner line */
        for (j = 0; j < 10; ++j) {
            const int t = j < 5 ? e->upper[j] : e->lower[j - 5];
            float P[3], Ph[3], rx, ry, a;
            ray_point(lm, t, img_w, img_h, K, Rn, P);
            to_head(Hr, P, c, Ph);
            rx = sgn * (Ph[0] - o[0]) / We;
            ry = (Ph[1] - o[1]) / We;
            a = (rx - rel_o[0]) / (rel_i[0] - rel_o[0] + 1e-9f);
            xs[4 + j] = ry - (rel_o[1] + a * (rel_i[1] - rel_o[1]));
        }
        {   /* iris edge ratio: |e2 - e4| / (|e1 - e3| + 1e-9) */
            const float v0 = iris[2][0] - iris[4][0], v1 = iris[2][1] - iris[4][1];
            const float h0 = iris[1][0] - iris[3][0], h1 = iris[1][1] - iris[3][1];
            xs[14] = sqrtf(v0 * v0 + v1 * v1) / (sqrtf(h0 * h0 + h1 * h1) + 1e-9f);
        }
        /* raw: contour (16 x 3), iris (5 x 2) */
        for (j = 0; j < 16; ++j) {
            float P[3], Ph[3];
            ray_point(lm, e->contour[j], img_w, img_h, K, Rn, P);
            to_head(Hr, P, c, Ph);
            xs[15 + 3 * j] = sgn * (Ph[0] - o[0]) / We;
            xs[15 + 3 * j + 1] = (Ph[1] - o[1]) / We;
            xs[15 + 3 * j + 2] = (Ph[2] - o[2]) / We;
        }
        for (j = 0; j < 5; ++j) {
            xs[63 + 2 * j] = ip[j][0];
            xs[63 + 2 * j + 1] = ip[j][1];
        }
        for (j = 0; j < DPV_GZE_NF; ++j)
            if (!isfinite(xs[j])) return 0;
        if (!isfinite(vis[s])) return 0;
    }
    return 1;
}
