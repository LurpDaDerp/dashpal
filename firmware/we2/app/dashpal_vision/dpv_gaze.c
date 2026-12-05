/* Gaze model C side: see dpv_gaze.h. No floating-point contraction (a fused multiply-add rounds differently from numpy):
 * the pragma keeps it off whatever the build's flags; the host Makefile also passes -ffp-contract=off. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif
#include "dpv_gaze.h"

#include <math.h>

const uint16_t dpv_gz_token_lm[DPV_GZ_TOKENS] = {
    33,  7,   163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, /* right eye (0-15) */
    468, 469, 470, 471, 472,                                                         /* right iris (16-20) */
    70,  63,  105, 66,  107, 55,  65,  52,  53,  46,                                 /* right brow (21-30) */
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, /* left eye (31-46) */
    473, 474, 475, 476, 477,                                                         /* left iris (47-51) */
    300, 293, 334, 296, 336, 285, 295, 282, 283, 276,                                /* left brow (52-61) */
    1,   4,   5,   6,   9,   10,  151, 152, 168, 197, 195, 2,   98,  327, 234, 454, 132, 361,
    58,  288, 93,  323, 127, 356, 162, 389, 21,  251, 54,  284, 103, 332, 67,  297, 109, 338 /* rigid (62-97) */
};

const uint8_t dpv_gz_head_tokens[DPV_GZ_HEAD_N] = {62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75,
                                                   76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89,
                                                   90, 91, 92, 93, 94, 95, 96, 97, 0,  8,  31, 39};

#define LM_OUTER_A 33
#define LM_OUTER_B 263
#define LM_R_IN 133
#define LM_L_IN 362

static float px_x(const float *lm, int i, float W)
{
    return lm[3 * i] * W;
}
static float px_y(const float *lm, int i, float H)
{
    return lm[3 * i + 1] * H;
}

/* |p_i - p_j| in pixels, as numpy: sqrt(dx * dx + dy * dy) of the pixel coordinates */
static float dist_px(const float *lm, int i, int j, float W, float H)
{
    const float dx = px_x(lm, i, W) - px_x(lm, j, W);
    const float dy = px_y(lm, i, H) - px_y(lm, j, H);
    return sqrtf(dx * dx + dy * dy);
}

int dpv_gz_landmarks_ok(const float *lm, int img_w, int img_h)
{
    const float W = (float)img_w, H = (float)img_h;
    int k;
    for (k = 0; k < DPV_GZ_TOKENS; ++k) {   /* the used landmarks: tokens (they include the four corners) */
        const int i = dpv_gz_token_lm[k];
        if (!isfinite(lm[3 * i]) || !isfinite(lm[3 * i + 1])) return 0;
    }
    return dist_px(lm, LM_OUTER_A, LM_OUTER_B, W, H) >= DPV_GZ_S_MIN_PX &&
           dist_px(lm, LM_OUTER_A, LM_R_IN, W, H) >= DPV_GZ_W_MIN_PX && dist_px(lm, LM_OUTER_B, LM_L_IN, W, H) >= DPV_GZ_W_MIN_PX;
}

void dpv_gz_features(const float *lm, int img_w, int img_h, float feat[DPV_GZ_TOKENS * DPV_GZ_FEATS])
{
    const float W = (float)img_w, H = (float)img_h;
    const float cx = 0.5f * (px_x(lm, LM_OUTER_A, W) + px_x(lm, LM_OUTER_B, W));
    const float cy = 0.5f * (px_y(lm, LM_OUTER_A, H) + px_y(lm, LM_OUTER_B, H));
    const float s = dist_px(lm, LM_OUTER_A, LM_OUTER_B, W, H);
    const float crx = 0.5f * (px_x(lm, LM_OUTER_A, W) + px_x(lm, LM_R_IN, W));
    const float cry = 0.5f * (px_y(lm, LM_OUTER_A, H) + px_y(lm, LM_R_IN, H));
    const float wr = dist_px(lm, LM_OUTER_A, LM_R_IN, W, H);
    const float clx = 0.5f * (px_x(lm, LM_OUTER_B, W) + px_x(lm, LM_L_IN, W));
    const float cly = 0.5f * (px_y(lm, LM_OUTER_B, H) + px_y(lm, LM_L_IN, H));
    const float wl = dist_px(lm, LM_OUTER_B, LM_L_IN, W, H);
    int k;
    for (k = 0; k < DPV_GZ_TOKENS; ++k) {
        const int i = dpv_gz_token_lm[k];
        const float x = px_x(lm, i, W), y = px_y(lm, i, H);
        float *f = feat + DPV_GZ_FEATS * k;
        f[0] = (x - cx) / s;
        f[1] = (y - cy) / s;
        if (k < 31) {
            f[2] = (x - crx) / wr;
            f[3] = (y - cry) / wr;
        } else if (k < 62) {
            f[2] = (x - clx) / wl;
            f[3] = (y - cly) / wl;
        } else {
            f[2] = f[0];
            f[3] = f[1];
        }
    }
}

int dpv_gz_inputs_in_range(const float feat[DPV_GZ_TOKENS * DPV_GZ_FEATS])
{
    int i;
    for (i = 0; i < DPV_GZ_TOKENS * DPV_GZ_FEATS; ++i)
        if (!(fabsf(feat[i]) <= DPV_GZ_FEATURE_LIMIT)) return 0;   /* NaN fails too */
    return 1;
}

void dpv_gz_gather(const float feat[DPV_GZ_TOKENS * DPV_GZ_FEATS], float head[DPV_GZ_HEAD_N * 2], float eye[DPV_GZ_EYE_N * 4])
{
    int k;
    for (k = 0; k < DPV_GZ_HEAD_N; ++k) {
        const float *f = feat + DPV_GZ_FEATS * dpv_gz_head_tokens[k];
        head[2 * k] = f[0];
        head[2 * k + 1] = f[1];
    }
    for (k = 0; k < DPV_GZ_EYE_N * 4; ++k) eye[k] = feat[k];   /* tokens 0-61, all four features */
}

int16_t dpv_gz_quant16(float x, float scale, int32_t zero_point)
{
    const float r = roundf(x / scale);
    float q;
    if (!(r == r)) return (int16_t)(zero_point < -32768 ? -32768 : (zero_point > 32767 ? 32767 : zero_point));   /* NaN */
    q = r + (float)zero_point;
    if (q <= -32768.0f) return -32768;
    if (q >= 32767.0f) return 32767;
    return (int16_t)q;
}

void dpv_gz_quantize16(const float *x, int n, float scale, int32_t zero_point, int16_t *q)
{
    int i;
    for (i = 0; i < n; ++i) q[i] = dpv_gz_quant16(x[i], scale, zero_point);
}

float dpv_gz_dequant16(int16_t q, float scale, int32_t zero_point)
{
    return (float)((int32_t)q - zero_point) * scale;
}

static float norm3(const float v[3])
{
    return sqrtf((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]);
}

static float maxf(float a, float b)
{
    return a > b ? a : b;
}

int dpv_gz_rot6d(const float a6[6], float R[9])
{
    const float n1 = norm3(a6);
    const float d1 = maxf(n1, DPV_GZ_NORM_EPS);
    float b1[3], b2[3], b3[3], u[3], dot, nu, d2;
    int i, fin = 1;
    for (i = 0; i < 6; ++i) fin &= isfinite(a6[i]) ? 1 : 0;
    for (i = 0; i < 3; ++i) b1[i] = a6[i] / d1;
    dot = (b1[0] * a6[3] + b1[1] * a6[4]) + b1[2] * a6[5];
    for (i = 0; i < 3; ++i) u[i] = a6[3 + i] - dot * b1[i];
    nu = norm3(u);
    d2 = maxf(nu, DPV_GZ_NORM_EPS);
    for (i = 0; i < 3; ++i) b2[i] = u[i] / d2;
    b3[0] = b1[1] * b2[2] - b1[2] * b2[1];
    b3[1] = b1[2] * b2[0] - b1[0] * b2[2];
    b3[2] = b1[0] * b2[1] - b1[1] * b2[0];
    for (i = 0; i < 3; ++i) {   /* columns b1, b2, b3 */
        R[3 * i] = b1[i];
        R[3 * i + 1] = b2[i];
        R[3 * i + 2] = b3[i];
    }
    return fin && n1 >= DPV_GZ_VEC_MIN && nu >= DPV_GZ_VEC_MIN;
}

int dpv_gz_post(const float R[9], const float e3[3], float e[3], float g_ray[3])
{
    const float ne = norm3(e3);
    const float de = maxf(ne, DPV_GZ_NORM_EPS);
    float g[3], ng, dg;
    int i;
    const int fin = isfinite(e3[0]) && isfinite(e3[1]) && isfinite(e3[2]);
    for (i = 0; i < 3; ++i) e[i] = e3[i] / de;
    for (i = 0; i < 3; ++i) g[i] = (R[3 * i] * e[0] + R[3 * i + 1] * e[1]) + R[3 * i + 2] * e[2];
    ng = norm3(g);
    dg = maxf(ng, DPV_GZ_NORM_EPS);
    for (i = 0; i < 3; ++i) g_ray[i] = g[i] / dg;
    return fin && ne >= DPV_GZ_VEC_MIN && ng >= DPV_GZ_VEC_MIN;
}
