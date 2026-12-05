/*
 * Gaze model C side (firmware/we2/models/gaze_manifest.json "cside", reference tools/models/gaze/cside.py): everything the
 * firmware does around the two int16 NPU graphs, in portable C with float32 maths.
 *
 *   1. rule a (dpv_gz_landmarks_ok), features (dpv_gz_features, 98 x 4), rule b (dpv_gz_inputs_in_range)
 *   2. gathers: head tokens = features[HEAD_TOKENS][0:2] (40 x 2), eye tokens = features[0:62][0:4] (62 x 4)
 *   3. int16 input quantisation q = clamp(roundf(x / scale) + zero_point) (dpv_gz_quantize16)
 *   4. graph A -> a6, dequantised (dpv_gz_dequant16); rot6d (dpv_gz_rot6d, rule c) -> R, graph B input R row-major
 *   5. graph B -> e3; post (dpv_gz_post, rule d): e = e3 / |e3|, g_ray = R e / |R e|
 *   6. ray_to_cam (mpgraph mpg_ray_to_cam) with the camera->face ray of mpg_measure
 *
 * Bit-exactness with cside.py (numpy float32): every expression keeps numpy's operation order: p = x * W before the
 * subtraction, c = 0.5 (p_a + p_b), sums of three squares as (a0 + a1) + a2 (numpy's float32 reduction over 3 elements,
 * checked on 200,000 random vectors), R e as ((R0 e0 + R1 e1) + R2 e2) (einsum, same check), cross product as a1 b2 - a2 b1.
 * The file must be compiled without floating-point contraction (-ffp-contract=off): a fused multiply-add changes the
 * rounding (the WE2 make file and the host Makefile set it for this file).
 *
 * Quantisation uses C roundf (half away from zero), as the manifest says. cside.quantize writes it as
 * sign(v) floor(|v| + 0.5), which equals roundf for every float32 v except |v| = 0.5 - 2^-25 (there floor(|v| + 0.5) gives 1
 * because |v| + 0.5 rounds up to 1.0 in float32); tests/test_we2_gaze.py checks both facts.
 *
 * The mpgraph token builder (mpg_gaze_tokens) computes the same features in a different order ((x_i - x_a) W + (x_i - x_b) W
 * instead of x_i W - (x_a W + x_b W) / 2), so it is not bit-identical with cside.py (tests/test_we2_gaze.py measures the
 * difference); this file therefore has its own builder.
 */
#ifndef DPV_GAZE_H
#define DPV_GAZE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DPV_GZ_TOKENS 98
#define DPV_GZ_FEATS 4
#define DPV_GZ_HEAD_N 40
#define DPV_GZ_EYE_N 62
#define DPV_GZ_FEATURE_LIMIT 8.0f   /* graph token inputs cover [-8, 8]; any |feature| above: rule b */
#define DPV_GZ_S_MIN_PX 10.0f       /* outer eye-corner distance (33, 263), virtual upright pixels */
#define DPV_GZ_W_MIN_PX 1.0f        /* eye width, each eye */
#define DPV_GZ_VEC_MIN 1e-6f        /* rot6d / post vectors shorter than this: rules c and d */
#define DPV_GZ_NORM_EPS 1e-12f

/* manifest "token_landmarks" and "gather.head_tokens" */
extern const uint16_t dpv_gz_token_lm[DPV_GZ_TOKENS];
extern const uint8_t dpv_gz_head_tokens[DPV_GZ_HEAD_N];

/* Rule a: every used landmark finite, s >= 10 px, w_R >= 1 px, w_L >= 1 px. lm: 478 x 3 image-normalised (x / W, y / H). */
int dpv_gz_landmarks_ok(const float *lm, int img_w, int img_h);
/* Features (98 x 4, row-major [token][feature]); defined when rule a holds. */
void dpv_gz_features(const float *lm, int img_w, int img_h, float feat[DPV_GZ_TOKENS * DPV_GZ_FEATS]);
/* Rule b: all 392 values finite and |value| <= DPV_GZ_FEATURE_LIMIT. */
int dpv_gz_inputs_in_range(const float feat[DPV_GZ_TOKENS * DPV_GZ_FEATS]);
/* Gathers: head (40 x 2), eye (62 x 4). */
void dpv_gz_gather(const float feat[DPV_GZ_TOKENS * DPV_GZ_FEATS], float head[DPV_GZ_HEAD_N * 2], float eye[DPV_GZ_EYE_N * 4]);
/* q = clamp(roundf(x / scale) + zero_point, -32768, 32767). */
int16_t dpv_gz_quant16(float x, float scale, int32_t zero_point);
void dpv_gz_quantize16(const float *x, int n, float scale, int32_t zero_point, int16_t *q);
/* x = (q - zero_point) * scale */
float dpv_gz_dequant16(int16_t q, float scale, int32_t zero_point);
/* rot6d: R (3 x 3 row-major, columns b1 b2 b3). Returns 1 if rule c holds (finite a6, |a[0:3]| and |u| >= VEC_MIN). */
int dpv_gz_rot6d(const float a6[6], float R[9]);
/* post: e = e3 / max(|e3|, eps), g_ray = R e, normalised. Returns 1 if rule d holds (finite e3, |e3| and |R e| >= VEC_MIN). */
int dpv_gz_post(const float R[9], const float e3[3], float e[3], float g_ray[3]);

#ifdef __cplusplus
}
#endif

#endif /* DPV_GAZE_H */
