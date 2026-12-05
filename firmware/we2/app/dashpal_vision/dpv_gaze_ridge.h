/*
 * Landmark ridge gaze head (A3 arm b, ridge V7 / V8: tools/gaze_eval/arms, PROTOCOL sections 7, 15). Float32 C on the M55,
 * no NPU graph: 401 x 3 multiply-adds.
 *
 *   input  feat  : the 98 x 4 gaze features (dpv_gz_features), row-major [token][feature], 392 values
 *          H     : Rn(ray) head_R, 3 x 3 row-major (ray = camera -> eye-midpoint ray of mpg_measure, head_R = the matrix head)
 *   z_i   = (feat_i - mu_i) / sd_i                                i = 0 .. 391
 *   o_k   = b_k + sum_i z_i A[i][k] + sum_j H_j A[392 + j][k]     k = 0 .. 2
 *   g_ray = o / |o|; the caller rotates it to the camera (mpg_ray_to_cam).
 * The weights (mu, sd, A, b) come from tools/gaze_eval/arms/export_ridge_c.py; the host reference is
 * tools/gaze_eval/arms/ablate.g_ray, checked by tests/test_gaze_ridge_c.py (<= 1e-4 deg).
 */
#ifndef DPV_GAZE_RIDGE_H
#define DPV_GAZE_RIDGE_H

#ifdef __cplusplus
extern "C" {
#endif

#define DPV_GZR_NFEAT 392
#define DPV_GZR_NIN 401

typedef struct {
    const float *mu;   /* 392 */
    const float *sd;   /* 392 */
    const float *A;    /* 401 x 3 row-major */
    const float *b;    /* 3 */
} dpv_gz_ridge_t;

/* Returns 1 when every input is finite and |o| >= 1e-6 (g_ray set), else 0 (g_ray untouched). */
int dpv_gz_ridge(const dpv_gz_ridge_t *m, const float feat[DPV_GZR_NFEAT], const float H[9], float g_ray[3]);

#ifdef __cplusplus
}
#endif

#endif /* DPV_GAZE_RIDGE_H */
