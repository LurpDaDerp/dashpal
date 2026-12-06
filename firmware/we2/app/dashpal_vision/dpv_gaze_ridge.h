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

/* The general C gaze head (run-through 3, F2): the same input x = [z (392), H (9)] (z as above), then n_layers dense layers
 *   h_0 = x;  h_{l+1} = act(h_l W_l + b_l)  (act = ReLU on hidden layers, none on the last);  o = h_{n_layers}  (3 values)
 * W_l is dims[l] x dims[l+1] row-major, dims[0] = 401, dims[n_layers] = 3, hidden widths at most DPV_GZH_MAX_HIDDEN.
 * out_mode 0: g_ray = o / |o| (the V9 ridge: one layer, W_0 = A, b_0 = b, the same sums in the same order as dpv_gz_ridge);
 * out_mode 1: o is the eye-in-head direction e in the frame of H (single-stream heads): g_ray = H e / |H e|.
 * Weights from tools/we2/ridge_weights.py (npz keys mu, sd and A, b for a ridge; W0, b0, W1, b1, ... and out_mode for an MLP). */
#define DPV_GZH_MAX_LAYERS 3
#define DPV_GZH_MAX_HIDDEN 128
typedef struct {
    const float *mu;   /* 392 */
    const float *sd;   /* 392 */
    int n_layers;
    int dims[DPV_GZH_MAX_LAYERS + 1];
    const float *W[DPV_GZH_MAX_LAYERS];
    const float *b[DPV_GZH_MAX_LAYERS];
    int out_mode;
} dpv_gz_head_t;

/* Returns 1 when every input is finite, the head is well formed and |g| >= 1e-6 (g_ray set), else 0 (g_ray untouched). */
int dpv_gz_head(const dpv_gz_head_t *m, const float feat[DPV_GZR_NFEAT], const float H[9], float g_ray[3]);

/* The layer engine of dpv_gz_head on an input the caller built (no standardisation, mu / sd unused): dims[0] inputs (at most
 * DPV_GZH_MAX_IN), dims[n_layers] outputs (at most DPV_GZH_MAX_OUT) written to out, ReLU between layers, the same summation
 * order. 1 on success, 0 on bad dims or a non-finite input. */
#define DPV_GZH_MAX_IN 512
#define DPV_GZH_MAX_OUT 32   /* binned eye heads: 3 + 28 pitch bins */
int dpv_gz_mlp(const dpv_gz_head_t *m, const float *x, float *out);

/* Per-eye shared head (Track G's shape, e.g. a 3,523-parameter MLP on the eye network's points; float weights 14 KB): the
 * same MLP m on each eye's input (x_r, x_l: dims[0] values each, built and, for the left eye, mirrored by the caller), each
 * output's first three values an eye-in-head direction (the caller's mirror_left = 1 flips the left eye's x back); the two
 * unit directions are fused with weights vis_r^2 and vis_l^2, renormalised and rotated to the camera by R (row-major, e.g.
 * the mesh fit's R_fit with relief 0.9): g = R e. An eye with vis <= 0 or a failed MLP is left out; 0 when neither eye is
 * usable. */
int dpv_gz_eye_fuse(const dpv_gz_head_t *m, const float *x_r, const float *x_l, float vis_r, float vis_l, int mirror_left,
                    const float R[9], float g[3]);

/* Per-eye binned head (Track G, tools/gaze_eval/arms/rt3_chead.reference): per eye o = net(x) (with net_me: a size gate,
 * o = a net(x[0:N]) + (1 - a) net_me(x[N:2N]), a = 1 / (1 + exp(-(gk x[2N] + gb))), N = net->dims[0]); output 3 + nb values
 * (direction, nb pitch-bin logits); left eye o[0] = -o[0]; e = norm(sum vis^2 o[0:3] / |o[0:3]|), yaw = atan2(e0, -e2);
 * lp = sum (vis^2 / sum vis^2) log_softmax(o[3:]); pitch = sum exp(lp) centers (deg, no renormalisation);
 * g = R (cos p sin y, -sin p, -cos p cos y) with R the head rotation in the output frame (R_fit, camera). An eye with vis <= 0
 * or a failed net is left out. 1 on success (g set), else 0. */
int dpv_gz_eye_fuse_bins(const dpv_gz_head_t *net, const dpv_gz_head_t *net_me, float gk, float gb, const float *centers, int nb,
                         const float *x_r, const float *x_l, float vis_r, float vis_l, const float R[9], float g[3]);

#ifdef __cplusplus
}
#endif

#endif /* DPV_GAZE_RIDGE_H */
