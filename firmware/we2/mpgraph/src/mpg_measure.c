/* Per-frame measurements: gaze-deploy DriverMonitor.inputs() (dms/system.py) without the gaze network, i.e.
 * dms/validity.py frame_features, dms/eyes.py ear, dms/head.py face_ray / matrix_head(mode='ray') / mesh_fit('rigid', 'pnp'),
 * dms/drowsy.py head_pitch_deg, gaze2/landmarks.py landmarks_to_features; plus the dashpal extras (IOD, head yaw / pitch /
 * roll for the AIM score, landmark box, mouth aspect ratio and mouth width). */
#include <float.h>
#include <string.h>

#include "mpg_internal.h"

#ifdef MPG_STATS
int mpg_stat_lm_iters;   /* Levenberg-Marquardt iterations of the last mesh fit (host statistics build only) */
#endif

#define LX(lm, i) ((lm)[3 * (i)])
#define LY(lm, i) ((lm)[3 * (i) + 1])

static const int RIGHT_EYE[16] = {33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246};
static const int LEFT_EYE[16] = {263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466};
static const int OUTER[2] = {33, 263}, INNER[2] = {133, 362}, IRIS[2] = {468, 473};
static const int UPPER_MID[2] = {159, 386}, LOWER_MID[2] = {145, 374};
static const int EAR_IDX[2][6] = {{33, 160, 158, 133, 153, 144}, {362, 385, 387, 263, 373, 380}};

/* pixel difference of landmarks a - b along x and y, computed in normalised units first (exact for nearby values) */
static inline float dpx(const float *lm, int a, int b, float W)
{
    return (LX(lm, a) - LX(lm, b)) * W;
}
static inline float dpy(const float *lm, int a, int b, float H)
{
    return (LY(lm, a) - LY(lm, b)) * H;
}
static inline float dist_px(const float *lm, int a, int b, float W, float H)
{
    const float dx = dpx(lm, a, b, W), dy = dpy(lm, a, b, H);
    return sqrtf(dx * dx + dy * dy);
}

/* 3-D distance in pixel units: x W, y H, z W (MediaPipe's z is in units of the image width) */
static inline float dist3_px(const float *lm, int a, int b, float W, float H)
{
    const float dx = dpx(lm, a, b, W), dy = dpy(lm, a, b, H), dz = (lm[3 * a + 2] - lm[3 * b + 2]) * W;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

void mpg_measure_default_opts(mpg_measure_opts_t *o)
{
    o->eye_min_px = 10.0f;
    o->lid_cross_tol = 0.05f;
    o->compute_resid = 1;
    o->fit_relief = 1.0f;
}

void mpg_ear(const float *lm, int img_w, int img_h, float ear[2])
{
    const float W = (float)img_w, H = (float)img_h;
    for (int e = 0; e < 2; ++e) {
        const int *p = EAR_IDX[e];
        ear[e] = (dist_px(lm, p[1], p[5], W, H) + dist_px(lm, p[2], p[4], W, H)) / (2.0f * dist_px(lm, p[0], p[3], W, H));
    }
}

int mpg_gaze_tokens(const float *lm, int img_w, int img_h, float tok[MPG_NUM_TOKENS * MPG_TOKEN_FEATURES])
{
    const float W = (float)img_w, H = (float)img_h;
    const float iod = dist_px(lm, 33, 263, W, H);
    const float wr = dist_px(lm, 33, 133, W, H), wl = dist_px(lm, 263, 362, W, H);
    if (!(iod >= 1e-6f) || !(wr >= 1e-6f) || !(wl >= 1e-6f)) return MPG_ERR_DEGENERATE;
    for (int k = 0; k < MPG_NUM_TOKENS; ++k) {
        const int i = mpg_token_idx[k];
        /* (p_i - (p_a + p_b) / 2) = ((p_i - p_a) + (p_i - p_b)) / 2, each difference in normalised units then pixels */
        const float fx = 0.5f * (dpx(lm, i, 33, W) + dpx(lm, i, 263, W)) / iod;
        const float fy = 0.5f * (dpy(lm, i, 33, H) + dpy(lm, i, 263, H)) / iod;
        float lx = fx, ly = fy;
        if (k < 31) {
            lx = 0.5f * (dpx(lm, i, 33, W) + dpx(lm, i, 133, W)) / wr;
            ly = 0.5f * (dpy(lm, i, 33, H) + dpy(lm, i, 133, H)) / wr;
        } else if (k < 62) {
            lx = 0.5f * (dpx(lm, i, 263, W) + dpx(lm, i, 362, W)) / wl;
            ly = 0.5f * (dpy(lm, i, 263, H) + dpy(lm, i, 362, H)) / wl;
        }
        tok[4 * k] = fx;
        tok[4 * k + 1] = fy;
        tok[4 * k + 2] = lx;
        tok[4 * k + 3] = ly;
    }
    return MPG_OK;
}

void mpg_matrix_head(const float Mx[16], const float ray[3], float R_cam[9])
{
    /* mp_head: R_mp = F ortho(M3) F with F = diag(1, -1, -1); ray_mp = F t / |t| */
    const float M3[9] = {Mx[0], Mx[1], Mx[2], Mx[4], Mx[5], Mx[6], Mx[8], Mx[9], Mx[10]};
    float O[9];
    mpg_ortho3(M3, O);
    const float f[3] = {1.0f, -1.0f, -1.0f};
    float Rmp[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) Rmp[3 * i + j] = f[i] * O[3 * i + j] * f[j];
    const float t[3] = {Mx[3], -Mx[7], -Mx[11]};
    float Rn_mp[9], Rn[9], RnT[9], T[9];
    mpg_ray_rotation(t, Rn_mp);
    mpg_ray_rotation(ray, Rn);
    mpg_mat3_transpose(Rn, RnT);
    mpg_mat3_mul(Rn_mp, Rmp, T);
    mpg_mat3_mul(RnT, T, R_cam);
}

float mpg_head_pitch_deg(const float Mx[16])
{
    const float c0 = Mx[2], c1 = Mx[6], c2 = Mx[10];   /* third column of the 3 x 3 part */
    float s = c1 / sqrtf(c0 * c0 + c1 * c1 + c2 * c2);
    if (s > 1.0f) s = 1.0f;
    if (s < -1.0f) s = -1.0f;
    return asinf(s) * (180.0f / MPG_PI);
}

void mpg_euler(const float R[9], float ypr[3])
{
    /* dms/head.py euler: forward f = -R[:, 2]; yaw = atan2(f_x, -f_z), pitch = asin(-f_y); roll from the first column */
    float f0 = -R[2], f1 = -R[5], f2 = -R[8];
    const float n = sqrtf(f0 * f0 + f1 * f1 + f2 * f2);
    f0 /= n;
    f1 /= n;
    f2 /= n;
    const float yaw = atan2f(f0, -f2);
    float sp = -f1;
    if (sp > 1.0f) sp = 1.0f;
    if (sp < -1.0f) sp = -1.0f;
    const float pitch = asinf(sp);
    const float cy = cosf(yaw), sy = sinf(yaw), cp = cosf(pitch), spp = sinf(pitch);
    const float a0 = cy * R[0] + sy * R[6];
    const float a1 = R[3];
    const float a2 = -sy * R[0] + cy * R[6];
    const float z10 = cp * a1 - spp * a2;
    ypr[0] = yaw * (180.0f / MPG_PI);
    ypr[1] = pitch * (180.0f / MPG_PI);
    ypr[2] = atan2f(z10, a0) * (180.0f / MPG_PI);
}

/* ------------------------------------------------------------------------------------------- rigid mesh fit (PnP) */
static void skew(const float v[3], float K[9])
{
    K[0] = 0.0f; K[1] = -v[2]; K[2] = v[1];
    K[3] = v[2]; K[4] = 0.0f; K[5] = -v[0];
    K[6] = -v[1]; K[7] = v[0]; K[8] = 0.0f;
}

static void expm3(const float w[3], float R[9])
{
    const float th = sqrtf(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    const float d = th > 1e-12f ? th : 1.0f;
    const float k[3] = {w[0] / d, w[1] / d, w[2] / d};
    float K[9], K2[9];
    skew(k, K);
    mpg_mat3_mul(K, K, K2);
    const float s = sinf(th), c = 1.0f - cosf(th);
    for (int i = 0; i < 9; ++i) R[i] = (i % 4 == 0 ? 1.0f : 0.0f) + s * K[i] + c * K2[i];
}

/* weighted image-plane cost of pose (R, t) on the unit-focal points m (n x 2) with model X (n x 3); INF if a point is
 * behind the camera */
static float pnp_cost(const float *m, const float *X, const uint8_t *use, int n, const float R[9], const float t[3])
{
    float c = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (!use[i]) continue;
        const float *x = X + 3 * i;
        const float p0 = R[0] * x[0] + R[1] * x[1] + R[2] * x[2] + t[0];
        const float p1 = R[3] * x[0] + R[4] * x[1] + R[5] * x[2] + t[1];
        const float p2 = R[6] * x[0] + R[7] * x[1] + R[8] * x[2] + t[2];
        if (!(p2 > 0.0f)) return INFINITY;
        const float r0 = p0 / p2 - m[2 * i], r1 = p1 / p2 - m[2 * i + 1];
        c += r0 * r0 + r1 * r1;
    }
    return isfinite(c) ? c : INFINITY;
}

/* 6 x 6 solve by Gaussian elimination with partial pivoting; returns 0 on success */
static int solve6(float A[36], float b[6], float x[6])
{
    for (int c = 0; c < 6; ++c) {
        int p = c;
        for (int r = c + 1; r < 6; ++r)
            if (fabsf(A[6 * r + c]) > fabsf(A[6 * p + c])) p = r;
        if (!(fabsf(A[6 * p + c]) > 0.0f)) return -1;
        if (p != c) {
            for (int k = 0; k < 6; ++k) {
                const float t = A[6 * c + k];
                A[6 * c + k] = A[6 * p + k];
                A[6 * p + k] = t;
            }
            const float t = b[c];
            b[c] = b[p];
            b[p] = t;
        }
        for (int r = c + 1; r < 6; ++r) {
            const float f = A[6 * r + c] / A[6 * c + c];
            for (int k = c; k < 6; ++k) A[6 * r + k] -= f * A[6 * c + k];
            b[r] -= f * b[c];
        }
    }
    for (int r = 5; r >= 0; --r) {
        float s = b[r];
        for (int k = r + 1; k < 6; ++k) s -= A[6 * r + k] * x[k];
        x[r] = s / A[6 * r + r];
    }
    return 0;
}

static int inv3(const float A[9], float B[9])
{
    const float d = mpg_det3(A);
    if (!(fabsf(d) > 0.0f) || !isfinite(d)) return -1;
    B[0] = (A[4] * A[8] - A[5] * A[7]) / d;
    B[1] = (A[2] * A[7] - A[1] * A[8]) / d;
    B[2] = (A[1] * A[5] - A[2] * A[4]) / d;
    B[3] = (A[5] * A[6] - A[3] * A[8]) / d;
    B[4] = (A[0] * A[8] - A[2] * A[6]) / d;
    B[5] = (A[2] * A[3] - A[0] * A[5]) / d;
    B[6] = (A[3] * A[7] - A[4] * A[6]) / d;
    B[7] = (A[1] * A[6] - A[0] * A[7]) / d;
    B[8] = (A[0] * A[4] - A[1] * A[3]) / d;
    return 0;
}

static void face_ray_px(const float *lm, float W, float H, const mpg_lens_t *lens, float ray[3])
{
    const float u = 0.5f * (LX(lm, 33) * W + LX(lm, 263) * W), v = 0.5f * (LY(lm, 33) * H + LY(lm, 263) * H);
    mpg_lens_pixel_to_ray(lens, u, v, ray);
}

int mpg_mesh_fit(const float *lm, int img_w, int img_h, const mpg_lens_t *lens, float R_cam[9], float t_cam[3], float *resid)
{
    return mpg_mesh_fit_relief(lm, img_w, img_h, lens, 1.0f, R_cam, t_cam, resid);
}

int mpg_mesh_fit_relief(const float *lm, int img_w, int img_h, const mpg_lens_t *lens, float relief, float R_cam[9],
                        float t_cam[3], float *resid)
{
    enum { N = MPG_NUM_RIGID };
    float Xs[3 * N];
    const float W = (float)img_w, H = (float)img_h;
    float ray[3];
    face_ray_px(lm, W, H, lens, ray);
    for (int i = 0; i < 9; ++i) R_cam[i] = mpg_nanf();
    t_cam[0] = t_cam[1] = t_cam[2] = mpg_nanf();
    *resid = mpg_nanf();
    if (!isfinite(ray[0]) || !isfinite(ray[1]) || !isfinite(ray[2])) return -1;
    float Rf[9];
    mpg_ray_rotation(ray, Rf);
    float m[2 * N];
    uint8_t use[N];
    int nuse = 0;
    float iod_m[2][2];
    for (int i = 0; i < N + 2; ++i) {
        const int id = i < N ? mpg_rigid_idx[i] : (i == N ? 33 : 263);
        float r[3];
        mpg_lens_pixel_to_ray(lens, LX(lm, id) * W, LY(lm, id) * H, r);
        const float n = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        float q[3];
        for (int k = 0; k < 3; ++k) q[k] = (Rf[3 * k] * r[0] + Rf[3 * k + 1] * r[1] + Rf[3 * k + 2] * r[2]) / n;
        const float mx = q[0] / q[2], my = q[1] / q[2];
        const int ok = isfinite(mx) && isfinite(my) && q[2] > 0.0f;
        if (i < N) {
            use[i] = (uint8_t)ok;
            m[2 * i] = ok ? mx : 0.0f;
            m[2 * i + 1] = ok ? my : 0.0f;
            nuse += ok;
        } else {
            iod_m[i - N][0] = mx;
            iod_m[i - N][1] = my;
        }
    }
    if (nuse < 6) return -1;
    const float iod = sqrtf((iod_m[0][0] - iod_m[1][0]) * (iod_m[0][0] - iod_m[1][0]) + (iod_m[0][1] - iod_m[1][1]) * (iod_m[0][1] - iod_m[1][1]));
    const float *X = mpg_rigid_mesh_mm;
    if (relief != 1.0f) {   /* relief scale about the mesh's mean z */
        float zc = 0.0f;
        for (int i = 0; i < N; ++i) zc += mpg_rigid_mesh_mm[3 * i + 2];
        zc /= (float)N;
        for (int i = 0; i < N; ++i) {
            Xs[3 * i] = mpg_rigid_mesh_mm[3 * i];
            Xs[3 * i + 1] = mpg_rigid_mesh_mm[3 * i + 1];
            Xs[3 * i + 2] = zc + relief * (mpg_rigid_mesh_mm[3 * i + 2] - zc);
        }
        X = Xs;
    }
    /* weak perspective start (dms/head.py weak_perspective) */
    float mb[2] = {0, 0}, Xb[3] = {0, 0, 0};
    for (int i = 0; i < N; ++i)
        if (use[i]) {
            mb[0] += m[2 * i];
            mb[1] += m[2 * i + 1];
            for (int k = 0; k < 3; ++k) Xb[k] += X[3 * i + k];
        }
    mb[0] /= (float)nuse;
    mb[1] /= (float)nuse;
    for (int k = 0; k < 3; ++k) Xb[k] /= (float)nuse;
    float Sxx[9] = {0}, Smx[6] = {0};
    for (int i = 0; i < N; ++i) {
        if (!use[i]) continue;
        const float xc[3] = {X[3 * i] - Xb[0], X[3 * i + 1] - Xb[1], X[3 * i + 2] - Xb[2]};
        const float mc[2] = {m[2 * i] - mb[0], m[2 * i + 1] - mb[1]};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) Sxx[3 * a + b] += xc[a] * xc[b];
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 3; ++b) Smx[3 * a + b] += mc[a] * xc[b];
    }
    float Si[9];
    if (inv3(Sxx, Si) != 0) return -1;
    float A[6];
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 3; ++b) A[3 * a + b] = Smx[3 * a] * Si[b] + Smx[3 * a + 1] * Si[3 + b] + Smx[3 * a + 2] * Si[6 + b];
    const float n1 = sqrtf(A[0] * A[0] + A[1] * A[1] + A[2] * A[2]), n2 = sqrtf(A[3] * A[3] + A[4] * A[4] + A[5] * A[5]);
    const float s = 0.5f * (n1 + n2);
    const float r1[3] = {A[0] / n1, A[1] / n1, A[2] / n1}, r2[3] = {A[3] / n2, A[4] / n2, A[5] / n2};
    const float M0[9] = {r1[0], r1[1], r1[2], r2[0], r2[1], r2[2],
                         r1[1] * r2[2] - r1[2] * r2[1], r1[2] * r2[0] - r1[0] * r2[2], r1[0] * r2[1] - r1[1] * r2[0]};
    float R[9], t[3];
    mpg_ortho3(M0, R);
    const float tz = 1.0f / s;
    for (int k = 0; k < 3; ++k) {
        const float rx = R[3 * k] * Xb[0] + R[3 * k + 1] * Xb[1] + R[3 * k + 2] * Xb[2];
        t[k] = (k < 2 ? mb[k] * tz : tz) - rx;
    }
    /* Levenberg-Marquardt (dms/head.py solve_pnp): 30 iterations, lambda 1e-3, x10 on reject, /10 on accept */
    float cost = pnp_cost(m, X, use, N, R, t);
    float lam = 1e-3f;
    int active = isfinite(cost);
    for (int it = 0; it < 30 && active; ++it) {
#ifdef MPG_STATS
        mpg_stat_lm_iters = it + 1;
#endif
        float Hm[36] = {0}, g[6] = {0};
        for (int i = 0; i < N; ++i) {
            if (!use[i]) continue;
            const float *x = X + 3 * i;
            const float RX[3] = {R[0] * x[0] + R[1] * x[1] + R[2] * x[2], R[3] * x[0] + R[4] * x[1] + R[5] * x[2],
                                 R[6] * x[0] + R[7] * x[1] + R[8] * x[2]};
            const float p[3] = {RX[0] + t[0], RX[1] + t[1], RX[2] + t[2]};
            const float iz = 1.0f / p[2];
            const float Jp[6] = {iz, 0.0f, -p[0] * iz * iz, 0.0f, iz, -p[1] * iz * iz};
            float K[9];
            skew(RX, K);
            float J[12];   /* 2 x 6: [-Jp K, Jp] */
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 3; ++b)
                    J[6 * a + b] = -(Jp[3 * a] * K[b] + Jp[3 * a + 1] * K[3 + b] + Jp[3 * a + 2] * K[6 + b]);
                for (int b = 0; b < 3; ++b) J[6 * a + 3 + b] = Jp[3 * a + b];
            }
            const float r[2] = {p[0] * iz - m[2 * i], p[1] * iz - m[2 * i + 1]};
            for (int a = 0; a < 6; ++a) {
                for (int b = a; b < 6; ++b) Hm[6 * a + b] += J[a] * J[b] + J[6 + a] * J[6 + b];
                g[a] += J[a] * r[0] + J[6 + a] * r[1];
            }
        }
        for (int a = 0; a < 6; ++a)
            for (int b = 0; b < a; ++b) Hm[6 * a + b] = Hm[6 * b + a];
        float Hd[36], rhs[6], dx[6];
        for (int i = 0; i < 36; ++i) Hd[i] = Hm[i];
        for (int a = 0; a < 6; ++a) {
            const float d = Hm[7 * a];
            Hd[7 * a] += lam * (d > 1e-12f ? d : 1e-12f);
            rhs[a] = -g[a];
        }
        if (solve6(Hd, rhs, dx) != 0) break;
        float dR[9], Rn[9], tn[3];
        expm3(dx, dR);
        mpg_mat3_mul(dR, R, Rn);
        for (int k = 0; k < 3; ++k) tn[k] = t[k] + dx[3 + k];
        const float cn = pnp_cost(m, X, use, N, Rn, tn);
        if (cn < cost) {
            const float rel = (cost - cn) / (cost > 1e-30f ? cost : 1e-30f);
            memcpy(R, Rn, sizeof R);
            memcpy(t, tn, sizeof t);
            cost = cn;
            lam = lam / 10.0f > 1e-9f ? lam / 10.0f : 1e-9f;
            if (rel < 1e-12f) active = 0;
        } else {
            lam *= 10.0f;
            if (lam > 1e8f) active = 0;
        }
    }
    if (!isfinite(cost) || !(iod > 0.0f)) return -1;
    *resid = sqrtf(cost / (float)nuse) / iod;
    /* R_cam = Rf^T R_fit, t_cam = Rf^T t */
    float RfT[9];
    mpg_mat3_transpose(Rf, RfT);
    mpg_mat3_mul(RfT, R, R_cam);
    for (int k = 0; k < 3; ++k) t_cam[k] = RfT[3 * k] * t[0] + RfT[3 * k + 1] * t[1] + RfT[3 * k + 2] * t[2];
    for (int i = 0; i < 9; ++i)
        if (!isfinite(R_cam[i])) return -1;
    return isfinite(*resid) ? 0 : -1;
}

/* ------------------------------------------------------------------------------------------------- frame features */
static float polygon_area(const float *lm, const int *idx, float W, float H)
{
    /* shoelace on pixel coordinates relative to the first point (same area, smaller rounding) */
    float a = 0.0f;
    for (int k = 0; k < 16; ++k) {
        const int i = idx[k], j = idx[(k + 1) % 16];
        const float xi = dpx(lm, i, idx[0], W), yi = dpy(lm, i, idx[0], H), xj = dpx(lm, j, idx[0], W), yj = dpy(lm, j, idx[0], H);
        a += xi * yj - xj * yi;
    }
    return 0.5f * a;
}

/* Eye block of mpg_measure (visibility, eye width, lid separation, eye_ok, EAR, lid, r_drowsy and their flags) on landmarks lm;
 * returns the IOD in pixels it used. Shared by mpg_measure and mpg_measure_eyes (same arithmetic, same order). */
static float measure_eyes(const float *lm, float W, float H, int img_w, int img_h, const mpg_measure_opts_t *opt, mpg_measure_t *m)
{
    const float ux0 = dpx(lm, 263, 33, W), uy0 = dpy(lm, 263, 33, H);
    const float iod = sqrtf(ux0 * ux0 + uy0 * uy0);
    const float ux = ux0 / iod, uy = uy0 / iod;
    /* s(q) = (q - p33) . u; bridge = midpoint of 168 and 6 */
    const float sbx = 0.5f * (dpx(lm, 168, 33, W) + dpx(lm, 6, 33, W)), sby = 0.5f * (dpy(lm, 168, 33, H) + dpy(lm, 6, 33, H));
    const float sb = sbx * ux + sby * uy;
    static const float EYE_SIGN[2] = {-1.0f, 1.0f};
    for (int e = 0; e < 2; ++e) {
        const float si = dpx(lm, IRIS[e], 33, W) * ux + dpy(lm, IRIS[e], 33, H) * uy;
        const int hidden = e == 0 ? (sb < si) : (sb > si);
        const float a = polygon_area(lm, e == 0 ? RIGHT_EYE : LEFT_EYE, W, H) / (iod * iod);
        const float sg = a > 0.0f ? 1.0f : (a < 0.0f ? -1.0f : 0.0f);
        const int folded = sg != EYE_SIGN[e];
        const int bad = !isfinite(a) || !isfinite(sb);
        m->reasons[e] = (uint8_t)((hidden ? 1 : 0) | ((folded || bad) ? 2 : 0));
        m->vis[e] = m->reasons[e] == 0;
        /* eye width and lid separation */
        const float ax0 = dpx(lm, INNER[e], OUTER[e], W), ay0 = dpy(lm, INNER[e], OUTER[e], H);
        const float wdt = sqrtf(ax0 * ax0 + ay0 * ay0);
        m->eye_w_px[e] = wdt;
        const float axx = ax0 / wdt, axy = ay0 / wdt;
        const float nx = e == 0 ? -axy : axy, ny = e == 0 ? axx : -axx;
        m->lid_sep[e] = (dpx(lm, LOWER_MID[e], UPPER_MID[e], W) * nx + dpy(lm, LOWER_MID[e], UPPER_MID[e], H) * ny) / wdt;
        m->eye_ok[e] = (uint8_t)(m->vis[e] && m->eye_w_px[e] >= opt->eye_min_px && m->lid_sep[e] >= -opt->lid_cross_tol);
    }
    mpg_ear(lm, img_w, img_h, m->ear);
    m->lid[0] = m->ear[0];
    m->lid[1] = m->ear[1];
    if (isfinite(m->ear[0]) && isfinite(m->ear[1])) {
        m->flags |= MPG_M_LID | MPG_M_R_DROWSY;
        m->r_drowsy = 0.5f * (m->ear[0] + m->ear[1]);
    }

    return iod;
}

int mpg_measure(const float *lm, int img_w, int img_h, const float *matrix, const mpg_lens_t *lens, const mpg_measure_opts_t *opt,
                mpg_measure_t *m)
{
    const float NaN = mpg_nanf();
    memset(m, 0, sizeof *m);
    m->resid = m->r_drowsy = m->head_pitch_deg = m->iod_px = m->mar = m->mouth_w = NaN;
    for (int i = 0; i < 9; ++i) m->head_R[i] = m->R_fit[i] = NaN;
    for (int i = 0; i < 3; ++i) m->ray[i] = m->head_ypr_deg[i] = NaN;
    for (int i = 0; i < 4; ++i) m->face_box[i] = m->lm_box[i] = NaN;
    m->lid[0] = m->lid[1] = m->ear[0] = m->ear[1] = m->eye_w_px[0] = m->eye_w_px[1] = m->lid_sep[0] = m->lid_sep[1] = NaN;
    m->eye_px[0] = m->eye_px[1] = NaN;
    if (!lm || img_w <= 0 || img_h <= 0 || !lens) return MPG_ERR_ARG;
    mpg_measure_opts_t dflt;
    if (!opt) {
        mpg_measure_default_opts(&dflt);
        opt = &dflt;
    }
    for (int i = 0; i < MPG_NUM_LANDMARKS; ++i)
        if (!isfinite(LX(lm, i)) || !isfinite(LY(lm, i))) return MPG_ERR_NOFACE;
    m->flags |= MPG_M_FACE;
    const float W = (float)img_w, H = (float)img_h;

    /* visibility (eye_visibility_px), eye width, lid separation, EAR */
    m->iod_px = measure_eyes(lm, W, H, img_w, img_h, opt, m);

    /* face ray through the pixel midpoint of the outer corners */
    face_ray_px(lm, W, H, lens, m->ray);
    const int ray_ok = isfinite(m->ray[0]) && isfinite(m->ray[1]) && isfinite(m->ray[2]);
    if (ray_ok) m->flags |= MPG_M_RAY;

    /* head rotation: from the face matrix (matrix_head mode 'ray'), else the rigid mesh fit's R_fit, as inputs() does with
     * head_source 'auto' (gaze-deploy configs/dms_default.json); head pitch only from the matrix */
    int mat_ok = matrix != NULL;
    if (mat_ok)
        for (int i = 0; i < 16; ++i) mat_ok &= isfinite(matrix[i]);
    if (mat_ok) {
        m->head_pitch_deg = mpg_head_pitch_deg(matrix);
        m->flags |= MPG_M_HEAD_PITCH;
        if (ray_ok) {
            mpg_matrix_head(matrix, m->ray, m->head_R);
            int fin = 1;
            for (int i = 0; i < 9; ++i) fin &= isfinite(m->head_R[i]);
            if (fin) m->flags |= MPG_M_HEAD_R;
            else
                for (int i = 0; i < 9; ++i) m->head_R[i] = NaN;
        }
    }

    /* rigid mesh fit: validity residual and the head fallback. Without a usable matrix it runs even when compute_resid is 0,
     * because head_R then comes from it. */
    if (opt->compute_resid || !(m->flags & MPG_M_HEAD_R)) {
        float t[3];
        if (mpg_mesh_fit_relief(lm, img_w, img_h, lens, opt->fit_relief, m->R_fit, t, &m->resid) == 0) m->flags |= MPG_M_RESID;
    }
    if (!(m->flags & MPG_M_HEAD_R) && (m->flags & MPG_M_RESID)) {
        for (int i = 0; i < 9; ++i) m->head_R[i] = m->R_fit[i];
        m->flags |= MPG_M_HEAD_R | MPG_M_HEAD_R_FIT;
    }

    /* AIM head angles: euler of the rotation relative to the camera-to-face line of sight, Rn(ray) head_R (the MediaPipe
     * ray-frame rotation), which is the frame of the old weak-perspective estimator that dms_aim's limits were set with */
    if ((m->flags & MPG_M_HEAD_R) && ray_ok) {
        float Rn[9], Rl[9];
        mpg_ray_rotation(m->ray, Rn);
        mpg_mat3_mul(Rn, m->head_R, Rl);
        mpg_euler(Rl, m->head_ypr_deg);
    }

    /* gaze tokens */
    if (mpg_gaze_tokens(lm, img_w, img_h, m->tokens) == MPG_OK) m->flags |= MPG_M_TOKENS;

    /* boxes and the eye midpoint */
    float x0 = FLT_MAX, y0 = FLT_MAX, x1 = -FLT_MAX, y1 = -FLT_MAX;
    for (int i = 0; i < MPG_NUM_LANDMARKS; ++i) {
        const float x = LX(lm, i), y = LY(lm, i);
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
        if (i == MPG_NUM_MESH - 1) {
            m->face_box[0] = x0 * W;
            m->face_box[1] = y0 * H;
            m->face_box[2] = x1 * W;
            m->face_box[3] = y1 * H;
        }
    }
    m->lm_box[0] = x0;
    m->lm_box[1] = y0;
    m->lm_box[2] = x1;
    m->lm_box[3] = y1;
    m->eye_px[0] = 0.5f * (LX(lm, 33) + LX(lm, 263)) * W;
    m->eye_px[1] = 0.5f * (LY(lm, 33) + LY(lm, 263)) * H;
    /* mouth: 3-D distances on the aspect-corrected landmarks (x W, y H, z W), as old dashpal's dms/features.py did on its
     * weak-3-D cloud (the ratios are scale-free, so the cloud's centring and IOD scaling drop out); 3-D keeps MAR from
     * growing by 1 / cos(yaw) when the head turns */
    const float mouth = dist3_px(lm, 61, 291, W, H), eyes3 = dist3_px(lm, 33, 263, W, H);
    m->mar = mouth > 1e-9f ? dist3_px(lm, 13, 14, W, H) / mouth : NaN;
    m->mouth_w = eyes3 > 1e-9f ? mouth / eyes3 : NaN;
    return MPG_OK;
}

int mpg_measure_eyes(const float *lm, int img_w, int img_h, const mpg_measure_opts_t *opt, mpg_measure_t *m)
{
    const float NaN = mpg_nanf();
    if (!m) return MPG_ERR_ARG;
    m->flags &= ~(uint32_t)(MPG_M_LID | MPG_M_R_DROWSY);
    m->r_drowsy = NaN;
    for (int e = 0; e < 2; ++e) {
        m->lid[e] = m->ear[e] = m->eye_w_px[e] = m->lid_sep[e] = NaN;
        m->vis[e] = m->reasons[e] = m->eye_ok[e] = 0;
    }
    if (!lm || img_w <= 0 || img_h <= 0) return MPG_ERR_ARG;
    mpg_measure_opts_t dflt;
    if (!opt) {
        mpg_measure_default_opts(&dflt);
        opt = &dflt;
    }
    for (int i = 0; i < MPG_NUM_LANDMARKS; ++i)
        if (!isfinite(LX(lm, i)) || !isfinite(LY(lm, i))) return MPG_ERR_NOFACE;
    (void)measure_eyes(lm, (float)img_w, (float)img_h, img_w, img_h, opt, m);
    return MPG_OK;
}
