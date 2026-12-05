/* MediaPipe face geometry pipeline (note F section 5; geometry_pipeline.cc, procrustes_solver.cc): the 4 x 4 facial
 * transformation matrix from the first 468 landmarks. Float32 like MediaPipe's Eigen code; the 3 x 3 SVD is one-sided
 * Jacobi. */
#include <string.h>

#include "mpg_internal.h"

#define MPG_FOV_DEG 63.0f
#define MPG_NEAR 1.0f
#define MPG_EPS 1e-9f

void mpg_svd3(const float A[9], float U[9], float S[3], float V[9])
{
    float B[9];
    memcpy(B, A, sizeof B);
    float Vm[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int sweep = 0; sweep < 30; ++sweep) {
        int rotated = 0;
        for (int p = 0; p < 2; ++p)
            for (int q = p + 1; q < 3; ++q) {
                float al = 0.0f, be = 0.0f, ga = 0.0f;
                for (int i = 0; i < 3; ++i) {
                    al += B[3 * i + p] * B[3 * i + p];
                    be += B[3 * i + q] * B[3 * i + q];
                    ga += B[3 * i + p] * B[3 * i + q];
                }
                if (fabsf(ga) <= 1e-7f * sqrtf(al * be) || ga == 0.0f) continue;
                rotated = 1;
                const float zeta = (be - al) / (2.0f * ga);
                const float t = (zeta >= 0.0f ? 1.0f : -1.0f) / (fabsf(zeta) + sqrtf(1.0f + zeta * zeta));
                const float cs = 1.0f / sqrtf(1.0f + t * t), sn = cs * t;
                for (int i = 0; i < 3; ++i) {
                    const float bp = B[3 * i + p], bq = B[3 * i + q];
                    B[3 * i + p] = cs * bp - sn * bq;
                    B[3 * i + q] = sn * bp + cs * bq;
                    const float vp = Vm[3 * i + p], vq = Vm[3 * i + q];
                    Vm[3 * i + p] = cs * vp - sn * vq;
                    Vm[3 * i + q] = sn * vp + cs * vq;
                }
            }
        if (!rotated) break;
    }
    float sv[3];
    for (int j = 0; j < 3; ++j) sv[j] = sqrtf(B[j] * B[j] + B[3 + j] * B[3 + j] + B[6 + j] * B[6 + j]);
    int ord[3] = {0, 1, 2};
    for (int i = 0; i < 3; ++i)
        for (int j = i + 1; j < 3; ++j)
            if (sv[ord[j]] > sv[ord[i]]) {
                const int t = ord[i];
                ord[i] = ord[j];
                ord[j] = t;
            }
    for (int k = 0; k < 3; ++k) {
        const int j = ord[k];
        S[k] = sv[j];
        for (int i = 0; i < 3; ++i) {
            V[3 * i + k] = Vm[3 * i + j];
            U[3 * i + k] = sv[j] > 1e-30f ? B[3 * i + j] / sv[j] : 0.0f;
        }
    }
    /* complete U where a singular value vanished: orthonormal to the earlier columns */
    if (!(S[2] > 1e-30f * (S[0] > 1.0f ? S[0] : 1.0f))) {
        if (!(S[1] > 1e-30f)) {   /* rank <= 1: any orthonormal completion */
            const float ax = fabsf(U[0]) < 0.9f ? 1.0f : 0.0f, ay = 1.0f - ax;
            float e[3] = {ax, ay, 0.0f};
            float d = e[0] * U[0] + e[1] * U[3] + e[2] * U[6];
            for (int i = 0; i < 3; ++i) e[i] -= d * U[3 * i];
            const float n = sqrtf(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
            for (int i = 0; i < 3; ++i) U[3 * i + 1] = e[i] / n;
        }
        U[2] = U[3] * U[7] - U[6] * U[4];
        U[5] = U[6] * U[1] - U[0] * U[7];
        U[8] = U[0] * U[4] - U[3] * U[1];
    }
}

void mpg_ortho3(const float M[9], float R[9])
{
    float U[9], S[3], V[9], Vt[9];
    mpg_svd3(M, U, S, V);
    mpg_mat3_transpose(V, Vt);
    float UV[9];
    mpg_mat3_mul(U, Vt, UV);
    if (mpg_det3(UV) < 0.0f) {
        U[2] = -U[2];
        U[5] = -U[5];
        U[8] = -U[8];
    }
    mpg_mat3_mul(U, Vt, R);
}

int mpg_procrustes(const float *src, const float *dst, const float *w, int n, float M[16])
{
    /* sqrt-weighted points; centre of mass of the source; design matrix B * Ac^T */
    float tw = 0.0f, com[3] = {0, 0, 0};
    for (int i = 0; i < n; ++i) {
        tw += w[i];
        for (int r = 0; r < 3; ++r) com[r] += src[r * n + i] * w[i];   /* (A .* sw) .* sw */
    }
    if (!(tw > 0.0f)) return MPG_ERR_DEGENERATE;
    for (int r = 0; r < 3; ++r) com[r] /= tw;
    float D[9] = {0}, den = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float sw = sqrtf(w[i]);
        float ac[3], b[3], a[3];
        for (int r = 0; r < 3; ++r) {
            a[r] = src[r * n + i] * sw;
            ac[r] = a[r] - com[r] * sw;
            b[r] = dst[r * n + i] * sw;
        }
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) D[3 * r + c] += b[r] * ac[c];
        den += ac[0] * a[0] + ac[1] * a[1] + ac[2] * a[2];
    }
    float nrm = 0.0f;
    for (int i = 0; i < 9; ++i) nrm += D[i] * D[i];
    if (sqrtf(nrm) < MPG_EPS) return MPG_ERR_DEGENERATE;
    float U[9], S[3], V[9], Vt[9], R[9];
    mpg_svd3(D, U, S, V);
    mpg_mat3_transpose(V, Vt);
    if (mpg_det3(U) * mpg_det3(Vt) < 0.0f) {
        U[2] = -U[2];
        U[5] = -U[5];
        U[8] = -U[8];
    }
    mpg_mat3_mul(U, Vt, R);
    float num = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float sw = sqrtf(w[i]);
        float ac[3], b[3];
        for (int r = 0; r < 3; ++r) {
            ac[r] = src[r * n + i] * sw - com[r] * sw;
            b[r] = dst[r * n + i] * sw;
        }
        for (int r = 0; r < 3; ++r) num += (R[3 * r] * ac[0] + R[3 * r + 1] * ac[1] + R[3 * r + 2] * ac[2]) * b[r];
    }
    if (den < MPG_EPS) return MPG_ERR_DEGENERATE;
    const float scale = num / den;
    if (scale < MPG_EPS) return MPG_ERR_DEGENERATE;
    float t[3] = {0, 0, 0};
    for (int i = 0; i < n; ++i) {
        const float sw = sqrtf(w[i]);
        for (int r = 0; r < 3; ++r) {
            const float ra = scale * (R[3 * r] * src[i] + R[3 * r + 1] * src[n + i] + R[3 * r + 2] * src[2 * n + i]) * sw;
            t[r] += (dst[r * n + i] * sw - ra) * sw;
        }
    }
    memset(M, 0, 16 * sizeof(float));
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) M[4 * r + c] = scale * R[3 * r + c];
        M[4 * r + 3] = t[r] / tw;
    }
    M[15] = 1.0f;
    return MPG_OK;
}

/* canonical mesh (source) and the screen points (target) at the 33 Procrustes landmarks */
static void canon_basis(float src[3 * MPG_NUM_PROCRUSTES])
{
    for (int i = 0; i < MPG_NUM_PROCRUSTES; ++i) {
        const int id = mpg_procrustes_idx[i];
        for (int r = 0; r < 3; ++r) src[r * MPG_NUM_PROCRUSTES + i] = mpg_canonical_mesh[3 * id + r];
    }
}

static int estimate(const float *src, const float *pts, float M[16])
{
    return mpg_procrustes(src, pts, mpg_procrustes_w, MPG_NUM_PROCRUSTES, M);
}

int mpg_face_geometry(const float *lm, int img_w, int img_h, float matrix[16])
{
    if (!lm || !matrix || img_w <= 0 || img_h <= 0) return MPG_ERR_ARG;
    for (int i = 0; i < 16; ++i) matrix[i] = mpg_nanf();
    for (int i = 0; i < 3 * MPG_NUM_MESH; ++i)
        if (!isfinite(lm[i])) return MPG_ERR_ARG;   /* a NaN landmark would give a NaN matrix */
    /* IsScreenLandmarkListTooCompact over the 468 mesh points (x, y) */
    float mx = 0.0f, my = 0.0f;
    for (int i = 0; i < MPG_NUM_MESH; ++i) {
        mx += lm[3 * i];
        my += lm[3 * i + 1];
    }
    mx /= (float)MPG_NUM_MESH;
    my /= (float)MPG_NUM_MESH;
    float md = 0.0f;
    for (int i = 0; i < MPG_NUM_MESH; ++i) {
        const float dx = lm[3 * i] - mx, dy = lm[3 * i + 1] - my;
        const float d = dx * dx + dy * dy;
        if (d > md) md = d;
    }
    if (sqrtf(md) <= 1e-3f) return MPG_ERR_DEGENERATE;
    /* perspective frustum at the near plane */
    const float hn = 2.0f * MPG_NEAR * tanf(0.5f * MPG_FOV_DEG * MPG_PI / 180.0f);
    const float wn = (float)img_w * hn / (float)img_h;
    const float left = -0.5f * wn, right = 0.5f * wn, bottom = -0.5f * hn, top = 0.5f * hn;
    const float xs = right - left, ys = top - bottom;
    /* depth offset: mean projected z over all 468 points */
    float zsum = 0.0f;
    for (int i = 0; i < MPG_NUM_MESH; ++i) zsum += lm[3 * i + 2] * xs;
    const float depth = zsum / (float)MPG_NUM_MESH;
    enum { N = MPG_NUM_PROCRUSTES };
    float P[3 * N];   /* projected screen points at the basis landmarks */
    for (int i = 0; i < N; ++i) {
        const int id = mpg_procrustes_idx[i];
        P[i] = lm[3 * id] * xs + left;
        P[N + i] = (1.0f - lm[3 * id + 1]) * ys + bottom;
        P[2 * N + i] = lm[3 * id + 2] * xs;
    }
    float src[3 * N], Q[3 * N], M[16];
    canon_basis(src);
    /* first scale: handedness flip only */
    for (int i = 0; i < N; ++i) {
        Q[i] = P[i];
        Q[N + i] = P[N + i];
        Q[2 * N + i] = -P[2 * N + i];
    }
    if (estimate(src, Q, M) != MPG_OK) return MPG_ERR_DEGENERATE;
    const float s1 = sqrtf(M[0] * M[0] + M[4] * M[4] + M[8] * M[8]);
    float scale = s1;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < N; ++i) {
            const float z = (P[2 * N + i] - depth + MPG_NEAR) / scale;
            Q[i] = P[i] * z / MPG_NEAR;
            Q[N + i] = P[N + i] * z / MPG_NEAR;
            Q[2 * N + i] = -z;
        }
        if (pass == 1) break;
        if (estimate(src, Q, M) != MPG_OK) return MPG_ERR_DEGENERATE;
        const float s2 = sqrtf(M[0] * M[0] + M[4] * M[4] + M[8] * M[8]);
        scale = s1 * s2;
    }
    if (estimate(src, Q, matrix) != MPG_OK) return MPG_ERR_DEGENERATE;
    for (int i = 0; i < 16; ++i)
        if (!isfinite(matrix[i])) {
            for (int j = 0; j < 16; ++j) matrix[j] = mpg_nanf();
            return MPG_ERR_DEGENERATE;
        }
    return MPG_OK;
}
