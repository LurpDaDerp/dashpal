/* Small 3-D helpers (dms/geometry.py) and the numpy reductions the reference relies on. Camera frame (OpenCV): x right,
 * y down, z away; looking into the camera is (0, 0, -1). Arithmetic follows the Python expressions term by term so the
 * host build agrees with dms to the last bits wherever the reference uses scalar maths (math.*), and to about 1e-15
 * where it uses numpy's vectorised kernels. */
#include "dms_internal.h"

/* DMS_ENGINE_NP_ROUNDING=1 (the host parity build) reproduces the operation order numpy's OpenBLAS kernels use on the parity
 * host for 3-element products: fused multiply-adds in the order k = 0, 1, 2 for dot products, matrix products and M^T v,
 * and k = 1, 0, 2 for a C-ordered matrix times a vector (measured: tools/numpy_rounding_probe.py). Without it (the device
 * build) the products are plain left-to-right sums; the two differ only in the last bits. */
#if DMS_ENGINE_NP_ROUNDING
#define DOT012(a0, b0, a1, b1, a2, b2) fma((a2), (b2), fma((a1), (b1), (a0) * (b0)))
#define DOT102(a0, b0, a1, b1, a2, b2) fma((a2), (b2), fma((a0), (b0), (a1) * (b1)))
#else
#define DOT012(a0, b0, a1, b1, a2, b2) ((a0) * (b0) + (a1) * (b1) + (a2) * (b2))
#define DOT102(a0, b0, a1, b1, a2, b2) ((a0) * (b0) + (a1) * (b1) + (a2) * (b2))
#endif

double g_hypot(double x, double y) { return hypot(x, y); }

/* CPython's math.hypot (Modules/mathmodule.c vector_norm, n = 2): exact squares and sums in double-double, one
 * correction step; the Python reference calls it in the calibrator and the decision layer */
double g_py_hypot(double x, double y)
{
    x = fabs(x);
    y = fabs(y);
    if (isinf(x) || isinf(y)) return INFINITY;
    if (isnan(x) || isnan(y)) return NAN;
    double mx = x > y ? x : y;
    if (mx == 0.0) return mx;
    int max_e;
    frexp(mx, &max_e);
    if (max_e < -1023) return 2.2250738585072014e-308 * g_py_hypot(x / 2.2250738585072014e-308, y / 2.2250738585072014e-308);
    double scale = ldexp(1.0, -max_e);
    double csum = 1.0, frac1 = 0.0, frac2 = 0.0, v[2] = {x, y};
    for (int i = 0; i < 2; i++) {
        double xi = v[i] * scale;
        double hi = xi * xi, lo = fma(xi, xi, -hi);
        double sx = csum + hi, z = sx - csum, sy = hi - z;
        csum = sx;
        frac1 += lo;
        frac2 += sy;
    }
    double h = sqrt(csum - 1.0 + (frac1 + frac2));
    double phi = -h * h, plo = fma(-h, h, -phi);
    double sx = csum + phi, z = sx - csum, sy = phi - z;
    csum = sx;
    frac1 += plo;
    frac2 += sy;
    double xx = csum - 1.0 + (frac1 + frac2);
    h += xx / (2.0 * h);
    return h / scale;
}

double g_dot(const double *a, const double *b) { return DOT012(a[0], b[0], a[1], b[1], a[2], b[2]); }

/* row-vector x times column c, as numpy computes X @ c for an (n, 3) C-ordered X */
double g_rowdot(const double *x, const double *c) { return DOT102(x[0], c[0], x[1], c[1], x[2], c[2]); }

/* M v with the k = 0, 1, 2 order (numpy G @ Q.T) */
void g_mv012(const double *M, const double *v, double *o)
{
    double x = DOT012(M[0], v[0], M[1], v[1], M[2], v[2]);
    double y = DOT012(M[3], v[0], M[4], v[1], M[5], v[2]);
    double z = DOT012(M[6], v[0], M[7], v[1], M[8], v[2]);
    o[0] = x;
    o[1] = y;
    o[2] = z;
}

double g_norm_axis(const double *a) { return sqrt((a[0] * a[0] + a[1] * a[1]) + a[2] * a[2]); }

void g_unit(const double *a, double *out)
{
    double n = g_norm_axis(a);
    out[0] = a[0] / n;
    out[1] = a[1] / n;
    out[2] = a[2] / n;
}

void g_cross(const double *a, const double *b, double *o)
{
    double x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0];
    o[0] = x;
    o[1] = y;
    o[2] = z;
}

void g_mv(const double *M, const double *v, double *o)
{
    double x = DOT102(M[0], v[0], M[1], v[1], M[2], v[2]);
    double y = DOT102(M[3], v[0], M[4], v[1], M[5], v[2]);
    double z = DOT102(M[6], v[0], M[7], v[1], M[8], v[2]);
    o[0] = x;
    o[1] = y;
    o[2] = z;
}

void g_mtv(const double *M, const double *v, double *o)
{
    double x = DOT012(M[0], v[0], M[3], v[1], M[6], v[2]);
    double y = DOT012(M[1], v[0], M[4], v[1], M[7], v[2]);
    double z = DOT012(M[2], v[0], M[5], v[1], M[8], v[2]);
    o[0] = x;
    o[1] = y;
    o[2] = z;
}

/* roll-free rotation taking unit a to (0, 0, 1); rt = the runtime's variant without the a = (0, 0, -1) case */
void g_ray_rotation(const double *a_in, double *R, int rt)
{
    double n = sqrt(g_dot(a_in, a_in));
    double a[3] = {a_in[0] / n, a_in[1] / n, a_in[2] / n};
    if (!rt && a[2] < -1 + 1e-12) {
        static const double D[9] = {1, 0, 0, 0, -1, 0, 0, 0, -1};
        memcpy(R, D, sizeof D);
        return;
    }
    double v0 = a[1], v1 = -a[0], v2 = 0.0;
    double vx[9] = {0, -v2, v1, v2, 0, -v0, -v1, v0, 0};
    double vv[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            vv[3 * i + j] = DOT012(vx[3 * i + 0], vx[0 + j], vx[3 * i + 1], vx[3 + j], vx[3 * i + 2], vx[6 + j]);
    double den = 1.0 + a[2];
    for (int k = 0; k < 9; k++) {
        double I = (k == 0 || k == 4 || k == 8) ? 1.0 : 0.0;
        R[k] = (I + vx[k]) + vv[k] / den;
    }
}

void g_q_of(const double *c, double *Q, int rt)
{
    double m[3] = {-c[0], -c[1], -c[2]};
    g_ray_rotation(m, Q, rt);
}

double g_ang_deg(const double *a, const double *b)
{
    double a0 = a[0], a1 = a[1], a2 = a[2], b0 = b[0], b1 = b[1], b2 = b[2];
    double cx = a1 * b2 - a2 * b1, cy = a2 * b0 - a0 * b2, cz = a0 * b1 - a1 * b0;
    return atan2(sqrt(cx * cx + cy * cy + cz * cz), a0 * b0 + a1 * b1 + a2 * b2) * DMS_RAD2DEG;
}

/* spherical median (Weiszfeld) of n unit rows X (row k at X + k * stride), tol 1e-7, at most 50 iterations */
void g_smedian(const double *X, int n, int stride, const double *init, double *out)
{
    double c[3];
    if (init) {
        c[0] = init[0];
        c[1] = init[1];
        c[2] = init[2];
    } else {
        c[0] = c[1] = c[2] = 0.0;
        for (int k = 0; k < n; k++) {
            const double *x = X + (size_t)k * stride;
            c[0] += x[0];
            c[1] += x[1];
            c[2] += x[2];
        }
    }
    double nc = sqrt(g_dot(c, c));
    c[0] /= nc;
    c[1] /= nc;
    c[2] /= nc;
    for (int it = 0; it < 50; it++) {
        OPS(OP_SMEDIAN, n);
#if DMS_ENGINE_FAST_GEOMETRY
        /* float32 terms, double sums; the 1e-7 stopping rule is below float resolution, so this build stops at 1e-6 */
        float cf[3] = {(float)c[0], (float)c[1], (float)c[2]};
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (int k = 0; k < n; k++) {
            const double *x = X + (size_t)k * stride;
            float x0 = (float)x[0], x1 = (float)x[1], x2 = (float)x[2];
            float cx = x1 * cf[2] - x2 * cf[1], cy = x2 * cf[0] - x0 * cf[2], cz = x0 * cf[1] - x1 * cf[0];
            float ang = atan2f(sqrtf(cx * cx + cy * cy + cz * cz), x0 * cf[0] + x1 * cf[1] + x2 * cf[2]);
            if (ang < 1e-6f) ang = 1e-6f;
            s0 += x0 / ang;
            s1 += x1 / ang;
            s2 += x2 / ang;
        }
        double cn[3] = {s0, s1, s2};
#else
        double cn[3] = {0.0, 0.0, 0.0};
        for (int k = 0; k < n; k++) {
            const double *x = X + (size_t)k * stride;
            double cr[3];
            g_cross(x, c, cr);
            double ang = atan2(g_norm_axis(cr), g_rowdot(x, c));
            if (ang < 1e-6) ang = 1e-6;
            cn[0] += x[0] / ang;
            cn[1] += x[1] / ang;
            cn[2] += x[2] / ang;
        }
#endif
        double nn = sqrt(g_dot(cn, cn));
        cn[0] /= nn;
        cn[1] /= nn;
        cn[2] /= nn;
        double d[3] = {cn[0] - c[0], cn[1] - c[1], cn[2] - c[2]};
        int done = sqrt(g_dot(d, d)) < (DMS_ENGINE_FAST_GEOMETRY ? 1e-6 : 1e-7);
        c[0] = cn[0];
        c[1] = cn[1];
        c[2] = cn[2];
        if (done) break;
    }
    out[0] = c[0];
    out[1] = c[1];
    out[2] = c[2];
}

/* symmetric 3x3 eigen-decomposition by cyclic Jacobi: A = V diag(w) V^T (V columns) */
static void jacobi3(const double *A_in, double *w, double *V)
{
    double A[9];
    memcpy(A, A_in, sizeof A);
    for (int k = 0; k < 9; k++) V[k] = (k == 0 || k == 4 || k == 8) ? 1.0 : 0.0;
    for (int sweep = 0; sweep < 50; sweep++) {
        double off = A[1] * A[1] + A[2] * A[2] + A[5] * A[5];
        if (off < 1e-300) break;
        for (int p = 0; p < 2; p++) {
            for (int q = p + 1; q < 3; q++) {
                double apq = A[3 * p + q];
                if (fabs(apq) < 1e-300) continue;
                double app = A[3 * p + p], aqq = A[3 * q + q];
                double theta = (aqq - app) / (2.0 * apq);
                double tt = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                double cs = 1.0 / sqrt(tt * tt + 1.0), sn = tt * cs;
                for (int k = 0; k < 3; k++) {
                    double akp = A[3 * k + p], akq = A[3 * k + q];
                    A[3 * k + p] = cs * akp - sn * akq;
                    A[3 * k + q] = sn * akp + cs * akq;
                }
                for (int k = 0; k < 3; k++) {
                    double apk = A[3 * p + k], aqk = A[3 * q + k];
                    A[3 * p + k] = cs * apk - sn * aqk;
                    A[3 * q + k] = sn * apk + cs * aqk;
                }
                for (int k = 0; k < 3; k++) {
                    double vkp = V[3 * k + p], vkq = V[3 * k + q];
                    V[3 * k + p] = cs * vkp - sn * vkq;
                    V[3 * k + q] = sn * vkp + cs * vkq;
                }
            }
        }
    }
    w[0] = A[0];
    w[1] = A[4];
    w[2] = A[8];
}

/* nearest rotation to M: U diag(1, 1, det(U V^T)) V^T = u1 v1^T + u2 v2^T + (u1 x u2)(v1 x v2)^T with v1, v2 the right
 * singular vectors of the two largest singular values and u_i = M v_i / |M v_i| */
#if DMS_ENGINE_COUNT_OPS
double dms_ops[OP_COUNT];
void dms_test_ops(double *out, int reset)
{
    for (int k = 0; k < OP_COUNT; k++) out[k] = dms_ops[k];
    if (reset) memset(dms_ops, 0, sizeof dms_ops);
}
#endif

void g_mean_rotation(const double *M, double *R)
{
    double MtM[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) MtM[3 * i + j] = M[i] * M[j] + M[3 + i] * M[3 + j] + M[6 + i] * M[6 + j];
    double w[3], V[9];
    jacobi3(MtM, w, V);
    int o[3] = {0, 1, 2};
    for (int a = 0; a < 3; a++)
        for (int b = a + 1; b < 3; b++)
            if (w[o[b]] > w[o[a]]) {
                int tmp = o[a];
                o[a] = o[b];
                o[b] = tmp;
            }
    double v1[3] = {V[o[0]], V[3 + o[0]], V[6 + o[0]]}, v2[3] = {V[o[1]], V[3 + o[1]], V[6 + o[1]]};
    double u1[3], u2[3], u3[3], v3[3];
    g_mv(M, v1, u1);
    g_mv(M, v2, u2);
    double n1 = sqrt(g_dot(u1, u1)), n2 = sqrt(g_dot(u2, u2));
    for (int k = 0; k < 3; k++) {
        u1[k] /= n1;
        u2[k] /= n2;
    }
    /* re-orthogonalise u2 against u1 (they are orthogonal up to rounding) */
    double d12 = g_dot(u1, u2);
    for (int k = 0; k < 3; k++) u2[k] -= d12 * u1[k];
    n2 = sqrt(g_dot(u2, u2));
    for (int k = 0; k < 3; k++) u2[k] /= n2;
    g_cross(u1, u2, u3);
    g_cross(v1, v2, v3);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) R[3 * i + j] = u1[i] * v1[j] + u2[i] * v2[j] + u3[i] * v3[j];
}

double g_roll_of(const double *Q, const double *down)
{
    double u[3];
    g_mv(Q, down, u);
    return atan2(u[0], u[1]);
}

void g_deviation(const double *Q, const double *g, double phi, double *yaw, double *pitch)
{
    double d[3];
    g_mv(Q, g, d);
    if (phi != 0.0) {
        double c = cos(phi), s = sin(phi);
        double x = c * d[0] - s * d[1], y = s * d[0] + c * d[1];
        d[0] = x;
        d[1] = y;
    }
    double p = -d[1];
    if (p < -1.0) p = -1.0;
    if (p > 1.0) p = 1.0;
    *yaw = atan2(d[0], -d[2]) * DMS_RAD2DEG;
    *pitch = asin(p) * DMS_RAD2DEG;
}

/* numpy's pairwise summation (add.reduce on a contiguous 1-D float64 array) */
double g_np_sum(const double *a, int n)
{
    if (n < 8) {
        double res = 0.0;
        for (int i = 0; i < n; i++) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        int i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    int n2 = n / 2;
    n2 -= n2 % 8;
    return g_np_sum(a, n2) + g_np_sum(a + n2, n - n2);
}

/* numpy quantile, method 'linear', on n sorted values */
double g_quantile_sorted(const double *s, int n, double q)
{
    double vi = (double)(n - 1) * q;
    double fl = floor(vi);
    int prev, next;
    double prev_idx;
    if (vi >= (double)(n - 1)) {
        prev = next = n - 1;
        prev_idx = -1.0;
    } else if (vi < 0) {
        prev = next = 0;
        prev_idx = 0.0;
    } else {
        prev = (int)fl;
        next = prev + 1;
        prev_idx = fl;
    }
    double gamma = vi - prev_idx;
    double a = s[prev], b = s[next];
    double diff = b - a;
    double r = a + diff * gamma;
    if (gamma >= 0.5) r = b - diff * (1 - gamma);
    return r;
}

static int cmp_d(double a, double b) { return a < b ? -1 : (a > b ? 1 : 0); }

void g_sort(double *a, int n)
{
    OPS(OP_QSORT, n > 1 ? n * log2((double)n) : 0);
    /* insertion sort for short runs, else a heap sort (values only: stability does not matter) */
    if (n < 32) {
        for (int i = 1; i < n; i++) {
            double v = a[i];
            int j = i - 1;
            while (j >= 0 && a[j] > v) {
                a[j + 1] = a[j];
                j--;
            }
            a[j + 1] = v;
        }
        return;
    }
    for (int start = n / 2 - 1; start >= 0; start--) {
        int root = start;
        for (;;) {
            int child = 2 * root + 1;
            if (child >= n) break;
            if (child + 1 < n && a[child] < a[child + 1]) child++;
            if (a[root] < a[child]) {
                double t = a[root];
                a[root] = a[child];
                a[child] = t;
                root = child;
            } else
                break;
        }
    }
    for (int end = n - 1; end > 0; end--) {
        double t = a[0];
        a[0] = a[end];
        a[end] = t;
        int root = 0;
        for (;;) {
            int child = 2 * root + 1;
            if (child >= end) break;
            if (child + 1 < end && a[child] < a[child + 1]) child++;
            if (a[root] < a[child]) {
                double u = a[root];
                a[root] = a[child];
                a[child] = u;
                root = child;
            } else
                break;
        }
    }
}

/* stable argsort (numpy kind='stable') by bottom-up merge sort of indices */
void g_argsort_stable(const double *x, int n, int *idx, int *tmp)
{
    OPS(OP_SORT, n > 1 ? n * log2((double)n) : 0);
    for (int i = 0; i < n; i++) idx[i] = i;
    for (int w = 1; w < n; w *= 2) {
        for (int lo = 0; lo < n; lo += 2 * w) {
            int mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n;
            int i = lo, j = mid, k = lo;
            while (i < mid && j < hi) tmp[k++] = (cmp_d(x[idx[j]], x[idx[i]]) < 0) ? idx[j++] : idx[i++];
            while (i < mid) tmp[k++] = idx[i++];
            while (j < hi) tmp[k++] = idx[j++];
        }
        memcpy(idx, tmp, (size_t)n * sizeof(int));
    }
}

/* test hook */
double dms_test_py_hypot(double x, double y) { return g_py_hypot(x, y); }
