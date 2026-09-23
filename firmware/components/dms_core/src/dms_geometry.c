/* Face geometry and angle helpers (dms_geometry.h): operation-for-operation twins of
 * dms/face_geometry.py, dms/features.py head_angles and dms/util.py angle helpers, in double
 * precision (the float cloud is widened first, as numpy's asarray(float64) does). */
#include "dms_geometry.h"

#include <math.h>

#include "dms_core_internal.h"

#define JACOBI_SWEEPS 30
#define CX(c, i, k) ((double)(c)[(i) * 3 + (k)])

/* Eigenvector of the largest eigenvalue of a symmetric 4 x 4 matrix (cyclic Jacobi, fixed order). */
static void jacobi_max_eigenvector(const double n[4][4], double q[4])
{
    double a[4][4], v[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            a[i][j] = n[i][j];
            v[i][j] = i == j ? 1.0 : 0.0;
        }
    for (int sweep = 0; sweep < JACOBI_SWEEPS; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < 4; ++p)
            for (int r = p + 1; r < 4; ++r) off += a[p][r] * a[p][r];
        if (off < 1e-30) break;
        for (int p = 0; p < 3; ++p) {
            for (int r = p + 1; r < 4; ++r) {
                double apq = a[p][r];
                if (fabs(apq) < 1e-300) continue;
                double theta = (a[r][r] - a[p][p]) / (2.0 * apq);
                double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0);
                double s = t * c;
                for (int k = 0; k < 4; ++k) {
                    double akp = a[k][p], akq = a[k][r];
                    a[k][p] = c * akp - s * akq;
                    a[k][r] = s * akp + c * akq;
                }
                for (int k = 0; k < 4; ++k) {
                    double apk = a[p][k], aqk = a[r][k];
                    a[p][k] = c * apk - s * aqk;
                    a[r][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < 4; ++k) {
                    double vkp = v[k][p], vkq = v[k][r];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][r] = s * vkp + c * vkq;
                }
            }
        }
    }
    int best = 0;
    for (int i = 1; i < 4; ++i)
        if (a[i][i] > a[best][best]) best = i;
    for (int k = 0; k < 4; ++k) q[k] = v[k][best];
    if (q[0] < 0.0)
        for (int k = 0; k < 4; ++k) q[k] = -q[k];
    double ss = 0.0;
    for (int k = 0; k < 4; ++k) ss += q[k] * q[k];
    double norm = sqrt(ss);
    for (int k = 0; k < 4; ++k) q[k] = q[k] / norm;
}

void dms_head_rotation(const float *cloud, double R[9])
{
    const int m = DMS_PROCRUSTES_N;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int k = 0; k < m; ++k) cx += CX(cloud, DMS_PROCRUSTES_BASIS[k], 0);
    for (int k = 0; k < m; ++k) cy += CX(cloud, DMS_PROCRUSTES_BASIS[k], 1);
    for (int k = 0; k < m; ++k) cz += CX(cloud, DMS_PROCRUSTES_BASIS[k], 2);
    cx /= m;
    cy /= m;
    cz /= m;
    double s[3][3] = {{0.0}};   /* s[a][b] = sum x_a y_b (x template, y cloud) */
    for (int k = 0; k < m; ++k) {
        const double *x = DMS_HEAD_TEMPLATE[k];
        int i = DMS_PROCRUSTES_BASIS[k];
        double y[3] = {CX(cloud, i, 0) - cx, CX(cloud, i, 1) - cy, CX(cloud, i, 2) - cz};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) s[a][b] += x[a] * y[b];
    }
    double sxx = s[0][0], sxy = s[0][1], sxz = s[0][2];
    double syx = s[1][0], syy = s[1][1], syz = s[1][2];
    double szx = s[2][0], szy = s[2][1], szz = s[2][2];
    const double n[4][4] = {
        {sxx + syy + szz, syz - szy, szx - sxz, sxy - syx},
        {syz - szy, sxx - syy - szz, sxy + syx, szx + sxz},
        {szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy},
        {sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz},
    };
    double q[4];
    jacobi_max_eigenvector(n, q);
    double q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
    R[0] = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3;
    R[1] = 2.0 * (q1 * q2 - q0 * q3);
    R[2] = 2.0 * (q1 * q3 + q0 * q2);
    R[3] = 2.0 * (q2 * q1 + q0 * q3);
    R[4] = q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3;
    R[5] = 2.0 * (q2 * q3 - q0 * q1);
    R[6] = 2.0 * (q3 * q1 - q0 * q2);
    R[7] = 2.0 * (q3 * q2 + q0 * q1);
    R[8] = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
}

/* util.unit: v / max(|v|, 1e-9) */
static void unit3(const double v[3], double out[3])
{
    double norm = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    double d = dms_py_max(norm, 1e-9);
    for (int k = 0; k < 3; ++k) out[k] = v[k] / d;
}

void dms_head_angles(const double R[9], double *yaw, double *pitch, double *roll)
{
    /* face-forward direction diag(1,1,-1) R diag(1,1,-1) e_z (util.head_direction) */
    double f[3] = {-R[2], -R[5], R[8]}, u[3];
    unit3(f, u);
    dms_vector_to_angles(u, yaw, pitch);
    *roll = dms_degrees(atan2(-R[1], R[4]));
}

void dms_signature(const float *cloud, double sig[DMS_SIGNATURE_LEN])
{
    double ss = 0.0;
    for (int k = 0; k < 3; ++k) ss += dms_py_sq(CX(cloud, 33, k) - CX(cloud, 263, k));
    double norm = sqrt(ss);
    for (int i = 0; i < DMS_SIGNATURE_LEN; ++i) {
        int a = DMS_SIGNATURE_PAIRS[i][0], b = DMS_SIGNATURE_PAIRS[i][1];
        double dd = 0.0;
        for (int k = 0; k < 3; ++k) dd += dms_py_sq(CX(cloud, a, k) - CX(cloud, b, k));
        double d = sqrt(dd);
        sig[i] = norm > 1e-9 ? DMS_SIGNATURE_SCALE[i] * d / norm : NAN;
    }
}

double dms_signature_distance(const double *a, const double *b)
{
    double total = 0.0;
    for (int i = 0; i < DMS_SIGNATURE_LEN; ++i) {
        double d = a[i] - b[i];
        if (!isfinite(d)) return NAN;
        total += d * d;
    }
    return sqrt(total / DMS_SIGNATURE_LEN);
}

void dms_angles_to_vector(double yaw, double pitch, double v[3])
{
    double y = dms_radians(yaw), p = dms_radians(pitch);
    v[0] = cos(p) * sin(y);
    v[1] = -sin(p);
    v[2] = cos(p) * cos(y);
}

void dms_vector_to_angles(const double v[3], double *yaw, double *pitch)
{
    *yaw = dms_degrees(atan2(v[0], v[2]));
    *pitch = dms_degrees(atan2(-v[1], hypot(v[0], v[2])));
}

void dms_reference_rotation(const double ref[3], double R[9])
{
    double r[3];
    unit3(ref, r);
    double k[3] = {0.0 * r[2] - 1.0 * r[1], 1.0 * r[0] - 0.0 * r[2], 0.0 * r[1] - 0.0 * r[0]};   /* e_z x r */
    double s = sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]);
    double c = 0.0 * r[0] + 0.0 * r[1] + 1.0 * r[2];
    if (s < 1e-9) {
        double d = c > 0 ? 1.0 : -1.0;
        const double m[9] = {1.0, 0.0, 0.0, 0.0, d, 0.0, 0.0, 0.0, d};
        for (int i = 0; i < 9; ++i) R[i] = m[i];
        return;
    }
    for (int i = 0; i < 3; ++i) k[i] = k[i] / s;
    const double kx[9] = {0.0, -k[2], k[1], k[2], 0.0, -k[0], -k[1], k[0], 0.0};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double kk = 0.0;
            for (int l = 0; l < 3; ++l) kk += kx[i * 3 + l] * kx[l * 3 + j];
            R[i * 3 + j] = ((i == j ? 1.0 : 0.0) + s * kx[i * 3 + j]) + (1.0 - c) * kk;
        }
    }
}
