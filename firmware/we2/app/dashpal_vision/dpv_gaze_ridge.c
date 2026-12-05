/* Landmark ridge gaze head: see dpv_gaze_ridge.h. */
#include "dpv_gaze_ridge.h"

#include <math.h>

int dpv_gz_ridge(const dpv_gz_ridge_t *m, const float feat[DPV_GZR_NFEAT], const float H[9], float g_ray[3])
{
    float o0 = m->b[0], o1 = m->b[1], o2 = m->b[2];
    for (int i = 0; i < DPV_GZR_NFEAT; i++) {
        float z = (feat[i] - m->mu[i]) / m->sd[i];
        if (!isfinite(z)) return 0;
        const float *a = m->A + 3 * i;
        o0 += z * a[0];
        o1 += z * a[1];
        o2 += z * a[2];
    }
    for (int j = 0; j < 9; j++) {
        if (!isfinite(H[j])) return 0;
        const float *a = m->A + 3 * (DPV_GZR_NFEAT + j);
        o0 += H[j] * a[0];
        o1 += H[j] * a[1];
        o2 += H[j] * a[2];
    }
    float n = sqrtf(o0 * o0 + o1 * o1 + o2 * o2);
    if (!(n >= 1e-6f)) return 0;
    g_ray[0] = o0 / n;
    g_ray[1] = o1 / n;
    g_ray[2] = o2 / n;
    return 1;
}
