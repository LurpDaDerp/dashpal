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

int dpv_gz_head(const dpv_gz_head_t *m, const float feat[DPV_GZR_NFEAT], const float H[9], float g_ray[3])
{
    float x[DPV_GZR_NIN], h0[DPV_GZH_MAX_HIDDEN], h1[DPV_GZH_MAX_HIDDEN], o[3];
    const float *in = x;
    int l, i, k;
    if (m->n_layers < 1 || m->n_layers > DPV_GZH_MAX_LAYERS || m->dims[0] != DPV_GZR_NIN || m->dims[m->n_layers] != 3) return 0;
    for (i = 0; i < DPV_GZR_NFEAT; i++) {
        x[i] = (feat[i] - m->mu[i]) / m->sd[i];
        if (!isfinite(x[i])) return 0;
    }
    for (i = 0; i < 9; i++) {
        if (!isfinite(H[i])) return 0;
        x[DPV_GZR_NFEAT + i] = H[i];
    }
    for (l = 0; l < m->n_layers; l++) {
        const int ni = m->dims[l], no = m->dims[l + 1], last = l == m->n_layers - 1;
        float *out = last ? o : (l & 1 ? h1 : h0);
        if (!last && no > DPV_GZH_MAX_HIDDEN) return 0;
        for (k = 0; k < no; k++) out[k] = m->b[l][k];
        for (i = 0; i < ni; i++) {   /* row by row: the order of dpv_gz_ridge for a one-layer head */
            const float v = in[i], *w = m->W[l] + no * i;
            for (k = 0; k < no; k++) out[k] += v * w[k];
        }
        if (!last)
            for (k = 0; k < no; k++) out[k] = out[k] > 0.0f ? out[k] : 0.0f;
        in = out;
    }
    if (m->out_mode == 1) {   /* e in the frame of H -> ray frame */
        const float e0 = o[0], e1 = o[1], e2 = o[2];
        o[0] = H[0] * e0 + H[1] * e1 + H[2] * e2;
        o[1] = H[3] * e0 + H[4] * e1 + H[5] * e2;
        o[2] = H[6] * e0 + H[7] * e1 + H[8] * e2;
    } else if (m->out_mode != 0) {
        return 0;
    }
    {
        const float n = sqrtf(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
        if (!(n >= 1e-6f)) return 0;
        g_ray[0] = o[0] / n;
        g_ray[1] = o[1] / n;
        g_ray[2] = o[2] / n;
    }
    return 1;
}
