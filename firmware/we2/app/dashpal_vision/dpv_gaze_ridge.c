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

static void mlp_layers(const dpv_gz_head_t *m, const float *in, float *o)
{
    float h0[DPV_GZH_MAX_HIDDEN], h1[DPV_GZH_MAX_HIDDEN];
    int l, i, k;
    for (l = 0; l < m->n_layers; l++) {
        const int ni = m->dims[l], no = m->dims[l + 1], last = l == m->n_layers - 1;
        float *out = last ? o : (l & 1 ? h1 : h0);
        for (k = 0; k < no; k++) out[k] = m->b[l][k];
        for (i = 0; i < ni; i++) {   /* row by row: the order of dpv_gz_ridge for a one-layer head */
            const float v = in[i], *w = m->W[l] + no * i;
            for (k = 0; k < no; k++) out[k] += v * w[k];
        }
        if (!last)
            for (k = 0; k < no; k++) out[k] = out[k] > 0.0f ? out[k] : 0.0f;
        in = out;
    }
}

static int dims_ok(const dpv_gz_head_t *m, int max_in, int max_out)
{
    int l;
    if (m->n_layers < 1 || m->n_layers > DPV_GZH_MAX_LAYERS || m->dims[0] < 1 || m->dims[0] > max_in) return 0;
    if (m->dims[m->n_layers] < 1 || m->dims[m->n_layers] > max_out) return 0;
    for (l = 1; l < m->n_layers; l++)
        if (m->dims[l] < 1 || m->dims[l] > DPV_GZH_MAX_HIDDEN) return 0;
    return 1;
}

int dpv_gz_mlp(const dpv_gz_head_t *m, const float *x, float *out)
{
    int i;
    if (!dims_ok(m, DPV_GZH_MAX_IN, DPV_GZH_MAX_OUT)) return 0;
    for (i = 0; i < m->dims[0]; i++)
        if (!isfinite(x[i])) return 0;
    mlp_layers(m, x, out);
    return 1;
}

int dpv_gz_eye_fuse_bins(const dpv_gz_head_t *net, const dpv_gz_head_t *net_me, float gk, float gb, const float *centers, int nb,
                         const float *x_r, const float *x_l, float vis_r, float vis_l, const float R[9], float g[3])
{
    float o[2][DPV_GZH_MAX_OUT], lp[DPV_GZH_MAX_OUT], w[2] = {0.0f, 0.0f}, e[3] = {0.0f, 0.0f, 0.0f}, wsum = 0.0f, pitch = 0.0f;
    float yaw, n, cp, sp, cy, sy;
    int s, i;
    const int N = net->dims[0];
    if (nb < 1 || 3 + nb > DPV_GZH_MAX_OUT || net->dims[net->n_layers] != 3 + nb) return 0;
    if (net_me && (net_me->dims[0] != N || net_me->dims[net_me->n_layers] != 3 + nb)) return 0;
    for (s = 0; s < 2; s++) {
        const float vis = s ? vis_l : vis_r, *x = s ? x_l : x_r;
        if (!(vis > 0.0f) || !dpv_gz_mlp(net, x, o[s])) continue;
        if (net_me) {   /* size gate: o = a net(x[0:N]) + (1 - a) net_me(x[N:2N]), a = sigmoid(gk x[2N] + gb) */
            float om[DPV_GZH_MAX_OUT], a;
            if (!isfinite(x[2 * N]) || !dpv_gz_mlp(net_me, x + N, om)) continue;
            a = 1.0f / (1.0f + expf(-(gk * x[2 * N] + gb)));
            for (i = 0; i < 3 + nb; i++) o[s][i] = a * o[s][i] + (1.0f - a) * om[i];
        }
        if (s) o[s][0] = -o[s][0];   /* left eye: features mirrored by the caller, direction mirrored back */
        n = sqrtf(o[s][0] * o[s][0] + o[s][1] * o[s][1] + o[s][2] * o[s][2]);
        if (!(n >= 1e-6f)) continue;
        w[s] = vis * vis;
        for (i = 0; i < 3; i++) e[i] += w[s] * o[s][i] / n;
        wsum += w[s];
    }
    if (!(wsum > 0.0f)) return 0;
    n = sqrtf(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
    if (!(n >= 1e-6f)) return 0;
    yaw = atan2f(e[0] / n, -e[2] / n);
    for (i = 0; i < nb; i++) lp[i] = 0.0f;
    for (s = 0; s < 2; s++) {   /* lp = sum_s (w_s / sum w) log_softmax(o_s[3:]) */
        const float *z = o[s] + 3;
        float mx, se = 0.0f, ls;
        if (!(w[s] > 0.0f)) continue;
        mx = z[0];
        for (i = 1; i < nb; i++) mx = z[i] > mx ? z[i] : mx;
        for (i = 0; i < nb; i++) se += expf(z[i] - mx);
        ls = logf(se);
        for (i = 0; i < nb; i++) lp[i] += (w[s] / wsum) * (z[i] - mx - ls);
    }
    for (i = 0; i < nb; i++) pitch += expf(lp[i]) * centers[i];   /* no renormalisation */
    pitch *= 0.017453292f;
    cp = cosf(pitch);
    sp = sinf(pitch);
    cy = cosf(yaw);
    sy = sinf(yaw);
    {
        const float ee[3] = {cp * sy, -sp, -cp * cy};
        float r[3];
        for (i = 0; i < 3; i++) {
            r[i] = R[3 * i] * ee[0] + R[3 * i + 1] * ee[1] + R[3 * i + 2] * ee[2];
            if (!isfinite(r[i])) return 0;
        }
        for (i = 0; i < 3; i++) g[i] = r[i];
    }
    return 1;
}

int dpv_gz_eye_fuse(const dpv_gz_head_t *m, const float *x_r, const float *x_l, float vis_r, float vis_l, int mirror_left,
                    const float R[9], float g[3])
{
    float e[3] = {0.0f, 0.0f, 0.0f}, o[DPV_GZH_MAX_OUT], wsum = 0.0f;
    int s, i;
    if (m->dims[m->n_layers] < 3) return 0;
    for (s = 0; s < 2; s++) {
        const float vis = s ? vis_l : vis_r;
        float n;
        if (!(vis > 0.0f) || !dpv_gz_mlp(m, s ? x_l : x_r, o)) continue;
        if (s && mirror_left) o[0] = -o[0];
        n = sqrtf(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
        if (!(n >= 1e-6f)) continue;
        for (i = 0; i < 3; i++) e[i] += vis * vis * o[i] / n;
        wsum += vis * vis;
    }
    if (!(wsum > 0.0f)) return 0;
    {
        const float n = sqrtf(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
        float r[3];
        if (!(n >= 1e-6f)) return 0;
        for (i = 0; i < 3; i++) r[i] = (R[3 * i] * e[0] + R[3 * i + 1] * e[1] + R[3 * i + 2] * e[2]) / n;
        for (i = 0; i < 3; i++) {
            if (!isfinite(r[i])) return 0;
            g[i] = r[i];
        }
    }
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
