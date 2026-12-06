/* F4 two-stage landmark stage: R192 part chain and the E64m eye stage (dpv_f4.h). */
#include "dpv_f4.h"

#include <math.h>
#include <string.h>

#define DPV_PI 3.14159265358979323846

/* ------------------------------------------------------------------------------------------------ chain */
static int chain_invoke(dpv_net_t *n)
{
    dpv_chain_t *c = (dpv_chain_t *)n->impl;
    uint32_t t[4] = {0u, 0u, 0u, 0u};
    int k;
    for (k = 0; k < 3; ++k) {
        dpv_net_t *p = c->part[k];
        if (k > 0) memmove(p->in[0].data, c->part[k - 1]->out[0].data, p->in[0].bytes);
        if (c->now_us) t[k] = c->now_us(c->ctx);
        if (p->invoke(p) != 0) return -1;
        if (c->now_us) {
            const uint32_t dt = c->now_us(c->ctx) - t[k];
            c->t_sum[k] += dt;
            if (dt > c->t_max[k]) c->t_max[k] = dt;
        }
    }
    c->n++;
    n->cpu_us = c->part[0]->cpu_us + c->part[1]->cpu_us + c->part[2]->cpu_us;
    return 0;
}

int dpv_chain_init(dpv_chain_t *c, dpv_net_t *a, dpv_net_t *b, dpv_net_t *h)
{
    int i;
    memset(&c->net, 0, sizeof(c->net));
    c->part[0] = a;
    c->part[1] = b;
    c->part[2] = h;
    c->t_sum[0] = c->t_sum[1] = c->t_sum[2] = 0u;
    c->t_max[0] = c->t_max[1] = c->t_max[2] = 0u;
    c->n = 0u;
    if (!a || !b || !h || !a->ready || !b->ready || !h->ready) return -1;
    if (a->n_out < 1 || b->n_in < 1 || b->n_out < 1 || h->n_in < 1 || h->n_out < 1) return -1;
    if (a->out[0].bytes != b->in[0].bytes || b->out[0].bytes != h->in[0].bytes || !a->out[0].data || !b->in[0].data ||
        !b->out[0].data || !h->in[0].data)
        return -1;
    c->net.name = "landmarks R192";
    c->net.n_in = a->n_in;
    for (i = 0; i < a->n_in; ++i) c->net.in[i] = a->in[i];
    c->net.n_out = h->n_out;
    for (i = 0; i < h->n_out; ++i) c->net.out[i] = h->out[i];
    c->net.invoke = chain_invoke;
    c->net.impl = c;
    c->net.ready = 1;
    return 0;
}

/* ------------------------------------------------------------------------------------------------ eye crop */
static const uint16_t k_cont[2][16] = {
    {33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173},   /* build_data.EYE_R */
    {263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398}, /* build_data.EYE_L */
};
static const uint16_t k_corner[2][2] = {{33, 133}, {362, 263}};   /* build_data.CORNERS R, L (image left -> right) */
static const uint16_t k_iris0[2] = {468, 473};                   /* rt3_feats.EYES[e]["iris"]: centre, then 4 edges */

static inline int clampi(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

/* cvRound for the warp's coordinates: round half to even (lrint in the default rounding mode, as OpenCV's x86 path) */
static inline int32_t round_even(double v)
{
    return (int32_t)lrint(v);
}

uint32_t dpv_eye_warp(const uint8_t *y, int stride, int w, int h, int bx, int by, int bw, int bh, const double M[6],
                      uint8_t *out)
{
    int32_t adelta[DPV_EYE_PX], bdelta[DPV_EYE_PX];
    uint32_t clip = 0;
    int i, j;
    for (j = 0; j < DPV_EYE_PX; ++j) {   /* WarpAffineInvoker: adelta[x] = saturate_cast<int>(M[0] * x * AB_SCALE) */
        adelta[j] = round_even(M[0] * (double)j * 1024.0);
        bdelta[j] = round_even(M[3] * (double)j * 1024.0);
    }
    for (i = 0; i < DPV_EYE_PX; ++i) {
        const int32_t X0 = round_even((M[1] * (double)i + M[2]) * 1024.0) + 16;   /* + round_delta (AB_SCALE / 32 / 2) */
        const int32_t Y0 = round_even((M[4] * (double)i + M[5]) * 1024.0) + 16;
        for (j = 0; j < DPV_EYE_PX; ++j) {
            const int32_t X = (X0 + adelta[j]) >> 5, Y = (Y0 + bdelta[j]) >> 5;   /* 1/32 px */
            const int x0 = (int)(X >> 5), y0 = (int)(Y >> 5), fx = (int)(X & 31), fy = (int)(Y & 31);
            int xs[2], ys[2], t, v;
            uint32_t px[4];
            xs[0] = clampi(x0, 0, w - 1);   /* BORDER_REPLICATE: each tap clamped to the frame */
            xs[1] = clampi(x0 + 1, 0, w - 1);
            ys[0] = clampi(y0, 0, h - 1);
            ys[1] = clampi(y0 + 1, 0, h - 1);
            for (t = 0; t < 2; ++t) {   /* then to the band (a band tap outside it: clamped and counted) */
                if (xs[t] < bx || xs[t] >= bx + bw) {
                    xs[t] = clampi(xs[t], bx, bx + bw - 1);
                    clip++;
                }
                if (ys[t] < by || ys[t] >= by + bh) {
                    ys[t] = clampi(ys[t], by, by + bh - 1);
                    clip++;
                }
                xs[t] -= bx;
                ys[t] -= by;
            }
            px[0] = y[ys[0] * stride + xs[0]];
            px[1] = y[ys[0] * stride + xs[1]];
            px[2] = y[ys[1] * stride + xs[0]];
            px[3] = y[ys[1] * stride + xs[1]];
            v = (int)((px[0] * (uint32_t)((32 - fx) * (32 - fy)) + px[1] * (uint32_t)(fx * (32 - fy)) +
                       px[2] * (uint32_t)((32 - fx) * fy) + px[3] * (uint32_t)(fx * fy)) * 32u);
            v = (v + (1 << 14)) >> 15;
            out[i * DPV_EYE_PX + j] = (uint8_t)(v > 255 ? 255 : v);
        }
    }
    return clip;
}

/* ------------------------------------------------------------------------------------------------ eye band */
void dpv_eye_no_band(dpv_eye_t *e)
{
    e->bx = e->by = e->bw = e->bh = 0;
}

int dpv_eye_band(dpv_eye_t *e, const mpg_image_t *img, const mpg_roi_t *roi)
{
    static const float cu[4] = {-DPV_EYE_BAND_U, DPV_EYE_BAND_U, DPV_EYE_BAND_U, -DPV_EYE_BAND_U};
    static const float cv[4] = {DPV_EYE_BAND_V0, DPV_EYE_BAND_V0, DPV_EYE_BAND_V1, DPV_EYE_BAND_V1};
    const uint32_t t0 = e->now_us ? e->now_us(e->ctx) : 0u;
    const float cr = cosf(roi->rotation), sr = sinf(roi->rotation);
    float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
    int k, bx, by, bx1, by1, r;
    dpv_eye_no_band(e);
    if (!e->buf || (img->fmt != MPG_FMT_YUV420 && img->fmt != MPG_FMT_GRAY8)) return -1;
    for (k = 0; k < 4; ++k) {
        const float u = cu[k] * roi->w, v = cv[k] * roi->h;
        float xp, yp;
        mpg_orient_to_physical(img->orient_k, img->w, img->h, roi->cx + cr * u - sr * v, roi->cy + sr * u + cr * v, &xp, &yp);
        if (!(xp == xp) || !(yp == yp)) return -1;
        if (xp < x0) x0 = xp;
        if (xp > x1) x1 = xp;
        if (yp < y0) y0 = yp;
        if (yp > y1) y1 = yp;
    }
    if (x0 < -1e6f || y0 < -1e6f || x1 > 1e6f || y1 > 1e6f) return -1;
    bx = clampi((int)floorf(x0) - 2, 0, img->w);
    by = clampi((int)floorf(y0) - 2, 0, img->h);
    bx1 = clampi((int)ceilf(x1) + 3, 0, img->w);
    by1 = clampi((int)ceilf(y1) + 3, 0, img->h);
    if (bx1 <= bx || by1 <= by) return -1;
    if ((uint32_t)(bx1 - bx) * (uint32_t)(by1 - by) > e->cap) {
        e->n_late++;
        return -1;
    }
    for (r = 0; r < by1 - by; ++r) memcpy(e->buf + r * (bx1 - bx), img->p0 + (by + r) * img->stride0 + bx, (size_t)(bx1 - bx));
    e->bx = bx;
    e->by = by;
    e->bw = bx1 - bx;
    e->bh = by1 - by;
    e->n_band++;
    if (e->now_us) e->band_us += e->now_us(e->ctx) - t0;
    return 0;
}

/* ------------------------------------------------------------------------------------------------ eye stage */
static int8_t q_i8(float x, float scale, int32_t zp)
{
    const float q = nearbyintf(x / scale + (float)zp);   /* common.quantize_input: np.round(x / s + z), clipped */
    return (int8_t)(q < -128.0f ? -128 : (q > 127.0f ? 127 : (int)q));
}

static float out_at(const dpv_tensor_t *t, int i)
{
    switch (t->type) {
    case DPV_T_I16: return ((float)((const int16_t *)t->data)[i] - (float)t->zero_point) * t->scale;
    case DPV_T_I8: return ((float)((const int8_t *)t->data)[i] - (float)t->zero_point) * t->scale;
    case DPV_T_F32: return ((const float *)t->data)[i];
    default: return NAN;
    }
}

static int one_eye(dpv_eye_t *e, const mpg_image_t *img, float *lm, int vw, int vh, int side, uint32_t *t_crop, uint32_t *t_net)
{
    dpv_net_t *n = e->net;
    const int mirror = side == 0;   /* the subject's right eye (image left) is mirrored */
    const double W = (double)vw, H = (double)vh;
    double p[2], q[2], d[2], c[2], ex[2], ey[2], wd, s, sx, M[6], Mp[6];
    double fp[DPV_EYE_NPTS][2], mc[5][2], ang[4];
    int i, k, mo[4];
    uint32_t t0;
    const uint8_t *src;
    int stride, bx, by, bw, bh;
    for (k = 0; k < 2; ++k) {   /* rt3_eyenet: dv = lm * (W, H) - 0.5 (mpgraph -> OpenCV pixel convention) */
        const float *l = lm + 3 * k_corner[side][k];
        double *o = k == 0 ? p : q;
        o[0] = (double)l[0] * W - 0.5;
        o[1] = (double)l[1] * H - 0.5;
    }
    d[0] = q[0] - p[0];
    d[1] = q[1] - p[1];
    wd = sqrt(d[0] * d[0] + d[1] * d[1]);
    if (!(wd >= 2.0) || !(wd < 1e5)) {
        e->n_skip++;
        return 0;
    }
    c[0] = 0.5 * (p[0] + q[0]);
    c[1] = 0.5 * (p[1] + q[1]);
    ex[0] = d[0] / wd;
    ex[1] = d[1] / wd;
    ey[0] = -ex[1];
    ey[1] = ex[0];
    s = 2.3 * wd / (double)DPV_EYE_PX;   /* build_data.crop: frame px per crop px */
    sx = mirror ? -1.0 : 1.0;
    M[0] = sx * ex[0] * s;
    M[1] = ey[0] * s;
    M[2] = c[0] + (0.5 - (double)DPV_EYE_PX / 2.0) * (sx * ex[0] + ey[0]) * s;
    M[3] = sx * ex[1] * s;
    M[4] = ey[1] * s;
    M[5] = c[1] + (0.5 - (double)DPV_EYE_PX / 2.0) * (sx * ex[1] + ey[1]) * s;
    if (img->orient_k & 3) {   /* virtual -> physical is affine: compose */
        float o0x, o0y, o1x, o1y, o2x, o2y;
        double A[4], tx, ty;
        mpg_orient_to_physical(img->orient_k, img->w, img->h, 0.0f, 0.0f, &o0x, &o0y);
        mpg_orient_to_physical(img->orient_k, img->w, img->h, 1.0f, 0.0f, &o1x, &o1y);
        mpg_orient_to_physical(img->orient_k, img->w, img->h, 0.0f, 1.0f, &o2x, &o2y);
        A[0] = (double)o1x - (double)o0x;
        A[1] = (double)o2x - (double)o0x;
        A[2] = (double)o1y - (double)o0y;
        A[3] = (double)o2y - (double)o0y;
        tx = (double)o0x;
        ty = (double)o0y;
        Mp[0] = A[0] * M[0] + A[1] * M[3];
        Mp[1] = A[0] * M[1] + A[1] * M[4];
        Mp[2] = A[0] * M[2] + A[1] * M[5] + tx;
        Mp[3] = A[2] * M[0] + A[3] * M[3];
        Mp[4] = A[2] * M[1] + A[3] * M[4];
        Mp[5] = A[2] * M[2] + A[3] * M[5] + ty;
    } else {
        memcpy(Mp, M, sizeof(Mp));
    }
    t0 = e->now_us ? e->now_us(e->ctx) : 0u;
    if (e->bw > 0) {
        src = e->buf;
        stride = e->bw;
        bx = e->bx;
        by = e->by;
        bw = e->bw;
        bh = e->bh;
    } else {
        src = img->p0;
        stride = img->stride0;
        bx = by = 0;
        bw = img->w;
        bh = img->h;
    }
    if (dpv_eye_warp(src, stride, img->w, img->h, bx, by, bw, bh, Mp, e->crop[side]) != 0u) e->n_clip++;
    {
        dpv_tensor_t *ti = &n->in[0];
        if (ti->type == DPV_T_I8) {
            int8_t *o = (int8_t *)ti->data;
            for (i = 0; i < DPV_EYE_PX * DPV_EYE_PX; ++i) o[i] = q_i8((float)e->crop[side][i] / 255.0f, ti->scale, ti->zero_point);
        } else {
            float *o = (float *)ti->data;
            for (i = 0; i < DPV_EYE_PX * DPV_EYE_PX; ++i) o[i] = (float)e->crop[side][i] / 255.0f;
        }
    }
    if (e->now_us) {
        const uint32_t t1 = e->now_us(e->ctx);
        *t_crop += t1 - t0;
        t0 = t1;
    }
    if (n->invoke(n) != 0) return -1;
    if (e->now_us) *t_net += e->now_us(e->ctx) - t0;
    for (k = 0; k < DPV_EYE_NPTS; ++k) {   /* rt3_eyenet.to_frame: crop units -> frame pixels */
        const double tu = (double)out_at(&n->out[0], 2 * k), tv = (double)out_at(&n->out[0], 2 * k + 1);
        const double u = mirror ? -tu : tu;
        fp[k][0] = c[0] + (u * ex[0] + tv * ey[0]) * wd;
        fp[k][1] = c[1] + (u * ex[1] + tv * ey[1]) * wd;
        e->pts[side][k][0] = (float)fp[k][0];
        e->pts[side][k][1] = (float)fp[k][1];
    }
    for (k = 0; k < 5; ++k) {   /* the mesh's own iris in crop units (to_crop_units), for the edge order */
        const float *l = lm + 3 * (k_iris0[side] + k);
        const double dx = (double)l[0] * W - 0.5 - c[0], dy = (double)l[1] * H - 0.5 - c[1];
        const double u = (dx * ex[0] + dy * ex[1]) / wd, v = (dx * ey[0] + dy * ey[1]) / wd;
        mc[k][0] = mirror ? -u : u;
        mc[k][1] = v;
    }
    for (k = 0; k < 4; ++k) {
        const double a = atan2(mc[k + 1][1] - mc[0][1], mc[k + 1][0] - mc[0][0]) + DPV_PI / 4.0;
        ang[k] = fmod(fmod(a, 2.0 * DPV_PI) + 2.0 * DPV_PI, 2.0 * DPV_PI);   /* np.mod: result in [0, 2 pi) */
        mo[k] = k;
    }
    for (k = 1; k < 4; ++k) {   /* argsort (insertion sort, stable) */
        int j = k;
        while (j > 0 && ang[mo[j - 1]] > ang[mo[j]]) {
            const int t = mo[j];
            mo[j] = mo[j - 1];
            mo[j - 1] = t;
            --j;
        }
    }
    for (k = 0; k < 16; ++k) {
        float *l = lm + 3 * k_cont[side][k];
        l[0] = (float)((fp[k][0] + 0.5) / W);
        l[1] = (float)((fp[k][1] + 0.5) / H);
    }
    lm[3 * k_iris0[side]] = (float)((fp[16][0] + 0.5) / W);
    lm[3 * k_iris0[side] + 1] = (float)((fp[16][1] + 0.5) / H);
    for (k = 0; k < 4; ++k) {   /* the mesh edge at sorted place k takes the network's edge k */
        float *l = lm + 3 * (k_iris0[side] + 1 + mo[k]);
        l[0] = (float)((fp[17 + k][0] + 0.5) / W);
        l[1] = (float)((fp[17 + k][1] + 0.5) / H);
    }
    e->ok[side] = 1;
    return 0;
}

int dpv_eye_run(dpv_eye_t *e, const mpg_image_t *img, float *lm, int vw, int vh)
{
    uint32_t t_crop = 0, t_net = 0;
    int side, rc = 0;
    e->ok[0] = e->ok[1] = 0;
    if (!e->net || !e->net->ready || (img->fmt != MPG_FMT_YUV420 && img->fmt != MPG_FMT_GRAY8)) {
        e->n_skip++;
        return 0;
    }
    for (side = 0; side < 2; ++side)
        if (one_eye(e, img, lm, vw, vh, side, &t_crop, &t_net) != 0) {
            e->n_fail++;
            rc = -1;
        }
    e->n_run++;
    e->crop_us += t_crop;
    e->net_us += t_net;
    if (t_net > e->net_max_us) e->net_max_us = t_net;
    dpv_eye_no_band(e);
    return rc;
}
