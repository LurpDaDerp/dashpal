/* egaze: see egaze.h.  Portable C99, float32 arithmetic, no allocation, no globals. */
#include "egaze.h"

#include <math.h>
#include <string.h>

#define EGAZE_MAGIC 0x315A4745u /* "EGZ1" */

static const uint16_t PAIRS_R[10] = {234, 127, 93, 132, 58, 70, 105, 61, 98, 129};
static const uint16_t PAIRS_L[10] = {454, 356, 323, 361, 288, 300, 334, 291, 327, 358};
static const uint16_t TOP[4] = {10, 151, 9, 8};
static const uint16_t BOTTOM[4] = {152, 175, 199, 200};

static uint32_t rd_u32(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }

int egaze_head_init(egaze_head_t *head, const void *blob, size_t blob_len)
{
    if (!head || !blob || blob_len < 32 || ((uintptr_t)blob & 3u)) return EGAZE_ERR_ARGS;
    const uint8_t *b = (const uint8_t *)blob;
    uint32_t ver = rd_u32(b + 4);
    if (rd_u32(b) != EGAZE_MAGIC || ver < 1u || ver > 3u) return EGAZE_ERR_MAGIC;
    uint32_t e = rd_u32(b + 8), f = rd_u32(b + 12), h = rd_u32(b + 16);
    uint32_t flags = ver >= 2u ? rd_u32(b + 28) : 0u;
    size_t hdr = 32;
    uint32_t nm = 1u;
    if (ver == 3u) { /* multi-model head: u32 n_models at 32, 12 reserved bytes, then n_models parameter sets */
        if (blob_len < 48) return EGAZE_ERR_TRUNCATED;
        nm = rd_u32(b + 32);
        hdr = 48;
    }
    if (e == 0 || nm == 0 || nm > EGAZE_MAX_MODELS || e * nm > EGAZE_MAX_EMB || f > EGAZE_MAX_FEAT || h == 0 || h > EGAZE_MAX_HIDDEN ||
        (flags & ~3u))
        return EGAZE_ERR_CONFIG;
    const size_t nin = (size_t)(e + f) * ((flags & 1u) ? 2u : 1u);
    const size_t stride = (size_t)h * nin + h + 3 * (size_t)h + 3;
    size_t need = hdr + 4 * stride * nm;
    if (blob_len < need) return EGAZE_ERR_TRUNCATED;
    head->joint = (int)(flags & 1u);
    head->head_frame = (int)((flags >> 1) & 1u);
    head->n_models = (int)nm;
    head->emb_per_model = (int)e;
    head->n_emb = (int)(e * nm);
    head->n_feat = (int)f;
    head->n_hidden = (int)h;
    head->model_stride = stride;
    memcpy(&head->emb_scale, b + 20, 4);
    int32_t zp;
    memcpy(&zp, b + 24, 4);
    head->emb_zero_point = (int)zp;
    const float *w = (const float *)(b + hdr);
    head->w1 = w;
    w += (size_t)h * nin;
    head->b1 = w;
    w += h;
    head->w2 = w;
    w += 3 * (size_t)h;
    head->b2 = w;
    return EGAZE_OK;
}

static float norm3(const float v[3]) { return sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
static float dot3(const float a[3], const float b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static void cross3(const float a[3], const float b[3], float o[3])
{
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}
static int unit3(float v[3])
{
    float n = norm3(v);
    if (!(n > 1e-12f)) return -1;
    v[0] /= n;
    v[1] /= n;
    v[2] /= n;
    return 0;
}

int egaze_head_rotation(const float *lm, int width, int height, float rh[9])
{
    const float ar = (float)height / (float)width;
    float x[3] = {0, 0, 0}, y[3] = {0, 0, 0}, z[3];
    for (int i = 0; i < 10; ++i) {
        const float *l = lm + 3 * PAIRS_L[i], *r = lm + 3 * PAIRS_R[i];
        x[0] += l[0] - r[0];
        x[1] += (l[1] - r[1]) * ar;
        x[2] += l[2] - r[2];
    }
    if (unit3(x)) return EGAZE_ERR_DEGENERATE;
    for (int i = 0; i < 4; ++i) {
        const float *bt = lm + 3 * BOTTOM[i], *tp = lm + 3 * TOP[i];
        y[0] += 0.25f * (bt[0] - tp[0]);
        y[1] += 0.25f * (bt[1] - tp[1]) * ar;
        y[2] += 0.25f * (bt[2] - tp[2]);
    }
    float d = dot3(y, x);
    y[0] -= d * x[0];
    y[1] -= d * x[1];
    y[2] -= d * x[2];
    if (unit3(y)) return EGAZE_ERR_DEGENERATE;
    cross3(x, y, z);
    for (int r = 0; r < 3; ++r) {
        rh[3 * r + 0] = x[r];
        rh[3 * r + 1] = y[r];
        rh[3 * r + 2] = z[r];
    }
    return EGAZE_OK;
}

void egaze_eye_frame(const egaze_rect_t *rect, int width, int height, float focal_scale, float rn[9])
{
    const float f = focal_scale * (float)width;
    float d[3] = {(rect->cx - 0.5f * (float)width) / f, (rect->cy - 0.5f * (float)height) / f, 1.0f};
    unit3(d);
    float u[3] = {cosf(rect->rotation), sinf(rect->rotation), 0.0f};
    float k = dot3(u, d);
    float x[3] = {u[0] - k * d[0], u[1] - k * d[1], u[2] - k * d[2]};
    unit3(x);
    float y[3];
    cross3(d, x, y);
    memcpy(rn, x, sizeof x);
    memcpy(rn + 3, y, sizeof y);
    memcpy(rn + 6, d, sizeof d);
}

static void eye_features(const float rn[9], const float rh[9], int right, float out[EGAZE_MAX_FEAT])
{
    float a[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) a[3 * i + j] = rn[3 * i] * rh[j] + rn[3 * i + 1] * rh[3 + j] + rn[3 * i + 2] * rh[6 + j];
    float dx = rn[6];
    if (right) { /* M A M, M = diag(-1, 1, 1): negate the elements with exactly one index 0 */
        a[1] = -a[1];
        a[2] = -a[2];
        a[3] = -a[3];
        a[6] = -a[6];
        dx = -dx;
    }
    out[0] = a[0];
    out[1] = a[3];
    out[2] = a[6];
    out[3] = a[1];
    out[4] = a[4];
    out[5] = a[7];
    out[6] = dx;
    out[7] = rn[7];
}

int egaze_features(const float *landmarks, const egaze_rect_t rects[2], int width, int height, float focal_scale,
                   float feats[2][EGAZE_MAX_FEAT], float rn[2][9])
{
    if (!landmarks || !rects || width <= 0 || height <= 0 || !(focal_scale > 0.0f)) return EGAZE_ERR_ARGS;
    float rh[9];
    int rc = egaze_head_rotation(landmarks, width, height, rh);
    if (rc) return rc;
    for (int e = 0; e < 2; ++e) {
        egaze_eye_frame(&rects[e], width, height, focal_scale, rn[e]);
        eye_features(rn[e], rh, e == 0, feats[e]);
    }
    return EGAZE_OK;
}

void egaze_eye_head_model(const egaze_head_t *h, int model, const int8_t *emb, const float *feats, const int8_t *emb_other,
                          const float *feats_other, float out[3])
{
    float x[2 * (EGAZE_MAX_EMB + EGAZE_MAX_FEAT)], hid[EGAZE_MAX_HIDDEN];
    const int ne = h->emb_per_model, nf = h->n_feat, nin = (ne + nf) * (h->joint ? 2 : 1);
    const size_t off = (size_t)model * h->model_stride; /* the parameter sets are contiguous and equally shaped */
    const float *w1 = h->w1 + off, *b1 = h->b1 + off, *w2 = h->w2 + off, *b2 = h->b2 + off;
    emb += model * ne;
    for (int i = 0; i < ne; ++i) x[i] = h->emb_scale * (float)((int)emb[i] - h->emb_zero_point);
    for (int i = 0; i < nf; ++i) x[ne + i] = feats[i];
    if (h->joint) {
        emb_other += model * ne;
        for (int i = 0; i < ne; ++i) x[ne + nf + i] = h->emb_scale * (float)((int)emb_other[i] - h->emb_zero_point);
        for (int i = 0; i < nf; ++i) x[2 * ne + nf + i] = feats_other[i];
    }
    for (int j = 0; j < h->n_hidden; ++j) {
        const float *w = w1 + (size_t)j * (size_t)nin;
        float s = b1[j];
        for (int i = 0; i < nin; ++i) s += w[i] * x[i];
        hid[j] = s > 0.0f ? s : 0.0f;
    }
    for (int k = 0; k < 3; ++k) {
        const float *w = w2 + (size_t)k * (size_t)h->n_hidden;
        float s = b2[k];
        for (int j = 0; j < h->n_hidden; ++j) s += w[j] * hid[j];
        out[k] = s;
    }
}

void egaze_eye_head(const egaze_head_t *h, const int8_t *emb, const float *feats, const int8_t *emb_other, const float *feats_other,
                    float out[3])
{
    egaze_eye_head_model(h, 0, emb, feats, emb_other, feats_other, out);
}

int egaze_combine(const float out[2][3], const float rn[2][9], float gaze[3])
{
    float p[2][3];
    for (int e = 0; e < 2; ++e) {
        float q[3] = {e == 0 ? -out[e][0] : out[e][0], out[e][1], -1.0f};
        unit3(q);
        for (int i = 0; i < 3; ++i) p[e][i] = rn[e][i] * q[0] + rn[e][3 + i] * q[1] + rn[e][6 + i] * q[2]; /* R_n^T q */
    }
    float m = out[0][2] > out[1][2] ? out[0][2] : out[1][2];
    float w0 = expf(out[0][2] - m), w1 = expf(out[1][2] - m), ws = w0 + w1;
    w0 /= ws;
    w1 /= ws;
    float g[3] = {w0 * p[0][0] + w1 * p[1][0], w0 * p[0][1] + w1 * p[1][1], w0 * p[0][2] + w1 * p[1][2]};
    if (unit3(g)) return EGAZE_ERR_DEGENERATE;
    gaze[0] = g[0];
    gaze[1] = g[1];
    gaze[2] = -g[2];
    return EGAZE_OK;
}

int egaze_compute(const egaze_head_t *head, const int8_t *emb_right, const int8_t *emb_left, const float *landmarks,
                  const egaze_rect_t rects[2], int width, int height, float focal_scale, float gaze[3])
{
    if (!head || !emb_right || !emb_left || !gaze) return EGAZE_ERR_ARGS;
    float feats[2][EGAZE_MAX_FEAT], rn[2][9], out[2][3];
    int rc = egaze_features(landmarks, rects, width, height, focal_scale, feats, rn);
    if (rc) return rc;
    if (head->head_frame) { /* read both eyes in the head frame: rows of R_h^T = columns of R_h */
        float rh[9];
        rc = egaze_head_rotation(landmarks, width, height, rh);
        if (rc) return rc;
        for (int e = 0; e < 2; ++e)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) rn[e][3 * i + j] = rh[3 * j + i];
    }
    if (head->n_models <= 1) {
        egaze_eye_head(head, emb_right, feats[0], emb_left, feats[1], out[0]);
        egaze_eye_head(head, emb_left, feats[1], emb_right, feats[0], out[1]);
        return egaze_combine((const float(*)[3])out, (const float(*)[9])rn, gaze);
    }
    /* ensemble (blob version 3): every model's gaze; the unit vectors are averaged and renormalized */
    float acc[3] = {0.0f, 0.0f, 0.0f}, g[3];
    for (int m = 0; m < head->n_models; ++m) {
        egaze_eye_head_model(head, m, emb_right, feats[0], emb_left, feats[1], out[0]);
        egaze_eye_head_model(head, m, emb_left, feats[1], emb_right, feats[0], out[1]);
        rc = egaze_combine((const float(*)[3])out, (const float(*)[9])rn, g);
        if (rc) return rc;
        acc[0] += g[0];
        acc[1] += g[1];
        acc[2] += g[2];
    }
    if (unit3(acc)) return EGAZE_ERR_DEGENERATE;
    memcpy(gaze, acc, sizeof acc);
    return EGAZE_OK;
}
