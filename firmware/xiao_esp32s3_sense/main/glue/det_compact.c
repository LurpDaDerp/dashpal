/* See det_compact.h.  float32 throughout, in the order of the Python twin (esd/det_decode.py). */
#include "det_compact.h"

#include <math.h>

static float sigmoid_clipped(float logit)
{
    if (logit > 100.0f) logit = 100.0f;
    if (logit < -100.0f) logit = -100.0f;
    return 1.0f / (1.0f + expf(-logit));
}

/* the smallest int8 code whose score passes (128 = none) */
static int code_threshold(const detc_tensor_t *t, float min_score)
{
    for (int q = -128; q <= 127; ++q)
        if (sigmoid_clipped(t->scale * (float)(q - t->zero_point)) >= min_score) return q;
    return 128;
}

static void push(detc_detection_t *out, int *n, int max_out, const detc_detection_t *d)
{
    if (*n < max_out) {
        out[(*n)++] = *d;
        return;
    }
    int weakest = 0;
    for (int j = 1; j < *n; j++)
        if (out[j].score < out[weakest].score) weakest = j;
    if (out[weakest].score < d->score) out[weakest] = *d;
}

static void decode_layer(const detc_tensor_t *cls, const detc_tensor_t *reg, const float *mean, const float *std, int grid, int per_cell,
                         float min_score, detc_detection_t *out, int *n, int max_out)
{
    const int qthr = code_threshold(cls, min_score);
    if (qthr > 127) return;
    for (int y = 0; y < grid; ++y)
        for (int x = 0; x < grid; ++x)
            for (int k = 0; k < per_cell; ++k) {
                const int a = (y * grid + x) * per_cell + k;
                const int q = cls->data[a];
                if (q < qthr) continue;
                const float ax = ((float)x + 0.5f) / (float)grid, ay = ((float)y + 0.5f) / (float)grid;
                float r[16];
                const int8_t *rq = reg->data + 16 * a;
                for (int c = 0; c < 16; ++c) r[c] = mean[c] + std[c] * (reg->scale * (float)(rq[c] - reg->zero_point));
                detc_detection_t d;
                d.score = sigmoid_clipped(cls->scale * (float)(q - cls->zero_point));
                const float cx = r[0] / (float)DETC_SIZE + ax, cy = r[1] / (float)DETC_SIZE + ay;
                const float w = r[2] / (float)DETC_SIZE, h = r[3] / (float)DETC_SIZE;
                d.box[0] = cx - w / 2.0f;
                d.box[1] = cy - h / 2.0f;
                d.box[2] = cx + w / 2.0f;
                d.box[3] = cy + h / 2.0f;
                for (int j = 0; j < DETC_NUM_KEYPOINTS; ++j) {
                    d.kp[j][0] = r[4 + 2 * j] / (float)DETC_SIZE + ax;
                    d.kp[j][1] = r[5 + 2 * j] / (float)DETC_SIZE + ay;
                }
                push(out, n, max_out, &d);
            }
}

int detc_decode(const detc_outputs_t *o, float min_score, detc_detection_t *out, int max_out)
{
    int n = 0;
    decode_layer(&o->cls8, &o->reg8, o->mean, o->std, 16, 2, min_score, out, &n, max_out);
    decode_layer(&o->cls16, &o->reg16, o->mean, o->std, 8, 6, min_score, out, &n, max_out);
    return n;
}
