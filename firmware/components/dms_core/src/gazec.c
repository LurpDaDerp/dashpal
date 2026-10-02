/* See gazec.h.  Mirrors gaze-direct/gaze_direct/{features,model}.py (DirectGazeNet, arch
 * "twostream") for any widths / depths; tools/gen_gaze_compact.py writes the blob and
 * tests/test_gazec_parity.py checks this file against the PyTorch model. */
#include "gazec.h"

#include <math.h>
#include <string.h>

#include "dms_math.h"
#include "mp_topology.h"

#define FEAT 7
#define N_EYE 98
#define GEO_IN (N_EYE * FEAT)
#define HEADER_BYTES 128u
#define ALIGN16(n) (((n) + 15u) & ~(size_t)15u)

/* ------------------------------------------------------------------ tensor order ---- */
/* 0..6: token_embedding, cls, context_embedding, input_projection w / b, context_projection w / b;
 * then 12 per face block; 11 (norm w / b, eye_embedding, eye_cls, eye_context_embedding,
 * eye_projection w / b, eye_context_projection w / b, fusion w / b); 12 per eye block; 20 (eye_norm
 * w / b, gaze_head 1 w / b, 2 w / b, geometric norm w / b, 1 w / b, 2 w / b, pose 1 w / b, 2 w / b,
 * stats mean, scale, offset w, b). */
enum { B_N1W, B_N1B, B_QKVW, B_QKVB, B_PW, B_PB, B_N2W, B_N2B, B_M1W, B_M1B, B_M2W, B_M2B };
enum { M_NW, M_NB, M_EEMB, M_ECLS, M_ECTXE, M_EPW, M_EPB, M_ECPW, M_ECPB, M_FW, M_FB };
enum { E_NW, E_NB, E_G1W, E_G1B, E_G2W, E_G2B, E_GNW, E_GNB, E_GE1W, E_GE1B, E_GE2W, E_GE2B,
       E_P1W, E_P1B, E_P2W, E_P2B, E_SM, E_SS, E_SW, E_SB };

static int face_block(const gazec_t *g, int i, int f) { (void)g; return 7 + 12 * i + f; }
static int mid(const gazec_t *g, int k) { return 7 + 12 * g->depth + k; }
static int eye_block(const gazec_t *g, int i, int f) { return 7 + 12 * g->depth + 11 + 12 * i + f; }
static int tail(const gazec_t *g, int k) { return 7 + 12 * g->depth + 11 + 12 * g->edepth + k; }
#define W(g, i) ((g)->t[(i)])

uint32_t gazec_prof[GAZEC_PROF_N];
uint32_t (*gazec_clock)(void) = NULL;
enum { P_FEAT, P_LN, P_QKV, P_SCORE, P_SOFTMAX, P_COPY, P_PV, P_PROJ, P_MLP1, P_GELU, P_MLP2, P_HEADS };
static uint32_t s_p0;
static void gelu_table(void);
static inline void prof_mark(void) { if (gazec_clock) s_p0 = gazec_clock(); }
static inline void prof_add(int slot) { if (gazec_clock) { uint32_t t = gazec_clock(); gazec_prof[slot] += t - s_p0; s_p0 = t; } }

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

static int n_tensors_for(int depth, int edepth) { return 7 + 12 * depth + 11 + 12 * edepth + 20; }

static void expected_counts(const gazec_t *g, uint32_t *c)
{
    int d = g->d, e = g->e, m = g->mlp;
    uint32_t k = 0;
    c[k++] = (uint32_t)(g->n_face * d); c[k++] = d; c[k++] = d; c[k++] = d * FEAT; c[k++] = d; c[k++] = d * 3; c[k++] = d;
    for (int i = 0; i < g->depth; ++i) {
        uint32_t b[12] = {d, d, 3u * d * d, 3u * d, (uint32_t)d * d, d, d, d, (uint32_t)m * d * d, (uint32_t)m * d, (uint32_t)m * d * d, d};
        for (int j = 0; j < 12; ++j) c[k++] = b[j];
    }
    c[k++] = d; c[k++] = d; c[k++] = N_EYE * e; c[k++] = e; c[k++] = e; c[k++] = e * FEAT; c[k++] = e; c[k++] = e * 3; c[k++] = e;
    c[k++] = (uint32_t)e * d; c[k++] = e;
    for (int i = 0; i < g->edepth; ++i) {
        uint32_t b[12] = {e, e, 3u * e * e, 3u * e, (uint32_t)e * e, e, e, e, (uint32_t)m * e * e, (uint32_t)m * e, (uint32_t)m * e * e, e};
        for (int j = 0; j < 12; ++j) c[k++] = b[j];
    }
    c[k++] = e; c[k++] = e; c[k++] = (uint32_t)d * e; c[k++] = d; c[k++] = 3u * d; c[k++] = 3;
    c[k++] = GEO_IN; c[k++] = GEO_IN; c[k++] = (uint32_t)g->geo * GEO_IN; c[k++] = g->geo; c[k++] = 3u * g->geo; c[k++] = 3;
    c[k++] = (uint32_t)d * d; c[k++] = d; c[k++] = 6u * d; c[k++] = 6;
    c[k++] = 4; c[k++] = 4; c[k++] = 4; c[k++] = 1;
}

static int read_config(gazec_t *g, const uint8_t *blob, size_t len)
{
    if (len < HEADER_BYTES) return GAZEC_ERR_TRUNCATED;
    if (memcmp(blob, "GZC1", 4) != 0) return GAZEC_ERR_MAGIC;
    if (rd32(blob + 4) != 1) return GAZEC_ERR_MAGIC;
    int32_t cfg[16];
    float fcfg[4];
    memcpy(cfg, blob + 24, sizeof cfg);
    memcpy(fcfg, blob + 24 + 64, sizeof fcfg);
    g->d = cfg[0]; g->depth = cfg[1]; g->heads = cfg[2]; g->mlp = cfg[3];
    g->e = cfg[4]; g->edepth = cfg[5]; g->eheads = cfg[6]; g->geo = cfg[7];
    g->n_face = cfg[8]; g->stats_mask = cfg[9];
    g->gate_lo = fcfg[0]; g->gate_hi = fcfg[1]; g->clip = fcfg[2]; g->eps = fcfg[3];
    if (g->d <= 0 || g->e <= 0 || g->heads <= 0 || g->eheads <= 0 || g->d % g->heads || g->e % g->eheads || g->mlp <= 0
        || g->depth < 1 || g->depth > GAZEC_MAX_DEPTH || g->edepth < 1 || g->edepth > GAZEC_MAX_DEPTH || g->geo <= 0
        || (g->n_face != N_EYE && g->n_face != MP_NUM_LANDMARKS))
        return GAZEC_ERR_CONFIG;
    g->n_tensors = n_tensors_for(g->depth, g->edepth);
    if ((int)rd32(blob + 8) != g->n_tensors) return GAZEC_ERR_CONFIG;
    return GAZEC_OK;
}

static int imax(int a, int b) { return a > b ? a : b; }

static size_t partition(gazec_t *g, uint8_t *base)
{
    int tf = g->n_face + 2, te = N_EYE + 3, T = imax(tf, te), D = imax(g->d, g->e);
    int hd = imax(g->d / g->heads, g->e / g->eheads);
    size_t off = 0;
#define TAKE(field, n) do { if (base) g->field = (float *)(void *)(base + off); off += ALIGN16((size_t)(n) * sizeof(float)); } while (0)
    TAKE(feats, g->n_face == MP_NUM_LANDMARKS ? (size_t)g->n_face * FEAT : 0);   /* eye98 face stream: the eye features serve both */
    TAKE(feats98, GEO_IN);
    TAKE(x, (size_t)imax(tf * g->d, te * g->e));
    TAKE(h, (size_t)T * D);
    TAKE(ao, (size_t)T * D);
    TAKE(hidden, (size_t)GAZEC_QBLOCK * g->mlp * D);
    TAKE(qh, (size_t)T * hd);
    TAKE(kh, (size_t)T * hd);
    TAKE(vt, (size_t)hd * T);
    TAKE(s, (size_t)GAZEC_QBLOCK * T);
    TAKE(oh, (size_t)T * hd);
    TAKE(vec, 3 * GEO_IN);
#undef TAKE
    return off;
}

size_t gazec_sizeof(void) { return sizeof(gazec_t); }

size_t gazec_workspace_bytes(const void *blob, size_t blob_len)
{
    gazec_t g;
    memset(&g, 0, sizeof g);
    if (!blob || read_config(&g, (const uint8_t *)blob, blob_len) != GAZEC_OK) return 0;
    return partition(&g, NULL) + 16;
}

int gazec_init(gazec_t *g, const void *blob_ptr, size_t blob_len, void *workspace, size_t workspace_len)
{
    if (!g || !blob_ptr || !workspace) return GAZEC_ERR_ARGS;
    const uint8_t *blob = (const uint8_t *)blob_ptr;
    memset(g, 0, sizeof *g);
    int rc = read_config(g, blob, blob_len);
    if (rc != GAZEC_OK) return rc;
    uint32_t table = rd32(blob + 12), data = rd32(blob + 16), total = rd32(blob + 20);
    if (total > blob_len || table + (uint32_t)g->n_tensors * 8u > data || data > total || (data & 15u)) return GAZEC_ERR_TRUNCATED;
    uint32_t want[GAZEC_MAX_TENSORS];
    expected_counts(g, want);
    for (int i = 0; i < g->n_tensors; ++i) {
        uint32_t off = rd32(blob + table + 8u * i), cnt = rd32(blob + table + 8u * i + 4);
        if (cnt != want[i]) return GAZEC_ERR_CONFIG;
        if ((size_t)data + off + (size_t)cnt * 4u > total || (off & 15u)) return GAZEC_ERR_TRUNCATED;
        g->t[i] = (const float *)(const void *)(blob + data + off);
        g->count[i] = cnt;
    }
    if (((uintptr_t)blob & 3u) != 0) return GAZEC_ERR_ARGS;
    gelu_table();
    uintptr_t base = (uintptr_t)workspace;
    size_t pad = (size_t)((16 - (base & 15u)) & 15u);
    if (workspace_len < partition(g, NULL) + pad) return GAZEC_ERR_WORKSPACE;
    partition(g, (uint8_t *)workspace + pad);
    for (int k = 0; k < 4; ++k) {
        g->stats_mean[k] = W(g, tail(g, E_SM))[k];
        g->stats_scale[k] = W(g, tail(g, E_SS))[k];
        g->stats_w[k] = W(g, tail(g, E_SW))[k];
    }
    g->stats_b = W(g, tail(g, E_SB))[0];
    return GAZEC_OK;
}

uint32_t gazec_mac_count(const gazec_t *g)
{
    uint32_t tf = (uint32_t)g->n_face + 2, te = N_EYE + 3, d = (uint32_t)g->d, e = (uint32_t)g->e, m = (uint32_t)g->mlp;
    uint32_t face = (uint32_t)g->n_face * FEAT * d + 3 * d
                    + (uint32_t)g->depth * (tf * d * 3 * d + tf * tf * d * 2 + tf * d * d + tf * d * m * d * 2);
    uint32_t eye = N_EYE * FEAT * e + 3 * e + d * e
                   + (uint32_t)g->edepth * (te * e * 3 * e + te * te * e * 2 + te * e * e + te * e * m * e * 2);
    uint32_t heads = e * d + d * 3 + GEO_IN * (uint32_t)g->geo + (uint32_t)g->geo * 3 + d * d + d * 6;
    return face + eye + heads;
}

/* ------------------------------------------------------------------ kernels ------- */
/* exp for the softmax (x <= 0 after the row maximum is subtracted; clamped below at -87):
 * 2^n * 2^f with |f| <= 0.5, 2^f by a degree-5 polynomial (relative error < 3e-6). */
static inline float soft_expf(float x)
{
    x = x < -87.0f ? -87.0f : x;
    float t = x * 1.4426950408889634f;
    int n = (int)(t - 0.5f);                  /* t <= 0: rounds to nearest (ties down) */
    float f = t - (float)n;                   /* [-0.5, 0.5] */
    float p = 1.0f + f * (0.6931471805599453f + f * (0.2402265069591007f + f * (0.0555041086648216f + f * (0.0096181291076285f + f * 0.0013333558146428f))));
    return p * dms_bits_to_f32((uint32_t)(n + 127) << 23);
}

/* GELU (the exact erf form) from a table: GELU on [-GELU_RANGE, GELU_RANGE] every 1 / GELU_STEPS,
 * linear interpolation (|error| < 7e-6); x outside: 0 or x. */
#define GELU_RANGE 8
#define GELU_STEPS 128
#define GELU_N (2 * GELU_RANGE * GELU_STEPS + 2)
static float s_gelu[GELU_N];
static int s_gelu_ready = 0;

static void gelu_table(void)
{
    if (s_gelu_ready) return;
    for (int i = 0; i < GELU_N; ++i) s_gelu[i] = dms_geluf((float)i / GELU_STEPS - GELU_RANGE);
    s_gelu_ready = 1;
}

static inline float gelu_fast(float x)
{
    float u = (x + (float)GELU_RANGE) * (float)GELU_STEPS;
    if (u <= 0.0f) return 0.0f;
    if (u >= (float)(GELU_N - 2)) return x;
    int i = (int)u;
    float fr = u - (float)i;
    return s_gelu[i] + fr * (s_gelu[i + 1] - s_gelu[i]);
}

/* acc[0..3] += w_k . x0, acc[4..7] += w_k . x1 over n terms (k = 0..3). */
static inline void dot4x2(const float *x0, const float *x1, const float *w0, const float *w1, const float *w2, const float *w3, int n,
                          float acc[8])
{
#if defined(__XTENSA__)
    /* post-increment loads (lsip) and fused multiply-adds: 6 loads + 8 madd.s per 8 MACs in a
     * zero-overhead loop - GCC turns the C version below into indexed loads with 6 address adds */
    float a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3], c0 = acc[4], c1 = acc[5], c2 = acc[6], c3 = acc[7];
    __asm__ volatile(
        "loopnez %[n], 1f\n\t"
        "lsip f10, %[x0], 4\n\t"   /* u */
        "lsip f12, %[w0], 4\n\t"   /* p */
        "lsip f11, %[x1], 4\n\t"   /* v */
        "lsip f13, %[w1], 4\n\t"   /* q */
        "madd.s %[a0], f12, f10\n\t"
        "madd.s %[c0], f12, f11\n\t"
        "lsip f14, %[w2], 4\n\t"   /* r */
        "madd.s %[a1], f13, f10\n\t"
        "madd.s %[c1], f13, f11\n\t"
        "lsip f15, %[w3], 4\n\t"   /* s */
        "madd.s %[a2], f14, f10\n\t"
        "madd.s %[c2], f14, f11\n\t"
        "madd.s %[a3], f15, f10\n\t"
        "madd.s %[c3], f15, f11\n\t"
        "1:\n\t"
        : [a0] "+f"(a0), [a1] "+f"(a1), [a2] "+f"(a2), [a3] "+f"(a3), [c0] "+f"(c0), [c1] "+f"(c1), [c2] "+f"(c2), [c3] "+f"(c3),
          [x0] "+a"(x0), [x1] "+a"(x1), [w0] "+a"(w0), [w1] "+a"(w1), [w2] "+a"(w2), [w3] "+a"(w3)
        : [n] "a"(n)
        : "f10", "f11", "f12", "f13", "f14", "f15", "memory");
    acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3; acc[4] = c0; acc[5] = c1; acc[6] = c2; acc[7] = c3;
#else
    for (int i = 0; i < n; ++i) {
        float u = x0[i], v = x1[i];
        float p = w0[i], q = w1[i], r = w2[i], s = w3[i];
        acc[0] += p * u; acc[1] += q * u; acc[2] += r * u; acc[3] += s * u;
        acc[4] += p * v; acc[5] += q * v; acc[6] += r * v; acc[7] += s * v;
    }
#endif
}

/* Y[t][o] (+)= b[o] + W[o] . X[t]  for t < n, o < out; W row-major (out x in).  4 outputs x 2
 * tokens per inner loop: 8 accumulators + 6 operands stay in the 16 float registers. */
static void linear(const float *restrict X, int xs, int n, int in, const float *restrict Wt, const float *restrict b,
                   float *restrict Y, int ys, int out, int accumulate)
{
    int o = 0;
    for (; o + 4 <= out; o += 4) {
        const float *w0 = Wt + (size_t)o * in, *w1 = w0 + in, *w2 = w1 + in, *w3 = w2 + in;
        float b0 = b ? b[o] : 0.0f, b1 = b ? b[o + 1] : 0.0f, b2 = b ? b[o + 2] : 0.0f, b3 = b ? b[o + 3] : 0.0f;
        int t = 0;
        for (; t + 2 <= n; t += 2) {
            const float *x0 = X + (size_t)t * xs, *x1 = x0 + xs;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            dot4x2(x0, x1, w0, w1, w2, w3, in, acc);
            float a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3], c0 = acc[4], c1 = acc[5], c2 = acc[6], c3 = acc[7];
            float *y0 = Y + (size_t)t * ys + o, *y1 = y0 + ys;
            if (accumulate) {
                y0[0] += a0 + b0; y0[1] += a1 + b1; y0[2] += a2 + b2; y0[3] += a3 + b3;
                y1[0] += c0 + b0; y1[1] += c1 + b1; y1[2] += c2 + b2; y1[3] += c3 + b3;
            } else {
                y0[0] = a0 + b0; y0[1] = a1 + b1; y0[2] = a2 + b2; y0[3] = a3 + b3;
                y1[0] = c0 + b0; y1[1] = c1 + b1; y1[2] = c2 + b2; y1[3] = c3 + b3;
            }
        }
        for (; t < n; ++t) {
            const float *x0 = X + (size_t)t * xs;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int i = 0; i < in; ++i) {
                float u = x0[i];
                a0 += w0[i] * u; a1 += w1[i] * u; a2 += w2[i] * u; a3 += w3[i] * u;
            }
            float *y0 = Y + (size_t)t * ys + o;
            if (accumulate) { y0[0] += a0 + b0; y0[1] += a1 + b1; y0[2] += a2 + b2; y0[3] += a3 + b3; }
            else { y0[0] = a0 + b0; y0[1] = a1 + b1; y0[2] = a2 + b2; y0[3] = a3 + b3; }
        }
    }
    for (; o + 2 <= out; o += 2) {   /* leftover pairs (hd 10): 2 x 2 accumulators hide the madd latency */
        const float *w0 = Wt + (size_t)o * in, *w1 = w0 + in;
        float b0 = b ? b[o] : 0.0f, b1 = b ? b[o + 1] : 0.0f;
        int t = 0;
        for (; t + 2 <= n; t += 2) {
            const float *x0 = X + (size_t)t * xs, *x1 = x0 + xs;
            float a0 = 0.0f, a1 = 0.0f, c0 = 0.0f, c1 = 0.0f;
            for (int i = 0; i < in; ++i) {
                float u = x0[i], v = x1[i], p = w0[i], q = w1[i];
                a0 += p * u; a1 += q * u; c0 += p * v; c1 += q * v;
            }
            float *y0 = Y + (size_t)t * ys + o, *y1 = y0 + ys;
            if (accumulate) { y0[0] += a0 + b0; y0[1] += a1 + b1; y1[0] += c0 + b0; y1[1] += c1 + b1; }
            else { y0[0] = a0 + b0; y0[1] = a1 + b1; y1[0] = c0 + b0; y1[1] = c1 + b1; }
        }
        for (; t < n; ++t) {
            const float *x0 = X + (size_t)t * xs;
            float a0 = 0.0f, a1 = 0.0f;
            for (int i = 0; i < in; ++i) { a0 += w0[i] * x0[i]; a1 += w1[i] * x0[i]; }
            float *y0 = Y + (size_t)t * ys + o;
            if (accumulate) { y0[0] += a0 + b0; y0[1] += a1 + b1; } else { y0[0] = a0 + b0; y0[1] = a1 + b1; }
        }
    }
    for (; o < out; ++o) {
        const float *w0 = Wt + (size_t)o * in;
        float b0 = b ? b[o] : 0.0f;
        for (int t = 0; t < n; ++t) {
            const float *x0 = X + (size_t)t * xs;
            float a = 0.0f;
            for (int i = 0; i < in; ++i) a += w0[i] * x0[i];
            if (accumulate) Y[(size_t)t * ys + o] += a + b0; else Y[(size_t)t * ys + o] = a + b0;
        }
    }
}

static void layernorm_rows(const float *x, int n, int d, const float *w, const float *b, float eps, float *y)
{
    for (int t = 0; t < n; ++t) dms_layernorm(x + (size_t)t * d, d, w, b, eps, y + (size_t)t * d);
}

/* Multi-head self-attention of g->h (the T rows' LN1 output) into g->ao (T x d): per head the
 * queries, keys and values straight from their weight rows (no T x 3d buffer), then the scores in
 * blocks of GAZEC_QBLOCK query rows (a GAZEC_QBLOCK x T buffer, not T x T) - the workspace then
 * fits the internal RAM.  Every score and output is the same arithmetic as the whole-matrix form. */
static void attention(gazec_t *g, int T, int d, int heads, int base)
{
    const int hd = d / heads;
    const float scale = 1.0f / sqrtf((float)hd);
    const float *Wqkv = W(g, base + B_QKVW), *bqkv = W(g, base + B_QKVB);
    for (int h = 0; h < heads; ++h) {
        prof_mark();
        linear(g->h, d, T, d, Wqkv + (size_t)(h * hd) * d, bqkv + h * hd, g->qh, hd, hd, 0);
        linear(g->h, d, T, d, Wqkv + (size_t)(d + h * hd) * d, bqkv + d + h * hd, g->kh, hd, hd, 0);
        linear(g->h, d, T, d, Wqkv + (size_t)(2 * d + h * hd) * d, bqkv + 2 * d + h * hd, g->oh, hd, hd, 0);
        prof_add(P_QKV);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < hd; ++c) {
                g->qh[t * hd + c] *= scale;
                g->vt[c * T + t] = g->oh[t * hd + c];
            }
        prof_add(P_COPY);
        for (int r0 = 0; r0 < T; r0 += GAZEC_QBLOCK) {
            const int n = T - r0 < GAZEC_QBLOCK ? T - r0 : GAZEC_QBLOCK;
            prof_mark();
            linear(g->qh + (size_t)r0 * hd, hd, n, hd, g->kh, NULL, g->s, T, T, 0);   /* s[r][j] = q_r . k_j */
            prof_add(P_SCORE);
            for (int r = 0; r < n; ++r) {
                float *s = g->s + (size_t)r * T;
                float m = s[0];
                for (int j = 1; j < T; ++j) m = s[j] > m ? s[j] : m;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                int j = 0;
                for (; j + 4 <= T; j += 4) {   /* four independent polynomial chains */
                    float e0 = soft_expf(s[j] - m), e1 = soft_expf(s[j + 1] - m), e2 = soft_expf(s[j + 2] - m), e3 = soft_expf(s[j + 3] - m);
                    s[j] = e0; s[j + 1] = e1; s[j + 2] = e2; s[j + 3] = e3;
                    s0 += e0; s1 += e1; s2 += e2; s3 += e3;
                }
                for (; j < T; ++j) { s[j] = soft_expf(s[j] - m); s0 += s[j]; }
                float inv = 1.0f / ((s0 + s1) + (s2 + s3));
                for (j = 0; j < T; ++j) s[j] *= inv;
            }
            prof_add(P_SOFTMAX);
            /* ao[r][h hd + c] = p_r . v^T_c */
            linear(g->s, T, n, T, g->vt, NULL, g->ao + (size_t)r0 * d + h * hd, d, hd, 0);
            prof_add(P_PV);
        }
    }
}

/* Pre-norm transformer blocks over x (T x d) in place; the MLP in blocks of GAZEC_QBLOCK tokens. */
static void blocks(gazec_t *g, float *x, int T, int d, int heads, int depth, int eye)
{
    const int m = g->mlp * d;
    for (int i = 0; i < depth; ++i) {
        const int base = eye ? eye_block(g, i, 0) : face_block(g, i, 0);
        prof_mark();
        layernorm_rows(x, T, d, W(g, base + B_N1W), W(g, base + B_N1B), g->eps, g->h);
        prof_add(P_LN);
        attention(g, T, d, heads, base);
        prof_mark();
        linear(g->ao, d, T, d, W(g, base + B_PW), W(g, base + B_PB), x, d, d, 1);
        prof_add(P_PROJ);
        for (int t0 = 0; t0 < T; t0 += GAZEC_QBLOCK) {
            const int n = T - t0 < GAZEC_QBLOCK ? T - t0 : GAZEC_QBLOCK;
            float *xb = x + (size_t)t0 * d;
            prof_mark();
            layernorm_rows(xb, n, d, W(g, base + B_N2W), W(g, base + B_N2B), g->eps, g->h);
            prof_add(P_LN);
            linear(g->h, d, n, d, W(g, base + B_M1W), W(g, base + B_M1B), g->hidden, m, m, 0);
            prof_add(P_MLP1);
            for (int k = 0; k < n * m; ++k) g->hidden[k] = gelu_fast(g->hidden[k]);
            prof_add(P_GELU);
            linear(g->hidden, m, n, m, W(g, base + B_M2W), W(g, base + B_M2B), xb, d, d, 1);
            prof_add(P_MLP2);
        }
    }
}

/* Linear -> GELU -> Linear on one vector. */
static void mlp_head(const float *in, int n_in, const float *w1, const float *b1, int hidden, const float *w2, const float *b2, int n_out,
                     float *scratch, float *out)
{
    linear(in, n_in, 1, n_in, w1, b1, scratch, hidden, hidden, 0);
    for (int i = 0; i < hidden; ++i) scratch[i] = gelu_fast(scratch[i]);
    linear(scratch, hidden, 1, hidden, w2, b2, out, n_out, n_out, 0);
}

/* ------------------------------------------------------------------ features ------- */
typedef struct {
    const float *cloud, *validity;
    float rc[3], lc[3], rs, ls, vis_r, vis_l, clip;
    const uint8_t *side, *eyez, *rg, *lg;
} fctx_t;

static void feature_setup(fctx_t *f, const gazec_t *g, const float *cloud, const float *validity)
{
    f->cloud = cloud;
    f->validity = validity;
    f->clip = g->clip;
    f->side = mp_side_table();
    f->eyez = mp_eye_z_table();
    f->rg = mp_right_gated_table();
    f->lg = mp_left_gated_table();
    const float *r0 = cloud + 3 * MP_RIGHT_OUTER, *r1 = cloud + 3 * MP_RIGHT_INNER;
    const float *l0 = cloud + 3 * MP_LEFT_OUTER, *l1 = cloud + 3 * MP_LEFT_INNER;
    for (int k = 0; k < 2; ++k) { f->rc[k] = 0.5f * (r0[k] + r1[k]); f->lc[k] = 0.5f * (l0[k] + l1[k]); }
    f->rc[2] = 0.0f; f->lc[2] = 0.0f;
    float wr = sqrtf((r0[0] - r1[0]) * (r0[0] - r1[0]) + (r0[1] - r1[1]) * (r0[1] - r1[1]));
    float wl = sqrtf((l0[0] - l1[0]) * (l0[0] - l1[0]) + (l0[1] - l1[1]) * (l0[1] - l1[1]));
    f->rs = dms_maxf(wr, 1e-4f);
    f->ls = dms_maxf(wl, 1e-4f);
    float gr = dms_maxf(wr, 1e-6f), gl = dms_maxf(wl, 1e-6f);
    if (g->gate_hi > g->gate_lo) {
        float span = dms_maxf(g->gate_hi - g->gate_lo, 1e-6f);
        f->vis_r = dms_clampf((gr / gl - g->gate_lo) / span, 0.0f, 1.0f);
        f->vis_l = dms_clampf((gl / gr - g->gate_lo) / span, 0.0f, 1.0f);
    } else {
        f->vis_r = f->vis_l = 1.0f;
    }
}

static void token_features(const fctx_t *f, int i, float out[FEAT])
{
    float x[3] = {f->cloud[3 * i], f->cloud[3 * i + 1], f->eyez[i] ? 0.0f : f->cloud[3 * i + 2]};
    float local[3];
    if (f->side[i] == 1) { for (int k = 0; k < 3; ++k) local[k] = (x[k] - f->rc[k]) / f->rs; }
    else if (f->side[i] == 2) { for (int k = 0; k < 3; ++k) local[k] = (x[k] - f->lc[k]) / f->ls; }
    else { for (int k = 0; k < 3; ++k) local[k] = x[k]; }
    float valid = f->validity ? f->validity[i] : 1.0f;
    valid *= 1.0f + (f->rg[i] ? f->vis_r - 1.0f : 0.0f) + (f->lg[i] ? f->vis_l - 1.0f : 0.0f);
    for (int k = 0; k < 3; ++k) {
        out[k] = dms_clampf(x[k] * valid, -f->clip, f->clip);
        out[3 + k] = dms_clampf(local[k] * valid, -f->clip, f->clip);
    }
    out[6] = dms_clampf(valid, -f->clip, f->clip);
}

static void rotation_6d_to_matrix(const float a[6], float R[9])
{
    float b1[3], b2[3], tmp[3];
    dms_normalize3(a, b1);
    float dot = b1[0] * a[3] + b1[1] * a[4] + b1[2] * a[5];
    for (int k = 0; k < 3; ++k) tmp[k] = a[3 + k] - dot * b1[k];
    dms_normalize3(tmp, b2);
    float b3[3] = {b1[1] * b2[2] - b1[2] * b2[1], b1[2] * b2[0] - b1[0] * b2[2], b1[0] * b2[1] - b1[1] * b2[0]};
    for (int i = 0; i < 3; ++i) { R[i * 3 + 0] = b1[i]; R[i * 3 + 1] = b2[i]; R[i * 3 + 2] = b3[i]; }
}

/* ------------------------------------------------------------------ forward -------- */
int gazec_run(gazec_t *g, const float *cloud, const float *context, const float *validity, float gaze_out[3], float rotation_out[9])
{
    if (!g || !g->x || !cloud || !context || !gaze_out) return GAZEC_ERR_ARGS;
    const int d = g->d, e = g->e, tf = g->n_face + 2, te = N_EYE + 3;
    fctx_t fc;
    prof_mark();
    feature_setup(&fc, g, cloud, validity);
    for (int j = 0; j < N_EYE; ++j) token_features(&fc, MP_EYE98[j], g->feats98 + j * FEAT);
    const float *face_feats = g->feats98;
    if (g->n_face == MP_NUM_LANDMARKS) {
        for (int i = 0; i < MP_NUM_LANDMARKS; ++i) token_features(&fc, i, g->feats + i * FEAT);
        face_feats = g->feats;
    }
    const float ctx3[3] = {context[0], context[1], context[2]};
    float *v = g->vec;

    /* face stream: [cls, camera, tokens] */
    float *x = g->x;
    memcpy(x, W(g, 1), (size_t)d * sizeof(float));
    linear(ctx3, 3, 1, 3, W(g, 5), W(g, 6), x + d, d, d, 0);
    for (int i = 0; i < d; ++i) x[d + i] += W(g, 2)[i];
    linear(face_feats, FEAT, g->n_face, FEAT, W(g, 3), W(g, 4), x + 2 * d, d, d, 0);
    for (int t = 0; t < g->n_face; ++t)
        for (int i = 0; i < d; ++i) x[(size_t)(2 + t) * d + i] += W(g, 0)[(size_t)t * d + i];
    prof_add(P_FEAT);
    blocks(g, x, tf, d, g->heads, g->depth, 0);
    prof_mark();
    float pooled[64 * 4];   /* d <= 256 */
    if (d > 256 || e > 256) return GAZEC_ERR_CONFIG;
    dms_layernorm(x, d, W(g, mid(g, M_NW)), W(g, mid(g, M_NB)), g->eps, pooled);

    if (rotation_out) {
        float six[6];
        mlp_head(pooled, d, W(g, tail(g, E_P1W)), W(g, tail(g, E_P1B)), d, W(g, tail(g, E_P2W)), W(g, tail(g, E_P2B)), 6, v, six);
        rotation_6d_to_matrix(six, rotation_out);
    }

    /* eye stream: [eye_cls, eye_camera, fusion(pooled), 98 eye tokens] */
    memcpy(x, W(g, mid(g, M_ECLS)), (size_t)e * sizeof(float));
    linear(ctx3, 3, 1, 3, W(g, mid(g, M_ECPW)), W(g, mid(g, M_ECPB)), x + e, e, e, 0);
    for (int i = 0; i < e; ++i) x[e + i] += W(g, mid(g, M_ECTXE))[i];
    linear(pooled, d, 1, d, W(g, mid(g, M_FW)), W(g, mid(g, M_FB)), x + 2 * e, e, e, 0);
    linear(g->feats98, FEAT, N_EYE, FEAT, W(g, mid(g, M_EPW)), W(g, mid(g, M_EPB)), x + 3 * e, e, e, 0);
    for (int t = 0; t < N_EYE; ++t)
        for (int i = 0; i < e; ++i) x[(size_t)(3 + t) * e + i] += W(g, mid(g, M_EEMB))[(size_t)t * e + i];
    prof_add(P_HEADS);
    blocks(g, x, te, e, g->eheads, g->edepth, 1);
    prof_mark();
    float state[256];
    dms_layernorm(x, e, W(g, tail(g, E_NW)), W(g, tail(g, E_NB)), g->eps, state);

    /* gaze head + geometric head */
    float gz[3], geo[3];
    mlp_head(state, e, W(g, tail(g, E_G1W)), W(g, tail(g, E_G1B)), d, W(g, tail(g, E_G2W)), W(g, tail(g, E_G2B)), 3, v, gz);
    dms_layernorm(g->feats98, GEO_IN, W(g, tail(g, E_GNW)), W(g, tail(g, E_GNB)), g->eps, v);
    mlp_head(v, GEO_IN, W(g, tail(g, E_GE1W)), W(g, tail(g, E_GE1B)), g->geo, W(g, tail(g, E_GE2W)), W(g, tail(g, E_GE2B)), 3,
             v + GEO_IN, geo);
    for (int k = 0; k < 3; ++k) gz[k] += geo[k];
    float unit[3];
    dms_normalize3(gz, unit);
    prof_add(P_HEADS);

    /* linear pitch offset from the subject statistic */
    float offset = g->stats_b;
    for (int k = 0; k < 4; ++k) {
        float mask = (g->stats_mask >> k) & 1 ? 1.0f : 0.0f;
        offset += g->stats_w[k] * ((context[3 + k] - g->stats_mean[k]) / g->stats_scale[k] * mask);
    }
    float yaw = atan2f(unit[0], unit[2]);
    float hyp = sqrtf(unit[0] * unit[0] + unit[2] * unit[2]);
    if (hyp < 1e-9f) hyp = 1e-9f;
    float pitch = atan2f(-unit[1], hyp) + offset;
    gaze_out[0] = cosf(pitch) * sinf(yaw);
    gaze_out[1] = -sinf(pitch);
    gaze_out[2] = cosf(pitch) * cosf(yaw);
    return GAZEC_OK;
}
