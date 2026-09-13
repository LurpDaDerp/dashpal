/* See gazenet.h.  Mirrors gaze-direct/gaze_direct/{features,model}.py for the promoted
 * configuration: all478 tokens, 7 feature channels, eye-z masking, the far-eye gate, a
 * 64-wide face transformer (3 blocks, 4 heads) whose pooled CLS state is fused into a
 * 112-wide eye-region transformer (4 blocks, 8 heads, 98 tokens); gaze head + geometric
 * head, 6-D pose head, and the linear pitch offset from the subject statistic. */
#include "gazenet.h"
#include "dms_math.h"
#include "mp_topology.h"

#define D GAZENET_D_MODEL
#define E GAZENET_EYE_D_MODEL
#define TB GAZENET_TOKEN_BLOCK
#define T_FACE (GAZENET_N_LANDMARKS + 2)
#define T_EYE (GAZENET_N_EYE_TOKENS + 3)
#define FEAT GAZENET_FEAT_DIM
#define GEO_IN (GAZENET_N_EYE_TOKENS * GAZENET_FEAT_DIM)
#define MAX_D E
#define MAX_MLP (GAZENET_MLP_RATIO * E)
#define MAX_IN GEO_IN
#define N_VECS 2048

#define ALIGN16(n) (((n) + 15u) & ~(size_t)15u)

/* ------------------------------------------------------------------ workspace ---- */
static size_t partition(gazenet_t *net, uint8_t *base, int kv_mode)
{
    size_t off = 0;
    size_t kv_item = kv_mode == GAZENET_KV_F32 ? 4 : 2;
#define TAKE(field, bytes) do { if (net) net->field = (void *)(base + off); off += ALIGN16(bytes); } while (0)
    TAKE(x, (size_t)T_FACE * D * sizeof(float));
    TAKE(kbuf, (size_t)T_FACE * D * kv_item);
    TAKE(vbuf, (size_t)T_FACE * D * kv_item);
    TAKE(feats98, (size_t)GEO_IN * sizeof(float));
    TAKE(pooled, (size_t)D * sizeof(float));
    TAKE(hblock, (size_t)TB * MAX_D * sizeof(float));
    TAKE(qblock, (size_t)TB * MAX_D * sizeof(float));
    TAKE(hidden, (size_t)TB * MAX_MLP * sizeof(float));
    TAKE(rowbuf, (size_t)MAX_IN * sizeof(float));
    TAKE(scores, (size_t)(GAZENET_ATTN_BLOCKED ? TB : 1) * T_FACE * sizeof(float));
    TAKE(vecs, (size_t)N_VECS * sizeof(float));
#undef TAKE
    return off;
}

size_t gazenet_sizeof(void) { return sizeof(gazenet_t); }

size_t gazenet_workspace_bytes(gazenet_kv_mode_t kv_mode)
{
    return partition(NULL, NULL, (int)kv_mode) + 16;
}

uint32_t gazenet_mac_count(void)
{
    uint32_t face = 0, eye = 0;
    face += (uint32_t)GAZENET_N_LANDMARKS * FEAT * D + 3 * D;                           /* projections */
    face += (uint32_t)GAZENET_DEPTH * ((uint32_t)T_FACE * D * 3 * D + (uint32_t)GAZENET_HEADS * T_FACE * T_FACE * (D / GAZENET_HEADS) * 2
                                       + (uint32_t)T_FACE * D * D + (uint32_t)T_FACE * D * GAZENET_MLP_RATIO * D * 2);
    eye += (uint32_t)GAZENET_N_EYE_TOKENS * FEAT * E + 3 * E + D * E;
    eye += (uint32_t)GAZENET_EYE_DEPTH * ((uint32_t)T_EYE * E * 3 * E + (uint32_t)GAZENET_EYE_HEADS * T_EYE * T_EYE * (E / GAZENET_EYE_HEADS) * 2
                                          + (uint32_t)T_EYE * E * E + (uint32_t)T_EYE * E * GAZENET_MLP_RATIO * E * 2);
    uint32_t heads = (uint32_t)E * D + D * 3 + (uint32_t)GEO_IN * GAZENET_GEOMETRIC_DIM + GAZENET_GEOMETRIC_DIM * 3 + D * D + D * 6;
    return face + eye + heads;
}

/* ------------------------------------------------------------------ blob ---------- */
static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

static const uint32_t EXPECTED_COUNTS[GAZENET_N_TENSORS] = {
#define V(n) (n)
    V(478 * D), V(D), V(D), V(D * FEAT), V(D), V(D * 3), V(D),
#define BLK(w, m) V(w), V(w), V(3 * w * w), V(3 * w), V(w * w), V(w), V(w), V(w), V(m * w), V(m), V(w * m), V(w)
    BLK(D, GAZENET_MLP_RATIO * D), BLK(D, GAZENET_MLP_RATIO * D), BLK(D, GAZENET_MLP_RATIO * D),
    V(D), V(D),
    V(98 * E), V(E), V(E), V(E * FEAT), V(E), V(E * 3), V(E), V(E * D), V(E),
    BLK(E, GAZENET_MLP_RATIO * E), BLK(E, GAZENET_MLP_RATIO * E), BLK(E, GAZENET_MLP_RATIO * E), BLK(E, GAZENET_MLP_RATIO * E),
    V(E), V(E),
    V(D * E), V(D), V(3 * D), V(3),
    V(GEO_IN), V(GEO_IN), V(GAZENET_GEOMETRIC_DIM * GEO_IN), V(GAZENET_GEOMETRIC_DIM), V(3 * GAZENET_GEOMETRIC_DIM), V(3),
    V(D * D), V(D), V(6 * D), V(6),
    V(4), V(4), V(4), V(1)
#undef BLK
#undef V
};

int gazenet_init(gazenet_t *net, const void *blob_ptr, size_t blob_len, void *workspace, size_t workspace_len, gazenet_kv_mode_t kv_mode)
{
    if (!net || !blob_ptr || !workspace) return GAZENET_ERR_ARGS;
    const uint8_t *blob = (const uint8_t *)blob_ptr;
    if (blob_len < GAZENET_BLOB_HEADER_BYTES) return GAZENET_ERR_TRUNCATED;
    if (memcmp(blob, GAZENET_BLOB_MAGIC, 4) != 0) return GAZENET_ERR_MAGIC;
    if (rd32(blob + 4) != GAZENET_BLOB_VERSION) return GAZENET_ERR_VERSION;
    uint32_t dtype = rd32(blob + 8), n_tensors = rd32(blob + 12), table_off = rd32(blob + 16), data_off = rd32(blob + 20), total = rd32(blob + 24);
    if (dtype != GAZENET_DTYPE_F32 && dtype != GAZENET_DTYPE_F16) return GAZENET_ERR_DTYPE;
    if (n_tensors != GAZENET_N_TENSORS) return GAZENET_ERR_TENSORS;
    if (total > blob_len || table_off + n_tensors * GAZENET_BLOB_ENTRY_BYTES > data_off || data_off > total) return GAZENET_ERR_TRUNCATED;
    const uint32_t *icfg = (const uint32_t *)(const void *)(blob + 28);
    uint32_t cfg_i[16];
    memcpy(cfg_i, icfg, sizeof cfg_i);
    if (cfg_i[0] != D || cfg_i[1] != GAZENET_DEPTH || cfg_i[2] != GAZENET_HEADS || cfg_i[3] != GAZENET_MLP_RATIO || cfg_i[4] != E
        || cfg_i[5] != GAZENET_EYE_DEPTH || cfg_i[6] != GAZENET_EYE_HEADS || cfg_i[7] != GAZENET_N_LANDMARKS || cfg_i[8] != GAZENET_N_EYE_TOKENS
        || cfg_i[9] != FEAT || cfg_i[10] != GAZENET_CONTEXT_DIM || cfg_i[11] != GAZENET_N_STATS || cfg_i[12] != GAZENET_STATS_MASK_BITS
        || cfg_i[13] != GAZENET_GEOMETRIC_DIM)
        return GAZENET_ERR_CONFIG;
    memset(net, 0, sizeof *net);
    net->blob = blob;
    net->blob_len = blob_len;
    net->f16 = dtype == GAZENET_DTYPE_F16;
    net->kv_mode = (int)kv_mode;
    size_t item = net->f16 ? 2 : 4;
    for (uint32_t i = 0; i < n_tensors; ++i) {
        const uint8_t *e = blob + table_off + i * GAZENET_BLOB_ENTRY_BYTES;
        uint32_t index = rd32(e), count = rd32(e + 20), offset = rd32(e + 24);
        if (index != i || count != EXPECTED_COUNTS[i]) return GAZENET_ERR_TENSORS;
        if ((size_t)data_off + offset + (size_t)count * item > total || (offset & 15u)) return GAZENET_ERR_TRUNCATED;
        net->tensors[i] = blob + data_off + offset;
        net->counts[i] = count;
    }
    /* workspace: align the base to 16 bytes */
    uintptr_t base = (uintptr_t)workspace;
    size_t pad = (size_t)((16 - (base & 15u)) & 15u);
    size_t need = partition(NULL, NULL, (int)kv_mode);
    if (workspace_len < need + pad) return GAZENET_ERR_WORKSPACE;
    partition(net, (uint8_t *)workspace + pad, (int)kv_mode);
    /* the small statistic tensors are read once */
    for (int k = 0; k < 4; ++k) {
        net->stats_mean[k] = net->f16 ? dms_f16_to_f32(((const uint16_t *)net->tensors[GZ_STATS_MEAN])[k]) : ((const float *)net->tensors[GZ_STATS_MEAN])[k];
        net->stats_scale[k] = net->f16 ? dms_f16_to_f32(((const uint16_t *)net->tensors[GZ_STATS_SCALE])[k]) : ((const float *)net->tensors[GZ_STATS_SCALE])[k];
        net->stats_w[k] = net->f16 ? dms_f16_to_f32(((const uint16_t *)net->tensors[GZ_STATS_OFFSET_W])[k]) : ((const float *)net->tensors[GZ_STATS_OFFSET_W])[k];
        net->stats_mask[k] = (GAZENET_STATS_MASK_BITS >> k) & 1u ? 1.0f : 0.0f;
    }
    net->stats_b = net->f16 ? dms_f16_to_f32(((const uint16_t *)net->tensors[GZ_STATS_OFFSET_B])[0]) : ((const float *)net->tensors[GZ_STATS_OFFSET_B])[0];
    return GAZENET_OK;
}

/* ------------------------------------------------------------------ tensor access -- */
/* A whole (small) tensor as float32: a pointer into the blob, or decoded into ``buf``. */
static const float *vec(const gazenet_t *g, int id, float *buf)
{
    if (!g->f16) return (const float *)g->tensors[id];
    const uint16_t *h = (const uint16_t *)g->tensors[id];
    uint32_t n = g->counts[id];
    for (uint32_t i = 0; i < n; ++i) buf[i] = dms_f16_to_f32(h[i]);
    return buf;
}

/* Row ``o`` (length ``in``) of the (out x in) matrix ``id``. */
static inline const float *weight_row(const gazenet_t *g, int id, int in, int o, float *buf)
{
    if (!g->f16) return (const float *)g->tensors[id] + (size_t)o * in;
    const uint16_t *h = (const uint16_t *)g->tensors[id] + (size_t)o * in;
    for (int i = 0; i < in; ++i) buf[i] = dms_f16_to_f32(h[i]);
    return buf;
}

/* Y[t][o] (+)= bias[o] + W[row_offset + o] . X[t] for t < n, o < out.  The weight row is
 * decoded once per block of tokens, which is what makes float16 storage affordable. */
static void linear_block(const gazenet_t *g, const float *X, int x_stride, int n, int in, int w_id, int row_offset,
                         const float *bias, float *Y, int y_stride, int out, int accumulate)
{
    for (int o = 0; o < out; ++o) {
        const float *row = weight_row(g, w_id, in, row_offset + o, g->rowbuf);
        float b = bias ? bias[o] : 0.0f;
        for (int t = 0; t < n; ++t) {
            float v = b + dms_dot(row, X + (size_t)t * x_stride, in);
            if (accumulate) Y[(size_t)t * y_stride + o] += v; else Y[(size_t)t * y_stride + o] = v;
        }
    }
}

/* ------------------------------------------------------------------ features ------- */
typedef struct {
    const float *cloud;
    const float *validity;
    float rc[3], lc[3];       /* right / left eye-local centres (eye z already masked) */
    float rs, ls;             /* corner widths */
    float vis_r, vis_l;       /* far-eye gate */
    const uint8_t *side, *eyez, *rg, *lg;
} feature_ctx_t;

static void feature_setup(feature_ctx_t *f, const float *cloud, const float *validity)
{
    f->cloud = cloud;
    f->validity = validity;
    f->side = mp_side_table();
    f->eyez = mp_eye_z_table();
    f->rg = mp_right_gated_table();
    f->lg = mp_left_gated_table();
    const float *r0 = cloud + 3 * MP_RIGHT_OUTER, *r1 = cloud + 3 * MP_RIGHT_INNER;
    const float *l0 = cloud + 3 * MP_LEFT_OUTER, *l1 = cloud + 3 * MP_LEFT_INNER;
    for (int k = 0; k < 2; ++k) { f->rc[k] = 0.5f * (r0[k] + r1[k]); f->lc[k] = 0.5f * (l0[k] + l1[k]); }
    f->rc[2] = 0.0f; f->lc[2] = 0.0f;   /* the corners are eye-region landmarks: their z is masked */
    float wr = sqrtf((r0[0] - r1[0]) * (r0[0] - r1[0]) + (r0[1] - r1[1]) * (r0[1] - r1[1]));
    float wl = sqrtf((l0[0] - l1[0]) * (l0[0] - l1[0]) + (l0[1] - l1[1]) * (l0[1] - l1[1]));
    f->rs = dms_maxf(wr, 1e-4f);
    f->ls = dms_maxf(wl, 1e-4f);
    float gr = dms_maxf(wr, 1e-6f), gl = dms_maxf(wl, 1e-6f);
    float span = GAZENET_EYE_GATE_HIGH - GAZENET_EYE_GATE_LOW;
    if (span < 1e-6f) span = 1e-6f;
    f->vis_r = dms_clampf((gr / gl - GAZENET_EYE_GATE_LOW) / span, 0.0f, 1.0f);
    f->vis_l = dms_clampf((gl / gr - GAZENET_EYE_GATE_LOW) / span, 0.0f, 1.0f);
}

/* features.build_token_features for one landmark: [x, y, z, lx, ly, lz, valid], clamped. */
static void token_features(const feature_ctx_t *f, int i, float out[FEAT])
{
    float x[3] = {f->cloud[3 * i], f->cloud[3 * i + 1], f->eyez[i] ? 0.0f : f->cloud[3 * i + 2]};
    float local[3];
    if (f->side[i] == 1) { for (int k = 0; k < 3; ++k) local[k] = (x[k] - f->rc[k]) / f->rs; }
    else if (f->side[i] == 2) { for (int k = 0; k < 3; ++k) local[k] = (x[k] - f->lc[k]) / f->ls; }
    else { for (int k = 0; k < 3; ++k) local[k] = x[k]; }
    float valid = f->validity ? f->validity[i] : 1.0f;
    valid *= 1.0f + (f->rg[i] ? f->vis_r - 1.0f : 0.0f) + (f->lg[i] ? f->vis_l - 1.0f : 0.0f);
    for (int k = 0; k < 3; ++k) {
        out[k] = dms_clampf(x[k] * valid, -GAZENET_FEATURE_CLIP, GAZENET_FEATURE_CLIP);
        out[3 + k] = dms_clampf(local[k] * valid, -GAZENET_FEATURE_CLIP, GAZENET_FEATURE_CLIP);
    }
    out[6] = dms_clampf(valid, -GAZENET_FEATURE_CLIP, GAZENET_FEATURE_CLIP);
}

/* ------------------------------------------------------------------ transformer ---- */
static inline uint16_t f32_to_bf16(float f)
{
    uint32_t x = dms_f32_to_bits(f);
    /* round to nearest even on the dropped 16 bits */
    uint32_t lsb = (x >> 16) & 1u;
    x += 0x7fffu + lsb;
    return (uint16_t)(x >> 16);
}

static inline float bf16_to_f32(uint16_t h)
{
    return dms_bits_to_f32((uint32_t)h << 16);   /* one shift + one register move */
}

/* q . k over 16-bit keys and out += p * v over 16-bit values, two accumulators each so the
 * multiply-add chain pipelines; the decode is one shift for bfloat16. */
static inline float dot_bf16(const float *q, const uint16_t *k, int n)
{
    float s0 = 0.0f, s1 = 0.0f;
    int i = 0;
    for (; i + 2 <= n; i += 2) { s0 += q[i] * bf16_to_f32(k[i]); s1 += q[i + 1] * bf16_to_f32(k[i + 1]); }
    for (; i < n; ++i) s0 += q[i] * bf16_to_f32(k[i]);
    return s0 + s1;
}

static inline float dot_f16(const float *q, const uint16_t *k, int n)
{
    float s0 = 0.0f, s1 = 0.0f;
    int i = 0;
    for (; i + 2 <= n; i += 2) { s0 += q[i] * dms_f16_to_f32(k[i]); s1 += q[i + 1] * dms_f16_to_f32(k[i + 1]); }
    for (; i < n; ++i) s0 += q[i] * dms_f16_to_f32(k[i]);
    return s0 + s1;
}

static inline void axpy_bf16(float *out, float p, const uint16_t *v, int n)
{
    for (int i = 0; i < n; ++i) out[i] += p * bf16_to_f32(v[i]);
}

static inline void axpy_f16(float *out, float p, const uint16_t *v, int n)
{
    for (int i = 0; i < n; ++i) out[i] += p * dms_f16_to_f32(v[i]);
}

static inline void kv_store(const gazenet_t *g, void *buf, int t, int d, const float *row)
{
    if (g->kv_mode == GAZENET_KV_F16) {
        uint16_t *dst = (uint16_t *)buf + (size_t)t * d;
        for (int i = 0; i < d; ++i) dst[i] = dms_f32_to_f16(row[i]);
    } else if (g->kv_mode == GAZENET_KV_BF16) {
        uint16_t *dst = (uint16_t *)buf + (size_t)t * d;
        for (int i = 0; i < d; ++i) dst[i] = f32_to_bf16(row[i]);
    } else {
        memcpy((float *)buf + (size_t)t * d, row, (size_t)d * sizeof(float));
    }
}

#if !GAZENET_ATTN_BLOCKED
static void attention_row(const gazenet_t *g, float *q_row, int T, int d, int heads, int hd)
{
    float scale = 1.0f / sqrtf((float)hd);
    float *s = g->scores;
    float tmp[MAX_D];
    for (int h = 0; h < heads; ++h) {
        float *q = q_row + h * hd;
        float m = -3.4e38f;
        if (g->kv_mode == GAZENET_KV_F32) {
            const float *K = (const float *)g->kbuf + h * hd;
            for (int j = 0; j < T; ++j) {
                s[j] = scale * dms_dot(q, K + (size_t)j * d, hd);
                if (s[j] > m) m = s[j];
            }
        } else if (g->kv_mode == GAZENET_KV_BF16) {
            const uint16_t *K = (const uint16_t *)g->kbuf + h * hd;
            for (int j = 0; j < T; ++j) {
                s[j] = scale * dot_bf16(q, K + (size_t)j * d, hd);
                if (s[j] > m) m = s[j];
            }
        } else {
            const uint16_t *K = (const uint16_t *)g->kbuf + h * hd;
            for (int j = 0; j < T; ++j) {
                s[j] = scale * dot_f16(q, K + (size_t)j * d, hd);
                if (s[j] > m) m = s[j];
            }
        }
        float sum = 0.0f;
        for (int j = 0; j < T; ++j) { s[j] = dms_expf(s[j] - m); sum += s[j]; }
        float inv = 1.0f / sum;
        for (int i = 0; i < hd; ++i) tmp[i] = 0.0f;
        if (g->kv_mode == GAZENET_KV_F32) {
            const float *V = (const float *)g->vbuf + h * hd;
            for (int j = 0; j < T; ++j) {
                float p = s[j] * inv;
                const float *v = V + (size_t)j * d;
                for (int i = 0; i < hd; ++i) tmp[i] += p * v[i];
            }
        } else if (g->kv_mode == GAZENET_KV_BF16) {
            const uint16_t *V = (const uint16_t *)g->vbuf + h * hd;
            for (int j = 0; j < T; ++j) axpy_bf16(tmp, s[j] * inv, V + (size_t)j * d, hd);
        } else {
            const uint16_t *V = (const uint16_t *)g->vbuf + h * hd;
            for (int j = 0; j < T; ++j) axpy_f16(tmp, s[j] * inv, V + (size_t)j * d, hd);
        }
        for (int i = 0; i < hd; ++i) q[i] = tmp[i];   /* the head's output overwrites its query */
    }
}
#endif

#if GAZENET_ATTN_BLOCKED
/* Two-accumulator dot product over decoded keys: the same arithmetic as dot_bf16 / dot_f16
 * (even terms in s0, odd terms in s1), so a key decoded once per block gives bit-identical
 * scores. */
static inline float dot2(const float *q, const float *k, int n)
{
    float s0 = 0.0f, s1 = 0.0f;
    int i = 0;
    for (; i + 2 <= n; i += 2) { s0 += q[i] * k[i]; s1 += q[i + 1] * k[i + 1]; }
    for (; i < n; ++i) s0 += q[i] * k[i];
    return s0 + s1;
}

#define ATTN_MAX_HD 16   /* face 64 / 4 = 16, eye 112 / 8 = 14 */

/* attention_row for ``n`` query rows at once (rows at stride d): keys and values are decoded
 * and streamed ONCE per block instead of once per row.  Bit-exact with attention_row. */
static void attention_block(const gazenet_t *g, float *q_rows, int n, int T, int d, int heads, int hd)
{
    float scale = 1.0f / sqrtf((float)hd);
    float *S = g->scores;                 /* n x T */
    float m[TB], inv[TB];
    float acc[TB][ATTN_MAX_HD];
    float kd[ATTN_MAX_HD];
    for (int h = 0; h < heads; ++h) {
        for (int r = 0; r < n; ++r) m[r] = -3.4e38f;
        if (g->kv_mode == GAZENET_KV_F32) {
            const float *K = (const float *)g->kbuf + h * hd;
            for (int j = 0; j < T; ++j) {
                const float *kj = K + (size_t)j * d;
                for (int r = 0; r < n; ++r) {
                    float v = scale * dms_dot(q_rows + (size_t)r * d + h * hd, kj, hd);
                    S[(size_t)r * T + j] = v;
                    if (v > m[r]) m[r] = v;
                }
            }
        } else {
            const uint16_t *K = (const uint16_t *)g->kbuf + h * hd;
            for (int j = 0; j < T; ++j) {
                const uint16_t *kj = K + (size_t)j * d;
                if (g->kv_mode == GAZENET_KV_BF16) { for (int i = 0; i < hd; ++i) kd[i] = bf16_to_f32(kj[i]); }
                else { for (int i = 0; i < hd; ++i) kd[i] = dms_f16_to_f32(kj[i]); }
                for (int r = 0; r < n; ++r) {
                    float v = scale * dot2(q_rows + (size_t)r * d + h * hd, kd, hd);
                    S[(size_t)r * T + j] = v;
                    if (v > m[r]) m[r] = v;
                }
            }
        }
        for (int r = 0; r < n; ++r) {
            float *s = S + (size_t)r * T;
            float sum = 0.0f;
            for (int j = 0; j < T; ++j) { s[j] = dms_expf(s[j] - m[r]); sum += s[j]; }
            inv[r] = 1.0f / sum;
            for (int i = 0; i < hd; ++i) acc[r][i] = 0.0f;
        }
        if (g->kv_mode == GAZENET_KV_F32) {
            const float *V = (const float *)g->vbuf + h * hd;
            for (int j = 0; j < T; ++j) {
                const float *vj = V + (size_t)j * d;
                for (int r = 0; r < n; ++r) {
                    float p = S[(size_t)r * T + j] * inv[r];
                    for (int i = 0; i < hd; ++i) acc[r][i] += p * vj[i];
                }
            }
        } else {
            const uint16_t *V = (const uint16_t *)g->vbuf + h * hd;
            for (int j = 0; j < T; ++j) {
                const uint16_t *vj = V + (size_t)j * d;
                if (g->kv_mode == GAZENET_KV_BF16) { for (int i = 0; i < hd; ++i) kd[i] = bf16_to_f32(vj[i]); }
                else { for (int i = 0; i < hd; ++i) kd[i] = dms_f16_to_f32(vj[i]); }
                for (int r = 0; r < n; ++r) {
                    float p = S[(size_t)r * T + j] * inv[r];
                    for (int i = 0; i < hd; ++i) acc[r][i] += p * kd[i];
                }
            }
        }
        for (int r = 0; r < n; ++r)
            for (int i = 0; i < hd; ++i) q_rows[(size_t)r * d + h * hd + i] = acc[r][i];
    }
}
#endif

/* ``depth`` pre-norm blocks over x (T x d) in place: x += proj(attn(LN1 x)); x += MLP(LN2 x). */
static void run_blocks(gazenet_t *g, float *x, int T, int d, int heads, int mlp, int block0, int depth)
{
    int hd = d / heads;
    float *ln1w = g->vecs, *ln1b = ln1w + d, *qkvb = ln1b + d, *projb = qkvb + 3 * d, *ln2w = projb + d, *ln2b = ln2w + d, *mlp1b = ln2b + d, *mlp2b = mlp1b + mlp;
    for (int layer = 0; layer < depth; ++layer) {
        int b = block0 + layer * GAZENET_BLOCK_STRIDE;
        const float *w_ln1 = vec(g, b + GZF_NORM1_W, ln1w), *b_ln1 = vec(g, b + GZF_NORM1_B, ln1b);
        const float *b_qkv = vec(g, b + GZF_QKV_B, qkvb), *b_proj = vec(g, b + GZF_PROJ_B, projb);
        const float *w_ln2 = vec(g, b + GZF_NORM2_W, ln2w), *b_ln2 = vec(g, b + GZF_NORM2_B, ln2b);
        const float *b_mlp1 = vec(g, b + GZF_MLP1_B, mlp1b), *b_mlp2 = vec(g, b + GZF_MLP2_B, mlp2b);
        /* keys and values of every token, from the block input */
        for (int t0 = 0; t0 < T; t0 += TB) {
            int n = T - t0 < TB ? T - t0 : TB;
            for (int t = 0; t < n; ++t) dms_layernorm(x + (size_t)(t0 + t) * d, d, w_ln1, b_ln1, GAZENET_LAYERNORM_EPS, g->hblock + (size_t)t * d);
            linear_block(g, g->hblock, d, n, d, b + GZF_QKV_W, d, b_qkv + d, g->qblock, d, d, 0);
            for (int t = 0; t < n; ++t) kv_store(g, g->kbuf, t0 + t, d, g->qblock + (size_t)t * d);
            linear_block(g, g->hblock, d, n, d, b + GZF_QKV_W, 2 * d, b_qkv + 2 * d, g->qblock, d, d, 0);
            for (int t = 0; t < n; ++t) kv_store(g, g->vbuf, t0 + t, d, g->qblock + (size_t)t * d);
        }
        /* attention, projection, MLP per block of rows (rows only ever modify themselves) */
        for (int t0 = 0; t0 < T; t0 += TB) {
            int n = T - t0 < TB ? T - t0 : TB;
            float *xb = x + (size_t)t0 * d;
            for (int t = 0; t < n; ++t) dms_layernorm(xb + (size_t)t * d, d, w_ln1, b_ln1, GAZENET_LAYERNORM_EPS, g->hblock + (size_t)t * d);
            linear_block(g, g->hblock, d, n, d, b + GZF_QKV_W, 0, b_qkv, g->qblock, d, d, 0);
#if GAZENET_ATTN_BLOCKED
            attention_block(g, g->qblock, n, T, d, heads, hd);
#else
            for (int t = 0; t < n; ++t) attention_row(g, g->qblock + (size_t)t * d, T, d, heads, hd);
#endif
            linear_block(g, g->qblock, d, n, d, b + GZF_PROJ_W, 0, b_proj, xb, d, d, 1);
            for (int t = 0; t < n; ++t) dms_layernorm(xb + (size_t)t * d, d, w_ln2, b_ln2, GAZENET_LAYERNORM_EPS, g->hblock + (size_t)t * d);
            linear_block(g, g->hblock, d, n, d, b + GZF_MLP1_W, 0, b_mlp1, g->hidden, mlp, mlp, 0);
            for (int i = 0; i < n * mlp; ++i) g->hidden[i] = dms_geluf(g->hidden[i]);
            linear_block(g, g->hidden, mlp, n, mlp, b + GZF_MLP2_W, 0, b_mlp2, xb, d, d, 1);
        }
    }
}

/* Linear -> GELU -> Linear head on one vector. */
static void mlp_head(const gazenet_t *g, const float *in, int n_in, int w1, int b1, int hidden, int w2, int b2, int n_out, float *out)
{
    float h[MAX_D];
    float bias1[MAX_D], bias2[MAX_D];
    const float *pb1 = vec(g, b1, bias1), *pb2 = vec(g, b2, bias2);
    linear_block(g, in, n_in, 1, n_in, w1, 0, pb1, h, hidden, hidden, 0);
    for (int i = 0; i < hidden; ++i) h[i] = dms_geluf(h[i]);
    linear_block(g, h, hidden, 1, hidden, w2, 0, pb2, out, n_out, n_out, 0);
}

static void rotation_6d_to_matrix(const float a[6], float R[9])
{
    float b1[3], b2[3], b3[3], tmp[3];
    dms_normalize3(a, b1);
    float dot = b1[0] * a[3] + b1[1] * a[4] + b1[2] * a[5];
    for (int k = 0; k < 3; ++k) tmp[k] = a[3 + k] - dot * b1[k];
    dms_normalize3(tmp, b2);
    b3[0] = b1[1] * b2[2] - b1[2] * b2[1];
    b3[1] = b1[2] * b2[0] - b1[0] * b2[2];
    b3[2] = b1[0] * b2[1] - b1[1] * b2[0];
    for (int i = 0; i < 3; ++i) { R[i * 3 + 0] = b1[i]; R[i * 3 + 1] = b2[i]; R[i * 3 + 2] = b3[i]; }
}

/* ------------------------------------------------------------------ forward -------- */
int gazenet_run(gazenet_t *g, const float *cloud, const float *context, const float *validity, float gaze_out[3], float rotation_out[9])
{
    if (!g || !g->blob || !cloud || !context || !gaze_out || !rotation_out) return GAZENET_ERR_ARGS;
    feature_ctx_t fc;
    feature_setup(&fc, cloud, validity);
    float *x = g->x;
    float ctx3[3] = {context[0], context[1], context[2]};
    float vbuf_a[MAX_D], vbuf_b[MAX_D];

    /* --- face stream tokens: [cls, camera, 478 landmark tokens] --- */
    memcpy(x, vec(g, GZ_CLS, vbuf_a), D * sizeof(float));
    {
        const float *emb = vec(g, GZ_CONTEXT_EMBEDDING, vbuf_a), *b = vec(g, GZ_CONTEXT_PROJ_B, vbuf_b);
        linear_block(g, ctx3, 3, 1, 3, GZ_CONTEXT_PROJ_W, 0, b, x + D, D, D, 0);
        for (int i = 0; i < D; ++i) x[D + i] += emb[i];
    }
    {
        const float *b = vec(g, GZ_INPUT_PROJ_B, vbuf_a);
        float feats[TB * FEAT];
        for (int t0 = 0; t0 < GAZENET_N_LANDMARKS; t0 += TB) {
            int n = GAZENET_N_LANDMARKS - t0 < TB ? GAZENET_N_LANDMARKS - t0 : TB;
            for (int t = 0; t < n; ++t) token_features(&fc, t0 + t, feats + t * FEAT);
            linear_block(g, feats, FEAT, n, FEAT, GZ_INPUT_PROJ_W, 0, b, x + (size_t)(2 + t0) * D, D, D, 0);
            for (int t = 0; t < n; ++t) {
                float *row = x + (size_t)(2 + t0 + t) * D;
                if (g->f16) {
                    const uint16_t *e = (const uint16_t *)g->tensors[GZ_TOKEN_EMBEDDING] + (size_t)(t0 + t) * D;
                    for (int i = 0; i < D; ++i) row[i] += dms_f16_to_f32(e[i]);
                } else {
                    const float *e = (const float *)g->tensors[GZ_TOKEN_EMBEDDING] + (size_t)(t0 + t) * D;
                    for (int i = 0; i < D; ++i) row[i] += e[i];
                }
            }
        }
    }
    for (int j = 0; j < GAZENET_N_EYE_TOKENS; ++j) token_features(&fc, MP_EYE98[j], g->feats98 + j * FEAT);

    run_blocks(g, x, T_FACE, D, GAZENET_HEADS, GAZENET_MLP_RATIO * D, GZ_BLOCK0_NORM1_W, GAZENET_DEPTH);
    dms_layernorm(x, D, vec(g, GZ_NORM_W, vbuf_a), vec(g, GZ_NORM_B, vbuf_b), GAZENET_LAYERNORM_EPS, g->pooled);

    /* --- auxiliary head rotation from the pooled state --- */
    {
        float six[6];
        mlp_head(g, g->pooled, D, GZ_POSE1_W, GZ_POSE1_B, D, GZ_POSE2_W, GZ_POSE2_B, 6, six);
        rotation_6d_to_matrix(six, rotation_out);
    }

    /* --- eye stream tokens: [eye_cls, eye_camera, fusion(pooled), 98 eye tokens] --- */
    float *e = x;   /* the face stream is finished; reuse its memory */
    memcpy(e, vec(g, GZ_EYE_CLS, vbuf_a), E * sizeof(float));
    {
        const float *emb = vec(g, GZ_EYE_CONTEXT_EMBEDDING, vbuf_a), *b = vec(g, GZ_EYE_CONTEXT_PROJ_B, vbuf_b);
        linear_block(g, ctx3, 3, 1, 3, GZ_EYE_CONTEXT_PROJ_W, 0, b, e + E, E, E, 0);
        for (int i = 0; i < E; ++i) e[E + i] += emb[i];
        linear_block(g, g->pooled, D, 1, D, GZ_FUSION_W, 0, vec(g, GZ_FUSION_B, vbuf_a), e + 2 * E, E, E, 0);
        b = vec(g, GZ_EYE_PROJ_B, vbuf_b);
        for (int t0 = 0; t0 < GAZENET_N_EYE_TOKENS; t0 += TB) {
            int n = GAZENET_N_EYE_TOKENS - t0 < TB ? GAZENET_N_EYE_TOKENS - t0 : TB;
            linear_block(g, g->feats98 + (size_t)t0 * FEAT, FEAT, n, FEAT, GZ_EYE_PROJ_W, 0, b, e + (size_t)(3 + t0) * E, E, E, 0);
            for (int t = 0; t < n; ++t) {
                float *row = e + (size_t)(3 + t0 + t) * E;
                if (g->f16) {
                    const uint16_t *em = (const uint16_t *)g->tensors[GZ_EYE_EMBEDDING] + (size_t)(t0 + t) * E;
                    for (int i = 0; i < E; ++i) row[i] += dms_f16_to_f32(em[i]);
                } else {
                    const float *em = (const float *)g->tensors[GZ_EYE_EMBEDDING] + (size_t)(t0 + t) * E;
                    for (int i = 0; i < E; ++i) row[i] += em[i];
                }
            }
        }
    }
    run_blocks(g, e, T_EYE, E, GAZENET_EYE_HEADS, GAZENET_MLP_RATIO * E, GZ_EYE_BLOCK0_NORM1_W, GAZENET_EYE_DEPTH);
    float gaze_state[E];
    dms_layernorm(e, E, vec(g, GZ_EYE_NORM_W, vbuf_a), vec(g, GZ_EYE_NORM_B, vbuf_b), GAZENET_LAYERNORM_EPS, gaze_state);

    /* --- gaze head + geometric head --- */
    float gaze[3], geo[3];
    mlp_head(g, gaze_state, E, GZ_GAZE_HEAD1_W, GZ_GAZE_HEAD1_B, D, GZ_GAZE_HEAD2_W, GZ_GAZE_HEAD2_B, 3, gaze);
    {
        /* LayerNorm(686) on the flattened eye98 features; its weight / bias decode into the (free) hidden scratch */
        float *lnw = g->hidden, *lnb = g->hidden + GEO_IN, *normed = g->hidden + 2 * GEO_IN;
        dms_layernorm(g->feats98, GEO_IN, vec(g, GZ_GEO_NORM_W, lnw), vec(g, GZ_GEO_NORM_B, lnb), GAZENET_LAYERNORM_EPS, normed);
        mlp_head(g, normed, GEO_IN, GZ_GEO1_W, GZ_GEO1_B, GAZENET_GEOMETRIC_DIM, GZ_GEO2_W, GZ_GEO2_B, 3, geo);
    }
    for (int k = 0; k < 3; ++k) gaze[k] += geo[k];
    float unit[3];
    dms_normalize3(gaze, unit);

    /* --- linear pitch offset from the subject statistic (model.py, subject_stats_mode "linear") --- */
    float offset = g->stats_b;
    for (int k = 0; k < 4; ++k) offset += g->stats_w[k] * ((context[3 + k] - g->stats_mean[k]) / g->stats_scale[k] * g->stats_mask[k]);
    float yaw = atan2f(unit[0], unit[2]);
    float hyp = sqrtf(unit[0] * unit[0] + unit[2] * unit[2]);
    if (hyp < 1e-9f) hyp = 1e-9f;
    float pitch = atan2f(-unit[1], hyp) + offset;
    gaze_out[0] = cosf(pitch) * sinf(yaw);
    gaze_out[1] = -sinf(pitch);
    gaze_out[2] = cosf(pitch) * cosf(yaw);
    return GAZENET_OK;
}
