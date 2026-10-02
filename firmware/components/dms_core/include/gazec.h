/* Compact gaze network (the on-device student of the promoted gaze-direct model): the same
 * two-stream architecture with every size read from its weight blob - face stream over the 98
 * eye-region tokens (or all 478), eye stream over the same 98, geometric head, pose head, linear
 * pitch offset from the subject statistic.  float32 weights and arithmetic; single pass.
 *
 * Blob "GZC1" (tools/gen_gaze_compact.py), little-endian:
 *   header 128 B: magic "GZC1", u32 version 1, u32 n_tensors, u32 table_offset, u32 data_offset,
 *                 u32 total_bytes, i32 cfg[16], f32 fcfg[4], reserved
 *   table       : n_tensors x (u32 offset from data_offset, u32 count)
 *   data        : float32, each tensor 16-byte aligned, in the order of tools/gen_gaze_compact.py
 * cfg: d_model, depth, heads, mlp_ratio, eye_d_model, eye_depth, eye_heads, geometric_dim,
 *      face_tokens (98 or 478), stats_mask_bits, parameters; fcfg: eye_gate low / high, feature
 *      clip, layer-norm eps. */
#ifndef GAZEC_H
#define GAZEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GAZEC_MAX_DEPTH 4
#define GAZEC_QBLOCK 32       /* query rows per attention block / tokens per MLP block (workspace size) */
#define GAZEC_MAX_TENSORS (7 + 12 * GAZEC_MAX_DEPTH + 11 + 12 * GAZEC_MAX_DEPTH + 20)

enum { GAZEC_OK = 0, GAZEC_ERR_MAGIC = -1, GAZEC_ERR_CONFIG = -2, GAZEC_ERR_TRUNCATED = -3, GAZEC_ERR_WORKSPACE = -4, GAZEC_ERR_ARGS = -5 };

typedef struct {
    /* configuration (from the blob) */
    int d, depth, heads, mlp, e, edepth, eheads, geo, n_face, stats_mask;
    float gate_lo, gate_hi, clip, eps;
    int n_tensors;
    const float *t[GAZEC_MAX_TENSORS];
    uint32_t count[GAZEC_MAX_TENSORS];
    float stats_mean[4], stats_scale[4], stats_w[4], stats_b;
    /* workspace */
    float *feats;      /* n_face x 7 token features (the eye98 tokens are the last 98 rows' source when n_face = 478) */
    float *feats98;    /* 98 x 7 */
    float *x;          /* (n_face + 2) x d face stream; then (98 + 3) x e eye stream */
    float *h;          /* T x max(d, e)      layer-norm output */
    float *ao;         /* T x max(d, e)      attention output (all heads) */
    float *hidden;     /* GAZEC_QBLOCK x mlp max(d, e): the MLP of one token block */
    float *qh, *kh, *vt, *s, *oh;   /* one head: T x hd (q), T x hd (k), hd x T (v transposed), GAZEC_QBLOCK x T (scores), T x hd (v) */
    float *vec;        /* small scratch (686 x 3) */
} gazec_t;

/* Workspace bytes for this blob (0 on a bad blob). */
size_t gazec_workspace_bytes(const void *blob, size_t blob_len);
/* Validate the blob (it must stay readable: weights are used in place, float32, 4-byte aligned)
 * and carve the workspace. */
int gazec_init(gazec_t *net, const void *blob, size_t blob_len, void *workspace, size_t workspace_len);
/* One frame: cloud (478 x 3 weak3d), context (ray_x, ray_y, iod / focal, 4 subject-statistic
 * medians), validity (478; NULL = all present) -> unit stored-convention gaze, row-major 3 x 3
 * auxiliary head rotation (may be NULL). */
int gazec_run(gazec_t *net, const float *cloud, const float *context, const float *validity, float gaze_out[3], float rotation_out[9]);
uint32_t gazec_mac_count(const gazec_t *net);
/* Optional stage profile: set gazec_clock (e.g. the CPU cycle counter) and the stages' counts
 * accumulate in gazec_prof (features + embeddings, layer norm, qkv, scores, softmax, head copies,
 * values, projection, mlp1, gelu, mlp2, output heads). */
#define GAZEC_PROF_N 12
extern uint32_t gazec_prof[GAZEC_PROF_N];
extern uint32_t (*gazec_clock)(void);
size_t gazec_sizeof(void);

#ifdef __cplusplus
}
#endif
#endif /* GAZEC_H */
