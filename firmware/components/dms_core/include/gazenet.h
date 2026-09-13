/* Portable C99 forward pass of the promoted gaze-direct network (DirectGazeNet, arch
 * "twostream", 867,069 parameters): weak3d cloud + 7-wide context + validity -> unit
 * camera-frame gaze (stored convention) + auxiliary head rotation.  Single pass (no
 * mirror TTA).  Weights come from the blob written by tools/gen_firmware_weights.py
 * (float32 or float16 storage; float32 arithmetic); the caller supplies the working
 * memory once and nothing is allocated per frame.  See README.md for the memory plan. */
#ifndef GAZENET_H
#define GAZENET_H

#include <stddef.h>
#include <stdint.h>
#include "gazenet_layout.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Tokens processed per block by the blocked matmuls (a float16 weight row is decoded once
 * per block).  16 on the host; 8 halves the block scratch (~21 KB less) on the MCU. */
/* 1: attention as a key/value-outer, query-block-inner scan (keys and values are streamed once
 * per block of GAZENET_TOKEN_BLOCK query rows instead of once per row; bit-exact with the
 * per-row form: every score is the same dot product in the same order and every output the same
 * j-ordered accumulation).  0: the original per-row scan (a 480-float score buffer). */
#ifndef GAZENET_ATTN_BLOCKED
#define GAZENET_ATTN_BLOCKED 1
#endif
#ifndef GAZENET_TOKEN_BLOCK
#define GAZENET_TOKEN_BLOCK 32   /* rows per weight-row decode (bit-exact for any value); 32 halves the f16 decodes and the flash traffic of 16 */
#endif

typedef enum {
    GAZENET_KV_F32 = 0,   /* exact: keys / values kept as float32 (~530 KB workspace at token block 32) */
    GAZENET_KV_F16 = 1,   /* keys / values stored as IEEE float16 (~407 KB; ~1e-3 deg effect; slow decode) */
    GAZENET_KV_BF16 = 2   /* keys / values stored as bfloat16 (~407 KB; ~5e-3 deg effect; decode = one shift: the MCU choice) */
} gazenet_kv_mode_t;

enum {
    GAZENET_OK = 0,
    GAZENET_ERR_MAGIC = -1,
    GAZENET_ERR_VERSION = -2,
    GAZENET_ERR_DTYPE = -3,
    GAZENET_ERR_TRUNCATED = -4,
    GAZENET_ERR_TENSORS = -5,
    GAZENET_ERR_CONFIG = -6,
    GAZENET_ERR_WORKSPACE = -7,
    GAZENET_ERR_ARGS = -8
};

typedef struct {
    const uint8_t *blob;
    size_t blob_len;
    int f16;                  /* blob dtype */
    int kv_mode;
    const void *tensors[GAZENET_N_TENSORS];
    uint32_t counts[GAZENET_N_TENSORS];
    /* workspace partitions */
    float *x;                 /* face residual stream (480 x 64); the eye stream (101 x 112) reuses it */
    void *kbuf;               /* keys, (480 x 64) float32 or float16 */
    void *vbuf;               /* values */
    float *feats98;           /* the 98 eye-region tokens' 7 features (also the geometric head input) */
    float *pooled;            /* 64 */
    float *hblock;            /* GAZENET_TOKEN_BLOCK x 112 */
    float *qblock;            /* GAZENET_TOKEN_BLOCK x 112 */
    float *hidden;            /* GAZENET_TOKEN_BLOCK x 448 */
    float *rowbuf;            /* 686 (one decoded weight row) */
    float *scores;            /* 480 */
    float *vecs;              /* decoded small vectors (2048 floats) */
    float stats_mean[4];
    float stats_scale[4];
    float stats_mask[4];
    float stats_w[4];
    float stats_b;
} gazenet_t;

/* Bytes of working memory gazenet_init needs for the given key / value storage mode
 * (16-byte aligned base recommended). */
size_t gazenet_workspace_bytes(gazenet_kv_mode_t kv_mode);

/* Validate the blob (magic, version, tensor table, architecture constants) and carve the
 * workspace.  The blob may live in read-only memory (flash mmap); nothing is copied. */
int gazenet_init(gazenet_t *net, const void *blob, size_t blob_len, void *workspace, size_t workspace_len, gazenet_kv_mode_t kv_mode);

/* One frame: cloud (478 x 3 weak3d), context (ray_x, ray_y, iod/focal, 4 subject-statistic
 * medians), validity (478, 1 = present).  Outputs the unit stored-convention gaze and the
 * row-major 3 x 3 head rotation.  Returns GAZENET_OK. */
int gazenet_run(gazenet_t *net, const float *cloud, const float *context, const float *validity, float gaze_out[3], float rotation_out[9]);

/* Multiply-accumulate count of one forward pass (documentation / benchmarking). */
uint32_t gazenet_mac_count(void);

/* sizeof(gazenet_t), for callers that allocate the context opaquely (ctypes tests). */
size_t gazenet_sizeof(void);

#ifdef __cplusplus
}
#endif

#endif /* GAZENET_H */
