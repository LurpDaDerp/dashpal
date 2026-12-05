/* Internal helpers of the mpgraph library. */
#ifndef MPG_INTERNAL_H
#define MPG_INTERNAL_H

/* MPG_FP_STRICT=1 (implied by MPG_WARP_FILL=1, the WE2's DPV_FAST_CROP build): no floating-point contraction (no fused
 * multiply-add) in mpgraph, as the host twin is built (host/Makefile -ffp-contract=off), so the crop's float border
 * pixels, the warp set-up and the landmark decode round the same on the board as in the twin that made the caches. */
#if ((defined(MPG_FP_STRICT) && MPG_FP_STRICT) || (defined(MPG_WARP_FILL) && MPG_WARP_FILL)) && defined(__GNUC__) && \
    !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

#include <math.h>
#include <stdint.h>

#include "mpgraph.h"
#include "mpg_tables.h"

#define MPG_PI 3.14159265358979323846f

static inline float mpg_tensor_at(const mpg_tensor_t *t, int i)
{
    return t->f ? t->f[i] : t->scale * (float)((int32_t)t->q[i] - t->zero_point);
}

static inline float mpg_sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

/* MediaPipe NormalizeRadians: angle - 2 pi floor((angle + pi) / (2 pi)) */
static inline float mpg_normalize_radians(float a)
{
    return a - 2.0f * MPG_PI * floorf((a - (-MPG_PI)) / (2.0f * MPG_PI));
}

static inline float mpg_nanf(void)
{
    return NAN;
}

/* 3 x 3 row-major helpers */
static inline void mpg_mat3_mul(const float A[9], const float B[9], float C[9])
{
    float T[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) T[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
    for (int i = 0; i < 9; ++i) C[i] = T[i];
}

static inline void mpg_mat3_transpose(const float A[9], float B[9])
{
    float T[9] = {A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]};
    for (int i = 0; i < 9; ++i) B[i] = T[i];
}

static inline float mpg_det3(const float A[9])
{
    return A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
}

/* nearest proper rotation of a 3 x 3 matrix (dms/head.py ortho) */
void mpg_ortho3(const float M[9], float R[9]);

#endif /* MPG_INTERNAL_H */
