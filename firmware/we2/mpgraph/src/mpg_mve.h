/* Helium (MVE) access for the vector warp path.
 *
 * On a Cortex-M55 build (__ARM_FEATURE_MVE) this is <arm_mve.h>. On the host, MPG_MVE_SHIM=1 provides a plain-C model of
 * the few MVE intrinsics the warp uses, with the same names, lane counts and integer semantics (as the Arm MVE intrinsics reference defines them),
 * so the very same vector source is compiled and tested bit for bit against the scalar path on the host. The shim
 * is a test device only: it is never compiled into the firmware.
 */
#ifndef MPG_MVE_H
#define MPG_MVE_H

#include <stdint.h>

#if defined(MPG_NO_MVE) && MPG_NO_MVE
#define MPG_HAVE_MVE 0
#elif defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1)
#include <arm_mve.h>
#define MPG_HAVE_MVE 1
#elif defined(MPG_MVE_SHIM) && MPG_MVE_SHIM
#define MPG_HAVE_MVE 1
#include <math.h>

typedef struct { int32_t v[4]; } int32x4_t;
typedef struct { uint32_t v[4]; } uint32x4_t;
typedef struct { float v[4]; } float32x4_t;
typedef uint16_t mve_pred16_t;   /* 4 predicate bits per 32-bit lane, as in MVE */

#define MPG_SHIM_MAP2(T, name, expr)                                                                                        \
    static inline T name(T a, T b)                                                                                          \
    {                                                                                                                       \
        T r;                                                                                                                \
        for (int i = 0; i < 4; ++i) r.v[i] = (expr);                                                                        \
        return r;                                                                                                           \
    }

static inline int32x4_t vdupq_n_s32(int32_t x)
{
    int32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = x;
    return r;
}
static inline uint32x4_t vdupq_n_u32(uint32_t x)
{
    uint32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = x;
    return r;
}
static inline int32x4_t vld1q_s32(const int32_t *p)
{
    int32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = p[i];
    return r;
}
static inline uint32x4_t vld1q_u32(const uint32_t *p)
{
    uint32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = p[i];
    return r;
}
/* wrapping 32-bit lane arithmetic (computed in unsigned to stay defined in C, as the hardware wraps) */
MPG_SHIM_MAP2(int32x4_t, vaddq_s32, (int32_t)((uint32_t)a.v[i] + (uint32_t)b.v[i]))
MPG_SHIM_MAP2(int32x4_t, vsubq_s32, (int32_t)((uint32_t)a.v[i] - (uint32_t)b.v[i]))
MPG_SHIM_MAP2(int32x4_t, vmulq_s32, (int32_t)((uint32_t)a.v[i] * (uint32_t)b.v[i]))
MPG_SHIM_MAP2(int32x4_t, vandq_s32, a.v[i] & b.v[i])
MPG_SHIM_MAP2(int32x4_t, vmaxq_s32, a.v[i] > b.v[i] ? a.v[i] : b.v[i])
MPG_SHIM_MAP2(int32x4_t, vminq_s32, a.v[i] < b.v[i] ? a.v[i] : b.v[i])
MPG_SHIM_MAP2(uint32x4_t, vaddq_u32, a.v[i] + b.v[i])

static inline int32x4_t vaddq_n_s32(int32x4_t a, int32_t b)
{
    return vaddq_s32(a, vdupq_n_s32(b));
}
static inline uint32x4_t vaddq_n_u32(uint32x4_t a, uint32_t b)
{
    return vaddq_u32(a, vdupq_n_u32(b));
}
static inline int32x4_t vmulq_n_s32(int32x4_t a, int32_t b)
{
    return vmulq_s32(a, vdupq_n_s32(b));
}
/* a + b * c (MVE has the vector-by-scalar form only) */
static inline int32x4_t vmlaq_n_s32(int32x4_t a, int32x4_t b, int32_t c)
{
    return vaddq_s32(a, vmulq_n_s32(b, c));
}
/* arithmetic shifts by an immediate; VRSHR rounds: (a + 2^(n-1)) >> n without intermediate overflow */
static inline int32x4_t vshrq_n_s32(int32x4_t a, int n)
{
    int32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = (int32_t)((int64_t)a.v[i] >> n);
    return r;
}
static inline int32x4_t vshlq_n_s32(int32x4_t a, int n)
{
    int32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = (int32_t)((uint32_t)a.v[i] << n);
    return r;
}
static inline int32x4_t vrshrq_n_s32(int32x4_t a, int n)
{
    int32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = (int32_t)(((int64_t)a.v[i] + ((int64_t)1 << (n - 1))) >> n);
    return r;
}
static inline int32x4_t vreinterpretq_s32_u32(uint32x4_t a)
{
    int32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = (int32_t)a.v[i];
    return r;
}
static inline uint32x4_t vreinterpretq_u32_s32(int32x4_t a)
{
    uint32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = (uint32_t)a.v[i];
    return r;
}
/* VCMP HI (unsigned a > b): the 4 predicate bits of each true lane are set */
static inline mve_pred16_t vcmphiq_u32(uint32x4_t a, uint32x4_t b)
{
    mve_pred16_t p = 0;
    for (int i = 0; i < 4; ++i)
        if (a.v[i] > b.v[i]) p = (mve_pred16_t)(p | (0xFu << (4 * i)));
    return p;
}
/* predicated add of a scalar: lanes with the predicate get a + b, the others take inactive */
static inline int32x4_t vaddq_m_n_s32(int32x4_t inactive, int32x4_t a, int32_t b, mve_pred16_t p)
{
    int32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = ((p >> (4 * i)) & 1) ? (int32_t)((uint32_t)a.v[i] + (uint32_t)b) : inactive.v[i];
    return r;
}
/* across-lane min / max with a scalar start value */
static inline int32_t vminvq_s32(int32_t a, int32x4_t b)
{
    for (int i = 0; i < 4; ++i) a = b.v[i] < a ? b.v[i] : a;
    return a;
}
static inline int32_t vmaxvq_s32(int32_t a, int32x4_t b)
{
    for (int i = 0; i < 4; ++i) a = b.v[i] > a ? b.v[i] : a;
    return a;
}
/* gathers (byte offsets) and scatters */
static inline uint32x4_t vldrbq_gather_offset_u32(const uint8_t *base, uint32x4_t off)
{
    uint32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = base[off.v[i]];
    return r;
}
static inline int32x4_t vldrbq_gather_offset_s32(const int8_t *base, uint32x4_t off)
{
    int32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = base[off.v[i]];
    return r;
}
static inline float32x4_t vldrwq_gather_shifted_offset_f32(const float *base, uint32x4_t off)
{
    float32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = base[off.v[i]];
    return r;
}
static inline void vstrbq_scatter_offset_s32(int8_t *base, uint32x4_t off, int32x4_t val)
{
    for (int i = 0; i < 4; ++i) base[off.v[i]] = (int8_t)val.v[i];
}
static inline void vstrwq_scatter_shifted_offset_f32(float *base, uint32x4_t off, float32x4_t val)
{
    for (int i = 0; i < 4; ++i) base[off.v[i]] = val.v[i];
}
/* float lanes and lane predicates (the replicate-border edge groups, MPG_WARP_FILL) */
static inline float32x4_t vcvtq_f32_s32(int32x4_t a)
{
    float32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = (float)a.v[i];
    return r;
}
static inline float32x4_t vdupq_n_f32(float x)
{
    float32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = x;
    return r;
}
static inline float32x4_t vmulq_n_f32(float32x4_t a, float b)
{
    float32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] * b;
    return r;
}
MPG_SHIM_MAP2(float32x4_t, vaddq_f32, a.v[i] + b.v[i])
MPG_SHIM_MAP2(float32x4_t, vsubq_f32, a.v[i] - b.v[i])
MPG_SHIM_MAP2(float32x4_t, vmaxnmq_f32, fmaxf(a.v[i], b.v[i]))
MPG_SHIM_MAP2(float32x4_t, vminnmq_f32, fminf(a.v[i], b.v[i]))
/* VCVTN: round to nearest, ties to even (lrintf in the default rounding mode) */
static inline int32x4_t vcvtnq_s32_f32(float32x4_t a)
{
    int32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = (int32_t)lrintf(a.v[i]);
    return r;
}
static inline mve_pred16_t vcmpgeq_n_s32(int32x4_t a, int32_t b)
{
    mve_pred16_t p = 0;
    for (int i = 0; i < 4; ++i)
        if (a.v[i] >= b) p = (mve_pred16_t)(p | (0xFu << (4 * i)));
    return p;
}
static inline mve_pred16_t vcmpltq_n_s32(int32x4_t a, int32_t b)
{
    mve_pred16_t p = 0;
    for (int i = 0; i < 4; ++i)
        if (a.v[i] < b) p = (mve_pred16_t)(p | (0xFu << (4 * i)));
    return p;
}
MPG_SHIM_MAP2(int32x4_t, vorrq_s32, a.v[i] | b.v[i])
#define vgetq_lane_s32(a, n) ((a).v[(n)])
/* VPSEL: lanes with the predicate from a, the others from b */
static inline int32x4_t vpselq_s32(int32x4_t a, int32x4_t b, mve_pred16_t p)
{
    int32x4_t r;
    for (int i = 0; i < 4; ++i) r.v[i] = ((p >> (4 * i)) & 1) ? a.v[i] : b.v[i];
    return r;
}
#undef MPG_SHIM_MAP2
#else
#define MPG_HAVE_MVE 0
#endif

#endif /* MPG_MVE_H */
