/* Small portable numeric helpers shared by the C driver-monitoring core.
 * Plain C99 + <math.h>; deterministic on the host and on the ESP32-S3. */
#ifndef DMS_MATH_H
#define DMS_MATH_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#define DMS_PI 3.14159265358979323846f
#define DMS_DEG(r) ((r) * (180.0f / DMS_PI))
#define DMS_RAD(d) ((d) * (DMS_PI / 180.0f))

static inline float dms_clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline float dms_maxf(float a, float b) { return a > b ? a : b; }

/* IEEE-754 binary16 <-> binary32 (round to nearest even on encode; subnormals handled). */
/* int <-> float reinterpretation that the compiler inlines.  Xtensa GCC turns a 4-byte
 * memcpy-based cast into a real call inside the attention / weight-decode loops (measured:
 * ~30 cycles per decoded element, the dominant cost of the gaze network on the ESP32-S3);
 * wfr / rfr move a value between the integer and the float register file in one instruction
 * and produce the identical 32-bit pattern. */
static inline float dms_bits_to_f32(uint32_t u)
{
#if defined(__XTENSA__) && defined(__XTENSA_FP__)
    float f;
    __asm__ __volatile__("wfr %0, %1" : "=f"(f) : "a"(u));
    return f;
#else
    union { uint32_t u; float f; } v;
    v.u = u;
    return v.f;
#endif
}

static inline uint32_t dms_f32_to_bits(float f)
{
#if defined(__XTENSA__) && defined(__XTENSA_FP__)
    uint32_t u;
    __asm__ __volatile__("rfr %0, %1" : "=a"(u) : "f"(f));
    return u;
#else
    union { uint32_t u; float f; } v;
    v.f = f;
    return v.u;
#endif
}

static inline float dms_f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = 0;
            while ((mant & 0x400u) == 0) { mant <<= 1; e++; }
            mant &= 0x3ffu;
            bits = sign | ((uint32_t)(113 - e) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return dms_bits_to_f32(bits);
}

static inline uint16_t dms_f32_to_f16(float f)
{
    uint32_t x = dms_f32_to_bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 255u) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    int e = (int)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half = ((uint32_t)e << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) half++;
    return (uint16_t)(sign | half);
}

/* exp(x) with ~1.5e-7 relative error: range reduction to 2^n * e^(f ln2), |f| <= 0.5,
 * degree-6 Taylor on the fraction, the power of two assembled in the exponent field.
 * The ESP32-S3 has no hardware exp; libm expf costs hundreds of cycles per call. */
static inline float dms_expf(float x)
{
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    float t = x * 1.4426950408889634f;
    float n = (float)(int)(t + (t >= 0.0f ? 0.5f : -0.5f));
    float f = (t - n) * 0.6931471805599453f;   /* |f| <= 0.3466 */
    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666666666f + f * (0.041666666666f + f * (0.0083333333333f + f * 0.0013888888889f)))));
    int32_t e = (int32_t)n + 127;
    if (e <= 0) return 0.0f;
    if (e >= 255) e = 254;
    return p * dms_bits_to_f32((uint32_t)e << 23);
}

/* erf(x), Abramowitz & Stegun 7.1.26 (|error| <= 1.5e-7), odd extension. */
static inline float dms_erff(float x)
{
    float s = x < 0.0f ? -1.0f : 1.0f;
    float a = x < 0.0f ? -x : x;
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * dms_expf(-a * a);
    return s * y;
}

/* torch.nn.GELU() (the exact erf form). */
static inline float dms_geluf(float x) { return 0.5f * x * (1.0f + dms_erff(x * 0.7071067811865476f)); }

/* torch.nn.LayerNorm over the last dimension (biased variance, eps inside the sqrt). */
static inline void dms_layernorm(const float *x, int n, const float *w, const float *b, float eps, float *y)
{
    float mean = 0.0f;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; ++i) { float d = x[i] - mean; var += d * d; }
    var /= (float)n;
    float inv = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < n; ++i) y[i] = (x[i] - mean) * inv * w[i] + b[i];
}

static inline float dms_dot(const float *a, const float *b, int n)
{
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

static inline float dms_norm3(const float v[3]) { return sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

/* torch.nn.functional.normalize(v, dim=-1): v / max(||v||, 1e-12). */
static inline void dms_normalize3(const float v[3], float out[3])
{
    float n = dms_norm3(v);
    if (n < 1e-12f) n = 1e-12f;
    out[0] = v[0] / n; out[1] = v[1] / n; out[2] = v[2] / n;
}

/* Stored-convention unit vector -> (yaw, pitch) degrees: yaw = atan2(x, z) (+ image right),
 * pitch = atan2(-y, hypot(x, z)) (+ up).  docs/DESIGN.md section 1. */
static inline void dms_vector_to_angles_deg(const float v[3], float *yaw_deg, float *pitch_deg)
{
    *yaw_deg = DMS_DEG(atan2f(v[0], v[2]));
    *pitch_deg = DMS_DEG(atan2f(-v[1], sqrtf(v[0] * v[0] + v[2] * v[2])));
}

static inline void dms_angles_to_vector(float yaw_deg, float pitch_deg, float v[3])
{
    float y = DMS_RAD(yaw_deg), p = DMS_RAD(pitch_deg);
    v[0] = cosf(p) * sinf(y);
    v[1] = -sinf(p);
    v[2] = cosf(p) * cosf(y);
}

#endif /* DMS_MATH_H */
