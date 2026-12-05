/*
 * DP_PRELU kernel: see dp_prelu.h for the reference it reproduces and the model contract.
 *
 * Three ways to compute the same numbers:
 *   direct, plain C   one element at a time, the reference formula (dp_prelu_one);
 *   direct, Helium    4 int32 lanes per step (built only for an MVE core);
 *   table             per-channel lookup tables built with dp_prelu_one: one 128-entry table of the x >= 0 branch shared by
 *                     all channels (it does not depend on alpha) and one 128-entry table of the x < 0 branch per channel.
 *                     Exact by construction. It wins on large feature maps with few channels (the 128 x 128 x 16 layers),
 *                     the direct path on small maps with many channels; dp_prelu_s8 picks the cheaper one per call from
 *                     an operation-count estimate (cycle figures are estimates, nothing ran on the M55 yet).
 */
#include "dp_prelu.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1)
#include <arm_mve.h>
#define DP_PRELU_MVE 1
#else
#define DP_PRELU_MVE 0
#endif

/* ---------------------------------------------------------------- reference arithmetic (TFLM, double rounding) ---- */
void dp_quantize_multiplier(double real_multiplier, int32_t *quantized_multiplier, int32_t *shift)
{
    int sh = 0;
    double q;
    int64_t q_fixed;
    if (real_multiplier == 0.) {
        *quantized_multiplier = 0;
        *shift = 0;
        return;
    }
    q = frexp(real_multiplier, &sh);
    q_fixed = (int64_t)round(q * (double)(1LL << 31));   /* TfLiteRound = std::round: half away from zero */
    if (q_fixed == (1LL << 31)) {
        q_fixed /= 2;
        ++sh;
    }
    if (sh < -31) {
        sh = 0;
        q_fixed = 0;
    }
    *quantized_multiplier = (int32_t)q_fixed;
    *shift = sh;
}

void dp_prelu_calc_params(float input_scale, int32_t input_zp, float alpha_scale, int32_t alpha_zp, float output_scale,
                          int32_t output_zp, dp_prelu_params_t *p)
{
    const double m1 = (double)input_scale / (double)output_scale;
    const double m2 = (double)input_scale * (double)alpha_scale / (double)output_scale;
    dp_quantize_multiplier(m1, &p->output_multiplier_1, &p->output_shift_1);
    dp_quantize_multiplier(m2, &p->output_multiplier_2, &p->output_shift_2);
    p->input_offset = -input_zp;
    p->alpha_offset = -alpha_zp;
    p->output_offset = output_zp;
}

/* gemmlowp::SaturatingRoundingDoublingHighMul(int32, int32) */
static int32_t srdhm(int32_t a, int32_t b)
{
    const int overflow = (a == b) && (a == INT32_MIN);
    const int64_t ab = (int64_t)a * (int64_t)b;
    const int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
    const int32_t hi = (int32_t)((ab + nudge) / (1LL << 31));   /* C division truncates toward zero, as in gemmlowp */
    return overflow ? INT32_MAX : hi;
}

/* gemmlowp::RoundingDivideByPOT(int32, exponent 0..31) */
static int32_t rdbpot(int32_t x, int32_t exponent)
{
    const int32_t mask = (int32_t)((1LL << exponent) - 1);
    const int32_t remainder = x & mask;
    const int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

int32_t dp_multiply_by_quantized_multiplier(int32_t x, int32_t quantized_multiplier, int32_t shift)
{
    const int32_t left_shift = shift > 0 ? shift : 0;
    const int32_t right_shift = shift > 0 ? 0 : -shift;
    /* TFLM writes x * (1 << left_shift) in int; the product wraps on overflow there, so wrap here too (defined in C) */
    const int32_t xs = (int32_t)((uint32_t)x * ((uint32_t)1 << left_shift));
    return rdbpot(srdhm(xs, quantized_multiplier), right_shift);
}

int8_t dp_prelu_one(const dp_prelu_params_t *p, int8_t x, int8_t alpha)
{
    const int32_t input_value = p->input_offset + x;
    int32_t output_value;
    if (input_value >= 0) {
        output_value = dp_multiply_by_quantized_multiplier(input_value, p->output_multiplier_1, p->output_shift_1);
    } else {
        const int32_t alpha_value = p->alpha_offset + alpha;
        output_value = dp_multiply_by_quantized_multiplier(input_value * alpha_value, p->output_multiplier_2, p->output_shift_2);
    }
    output_value += p->output_offset;
    if (output_value < -128) output_value = -128;
    if (output_value > 127) output_value = 127;
    return (int8_t)output_value;
}

/* ---------------------------------------------------------------- shapes ----------------------------------------- */
void dp_shape4_extend(const int32_t *dims, int ndims, dp_shape4_t *out)
{
    int i, pad;
    if (ndims < 0) ndims = 0;
    if (ndims > 4) ndims = 4;
    pad = 4 - ndims;
    for (i = 0; i < 4; ++i) out->dims[i] = i < pad ? 1 : dims[i - pad];
}

int dp_prelu_s8_generic(const dp_prelu_params_t *p, const dp_shape4_t *in_shape, const int8_t *in, const dp_shape4_t *alpha_shape,
                        const int8_t *alpha, const dp_shape4_t *out_shape, int8_t *out)
{
    int32_t si[4], sa[4], ci = 1, ca = 1, d, b, y, x, c;
    for (d = 3; d >= 0; --d) {
        const int32_t od = out_shape->dims[d];
        if (in_shape->dims[d] != od && in_shape->dims[d] != 1) return -1;
        if (alpha_shape->dims[d] != od && alpha_shape->dims[d] != 1) return -1;
        si[d] = in_shape->dims[d] == 1 ? 0 : ci;
        sa[d] = alpha_shape->dims[d] == 1 ? 0 : ca;
        ci *= in_shape->dims[d];
        ca *= alpha_shape->dims[d];
    }
    for (b = 0; b < out_shape->dims[0]; ++b)
        for (y = 0; y < out_shape->dims[1]; ++y)
            for (x = 0; x < out_shape->dims[2]; ++x)
                for (c = 0; c < out_shape->dims[3]; ++c) {
                    const int32_t o = ((b * out_shape->dims[1] + y) * out_shape->dims[2] + x) * out_shape->dims[3] + c;
                    const int32_t ii = b * si[0] + y * si[1] + x * si[2] + c * si[3];
                    const int32_t ia = b * sa[0] + y * sa[1] + x * sa[2] + c * sa[3];
                    out[o] = dp_prelu_one(p, in[ii], alpha[ia]);
                }
    return 0;
}

int dp_prelu_pick_layout(const dp_shape4_t *in_shape, const dp_shape4_t *alpha_shape, const dp_shape4_t *out_shape, int32_t *n_outer,
                         int32_t *c)
{
    int d;
    int32_t na = 1;
    for (d = 0; d < 4; ++d) {
        if (in_shape->dims[d] != out_shape->dims[d]) return -1;
        na *= alpha_shape->dims[d];
    }
    *c = out_shape->dims[3];
    *n_outer = out_shape->dims[0] * out_shape->dims[1] * out_shape->dims[2];
    if (na == 1) return DP_PRELU_SCALAR;
    if (alpha_shape->dims[0] == 1 && alpha_shape->dims[1] == 1 && alpha_shape->dims[2] == 1 && alpha_shape->dims[3] == *c)
        return DP_PRELU_PER_CHANNEL;
    for (d = 0; d < 4; ++d)
        if (alpha_shape->dims[d] != out_shape->dims[d]) return -1;
    return DP_PRELU_ELEMENTWISE;
}

/* ---------------------------------------------------------------- plain-C direct path ---------------------------- */
void dp_prelu_s8_c(const dp_prelu_params_t *p, const int8_t *in, const int8_t *alpha, int8_t *out, int32_t n_outer, int32_t c,
                   int layout)
{
    int32_t o, i;
    for (o = 0; o < n_outer; ++o) {
        const int8_t *ip = in + (size_t)o * (size_t)c;
        int8_t *op = out + (size_t)o * (size_t)c;
        const int8_t *ap = layout == DP_PRELU_ELEMENTWISE ? alpha + (size_t)o * (size_t)c : alpha;
        for (i = 0; i < c; ++i) op[i] = dp_prelu_one(p, ip[i], layout == DP_PRELU_SCALAR ? ap[0] : ap[i]);
    }
}

/* ---------------------------------------------------------------- table path ------------------------------------- */
/* 128 + 128 * DP_PRELU_LUT_MAX_C bytes; one static table (kernels run one at a time). On the WE2 it sits in .bss, which the
 * application's linker script places in DTCM (single-cycle random access). */
#define DP_PRELU_LUT_MAX_C 256
static int8_t g_lut_pos[128];
static int8_t g_lut_neg[128 * DP_PRELU_LUT_MAX_C];

static void prelu_s8_table(const dp_prelu_params_t *p, const int8_t *in, const int8_t *alpha, int8_t *out, int32_t n_outer, int32_t c)
{
    int32_t o, i, v;
    /* x >= 0 branch: input_value = x - zp_in >= 0, which only depends on x. Index by x + 128 (x in -128..127). The tables
     * are filled for every x so the lookup needs no knowledge of where the branch switches. */
    for (v = 0; v < 128; ++v) g_lut_pos[v] = dp_prelu_one(p, (int8_t)v, 0);
    for (i = 0; i < c; ++i)
        for (v = 0; v < 128; ++v) g_lut_neg[i * 128 + v] = dp_prelu_one(p, (int8_t)(v - 128), alpha[i]);
    /* dp_prelu_one picks its branch from input_value = x - zp_in, not from the sign of x, so every entry is exact for its x.
     * The shared x >= 0 table is only alpha-free when x - zp_in >= 0 for all x >= 0, i.e. zp_in <= 0; callers check that
     * with table_pos_shared_ok and use the direct path otherwise. */
    for (o = 0; o < n_outer; ++o) {
        const int8_t *ip = in + (size_t)o * (size_t)c;
        int8_t *op = out + (size_t)o * (size_t)c;
        for (i = 0; i < c; ++i) {
            const int32_t x = ip[i];
            op[i] = x >= 0 ? g_lut_pos[x] : g_lut_neg[i * 128 + (x + 128)];
        }
    }
}

/* Is the shared positive table valid for these params? Every x in 0..127 must take the alpha-free branch. */
static int table_pos_shared_ok(const dp_prelu_params_t *p)
{
    return p->input_offset >= 0;   /* input_value = x + input_offset >= 0 for every x >= 0 */
}

/* ---------------------------------------------------------------- Helium direct path ----------------------------- */
#if DP_PRELU_MVE
static inline int32x4_t mbqm_mve(int32x4_t x, int32_t qm, int32_t shift)
{
    const int32_t left = shift > 0 ? shift : 0;
    const int32_t right = shift > 0 ? 0 : -shift;
    int32x4_t r;
    int32x4_t sh, fixup;
    x = vshlq_s32(x, vdupq_n_s32(left));                 /* x * (1 << left), wraps like the C code */
    r = vqrdmulhq_n_s32(x, qm);                          /* == gemmlowp SaturatingRoundingDoublingHighMul */
    sh = vdupq_n_s32(-right);
    fixup = vshrq_n_s32(vandq_s32(r, sh), 31);           /* -1 for negative r when right > 0 (CMSIS-NN) */
    return vrshlq_s32(vqaddq_s32(r, fixup), sh);         /* == gemmlowp RoundingDivideByPOT */
}

static void prelu_s8_mve(const dp_prelu_params_t *p, const int8_t *in, const int8_t *alpha, int8_t *out, int32_t n_outer, int32_t c,
                         int layout)
{
    const int32x4_t lo = vdupq_n_s32(-128), hi = vdupq_n_s32(127);
    int32_t o, i;
    if (layout == DP_PRELU_ELEMENTWISE || layout == DP_PRELU_SCALAR) {
        /* flatten: one long row */
        const int32_t n = n_outer * c;
        const int32x4_t a_s = vdupq_n_s32((int32_t)alpha[0] + p->alpha_offset);
        for (i = 0; i < n; i += 4) {
            const mve_pred16_t pr = vctp32q((uint32_t)(n - i));
            int32x4_t x = vaddq_n_s32(vldrbq_z_s32(in + i, pr), p->input_offset);
            int32x4_t a = layout == DP_PRELU_SCALAR ? a_s : vaddq_n_s32(vldrbq_z_s32(alpha + i, pr), p->alpha_offset);
            int32x4_t pos = mbqm_mve(x, p->output_multiplier_1, p->output_shift_1);
            int32x4_t neg = mbqm_mve(vmulq_s32(x, a), p->output_multiplier_2, p->output_shift_2);
            int32x4_t r = vpselq_s32(pos, neg, vcmpgeq_n_s32(x, 0));
            r = vminq_s32(vmaxq_s32(vaddq_n_s32(r, p->output_offset), lo), hi);
            vstrbq_p_s32(out + i, r, pr);
        }
        return;
    }
    for (o = 0; o < n_outer; ++o) {
        const int8_t *ip = in + (size_t)o * (size_t)c;
        int8_t *op = out + (size_t)o * (size_t)c;
        for (i = 0; i < c; i += 4) {
            const mve_pred16_t pr = vctp32q((uint32_t)(c - i));
            int32x4_t x = vaddq_n_s32(vldrbq_z_s32(ip + i, pr), p->input_offset);
            int32x4_t a = vaddq_n_s32(vldrbq_z_s32(alpha + i, pr), p->alpha_offset);
            int32x4_t pos = mbqm_mve(x, p->output_multiplier_1, p->output_shift_1);
            int32x4_t neg = mbqm_mve(vmulq_s32(x, a), p->output_multiplier_2, p->output_shift_2);
            int32x4_t r = vpselq_s32(pos, neg, vcmpgeq_n_s32(x, 0));
            r = vminq_s32(vmaxq_s32(vaddq_n_s32(r, p->output_offset), lo), hi);
            vstrbq_p_s32(op + i, r, pr);
        }
    }
}
#endif

int dp_prelu_has_mve(void)
{
    return DP_PRELU_MVE;
}

/* Operation-count estimates (cycles per element / per table entry; estimates, to be replaced by board measurements). */
#define DP_COST_TABLE_ENTRY 30
#define DP_COST_TABLE_LOOKUP 4
#if DP_PRELU_MVE
#define DP_COST_DIRECT 10
#else
#define DP_COST_DIRECT 30
#endif

void dp_prelu_s8(const dp_prelu_params_t *p, const int8_t *in, const int8_t *alpha, int8_t *out, int32_t n_outer, int32_t c,
                 int layout)
{
    const int64_t n = (int64_t)n_outer * (int64_t)c;
    if (layout != DP_PRELU_ELEMENTWISE && table_pos_shared_ok(p)) {
        const int32_t cc = layout == DP_PRELU_SCALAR ? 1 : c;
        if (cc <= DP_PRELU_LUT_MAX_C) {
            const int64_t cost_table = (int64_t)DP_COST_TABLE_ENTRY * (128 + 128 * (int64_t)cc) + DP_COST_TABLE_LOOKUP * n;
            const int64_t cost_direct = DP_COST_DIRECT * n;
            if (cost_table < cost_direct) {
                if (layout == DP_PRELU_SCALAR)
                    prelu_s8_table(p, in, alpha, out, (int32_t)n, 1);   /* scalar alpha = one channel */
                else
                    prelu_s8_table(p, in, alpha, out, n_outer, c);
                return;
            }
        }
    }
#if DP_PRELU_MVE
    prelu_s8_mve(p, in, alpha, out, n_outer, c, layout);
#else
    dp_prelu_s8_c(p, in, alpha, out, n_outer, c, layout);
#endif
}

/* Test hook: force the table path (used by the host unit test to check it on every shape). */
void dp_prelu_s8_table_for_test(const dp_prelu_params_t *p, const int8_t *in, const int8_t *alpha, int8_t *out, int32_t n_outer,
                                int32_t c, int layout);
void dp_prelu_s8_table_for_test(const dp_prelu_params_t *p, const int8_t *in, const int8_t *alpha, int8_t *out, int32_t n_outer,
                                int32_t c, int layout)
{
    if (layout == DP_PRELU_SCALAR && table_pos_shared_ok(p)) {
        prelu_s8_table(p, in, alpha, out, n_outer * c, 1);
        return;
    }
    if (layout != DP_PRELU_PER_CHANNEL || !table_pos_shared_ok(p) || c > DP_PRELU_LUT_MAX_C) {
        dp_prelu_s8_c(p, in, alpha, out, n_outer, c, layout);
        return;
    }
    prelu_s8_table(p, in, alpha, out, n_outer, c);
}
