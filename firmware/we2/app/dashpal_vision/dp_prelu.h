/*
 * DP_PRELU: int8 PReLU for the Cortex-M55, bit-exact with TFLM's reference int8 PRELU kernel.
 *
 * Reference (Himax SDK TFLM tree, library/inference/tflmtag2412_u55tag2411):
 *   tensorflow/lite/micro/kernels/prelu_common.cc   CalculatePreluParams (QuantizeMultiplier of in/out and in*alpha/out)
 *   tensorflow/lite/kernels/internal/reference/prelu.h   BroadcastPrelu4DSlow<int8_t>
 *   tensorflow/lite/kernels/internal/common.cc      MultiplyByQuantizedMultiplier(int32_t, ...), double-rounding build
 *                                                   (the SDK does not define TFLITE_SINGLE_ROUNDING)
 *   third_party/gemmlowp/fixedpoint/fixedpoint.h    SaturatingRoundingDoublingHighMul, RoundingDivideByPOT
 *
 * Model contract (track T1, tools/models/prelu_rewrite.py --custom): every PRELU of the integer graph becomes the CUSTOM
 * operator "DP_PRELU" with the same inputs (0: x int8, 1: alpha int8, constant) and output (int8), no custom options.
 * Vela leaves unknown custom operators on the CPU, so the TFLM interpreter calls the kernel registered under this name.
 *
 * Two implementations of the same arithmetic:
 *   - plain C (always built; the host unit test proves it bit-exact against TFLM's reference code on random tensors);
 *   - Helium (MVE) intrinsics, built when the compiler targets an MVE core (__ARM_FEATURE_MVE, e.g. -mcpu=cortex-m55).
 *     vqrdmulhq_s32 equals gemmlowp's SaturatingRoundingDoublingHighMul for every input (same nudge, same saturation),
 *     and RoundingDivideByPOT is done with CMSIS-NN's fix-up (subtract 1 from negative values, then vrshlq_s32).
 *     The MVE path cannot run on the host: only its compilation for cortex-m55 is checked there.
 *
 * C99, no allocation, no SDK dependency.
 */
#ifndef DP_PRELU_H
#define DP_PRELU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DP_PRELU_CUSTOM_NAME "DP_PRELU"

typedef struct {
    int32_t input_offset;    /* -input zero point */
    int32_t alpha_offset;    /* -alpha zero point */
    int32_t output_offset;   /* output zero point */
    int32_t output_multiplier_1;
    int32_t output_shift_1;  /* x >= 0 branch: in_scale / out_scale */
    int32_t output_multiplier_2;
    int32_t output_shift_2;  /* x < 0 branch: in_scale * alpha_scale / out_scale */
} dp_prelu_params_t;

/* tflite::QuantizeMultiplier (double-rounding build, no TFLITE_EMULATE_FLOAT). */
void dp_quantize_multiplier(double real_multiplier, int32_t *quantized_multiplier, int32_t *shift);

/* tflite::CalculatePreluParams for int8 tensors. */
void dp_prelu_calc_params(float input_scale, int32_t input_zp, float alpha_scale, int32_t alpha_zp, float output_scale,
                          int32_t output_zp, dp_prelu_params_t *p);

/* tflite::MultiplyByQuantizedMultiplier(int32_t x, ...), double rounding. */
int32_t dp_multiply_by_quantized_multiplier(int32_t x, int32_t quantized_multiplier, int32_t shift);

/* One element, exactly as BroadcastPrelu4DSlow<int8_t>. */
int8_t dp_prelu_one(const dp_prelu_params_t *p, int8_t x, int8_t alpha);

/* Shapes are TFLite shapes extended to 4-D (leading 1s). Output shape = broadcast of input and alpha shapes.
 * Layout helpers: */
typedef struct {
    int32_t dims[4];
} dp_shape4_t;
void dp_shape4_extend(const int32_t *dims, int ndims, dp_shape4_t *out);   /* ndims 0..4 */

/* Generic broadcast PReLU, plain C, any 4-D broadcast (the reference loop, element by element). Returns 0, or -1 if the
 * shapes cannot broadcast to out_shape. */
int dp_prelu_s8_generic(const dp_prelu_params_t *p, const dp_shape4_t *in_shape, const int8_t *in, const dp_shape4_t *alpha_shape,
                        const int8_t *alpha, const dp_shape4_t *out_shape, int8_t *out);

/* Fast layouts (input shape == output shape):
 *   DP_PRELU_PER_CHANNEL : alpha has c elements, broadcast over the n_outer leading positions (alpha shape [1,1,1,c])
 *   DP_PRELU_ELEMENTWISE : alpha has n_outer * c elements, same layout as the input
 *   DP_PRELU_SCALAR      : one alpha value */
enum { DP_PRELU_PER_CHANNEL = 0, DP_PRELU_ELEMENTWISE = 1, DP_PRELU_SCALAR = 2 };

/* Plain-C fast path. */
void dp_prelu_s8_c(const dp_prelu_params_t *p, const int8_t *in, const int8_t *alpha, int8_t *out, int32_t n_outer, int32_t c,
                   int layout);
/* Helium path when built for an MVE core, otherwise the plain-C path. */
void dp_prelu_s8(const dp_prelu_params_t *p, const int8_t *in, const int8_t *alpha, int8_t *out, int32_t n_outer, int32_t c,
                 int layout);
/* 1 if dp_prelu_s8 uses Helium in this build. */
int dp_prelu_has_mve(void);

/* Picks the fast layout for these shapes (DP_PRELU_* and n_outer, c), or returns -1 when only the generic path applies. */
int dp_prelu_pick_layout(const dp_shape4_t *in_shape, const dp_shape4_t *alpha_shape, const dp_shape4_t *out_shape, int32_t *n_outer,
                         int32_t *c);

#ifdef __cplusplus
}
#endif

#endif /* DP_PRELU_H */
