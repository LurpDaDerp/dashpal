/*
 * DMS patch: drivers of the driver monitor's int8 kernels for ESP32-S3 (esp_nn_dms.h).  Each checks
 * that its kernel computes exactly what esp-nn's kernel for the layer computes and declines otherwise
 * (the caller then runs esp-nn's kernel):
 *  - the accumulator is the same integer (bias + sum((x + input_offset) * w)), with no int32 overflow
 *    and none of esp-nn's saturating adds reached: |bias| <= 2^28 and every requantization shift in
 *    [-16, 0] (a right shift: multipliers below 1, as every layer of the dashcam's models has; the
 *    pointwise kernel [-16, -1]);
 *  - it is requantized with TFLite's rounding (tools/gen_esp_nn_dms_pw.py, esp_nn_dms_dw_esp32s3.S);
 *  - the activation is the whole int8 range (ReLU into zero point -128, or none): one clamps.
 */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <esp_nn_defs.h>
#include <esp_nn_dms.h>

#include "../common/esp_nn_filter_sum_esp32s3.h"

volatile int esp_nn_dms_mode = 1;
volatile uint32_t esp_nn_dms_hits[2];

/* ---- pointwise (1x1) convolution: esp_nn_dms_pw_esp32s3.S (tools/gen_esp_nn_dms_pw.py) ---- */
typedef struct {
    const int8_t *in;
    const int8_t *w;
    int8_t *out;
    const int32_t *qp;
    int32_t P, OC;
} dms_pw_args_t;

typedef void (*dms_pw_kernel_t)(const dms_pw_args_t *a);
extern void esp_nn_dms_pw_k1_esp32s3(const dms_pw_args_t *a);
extern void esp_nn_dms_pw_k2_esp32s3(const dms_pw_args_t *a);
extern void esp_nn_dms_pw_k3_esp32s3(const dms_pw_args_t *a);
extern void esp_nn_dms_pw_k4_esp32s3(const dms_pw_args_t *a);
extern void esp_nn_dms_pw_k5_esp32s3(const dms_pw_args_t *a);
extern void esp_nn_dms_pw_k6_esp32s3(const dms_pw_args_t *a);
extern void esp_nn_dms_pw_k7_esp32s3(const dms_pw_args_t *a);
extern void esp_nn_dms_pw_k8_esp32s3(const dms_pw_args_t *a);
extern void esp_nn_dms_pw_k9_esp32s3(const dms_pw_args_t *a);
extern void esp_nn_dms_pw_k10_esp32s3(const dms_pw_args_t *a);
static const dms_pw_kernel_t s_pw_kernels[10] = {esp_nn_dms_pw_k1_esp32s3, esp_nn_dms_pw_k2_esp32s3, esp_nn_dms_pw_k3_esp32s3,
                                                 esp_nn_dms_pw_k4_esp32s3, esp_nn_dms_pw_k5_esp32s3, esp_nn_dms_pw_k6_esp32s3,
                                                 esp_nn_dms_pw_k7_esp32s3, esp_nn_dms_pw_k8_esp32s3, esp_nn_dms_pw_k9_esp32s3,
                                                 esp_nn_dms_pw_k10_esp32s3};

#define DMS_QP_WORDS 8   /* per output channel: the kernels' constants (pointwise / depthwise layouts below) */
#define DMS_BIAS_MAX (1 << 28)
#define DMS_SHIFT_MIN (-16)
#define DMS_PW_TILE_BYTES 8192
#define DMS_PW_KMAX 10
#define DMS_PW_KHELD 6   /* above: the kernel streams weight chunks with aligned loads (the rows are copied when needed) */

/* a channel's requantization shift, bias and multiplier are inside the kernels' exact domain */
static bool dms_quant_ok(int32_t s, int32_t b, int32_t m, int32_t shift_max)
{
    return s <= shift_max && s >= DMS_SHIFT_MIN && b <= DMS_BIAS_MAX && b >= -DMS_BIAS_MAX && m >= 0;
}

int esp_nn_dms_pw_scratch_size(const data_dims_t *input_dims, const data_dims_t *filter_dims, const data_dims_t *output_dims,
                               const conv_params_t *conv_params)
{
    (void)filter_dims;
    (void)conv_params;
    const int C = input_dims->channels, OC = output_dims->channels;
    const int copy = (C >> 4) > DMS_PW_KHELD ? OC * C : 0;   /* an off-grid weight tensor's aligned copy */
    return OC * DMS_QP_WORDS * 4 + copy + 48;
}

/* true: done (out written) */
bool esp_nn_dms_pw_conv_s8(const data_dims_t *input_dims, const int8_t *input, const data_dims_t *filter_dims, const int8_t *filter_data,
                           const int32_t *bias, const data_dims_t *output_dims, int8_t *out_data, const conv_params_t *conv_params,
                           const quant_data_t *quant_data, void *scratch, int scratch_size)
{
    const int C = input_dims->channels, OC = output_dims->channels, K = C >> 4;
    const int P = input_dims->width * input_dims->height;
    if (!esp_nn_dms_mode || filter_dims->width != 1 || filter_dims->height != 1 || filter_dims->channels != C ||
        conv_params->stride.width != 1 || conv_params->stride.height != 1 || conv_params->padding.width != 0 ||
        conv_params->padding.height != 0 || output_dims->width != input_dims->width || output_dims->height != input_dims->height ||
        (C & 15) || K < 1 || K > DMS_PW_KMAX || P < 1 || OC < 1 || ((uintptr_t)input & 15) || !scratch ||
        conv_params->activation.min != -128 || conv_params->activation.max != 127 ||
        scratch_size < esp_nn_dms_pw_scratch_size(input_dims, filter_dims, output_dims, conv_params)) {
        return false;
    }
    /* per output channel {corr (int64: ACCX's start), M, e, h'}: a right shift of 1-16 (h' holds 2^(e-1)) */
    int32_t *qp = (int32_t *)(((uintptr_t)scratch + 15) & ~(uintptr_t)15);
    for (int c = 0; c < OC; c++) {
        const int32_t s = quant_data->shift[c], b = bias ? bias[c] : 0;
        if (!dms_quant_ok(s, b, quant_data->mult[c], -1)) {
            return false;
        }
        const int32_t e = -s;
        const int32_t corr = b + conv_params->in_offset * esp_nn_filter_sum_s8_esp32s3(filter_data + c * C, C);
        int32_t *q = qp + c * DMS_QP_WORDS;
        q[0] = corr;
        q[1] = corr < 0 ? -1 : 0;
        q[2] = quant_data->mult[c];
        q[3] = e;
        q[4] = (1 << (e - 1)) + conv_params->out_offset * (1 << e);
    }
    const int8_t *w = filter_data;
    if (K > DMS_PW_KHELD && ((uintptr_t)filter_data & 15)) {
        int8_t *copy = (int8_t *)(qp + OC * DMS_QP_WORDS);
        memcpy(copy, filter_data, OC * C);
        w = copy;
    }
    /* the kernel streams every position past each output channel: tiles of ~8 KB of input stay in the
     * data cache across the channels when the tensor is in PSRAM */
    int tile = DMS_PW_TILE_BYTES / C;
    if (tile < 16) {
        tile = 16;
    }
    for (int p0 = 0; p0 < P; p0 += tile) {
        const int n = P - p0 < tile ? P - p0 : tile;
        const dms_pw_args_t a = {input + p0 * C, w, out_data + p0 * OC, qp, n, OC};
        s_pw_kernels[K - 1](&a);
    }
    esp_nn_dms_hits[0]++;
    return true;
}

/* ---- 3 x 3 depthwise convolution: esp_nn_dms_dw_esp32s3.S, one output row a call ----
 * The input rows go through a ring of three padded rows (the border holds -input_offset, as esp-nn's
 * padded copy does; rows above / below the input use one row of padding): a few KB of scratch where
 * esp-nn pads the whole input (up to 40 KB). */
typedef struct {
    const int8_t *row0, *row1, *row2;
    const int8_t *w;
    const int32_t *qp;
    int8_t *out;
    int32_t OW, C, stride;
    uint8_t *buf;
} dms_dw_args_t;

extern void esp_nn_dms_dw3x3_row_esp32s3(const dms_dw_args_t *a);
extern void esp_nn_depthwise_conv_s8_ansi(const data_dims_t *input_dims, const int8_t *input_data, const data_dims_t *filter_dims,
                                          const int8_t *filter_data, const int32_t *bias, const data_dims_t *output_dims,
                                          int8_t *out_data, const dw_conv_params_t *conv_params, const quant_data_t *quant_data);

volatile int esp_nn_dms_reserve_old;

static int dms_dw_pad_right(const data_dims_t *in, const data_dims_t *out, const dw_conv_params_t *p)
{
    const int r = (out->width - 1) * p->stride.width + 3 - p->padding.width - in->width;
    return r > 0 ? r : 0;
}

static int dms_dw_pad_bottom(const data_dims_t *in, const data_dims_t *out, const dw_conv_params_t *p)
{
    const int r = (out->height - 1) * p->stride.height + 3 - p->padding.height - in->height;
    return r > 0 ? r : 0;
}

/* the layers the DMS depthwise kernel covers: decided on the shapes alone, so the scratch size (asked
 * for at Prepare) and the kernel (at Eval) always agree */
static bool dms_dw_shape_ok(const data_dims_t *in, const data_dims_t *f, const data_dims_t *out, const dw_conv_params_t *p)
{
    const int s = p->stride.width;
    return p->ch_mult == 1 && f->width == 3 && f->height == 3 && f->channels == in->channels && out->channels == in->channels &&
           (in->channels & 15) == 0 && in->channels >= 16 && in->channels <= 1024 && p->stride.height == s && (s == 1 || s == 2) &&
           in->width >= 1 && in->height >= 1 && out->width >= 1 && out->height >= 1 && p->padding.width >= 0 && p->padding.width <= 2 &&
           p->padding.height >= 0 && p->padding.height <= 2 && dms_dw_pad_right(in, out, p) <= 2 && dms_dw_pad_bottom(in, out, p) <= 2;
}

int esp_nn_dms_dw_scratch_size(const data_dims_t *in, const data_dims_t *f, const data_dims_t *out, const dw_conv_params_t *p)
{
    if (!dms_dw_shape_ok(in, f, out, p)) {
        return 0;
    }
    const int C = in->channels;
    const int PW = in->width + p->padding.width + dms_dw_pad_right(in, out, p);
    return C * DMS_QP_WORDS * 4 + 9 * C + 4 * PW * C + 256 + 32;
}

/* true: done (out written) */
bool esp_nn_dms_dw_conv_s8(const data_dims_t *in, const int8_t *input, const data_dims_t *f, const int8_t *filter_data, const int32_t *bias,
                           const data_dims_t *out, int8_t *out_data, const dw_conv_params_t *p, const quant_data_t *q, void *scratch,
                           int scratch_size)
{
    if (!esp_nn_dms_mode || !dms_dw_shape_ok(in, f, out, p) || !scratch || scratch_size < esp_nn_dms_dw_scratch_size(in, f, out, p)) {
        return false;
    }
    const int C = in->channels, W = in->width, H = in->height, OW = out->width, OH = out->height, s = p->stride.width;
    const int pad_l = p->padding.width, pad_t = p->padding.height, pad_r = dms_dw_pad_right(in, out, p);
    const int PW = W + pad_l + pad_r, row_bytes = PW * C;
    int32_t *qp = (int32_t *)(((uintptr_t)scratch + 15) & ~(uintptr_t)15);
    int8_t *w = (int8_t *)(qp + C * DMS_QP_WORDS);
    int8_t *rows = w + 9 * C;   /* 3 ring slots and the padding row, then buf */
    int8_t *pad_row = rows + 3 * row_bytes;
    uint8_t *buf = (uint8_t *)(pad_row + row_bytes);
    int32_t *sums = (int32_t *)rows;   /* before the rows are filled */
    for (int c = 0; c < C; c++) {
        int32_t sw = 0;
        for (int t = 0; t < 9; t++) {
            sw += filter_data[t * C + c];
        }
        sums[c] = sw;
    }
    bool in_domain = p->activation.min == -128 && p->activation.max == 127;
    for (int c = 0; c < C && in_domain; c++) {
        const int32_t s = q->shift[c], b = bias ? bias[c] : 0;
        if (!dms_quant_ok(s, b, q->mult[c], 0)) {
            in_domain = false;
            break;
        }
        /* {corr, M, e, h', emask}: a right shift of 0-16 (emask clears the sign term of e 0) */
        const int32_t e = -s;
        int32_t *k = qp + c * DMS_QP_WORDS;
        k[0] = b + p->in_offset * sums[c];
        k[1] = q->mult[c];
        k[2] = e;
        k[3] = (e > 0 ? (1 << (e - 1)) : 0) + p->out_offset * (1 << e);
        k[4] = e > 0 ? -1 : 0;
    }
    if (!in_domain) {
        /* outside the kernel's exact domain (no layer of the dashcam's models is): the reference kernel,
         * which needs no scratch (esp-nn's own would need more than was reserved for this layer) */
        esp_nn_depthwise_conv_s8_ansi(in, input, f, filter_data, bias, out, out_data, p, q);
        return true;
    }
    memcpy(w, filter_data, 9 * C);
    const int8_t pad = (int8_t)(-p->in_offset);
    memset(pad_row, pad, row_bytes);
    int slot_row[3] = {-1000000, -1000000, -1000000};
    for (int oy = 0; oy < OH; oy++) {
        const int8_t *r[3];
        for (int k = 0; k < 3; k++) {
            const int iy = oy * s - pad_t + k;
            if (iy < 0 || iy >= H) {
                r[k] = pad_row;
                continue;
            }
            const int slot = iy % 3;
            int8_t *dst = rows + slot * row_bytes;
            if (slot_row[slot] != iy) {
                memset(dst, pad, pad_l * C);
                memcpy(dst + pad_l * C, input + iy * W * C, W * C);
                memset(dst + (pad_l + W) * C, pad, pad_r * C);
                slot_row[slot] = iy;
            }
            r[k] = dst;
        }
        const dms_dw_args_t a = {r[0], r[1], r[2], w, qp, out_data + oy * OW * C, OW, C, s, buf};
        esp_nn_dms_dw3x3_row_esp32s3(&a);
    }
    esp_nn_dms_hits[1]++;
    return true;
}
