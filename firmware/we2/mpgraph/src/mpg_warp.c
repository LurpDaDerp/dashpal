/* Image warps (note F sections 2-3, ImageToTensorOpenCvConverter): the detector letterbox and the landmark crop, from RGB,
 * gray or YUV420 frames, with the mount orientation applied, OpenCV's integer-coordinate convention and its borders.
 * The integer plane-wise YUV path also has a Helium (MVE) version that handles 4 tensor pixels per step (mpg_mve.h). */
#include <string.h>

#include "mpg_internal.h"
#include "mpg_mve.h"

#if defined(MPG_WARP_STATS) && MPG_WARP_STATS
mpg_warp_stats_t mpg_warp_stats;
#define WSTAT(field, n) (mpg_warp_stats.field += (uint32_t)(n))
#else
#define WSTAT(field, n) ((void)0)
#endif
/* MPG_WARP_FILL=1: on the Helium path, a group of 4 tensor pixels whose 2 x 2 luma taps all lie outside the frame on the
 * same side, with a zero border, is filled with the constant warp_px gives such a pixel (its float border branch with no
 * tap inside: every channel stores 0, i.e. alpha * 0 + beta quantised), computed once per warp by the same store(). The
 * output is bit-identical (tests/test_mpgraph_mve.py, variant "mvefill"); it only skips the per-pixel float work on the
 * detector letterbox's empty rows and columns. */
#ifndef MPG_WARP_FILL
#define MPG_WARP_FILL 0
#endif
/* The same builds also run the replicate-border crop (the landmark crop) without a scalar pixel: per tensor row, the span of
 * columns whose 2 x 2 luma taps all lie inside the frame is computed once (the coordinates are affine in the column) and
 * runs on Helium with no per-group test; the groups outside it take mve_yuv_edge4, a vector form of warp_px's float border
 * branch (with a replicate border its luma and chroma sums are exact in float, so it equals the scalar result bit for bit),
 * selected lane by lane against the integer interior result. Byte-identical: tests/test_mpgraph_mve.py. These builds
 * compile mpgraph without floating-point contraction (mpg_internal.h), as the host twin, so the float arithmetic rounds the
 * same on the board. */

/* Float-only set-up by default: the HX6538 datasheet lists a half/single-precision FPU (note D), so no double-precision
 * instruction may reach the firmware until bring-up shows otherwise. MPG_NO_DOUBLE=0 restores OpenCV's double set-up. */
#ifndef MPG_NO_DOUBLE
#define MPG_NO_DOUBLE 1
#endif

/* The largest ROI centre or size magnitude a warp accepts, in pixels. Keeps every Q32.32 coordinate, every 1/32-pixel
 * int32 and every float-to-int conversion in range (|coordinate| < 4e6 px against the int32 limit of 6.7e7 px). */
#define MPG_ROI_MAX 1.0e6f

void mpg_image_virtual_size(const mpg_image_t *img, int *vw, int *vh)
{
    if (img->orient_k & 1) {
        *vw = img->h;
        *vh = img->w;
    } else {
        *vw = img->w;
        *vh = img->h;
    }
}

void mpg_orient_to_physical(int k, int W, int H, float xv, float yv, float *xp, float *yp)
{
    switch (k & 3) {
    case 1: *xp = (float)(W - 1) - yv; *yp = xv; break;
    case 2: *xp = (float)(W - 1) - xv; *yp = (float)(H - 1) - yv; break;
    case 3: *xp = yv; *yp = (float)(H - 1) - xv; break;
    default: *xp = xv; *yp = yv; break;
    }
}

void mpg_orient_to_virtual(int k, int W, int H, float xp, float yp, float *xv, float *yv)
{
    switch (k & 3) {
    case 1: *xv = yp; *yv = (float)(W - 1) - xp; break;
    case 2: *xv = (float)(W - 1) - xp; *yv = (float)(H - 1) - yp; break;
    case 3: *xv = (float)(H - 1) - yp; *yv = xp; break;
    default: *xv = xp; *yv = yp; break;
    }
}

/* ---------------------------------------------------------------------------------------------------- pixel access */
static inline int clampi(int v, int lo, int hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

static inline uint8_t sat_u8(float v)
{
    if (!(v > 0.0f)) return 0;
    if (v >= 255.0f) return 255;
    return (uint8_t)lrintf(v);
}

/* one chroma value at luma pixel (x, y): centred siting, chroma (i, j) at luma (2i + 0.5, 2j + 0.5); bilinear with the
 * fixed 1/4, 3/4 weights, replicate at the chroma plane edges */
static inline float chroma_at(const uint8_t *plane, int stride, int step, int cw, int ch, int x, int y)
{
    const int i1 = x >> 1, j1 = y >> 1;
    const int i0 = (x & 1) ? i1 : i1 - 1, j0 = (y & 1) ? j1 : j1 - 1;
    const int ia = clampi(i0, 0, cw - 1), ib = clampi(i0 + 1, 0, cw - 1);
    const int ja = clampi(j0, 0, ch - 1), jb = clampi(j0 + 1, 0, ch - 1);
    const float wx1 = (x & 1) ? 0.25f : 0.75f, wy1 = (y & 1) ? 0.25f : 0.75f;
    const float wx0 = 1.0f - wx1, wy0 = 1.0f - wy1;
    const uint8_t *ra = plane + ja * stride, *rb = plane + jb * stride;
    return wy0 * (wx0 * ra[ia * step] + wx1 * ra[ib * step]) + wy1 * (wx0 * rb[ia * step] + wx1 * rb[ib * step]);
}

static inline void yuv_to_rgb(int matrix, float Y, float U, float V, float rgb[3])
{
    float r, g, b;
    if (matrix == MPG_YUV_BT601_LIMITED) {
        Y = 1.164383f * (Y - 16.0f);
        r = Y + 1.596027f * V;
        g = Y - 0.391762f * U - 0.812968f * V;
        b = Y + 2.017232f * U;
    } else {
        r = Y + 1.402f * V;
        g = Y - 0.344136f * U - 0.714136f * V;
        b = Y + 1.772f * U;
    }
    rgb[0] = r < 0.0f ? 0.0f : r > 255.0f ? 255.0f : r;
    rgb[1] = g < 0.0f ? 0.0f : g > 255.0f ? 255.0f : g;
    rgb[2] = b < 0.0f ? 0.0f : b > 255.0f ? 255.0f : b;
}

/* RGB of physical pixel (x, y), which must be inside the frame; float (0..255) */
static inline void pixel_rgb(const mpg_image_t *img, int x, int y, float rgb[3])
{
    if (img->fmt == MPG_FMT_RGB888) {
        const uint8_t *p = img->p0 + y * img->stride0 + 3 * x;
        rgb[0] = p[0];
        rgb[1] = p[1];
        rgb[2] = p[2];
    } else if (img->fmt == MPG_FMT_GRAY8) {
        rgb[0] = rgb[1] = rgb[2] = img->p0[y * img->stride0 + x];
    } else {
        const int cw = (img->w + 1) / 2, ch = (img->h + 1) / 2;
        const float Y = img->p0[y * img->stride0 + x];
        const float U = chroma_at(img->u, img->stride_uv, img->uv_step, cw, ch, x, y) - 128.0f;
        const float V = chroma_at(img->v, img->stride_uv, img->uv_step, cw, ch, x, y) - 128.0f;
        yuv_to_rgb(img->yuv_matrix, Y, U, V, rgb);
    }
}

/* tap with border: returns 0 (and black) for a constant border outside the frame */
static inline void tap_rgb(const mpg_image_t *img, int x, int y, int border, int u8, float rgb[3])
{
    if (x < 0 || y < 0 || x >= img->w || y >= img->h) {
        if (border == MPG_BORDER_ZERO) {
            rgb[0] = rgb[1] = rgb[2] = 0.0f;
            return;
        }
        x = clampi(x, 0, img->w - 1);
        y = clampi(y, 0, img->h - 1);
    }
    pixel_rgb(img, x, y, rgb);
    if (u8 && img->fmt == MPG_FMT_YUV420) {   /* an 8-bit RGB frame: the decoded YUV rounded per pixel */
        rgb[0] = (float)sat_u8(rgb[0]);
        rgb[1] = (float)sat_u8(rgb[1]);
        rgb[2] = (float)sat_u8(rgb[2]);
    }
}

/* a coordinate in 1/32 pixel as Q32.32 (round to nearest) */
#if MPG_NO_DOUBLE
static int64_t to_q32(float x)
{
    /* x * 32 split into integer and fraction so that float keeps 24 bits for the fraction */
    const float s = x * 32.0f;
    const float ip = floorf(s);
    return (int64_t)ip * ((int64_t)1 << 32) + (int64_t)lrintf((s - ip) * 4294967296.0f);
}
#else
static int64_t to_q32(double x)
{
    return (int64_t)llround(x * 32.0 * 4294967296.0);
}
#endif

/* int8 quantisation of one model-input value: q = clamp(round(val / q_scale) + q_zero_point, -128, 127), rounding half away
 * from zero (TFLite's Quantize kernel, TfLiteRound = std::round). Quotients within 1e-3 of a .5 tie count as the tie, so
 * float32 error never picks the direction: with the detector's input parameters (scale 1/127.5, zero point 0) every 8-bit
 * level is an exact tie, and level i gives i - 128 for i < 128 and i - 127 above (255 clamps to 127). */
static inline int8_t quant_i8(float val, float q_scale, int32_t zp)
{
    float t = val / q_scale;
    if (!(t == t)) t = 0.0f;
    if (t > 1.0e6f) t = 1.0e6f;
    if (t < -1.0e6f) t = -1.0e6f;
    const float a = fabsf(t);
    float r = floorf(a);
    if (a - r >= 0.5f - 1.0e-3f) r += 1.0f;
    long q = (long)(t < 0.0f ? -r : r) + (long)zp;
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    return (int8_t)q;
}

static inline void store(const mpg_warp_opts_t *o, void *out, int idx, float v)
{
    const float val = v * o->alpha + o->beta;
    if (o->out_type == MPG_OUT_INT8) ((int8_t *)out)[idx] = quant_i8(val, o->q_scale, o->q_zero_point);
    else ((float *)out)[idx] = val;
}

/* everything one tensor pixel needs, fixed for the whole warp */
typedef struct {
    const mpg_image_t *img;
    const mpg_warp_opts_t *o;
    int ow, u8;
    float p0, q0;             /* FLOAT mode: physical x, y = p0 u + pv, q0 u + qv */
    int64_t XU, YU;           /* CV modes: Q32.32 steps per tensor column */
    const float *lutf;        /* CV8U: output of an 8-bit value */
    const int8_t *lut8;
    int fill_ok;              /* MPG_WARP_FILL: zero border, so a wholly outside pixel is the constant below */
    int edge_vec;             /* MPG_WARP_FILL: replicate border, so edge groups go to mve_yuv_edge4 */
    int lut_off;              /* MPG_WARP_FILL: int8 table lut8[i] = lut8[0] + i (contiguous group store) */
    int8_t fill8;
    float fillf;
} warp_ctx_t;

static inline void put_lut3(const warp_ctx_t *c, void *out, int base, const int r[3])
{
    if (c->o->out_type == MPG_OUT_INT8) {
        int8_t *q8 = (int8_t *)out + base;
        q8[0] = c->lut8[r[0]];
        q8[1] = c->lut8[r[1]];
        q8[2] = c->lut8[r[2]];
    } else {
        float *qf = (float *)out + base;
        qf[0] = c->lutf[r[0]];
        qf[1] = c->lutf[r[1]];
        qf[2] = c->lutf[r[2]];
    }
}

/* one tensor pixel (u, v); xr, yr: its Q32.32 physical coordinate plus one half (CV modes); pv, qv: the row's FLOAT-mode
 * offsets */
static inline void warp_px(const warp_ctx_t *c, int u, int v, int64_t xr, int64_t yr, float pv, float qv, void *out)
{
    const mpg_image_t *img = c->img;
    const mpg_warp_opts_t *o = c->o;
    const int u8 = c->u8;
    int x0, y0;
    WSTAT(px_scalar, 1);
    float w00, w01, w10, w11;
    int iw00 = 0, iw01 = 0, iw10 = 0, iw11 = 0;
    if (o->interp == MPG_INTERP_FLOAT) {
        const float xs = c->p0 * (float)u + pv, ys = c->q0 * (float)u + qv;
        const float fx0 = floorf(xs), fy0 = floorf(ys);
        const float ax = xs - fx0, ay = ys - fy0;
        x0 = (int)fx0;
        y0 = (int)fy0;
        w00 = (1.0f - ay) * (1.0f - ax);
        w01 = (1.0f - ay) * ax;
        w10 = ay * (1.0f - ax);
        w11 = ay * ax;
    } else {
        const int32_t X = (int32_t)(xr >> 32), Y = (int32_t)(yr >> 32);   /* nearest 1/32 pixel (floor of x + 1/2) */
        x0 = (int)(X >> 5);   /* arithmetic shift = floor for negatives */
        y0 = (int)(Y >> 5);
        const int fx = (int)(X & 31), fy = (int)(Y & 31);
        const float tx1 = (float)fx * (1.0f / 32.0f), ty1 = (float)fy * (1.0f / 32.0f);
        const float tx0 = 1.0f - tx1, ty0 = 1.0f - ty1;
        w00 = ty0 * tx0;
        w01 = ty0 * tx1;
        w10 = ty1 * tx0;
        w11 = ty1 * tx1;
        iw00 = (32 - fx) * (32 - fy) * 32;
        iw01 = fx * (32 - fy) * 32;
        iw10 = (32 - fx) * fy * 32;
        iw11 = fx * fy * 32;
    }
    const int base = (v * c->ow + u) * 3;
    if (u8 && img->fmt != MPG_FMT_YUV420) {
        /* 8-bit RGB / gray: OpenCV's integer bilinear, a direct read when all four taps are inside */
        const int cn = img->fmt == MPG_FMT_RGB888 ? 3 : 1;
        int px[4][3];
        if (x0 >= 0 && y0 >= 0 && x0 + 1 < img->w && y0 + 1 < img->h) {
            const uint8_t *pa = img->p0 + y0 * img->stride0 + x0 * cn, *pb = pa + img->stride0;
            for (int ch = 0; ch < cn; ++ch) {
                px[0][ch] = pa[ch];
                px[1][ch] = pa[cn + ch];
                px[2][ch] = pb[ch];
                px[3][ch] = pb[cn + ch];
            }
        } else {
            for (int t = 0; t < 4; ++t) {
                int xx = x0 + (t & 1), yy = y0 + (t >> 1);
                if (xx < 0 || yy < 0 || xx >= img->w || yy >= img->h) {
                    if (o->border == MPG_BORDER_ZERO) {
                        px[t][0] = px[t][1] = px[t][2] = 0;
                        continue;
                    }
                    xx = clampi(xx, 0, img->w - 1);
                    yy = clampi(yy, 0, img->h - 1);
                }
                const uint8_t *q = img->p0 + yy * img->stride0 + xx * cn;
                for (int ch = 0; ch < cn; ++ch) px[t][ch] = q[ch];
            }
        }
        int r[3];
        for (int ch = 0; ch < cn; ++ch)
            r[ch] = (px[0][ch] * iw00 + px[1][ch] * iw01 + px[2][ch] * iw10 + px[3][ch] * iw11 + (1 << 14)) >> 15;
        if (cn == 1) r[1] = r[2] = r[0];
        put_lut3(c, out, base, r);
        return;
    }
    if (img->fmt == MPG_FMT_YUV420 && img->yuv_fast && u8 && x0 >= 0 && y0 >= 0 && x0 + 1 < img->w && y0 + 1 < img->h) {
        /* plane-wise YUV, all-integer interior path: Y by the 8-bit bilinear, U and V bilinear on their planes at
         * (x / 2 - 1/4, y / 2 - 1/4), which in 1/64 chroma pixels is exactly X - 16 (X in 1/32 luma pixels), and a
         * fixed-point BT.601 conversion at 2^20. mve_yuv_group4 is the same arithmetic on 4 pixels at once. */
        const uint8_t *pa = img->p0 + y0 * img->stride0 + x0, *pb = pa + img->stride0;
        const int yi = (pa[0] * iw00 + pa[1] * iw01 + pb[0] * iw10 + pb[1] * iw11 + (1 << 14)) >> 15;
        const int32_t Xc = (int32_t)(xr >> 32) - 16, Yc = (int32_t)(yr >> 32) - 16;
        const int cw = (img->w + 1) / 2, chh = (img->h + 1) / 2;
        const int ia = Xc >> 6, ja = Yc >> 6, fxc = Xc & 63, fyc = Yc & 63;
        const int i0 = clampi(ia, 0, cw - 1), i1 = clampi(ia + 1, 0, cw - 1);
        const int j0 = clampi(ja, 0, chh - 1), j1 = clampi(ja + 1, 0, chh - 1);
        const int st = img->uv_step, sr = img->stride_uv;
        const uint8_t *u0 = img->u + j0 * sr, *u1 = img->u + j1 * sr, *v0 = img->v + j0 * sr, *v1 = img->v + j1 * sr;
        const int wx0 = 64 - fxc, wy0 = 64 - fyc;
        const int ua = (u0[i0 * st] * wx0 + u0[i1 * st] * fxc) * wy0 + (u1[i0 * st] * wx0 + u1[i1 * st] * fxc) * fyc;
        const int va = (v0[i0 * st] * wx0 + v0[i1 * st] * fxc) * wy0 + (v1[i0 * st] * wx0 + v1[i1 * st] * fxc) * fyc;
        const int32_t U6 = ((ua + 32) >> 6) - 128 * 64, V6 = ((va + 32) >> 6) - 128 * 64;   /* chroma - 128, 1/64 */
        int32_t y20, r20, g20, b20;
        if (img->yuv_matrix == MPG_YUV_BT601_LIMITED) {
            y20 = 19077 * (yi - 16) * 64;                                  /* 1.164383 * 2^14, then 2^20 */
            r20 = y20 + 26149 * V6;
            g20 = y20 - 6419 * U6 - 13320 * V6;
            b20 = y20 + 33050 * U6;
        } else {
            y20 = yi << 20;
            r20 = y20 + 22970 * V6;                                        /* 1.402 * 2^14 */
            g20 = y20 - 5638 * U6 - 11700 * V6;                            /* 0.344136, 0.714136 */
            b20 = y20 + 29032 * U6;                                        /* 1.772 */
        }
        const int r[3] = {clampi((r20 + (1 << 19)) >> 20, 0, 255), clampi((g20 + (1 << 19)) >> 20, 0, 255),
                          clampi((b20 + (1 << 19)) >> 20, 0, 255)};
        put_lut3(c, out, base, r);
        return;
    }
    if (img->fmt == MPG_FMT_YUV420 && img->yuv_fast) {
        /* plane-wise YUV, float path (other interpolations, and border pixels): Y interpolated like a gray frame, U
         * and V bilinear on the chroma planes at the same point, one colour conversion per tensor pixel */
        float yv = 0.0f, sw = 0.0f;
        WSTAT(px_border, 1);
        const float wts[4] = {u8 ? (float)iw00 * (1.0f / 32768.0f) : w00, u8 ? (float)iw01 * (1.0f / 32768.0f) : w01,
                              u8 ? (float)iw10 * (1.0f / 32768.0f) : w10, u8 ? (float)iw11 * (1.0f / 32768.0f) : w11};
        if (x0 >= 0 && y0 >= 0 && x0 + 1 < img->w && y0 + 1 < img->h) {
            const uint8_t *pa = img->p0 + y0 * img->stride0 + x0, *pb = pa + img->stride0;
            if (u8) {
                yv = (float)((pa[0] * iw00 + pa[1] * iw01 + pb[0] * iw10 + pb[1] * iw11 + (1 << 14)) >> 15);
            } else {
                yv = pa[0] * w00 + pa[1] * w01 + pb[0] * w10 + pb[1] * w11;
            }
            sw = 1.0f;
        } else {
            for (int t = 0; t < 4; ++t) {
                int xx = x0 + (t & 1), yy = y0 + (t >> 1);
                if (xx < 0 || yy < 0 || xx >= img->w || yy >= img->h) {
                    if (o->border == MPG_BORDER_ZERO) continue;
                    xx = clampi(xx, 0, img->w - 1);
                    yy = clampi(yy, 0, img->h - 1);
                }
                yv += wts[t] * img->p0[yy * img->stride0 + xx];
                sw += wts[t];
            }
            if (sw > 0.0f) yv /= sw;
        }
        float rgb[3] = {0.0f, 0.0f, 0.0f};
        if (sw > 0.0f) {
            float xs, ys;
            if (o->interp == MPG_INTERP_FLOAT) {
                xs = c->p0 * (float)u + pv;
                ys = c->q0 * (float)u + qv;
            } else {
                xs = (float)(int32_t)(xr >> 32) * (1.0f / 32.0f);
                ys = (float)(int32_t)(yr >> 32) * (1.0f / 32.0f);
            }
            const int cw = (img->w + 1) / 2, chh = (img->h + 1) / 2;
            const float xc = 0.5f * xs - 0.25f, yc = 0.5f * ys - 0.25f;
            const float fxc = floorf(xc), fyc = floorf(yc);
            const float ax = xc - fxc, ay = yc - fyc;
            const int i0 = clampi((int)fxc, 0, cw - 1), i1 = clampi((int)fxc + 1, 0, cw - 1);
            const int j0 = clampi((int)fyc, 0, chh - 1), j1 = clampi((int)fyc + 1, 0, chh - 1);
            const int st = img->uv_step, sr = img->stride_uv;
            const uint8_t *u0 = img->u + j0 * sr, *u1 = img->u + j1 * sr, *v0 = img->v + j0 * sr, *v1 = img->v + j1 * sr;
            const float U = (1.0f - ay) * ((1.0f - ax) * u0[i0 * st] + ax * u0[i1 * st]) + ay * ((1.0f - ax) * u1[i0 * st] + ax * u1[i1 * st]) - 128.0f;
            const float V = (1.0f - ay) * ((1.0f - ax) * v0[i0 * st] + ax * v0[i1 * st]) + ay * ((1.0f - ax) * v1[i0 * st] + ax * v1[i1 * st]) - 128.0f;
            yuv_to_rgb(img->yuv_matrix, yv, U, V, rgb);
            for (int ch = 0; ch < 3; ++ch) {
                if (u8) rgb[ch] = (float)sat_u8(rgb[ch]);
                rgb[ch] *= sw;
            }
        }
        for (int ch = 0; ch < 3; ++ch) store(o, out, base + ch, rgb[ch]);
        return;
    }
    float t00[3], t01[3], t10[3], t11[3];
    tap_rgb(img, x0, y0, o->border, u8, t00);
    tap_rgb(img, x0 + 1, y0, o->border, u8, t01);
    tap_rgb(img, x0, y0 + 1, o->border, u8, t10);
    tap_rgb(img, x0 + 1, y0 + 1, o->border, u8, t11);
    for (int ch = 0; ch < 3; ++ch) {
        float val;
        if (u8) {
            const int acc = (int)t00[ch] * iw00 + (int)t01[ch] * iw01 + (int)t10[ch] * iw10 + (int)t11[ch] * iw11;
            int r = (acc + (1 << 14)) >> 15;
            val = (float)(r > 255 ? 255 : r);
        } else {
            val = t00[ch] * w00 + t01[ch] * w01 + t10[ch] * w10 + t11[ch] * w11;
        }
        store(o, out, base + ch, val);
    }
}

/* ---------------------------------------------------------------------------------------- Helium (MVE) YUV path */
#if MPG_HAVE_MVE
#ifdef MPG_MVE_COUNT
#define MPG_MVE_INLINE __attribute__((noinline))   /* tools/mpgraph/cost_model.py counts this function's instructions */
#else
#define MPG_MVE_INLINE inline
#endif

static inline int32x4_t mla_s32(int32x4_t a, int32x4_t b, int32x4_t c)
{
    return vaddq_s32(a, vmulq_s32(b, c));
}

#if MPG_WARP_FILL
/* The 4 pixels' 0..255 values to the tensor. An int8 table that is an offset (c->lut_off: lut8[i] = lut8[0] + i, the
 * landmark crop's i - 128) is applied as an add and the 12 bytes (r g b of 4 consecutive pixels) are written as three
 * 32-bit words; any other table by gathers and scatters as before. The same bytes either way. */
static inline void put_group4(const warp_ctx_t *c, int32x4_t r, int32x4_t g, int32x4_t b, uint32x4_t obase, void *out)
{
    if (c->lut_off) {
        const int32x4_t m = vdupq_n_s32(0xFF), k = vdupq_n_s32((int32_t)c->lut8[0]);
        const int32x4_t px = vorrq_s32(vorrq_s32(vandq_s32(vaddq_s32(r, k), m), vshlq_n_s32(vandq_s32(vaddq_s32(g, k), m), 8)),
                                       vshlq_n_s32(vandq_s32(vaddq_s32(b, k), m), 16));
        const uint32_t p0 = (uint32_t)vgetq_lane_s32(px, 0), p1 = (uint32_t)vgetq_lane_s32(px, 1);
        const uint32_t p2 = (uint32_t)vgetq_lane_s32(px, 2), p3 = (uint32_t)vgetq_lane_s32(px, 3);
        const uint32_t w[3] = {p0 | (p1 << 24), (p1 >> 8) | (p2 << 16), (p2 >> 16) | (p3 << 8)};   /* little-endian bytes */
        memcpy((int8_t *)out + vgetq_lane_s32(vreinterpretq_s32_u32(obase), 0), w, sizeof(w));
        WSTAT(px_store, 4);
        return;
    }
    const uint32x4_t rr = vreinterpretq_u32_s32(r), gg = vreinterpretq_u32_s32(g), bb = vreinterpretq_u32_s32(b);
    if (c->o->out_type == MPG_OUT_INT8) {
        int8_t *q8 = (int8_t *)out;
        vstrbq_scatter_offset_s32(q8, obase, vldrbq_gather_offset_s32(c->lut8, rr));
        vstrbq_scatter_offset_s32(q8, vaddq_n_u32(obase, 1u), vldrbq_gather_offset_s32(c->lut8, gg));
        vstrbq_scatter_offset_s32(q8, vaddq_n_u32(obase, 2u), vldrbq_gather_offset_s32(c->lut8, bb));
    } else {
        float *qf = (float *)out;
        vstrwq_scatter_shifted_offset_f32(qf, obase, vldrwq_gather_shifted_offset_f32(c->lutf, rr));
        vstrwq_scatter_shifted_offset_f32(qf, vaddq_n_u32(obase, 1u), vldrwq_gather_shifted_offset_f32(c->lutf, gg));
        vstrwq_scatter_shifted_offset_f32(qf, vaddq_n_u32(obase, 2u), vldrwq_gather_shifted_offset_f32(c->lutf, bb));
    }
}
#endif

/* Four tensor pixels on the integer plane-wise YUV path (warp_px, the yuv_fast && CV8U interior branch), lane for lane the
 * same integer arithmetic. X, Y: the pixels' coordinates in 1/32 physical pixel (already rounded); obase: their output
 * element index (v ow + u) 3. Returns 0, writing nothing, when a lane's 2 x 2 luma taps are not all inside the frame (the
 * caller then runs warp_px on the four pixels). */
static MPG_MVE_INLINE int mve_yuv_group4(const warp_ctx_t *c, int32x4_t X, int32x4_t Y, uint32x4_t obase, void *out, int check)
{
    const mpg_image_t *img = c->img;
#ifdef MPG_MVE_COUNT
    const int int8_out = 1, limited = 0;   /* instruction-count build only: the device's case, int8 output and full range */
#else
    const int int8_out = c->o->out_type == MPG_OUT_INT8, limited = img->yuv_matrix == MPG_YUV_BT601_LIMITED;
#endif
    const int32x4_t x0 = vshrq_n_s32(X, 5), y0 = vshrq_n_s32(Y, 5);
    if (check && (vminvq_s32(INT32_MAX, x0) < 0 || vminvq_s32(INT32_MAX, y0) < 0 || vmaxvq_s32(INT32_MIN, x0) >= img->w - 1 ||
                  vmaxvq_s32(INT32_MIN, y0) >= img->h - 1))
        return 0;
    const int32_t s0 = img->stride0;
    /* Y: (((p00 (32 - fx) + p01 fx) (32 - fy) + (p10 (32 - fx) + p11 fx) fy) + 2^9) >> 10, which equals the scalar
     * (sum p iw + 2^14) >> 15 with iw = the products times 32 */
    const int32x4_t fx = vandq_s32(X, vdupq_n_s32(31)), fy = vandq_s32(Y, vdupq_n_s32(31));
    const int32x4_t gx = vsubq_s32(vdupq_n_s32(32), fx), gy = vsubq_s32(vdupq_n_s32(32), fy);
    const uint32x4_t o00 = vreinterpretq_u32_s32(vmlaq_n_s32(x0, y0, s0));
    const int32x4_t p00 = vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->p0, o00));
    const int32x4_t p01 = vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->p0, vaddq_n_u32(o00, 1u)));
    const int32x4_t p10 = vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->p0, vaddq_n_u32(o00, (uint32_t)s0)));
    const int32x4_t p11 = vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->p0, vaddq_n_u32(o00, (uint32_t)s0 + 1u)));
    const int32x4_t ta = mla_s32(vmulq_s32(p00, gx), p01, fx), tb = mla_s32(vmulq_s32(p10, gx), p11, fx);
    const int32x4_t yi = vrshrq_n_s32(mla_s32(vmulq_s32(ta, gy), tb, fy), 10);
    /* chroma point in 1/64 chroma pixels and its clamped 2 x 2 neighbours; each chroma row is blended horizontally right
     * after its gathers (fewer live vectors: the M55 has 8 Q registers), the same integer sum as the scalar path */
    const int32x4_t zero = vdupq_n_s32(0);
    const int32_t st = img->uv_step, sr = img->stride_uv;
    const int32x4_t Xc = vaddq_n_s32(X, -16), Yc = vaddq_n_s32(Y, -16);
    const int32x4_t ia = vshrq_n_s32(Xc, 6), ja = vshrq_n_s32(Yc, 6);
    const int32x4_t fxc = vandq_s32(Xc, vdupq_n_s32(63));
    const int32x4_t wx0 = vsubq_s32(vdupq_n_s32(64), fxc);
    const int32x4_t cwm = vdupq_n_s32((img->w + 1) / 2 - 1), chm = vdupq_n_s32((img->h + 1) / 2 - 1);
    const int32x4_t ci0 = vmulq_n_s32(vminq_s32(vmaxq_s32(ia, zero), cwm), st);
    const int32x4_t ci1 = vmulq_n_s32(vminq_s32(vmaxq_s32(vaddq_n_s32(ia, 1), zero), cwm), st);
    int32x4_t jr = vmulq_n_s32(vminq_s32(vmaxq_s32(ja, zero), chm), sr);
    uint32x4_t qa = vreinterpretq_u32_s32(vaddq_s32(ci0, jr)), qb = vreinterpretq_u32_s32(vaddq_s32(ci1, jr));
    const int32x4_t uh0 = mla_s32(vmulq_s32(vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->u, qa)), wx0),
                                  vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->u, qb)), fxc);
    const int32x4_t vh0 = mla_s32(vmulq_s32(vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->v, qa)), wx0),
                                  vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->v, qb)), fxc);
    jr = vmulq_n_s32(vminq_s32(vmaxq_s32(vaddq_n_s32(ja, 1), zero), chm), sr);
    qa = vreinterpretq_u32_s32(vaddq_s32(ci0, jr));
    qb = vreinterpretq_u32_s32(vaddq_s32(ci1, jr));
    const int32x4_t uh1 = mla_s32(vmulq_s32(vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->u, qa)), wx0),
                                  vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->u, qb)), fxc);
    const int32x4_t vh1 = mla_s32(vmulq_s32(vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->v, qa)), wx0),
                                  vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->v, qb)), fxc);
    const int32x4_t fyc = vandq_s32(Yc, vdupq_n_s32(63));
    const int32x4_t wy0 = vsubq_s32(vdupq_n_s32(64), fyc);
    const int32x4_t U6 = vaddq_n_s32(vrshrq_n_s32(mla_s32(vmulq_s32(uh0, wy0), uh1, fyc), 6), -128 * 64);
    const int32x4_t V6 = vaddq_n_s32(vrshrq_n_s32(mla_s32(vmulq_s32(vh0, wy0), vh1, fyc), 6), -128 * 64);
    /* fixed-point BT.601 at 2^20, rounded, clamped to 0..255 */
    int32x4_t y20, r20, g20, b20;
    if (limited) {
        y20 = vmulq_n_s32(vaddq_n_s32(yi, -16), 19077 * 64);
        r20 = vmlaq_n_s32(y20, V6, 26149);
        g20 = vmlaq_n_s32(vmlaq_n_s32(y20, U6, -6419), V6, -13320);
        b20 = vmlaq_n_s32(y20, U6, 33050);
    } else {
        y20 = vshlq_n_s32(yi, 20);
        r20 = vmlaq_n_s32(y20, V6, 22970);
        g20 = vmlaq_n_s32(vmlaq_n_s32(y20, U6, -5638), V6, -11700);
        b20 = vmlaq_n_s32(y20, U6, 29032);
    }
    const int32x4_t c255 = vdupq_n_s32(255);
#if MPG_WARP_FILL
    (void)int8_out;
    put_group4(c, vminq_s32(vmaxq_s32(vrshrq_n_s32(r20, 20), zero), c255), vminq_s32(vmaxq_s32(vrshrq_n_s32(g20, 20), zero), c255),
               vminq_s32(vmaxq_s32(vrshrq_n_s32(b20, 20), zero), c255), obase, out);
    return 1;
#endif
    const uint32x4_t rr = vreinterpretq_u32_s32(vminq_s32(vmaxq_s32(vrshrq_n_s32(r20, 20), zero), c255));
    const uint32x4_t gg = vreinterpretq_u32_s32(vminq_s32(vmaxq_s32(vrshrq_n_s32(g20, 20), zero), c255));
    const uint32x4_t bb = vreinterpretq_u32_s32(vminq_s32(vmaxq_s32(vrshrq_n_s32(b20, 20), zero), c255));
    /* output table lookups, scattered to the interleaved RGB tensor */
    if (int8_out) {
        int8_t *q8 = (int8_t *)out;
        vstrbq_scatter_offset_s32(q8, obase, vldrbq_gather_offset_s32(c->lut8, rr));
        vstrbq_scatter_offset_s32(q8, vaddq_n_u32(obase, 1u), vldrbq_gather_offset_s32(c->lut8, gg));
        vstrbq_scatter_offset_s32(q8, vaddq_n_u32(obase, 2u), vldrbq_gather_offset_s32(c->lut8, bb));
    } else {
        float *qf = (float *)out;
        vstrwq_scatter_shifted_offset_f32(qf, obase, vldrwq_gather_shifted_offset_f32(c->lutf, rr));
        vstrwq_scatter_shifted_offset_f32(qf, vaddq_n_u32(obase, 1u), vldrwq_gather_shifted_offset_f32(c->lutf, gg));
        vstrwq_scatter_shifted_offset_f32(qf, vaddq_n_u32(obase, 2u), vldrwq_gather_shifted_offset_f32(c->lutf, bb));
    }
    return 1;
}

#if MPG_WARP_FILL
/* The columns u in [0, n) whose tap index ((a + step u) >> 37, i.e. floor of the 1/32-pixel coordinate / 32) lies in
 * [0, hi]: an interval, the index being monotone in u. *u0 = *u1 when empty. */
static int tap_idx(int64_t a, int64_t step, int u)
{
    return (int)((a + step * u) >> 37);
}
static int first_true(int64_t a, int64_t step, int n, int lim, int ge)   /* first u in [0, n] with idx >= lim (ge) / <= lim */
{
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) / 2, t = tap_idx(a, step, mid);
        if (ge ? t >= lim : t <= lim) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}
static void tap_span(int64_t a, int64_t step, int hi, int n, int *u0, int *u1)
{
    if (step >= 0) {   /* nondecreasing */
        *u0 = first_true(a, step, n, 0, 1);
        *u1 = first_true(a, step, n, hi + 1, 1);
    } else {           /* nonincreasing */
        *u0 = first_true(a, step, n, hi, 0);
        *u1 = first_true(a, step, n, -1, 0);
    }
    if (*u1 < *u0) *u1 = *u0;
}

/* Four tensor pixels of a replicate-border crop at least one of which has a tap outside the frame: each lane is what
 * warp_px gives it. Interior lanes: the integer path (mve_yuv_group4's arithmetic). Edge lanes: the float border branch,
 * whose operands are exact here (the clamped-tap luma sum is T / 1024, T = the integer bilinear sum before rounding; the
 * chroma U = ua / 4096 - 128 with ua the integer sum before rounding), then yuv_to_rgb in float with the same operation
 * order (no contraction), the clamp to 0..255 and lrintf (VCVTN, ties to even), and the same output table. */
static MPG_MVE_INLINE void mve_yuv_edge4(const warp_ctx_t *c, int32x4_t X, int32x4_t Y, uint32x4_t obase, void *out)
{
    const mpg_image_t *img = c->img;
    const int limited = img->yuv_matrix == MPG_YUV_BT601_LIMITED;
    const int32x4_t x0 = vshrq_n_s32(X, 5), y0 = vshrq_n_s32(Y, 5);
    const mve_pred16_t in = (mve_pred16_t)(vcmpgeq_n_s32(x0, 0) & vcmpltq_n_s32(x0, img->w - 1) & vcmpgeq_n_s32(y0, 0) &
                                           vcmpltq_n_s32(y0, img->h - 1));
    const int32_t s0 = img->stride0;
    const int32x4_t zero = vdupq_n_s32(0), wm = vdupq_n_s32(img->w - 1), hm = vdupq_n_s32(img->h - 1);
    const int32x4_t xa = vminq_s32(vmaxq_s32(x0, zero), wm), xb = vminq_s32(vmaxq_s32(vaddq_n_s32(x0, 1), zero), wm);
    const int32x4_t ra = vmulq_n_s32(vminq_s32(vmaxq_s32(y0, zero), hm), s0);
    const int32x4_t rb = vmulq_n_s32(vminq_s32(vmaxq_s32(vaddq_n_s32(y0, 1), zero), hm), s0);
    const int32x4_t p00 = vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->p0, vreinterpretq_u32_s32(vaddq_s32(ra, xa))));
    const int32x4_t p01 = vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->p0, vreinterpretq_u32_s32(vaddq_s32(ra, xb))));
    const int32x4_t p10 = vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->p0, vreinterpretq_u32_s32(vaddq_s32(rb, xa))));
    const int32x4_t p11 = vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->p0, vreinterpretq_u32_s32(vaddq_s32(rb, xb))));
    const int32x4_t fx = vandq_s32(X, vdupq_n_s32(31)), fy = vandq_s32(Y, vdupq_n_s32(31));
    const int32x4_t gx = vsubq_s32(vdupq_n_s32(32), fx), gy = vsubq_s32(vdupq_n_s32(32), fy);
    const int32x4_t ta = mla_s32(vmulq_s32(p00, gx), p01, fx), tb = mla_s32(vmulq_s32(p10, gx), p11, fx);
    const int32x4_t T = mla_s32(vmulq_s32(ta, gy), tb, fy);
    const int32x4_t yi = vrshrq_n_s32(T, 10);
    /* chroma: as mve_yuv_group4 (always clamped) */
    const int32_t st = img->uv_step, sr = img->stride_uv;
    const int32x4_t Xc = vaddq_n_s32(X, -16), Yc = vaddq_n_s32(Y, -16);
    const int32x4_t ia = vshrq_n_s32(Xc, 6), ja = vshrq_n_s32(Yc, 6);
    const int32x4_t fxc = vandq_s32(Xc, vdupq_n_s32(63)), wx0 = vsubq_s32(vdupq_n_s32(64), fxc);
    const int32x4_t cwm = vdupq_n_s32((img->w + 1) / 2 - 1), chm = vdupq_n_s32((img->h + 1) / 2 - 1);
    const int32x4_t ci0 = vmulq_n_s32(vminq_s32(vmaxq_s32(ia, zero), cwm), st);
    const int32x4_t ci1 = vmulq_n_s32(vminq_s32(vmaxq_s32(vaddq_n_s32(ia, 1), zero), cwm), st);
    int32x4_t jr = vmulq_n_s32(vminq_s32(vmaxq_s32(ja, zero), chm), sr);
    uint32x4_t qa = vreinterpretq_u32_s32(vaddq_s32(ci0, jr)), qb = vreinterpretq_u32_s32(vaddq_s32(ci1, jr));
    const int32x4_t uh0 = mla_s32(vmulq_s32(vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->u, qa)), wx0),
                                  vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->u, qb)), fxc);
    const int32x4_t vh0 = mla_s32(vmulq_s32(vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->v, qa)), wx0),
                                  vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->v, qb)), fxc);
    jr = vmulq_n_s32(vminq_s32(vmaxq_s32(vaddq_n_s32(ja, 1), zero), chm), sr);
    qa = vreinterpretq_u32_s32(vaddq_s32(ci0, jr));
    qb = vreinterpretq_u32_s32(vaddq_s32(ci1, jr));
    const int32x4_t uh1 = mla_s32(vmulq_s32(vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->u, qa)), wx0),
                                  vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->u, qb)), fxc);
    const int32x4_t vh1 = mla_s32(vmulq_s32(vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->v, qa)), wx0),
                                  vreinterpretq_s32_u32(vldrbq_gather_offset_u32(img->v, qb)), fxc);
    const int32x4_t fyc = vandq_s32(Yc, vdupq_n_s32(63)), wy0 = vsubq_s32(vdupq_n_s32(64), fyc);
    const int32x4_t ua = mla_s32(vmulq_s32(uh0, wy0), uh1, fyc), va = mla_s32(vmulq_s32(vh0, wy0), vh1, fyc);
    /* integer interior result */
    const int32x4_t U6 = vaddq_n_s32(vrshrq_n_s32(ua, 6), -128 * 64), V6 = vaddq_n_s32(vrshrq_n_s32(va, 6), -128 * 64);
    int32x4_t y20, r20, g20, b20;
    if (limited) {
        y20 = vmulq_n_s32(vaddq_n_s32(yi, -16), 19077 * 64);
        r20 = vmlaq_n_s32(y20, V6, 26149);
        g20 = vmlaq_n_s32(vmlaq_n_s32(y20, U6, -6419), V6, -13320);
        b20 = vmlaq_n_s32(y20, U6, 33050);
    } else {
        y20 = vshlq_n_s32(yi, 20);
        r20 = vmlaq_n_s32(y20, V6, 22970);
        g20 = vmlaq_n_s32(vmlaq_n_s32(y20, U6, -5638), V6, -11700);
        b20 = vmlaq_n_s32(y20, U6, 29032);
    }
    const int32x4_t c255 = vdupq_n_s32(255);
    int32x4_t ri = vminq_s32(vmaxq_s32(vrshrq_n_s32(r20, 20), zero), c255);
    int32x4_t gi = vminq_s32(vmaxq_s32(vrshrq_n_s32(g20, 20), zero), c255);
    int32x4_t bi = vminq_s32(vmaxq_s32(vrshrq_n_s32(b20, 20), zero), c255);
    if (in != 0xFFFFu) {   /* edge lanes: the float border branch */
        float32x4_t Yf = vmulq_n_f32(vcvtq_f32_s32(T), 1.0f / 1024.0f);
        const float32x4_t c128 = vdupq_n_f32(128.0f);
        const float32x4_t Uf = vsubq_f32(vmulq_n_f32(vcvtq_f32_s32(ua), 1.0f / 4096.0f), c128);
        const float32x4_t Vf = vsubq_f32(vmulq_n_f32(vcvtq_f32_s32(va), 1.0f / 4096.0f), c128);
        float32x4_t rf, gf, bf;
        if (limited) {
            Yf = vmulq_n_f32(vsubq_f32(Yf, vdupq_n_f32(16.0f)), 1.164383f);
            rf = vaddq_f32(Yf, vmulq_n_f32(Vf, 1.596027f));
            gf = vsubq_f32(vsubq_f32(Yf, vmulq_n_f32(Uf, 0.391762f)), vmulq_n_f32(Vf, 0.812968f));
            bf = vaddq_f32(Yf, vmulq_n_f32(Uf, 2.017232f));
        } else {
            rf = vaddq_f32(Yf, vmulq_n_f32(Vf, 1.402f));
            gf = vsubq_f32(vsubq_f32(Yf, vmulq_n_f32(Uf, 0.344136f)), vmulq_n_f32(Vf, 0.714136f));
            bf = vaddq_f32(Yf, vmulq_n_f32(Uf, 1.772f));
        }
        const float32x4_t f0 = vdupq_n_f32(0.0f), f255 = vdupq_n_f32(255.0f);
        ri = vpselq_s32(ri, vcvtnq_s32_f32(vminnmq_f32(vmaxnmq_f32(rf, f0), f255)), in);
        gi = vpselq_s32(gi, vcvtnq_s32_f32(vminnmq_f32(vmaxnmq_f32(gf, f0), f255)), in);
        bi = vpselq_s32(bi, vcvtnq_s32_f32(vminnmq_f32(vmaxnmq_f32(bf, f0), f255)), in);
    }
    put_group4(c, ri, gi, bi, obase, out);
}
#endif

/* One tensor row on the integer plane-wise YUV path, 4 pixels per step; groups that touch the frame edge fall back to
 * warp_px. xr, yr: the row's Q32.32 coordinate of column 0 plus one half. Returns the number of columns done (a multiple
 * of 4); the caller finishes the row. The 64-bit Q32.32 lane coordinates are kept as a low (uint32) and a high (int32)
 * half with an explicit carry, which is exact. */
static int mve_yuv_row(const warp_ctx_t *c, int v, int64_t xr, int64_t yr, float pv, float qv, void *out)
{
    const int n4 = c->ow & ~3;
    if (n4 == 0) return 0;
    uint32_t xl[4], yl[4], ob[4];
    int32_t xh[4], yh[4];
    for (int k = 0; k < 4; ++k) {
        const int64_t a = xr + c->XU * k, b = yr + c->YU * k;
        xl[k] = (uint32_t)((uint64_t)a & 0xFFFFFFFFu);
        xh[k] = (int32_t)(a >> 32);
        yl[k] = (uint32_t)((uint64_t)b & 0xFFFFFFFFu);
        yh[k] = (int32_t)(b >> 32);
        ob[k] = (uint32_t)((v * c->ow + k) * 3);
    }
    uint32x4_t XL = vld1q_u32(xl), YL = vld1q_u32(yl), OB = vld1q_u32(ob);
    int32x4_t XH = vld1q_s32(xh), YH = vld1q_s32(yh);
    const int64_t sx = 4 * c->XU, sy = 4 * c->YU;
    const uint32_t sxl = (uint32_t)((uint64_t)sx & 0xFFFFFFFFu), syl = (uint32_t)((uint64_t)sy & 0xFFFFFFFFu);
    const int32_t sxh = (int32_t)(sx >> 32), syh = (int32_t)(sy >> 32);
    const uint32x4_t vsxl = vdupq_n_u32(sxl), vsyl = vdupq_n_u32(syl);
#if MPG_WARP_FILL
    int sp0 = 0, sp1 = 0;
    if (c->edge_vec) {   /* columns whose taps are all inside: 0 <= x0 <= w - 2 and 0 <= y0 <= h - 2 */
        int a0, a1, b0, b1;
        tap_span(xr, c->XU, c->img->w - 2, c->ow, &a0, &a1);
        tap_span(yr, c->YU, c->img->h - 2, c->ow, &b0, &b1);
        sp0 = a0 > b0 ? a0 : b0;
        sp1 = a1 < b1 ? a1 : b1;
    }
#endif
    for (int u = 0; u < n4; u += 4) {
#if MPG_WARP_FILL
        if (c->fill_ok) {   /* all four pixels' taps outside on one side (x0 + 1 < 0, x0 >= w, likewise y) */
            const int32x4_t x0 = vshrq_n_s32(XH, 5), y0 = vshrq_n_s32(YH, 5);
            if (vmaxvq_s32(INT32_MIN, x0) < -1 || vminvq_s32(INT32_MAX, x0) >= c->img->w || vmaxvq_s32(INT32_MIN, y0) < -1 ||
                vminvq_s32(INT32_MAX, y0) >= c->img->h) {
                const int base = (v * c->ow + u) * 3;
                if (c->o->out_type == MPG_OUT_INT8) {
                    int8_t *q8 = (int8_t *)out + base;
                    for (int k = 0; k < 12; ++k) q8[k] = c->fill8;
                } else {
                    float *qf = (float *)out + base;
                    for (int k = 0; k < 12; ++k) qf[k] = c->fillf;
                }
                WSTAT(px_fill, 4);
                goto next;
            }
        }
#endif
#if MPG_WARP_FILL
        if (c->edge_vec) {   /* replicate border: the inside span without a test, the rest by the exact edge form */
            if (u >= sp0 && u + 4 <= sp1) mve_yuv_group4(c, XH, YH, OB, out, 0);
            else mve_yuv_edge4(c, XH, YH, OB, out);
            WSTAT(px_vec, 4);
            goto next;
        }
#endif
        if (!mve_yuv_group4(c, XH, YH, OB, out, 1)) {
            int64_t a = xr + c->XU * u, b = yr + c->YU * u;
            for (int k = 0; k < 4; ++k, a += c->XU, b += c->YU) warp_px(c, u + k, v, a, b, pv, qv, out);
        } else {
            WSTAT(px_vec, 4);
        }
#if MPG_WARP_FILL
    next:
#endif
        XL = vaddq_u32(XL, vsxl);
        YL = vaddq_u32(YL, vsyl);
        const int32x4_t nxh = vaddq_n_s32(XH, sxh), nyh = vaddq_n_s32(YH, syh);
        XH = vaddq_m_n_s32(nxh, nxh, 1, vcmphiq_u32(vsxl, XL));   /* carry out of the low half */
        YH = vaddq_m_n_s32(nyh, nyh, 1, vcmphiq_u32(vsyl, YL));
        OB = vaddq_n_u32(OB, 12u);
    }
    return n4;
}
#endif /* MPG_HAVE_MVE */

static int finite_lim(float x)
{
    return isfinite(x) && fabsf(x) <= MPG_ROI_MAX;
}

int mpg_warp(const mpg_image_t *img, const mpg_roi_t *roi, int ow, int oh, const mpg_warp_opts_t *o, void *out)
{
    if (!img || !roi || !o || !out || !img->p0 || ow <= 0 || oh <= 0 || img->w <= 0 || img->h <= 0) return MPG_ERR_ARG;
    if (ow > 4096 || oh > 4096) return MPG_ERR_ARG;
    if (img->fmt == MPG_FMT_YUV420 && (!img->u || !img->v || img->uv_step <= 0)) return MPG_ERR_ARG;
    if (o->out_type == MPG_OUT_INT8 && !(o->q_scale > 0.0f && isfinite(o->q_scale))) return MPG_ERR_ARG;
    if (!isfinite(o->alpha) || !isfinite(o->beta)) return MPG_ERR_ARG;
    /* a non-finite or absurd ROI (a NaN rotation, a lost track's garbage) would overflow the fixed-point stepping */
    if (!finite_lim(roi->cx) || !finite_lim(roi->cy) || !finite_lim(roi->w) || !finite_lim(roi->h) || !isfinite(roi->rotation) ||
        fabsf(roi->rotation) > 1.0e3f)
        return MPG_ERR_ARG;
    /* tensor (u, v) -> virtual point: centre + R(rot) ((u / ow - 0.5) w, (v / oh - 0.5) h) */
    const float c = cosf(roi->rotation), s = sinf(roi->rotation);
    const float a0 = c * roi->w / (float)ow, a1 = -s * roi->h / (float)oh, a2 = roi->cx - 0.5f * c * roi->w + 0.5f * s * roi->h;
    const float b0 = s * roi->w / (float)ow, b1 = c * roi->h / (float)oh, b2 = roi->cy - 0.5f * s * roi->w - 0.5f * c * roi->h;
    /* virtual -> physical (an exact integer-offset quarter-turn) folded into the affine map */
    float p0, p1, p2, q0, q1, q2;
    const float Wm1 = (float)(img->w - 1), Hm1 = (float)(img->h - 1);
    switch (img->orient_k & 3) {
    case 1: p0 = -b0; p1 = -b1; p2 = Wm1 - b2; q0 = a0; q1 = a1; q2 = a2; break;
    case 2: p0 = -a0; p1 = -a1; p2 = Wm1 - a2; q0 = -b0; q1 = -b1; q2 = Hm1 - b2; break;
    case 3: p0 = b0; p1 = b1; p2 = b2; q0 = -a0; q1 = -a1; q2 = Hm1 - a2; break;
    default: p0 = a0; p1 = a1; p2 = a2; q0 = b0; q1 = b1; q2 = b2; break;
    }
    const int u8 = o->interp == MPG_INTERP_CV8U;
    /* CV modes: OpenCV's own arithmetic. MediaPipe builds cv::RotatedRect(centre, size, rotation * 180.f / M_PI), takes its
     * float boxPoints, maps them to the tensor corners and lets warpPerspective evaluate the inverse map per pixel in double
     * and round it to 1/32 pixel. Here: the same float corners, the inverse affine map once per warp (in double when
     * MPG_NO_DOUBLE=0), then exact Q32.32 fixed-point steps per pixel (no double arithmetic in the pixel loop). */
    int64_t X0 = 0, XU = 0, XV = 0, Y0 = 0, YU = 0, YV = 0;
    if (o->interp != MPG_INTERP_FLOAT) {
#if MPG_NO_DOUBLE
        /* float-only set-up for an FPU without double precision: the same formulas in float (a rare 1/32 px flip) */
        typedef float real_t;
        const float ang = roi->rotation * 180.0f / MPG_PI;
        const float ar = ang * MPG_PI / 180.0f;
        const float bb = cosf(ar) * 0.5f, aa = sinf(ar) * 0.5f;
#else
        typedef double real_t;
        const float ang = (float)((double)(roi->rotation * 180.0f) / 3.14159265358979323846);
        const double ar = (double)ang * 3.14159265358979323846 / 180.0;
        const float bb = (float)cos(ar) * 0.5f, aa = (float)sin(ar) * 0.5f;
#endif
        const float cxf = roi->cx, cyf = roi->cy, wf = roi->w, hf = roi->h;
        const float p0x = cxf - aa * hf - bb * wf, p0y = cyf + bb * hf - aa * wf;   /* -> tensor (0, oh) */
        const float p1x = cxf + aa * hf - bb * wf, p1y = cyf - bb * hf - aa * wf;   /* -> tensor (0, 0) */
        const float p2x = 2.0f * cxf - p0x, p2y = 2.0f * cyf - p0y;                 /* -> tensor (ow, 0) */
        /* virtual point = p1 + u (p2 - p1) / ow + v (p0 - p1) / oh */
        const real_t ux = ((real_t)p2x - (real_t)p1x) / (real_t)ow, uy = ((real_t)p2y - (real_t)p1y) / (real_t)ow;
        const real_t vx = ((real_t)p0x - (real_t)p1x) / (real_t)oh, vy = ((real_t)p0y - (real_t)p1y) / (real_t)oh;
        real_t cx0 = p1x, cy0 = p1y, cux = ux, cuy = uy, cvx = vx, cvy = vy;
        const real_t Wm = (real_t)(img->w - 1), Hm = (real_t)(img->h - 1);
        real_t ex0, eux, evx, ey0, euy, evy;   /* physical x and y as affine functions of (u, v) */
        switch (img->orient_k & 3) {
        case 1: ex0 = Wm - cy0; eux = -cuy; evx = -cvy; ey0 = cx0; euy = cux; evy = cvx; break;
        case 2: ex0 = Wm - cx0; eux = -cux; evx = -cvx; ey0 = Hm - cy0; euy = -cuy; evy = -cvy; break;
        case 3: ex0 = cy0; eux = cuy; evx = cvy; ey0 = Hm - cx0; euy = -cux; evy = -cvx; break;
        default: ex0 = cx0; eux = cux; evx = cvx; ey0 = cy0; euy = cuy; evy = cvy; break;
        }
        X0 = to_q32(ex0);
        XU = to_q32(eux);
        XV = to_q32(evx);
        Y0 = to_q32(ey0);
        YU = to_q32(euy);
        YV = to_q32(evy);
    }
    const int64_t half = (int64_t)1 << 31;
    /* output of an 8-bit value v (0..255): one table per warp */
    float lutf[256];
    int8_t lut8[256];
    if (u8) {
        for (int i = 0; i < 256; ++i) {
            const float val = (float)i * o->alpha + o->beta;
            if (o->out_type == MPG_OUT_INT8) lut8[i] = quant_i8(val, o->q_scale, o->q_zero_point);
            else lutf[i] = val;
        }
    }
    warp_ctx_t cx;
    cx.img = img;
    cx.o = o;
    cx.ow = ow;
    cx.u8 = u8;
    cx.p0 = p0;
    cx.q0 = q0;
    cx.XU = XU;
    cx.YU = YU;
    cx.lutf = lutf;
    cx.lut8 = lut8;
    cx.fill_ok = 0;
    cx.edge_vec = 0;
    cx.lut_off = 0;
    cx.fill8 = 0;
    cx.fillf = 0.0f;
#if MPG_WARP_FILL
    cx.edge_vec = o->border == MPG_BORDER_REPLICATE;
    if (u8 && o->out_type == MPG_OUT_INT8) {   /* is the table an offset? (checked, not assumed) */
        cx.lut_off = 1;
        for (int i = 1; i < 256 && cx.lut_off; ++i) cx.lut_off = (int)lut8[i] == (int)lut8[0] + i;
    }
    if (o->border == MPG_BORDER_ZERO) {   /* the value warp_px stores for a pixel with no tap inside the frame */
        cx.fill_ok = 1;
        if (o->out_type == MPG_OUT_INT8) store(o, &cx.fill8, 0, 0.0f);
        else store(o, &cx.fillf, 0, 0.0f);
    }
#endif
    WSTAT(calls, 1);
#if MPG_HAVE_MVE
    const int vec = img->fmt == MPG_FMT_YUV420 && img->yuv_fast && u8;
#endif
    for (int v = 0; v < oh; ++v) {
        const float pv = p1 * (float)v + p2, qv = q1 * (float)v + q2;
        const int64_t xr0 = X0 + XV * v + half, yr0 = Y0 + YV * v + half;
        int u = 0;
#if MPG_HAVE_MVE
        if (vec) u = mve_yuv_row(&cx, v, xr0, yr0, pv, qv, out);
#endif
        int64_t xr = xr0 + XU * u, yr = yr0 + YU * u;
        for (; u < ow; ++u, xr += XU, yr += YU) warp_px(&cx, u, v, xr, yr, pv, qv, out);
    }
    return MPG_OK;
}

int mpg_warp_detector_input(const mpg_image_t *img, int interp, float q_scale, int32_t q_zero_point, void *out, mpg_roi_t *roi_out)
{
    if (!img) return MPG_ERR_ARG;
    int vw, vh;
    mpg_image_virtual_size(img, &vw, &vh);
    const mpg_roi_t roi = mpg_letterbox_roi(vw, vh);
    if (roi_out) *roi_out = roi;
    mpg_warp_opts_t o;
    o.border = MPG_BORDER_ZERO;
    o.interp = interp;
    o.out_type = q_scale > 0.0f ? MPG_OUT_INT8 : MPG_OUT_FLOAT;
    o.alpha = 1.0f / 127.5f;
    o.beta = -1.0f;
    o.q_scale = q_scale;
    o.q_zero_point = q_zero_point;
    return mpg_warp(img, &roi, MPG_DET_SIZE, MPG_DET_SIZE, &o, out);
}

int mpg_warp_landmark_input(const mpg_image_t *img, const mpg_roi_t *roi, int interp, float q_scale, int32_t q_zero_point, void *out)
{
    return mpg_warp_landmark_input_n(img, roi, MPG_LMK_SIZE, interp, q_scale, q_zero_point, out);
}

int mpg_warp_landmark_input_n(const mpg_image_t *img, const mpg_roi_t *roi, int n, int interp, float q_scale, int32_t q_zero_point,
                              void *out)
{
    mpg_warp_opts_t o;
    o.border = MPG_BORDER_REPLICATE;
    o.interp = interp;
    o.out_type = q_scale > 0.0f ? MPG_OUT_INT8 : MPG_OUT_FLOAT;
    o.alpha = 1.0f / 255.0f;
    o.beta = 0.0f;
    o.q_scale = q_scale;
    o.q_zero_point = q_zero_point;
    return mpg_warp(img, roi, n, n, &o, out);
}

/* The physical pixel range of the virtual box [x0, x1) x [y0, y1): the virtual pixels floor(x0) .. ceil(x1) - 1 (inclusive)
 * are clipped to the virtual image, their inclusive corners mapped to the physical frame (an exact permutation), and the
 * result returned as a half-open physical range. Returns 0 for an empty or non-finite box. */
static int phys_box(const mpg_image_t *img, float x0, float y0, float x1, float y1, int *px0, int *py0, int *px1, int *py1)
{
    if (!isfinite(x0) || !isfinite(y0) || !isfinite(x1) || !isfinite(y1)) return 0;
    int vw, vh;
    mpg_image_virtual_size(img, &vw, &vh);
    const float lim = 1.0e7f;
    x0 = x0 < -lim ? -lim : x0 > lim ? lim : x0;
    x1 = x1 < -lim ? -lim : x1 > lim ? lim : x1;
    y0 = y0 < -lim ? -lim : y0 > lim ? lim : y0;
    y1 = y1 < -lim ? -lim : y1 > lim ? lim : y1;
    int a = (int)floorf(x0), b = (int)ceilf(x1) - 1, cc = (int)floorf(y0), d = (int)ceilf(y1) - 1;
    if (a < 0) a = 0;
    if (cc < 0) cc = 0;
    if (b > vw - 1) b = vw - 1;
    if (d > vh - 1) d = vh - 1;
    if (b < a || d < cc) return 0;
    float ax, ay, bx, by;
    mpg_orient_to_physical(img->orient_k, img->w, img->h, (float)a, (float)cc, &ax, &ay);
    mpg_orient_to_physical(img->orient_k, img->w, img->h, (float)b, (float)d, &bx, &by);
    *px0 = (int)(ax < bx ? ax : bx);
    *px1 = (int)(ax < bx ? bx : ax) + 1;
    *py0 = (int)(ay < by ? ay : by);
    *py1 = (int)(ay < by ? by : ay) + 1;
    return 1;
}

float mpg_luma_mean(const mpg_image_t *img, float x0, float y0, float x1, float y1, int step)
{
    if (!img || !img->p0 || step < 1 || img->w <= 0 || img->h <= 0) return mpg_nanf();
    int px0, py0, px1, py1;
    if (!phys_box(img, x0, y0, x1, y1, &px0, &py0, &px1, &py1)) return mpg_nanf();
    uint32_t sum = 0, n = 0;
    for (int y = py0; y < py1; y += step) {
        const uint8_t *row = img->p0 + y * img->stride0;
        for (int x = px0; x < px1; x += step) {
            if (img->fmt == MPG_FMT_RGB888) {
                const uint8_t *p = row + 3 * x;
                sum += (77u * p[0] + 150u * p[1] + 29u * p[2]) >> 8;
            } else {
                sum += row[x];
            }
            ++n;
        }
    }
    return n ? (float)sum / (float)n : mpg_nanf();
}

float mpg_chroma_mean(const mpg_image_t *img, float x0, float y0, float x1, float y1, int step)
{
    if (!img || !img->p0 || step < 1 || img->w <= 0 || img->h <= 0 || img->fmt == MPG_FMT_GRAY8) return mpg_nanf();
    if (img->fmt == MPG_FMT_YUV420 && (!img->u || !img->v || img->uv_step <= 0)) return mpg_nanf();
    int px0, py0, px1, py1;
    if (!phys_box(img, x0, y0, x1, y1, &px0, &py0, &px1, &py1)) return mpg_nanf();
    uint32_t sum = 0, n = 0;
    for (int y = py0; y < py1; y += step) {
        for (int x = px0; x < px1; x += step) {
            int s;
            if (img->fmt == MPG_FMT_RGB888) {
                /* chroma magnitude of full-range BT.601: |U| + |V| with U = 0.564 (B - Y), V = 0.713 (R - Y), at 2^8 */
                const uint8_t *p = img->p0 + y * img->stride0 + 3 * x;
                const int yy = 77 * p[0] + 150 * p[1] + 29 * p[2];
                const int uu = (144 * (256 * p[2] - yy)) / 65536, vv = (183 * (256 * p[0] - yy)) / 65536;
                s = (uu < 0 ? -uu : uu) + (vv < 0 ? -vv : vv);
            } else {
                const int off = (y >> 1) * img->stride_uv + (x >> 1) * img->uv_step;
                const int uu = (int)img->u[off] - 128, vv = (int)img->v[off] - 128;
                s = (uu < 0 ? -uu : uu) + (vv < 0 ? -vv : vv);
            }
            sum += (uint32_t)s;
            ++n;
        }
    }
    return n ? (float)sum / (float)n : mpg_nanf();
}
