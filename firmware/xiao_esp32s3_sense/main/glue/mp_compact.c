/* The compact face / eye models' crop, eye rectangles and projections (mp_glue.h);
 * dms/compact_pipeline.py is the reference (tests/test_compact_crop.py compares the two).  Per-pixel
 * coordinates are float32 in the reference's operation order without fused multiply-adds (the file
 * is compiled with -ffp-contract=off: main/CMakeLists.txt, host/CMakeLists.txt), the bilinear
 * weights in 1/256-pixel fixed point, so the two agree bit for bit. */
#include <math.h>
#include <string.h>

#include "mp_glue.h"


const uint16_t MP_RIGHT_EYE_SLOTS[MP_EYE_POINTS] = {33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
                                                    468, 471, 470, 469, 472};
const uint16_t MP_LEFT_EYE_SLOTS[MP_EYE_POINTS] = {263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
                                                   473, 474, 475, 476, 477};

/* esp32-camera RGB565 (high byte first) read as a little-endian 16-bit word v: hb = v & 0xff,
 * lb = v >> 8; expanded without low-bit replication (as mp_glue.c) */
#define R565(v) ((int)((v) & 0xF8))
#define G565(v) ((int)((((v) & 7) << 5) | (((v) >> 11) & 0x1C)))
#define B565(v) ((int)(((v) >> 5) & 0xF8))

static inline void src_pixel(const mp_image_t *img, int x, int y, int rgb[3])
{
    if (x < 0 || y < 0 || x >= img->width || y >= img->height) { rgb[0] = rgb[1] = rgb[2] = 0; return; }
    if (img->format == MP_PIX_RGB888) {
        const uint8_t *p = img->data + ((size_t)y * img->width + x) * 3;
        rgb[0] = p[0]; rgb[1] = p[1]; rgb[2] = p[2];
    } else {
        const uint8_t *p = img->data + ((size_t)y * img->width + x) * 2;
        const unsigned v = (unsigned)p[0] | ((unsigned)p[1] << 8);
        rgb[0] = R565(v); rgb[1] = G565(v); rgb[2] = B565(v);
    }
}

static inline int ifloorf(float t)
{
    int i = (int)t;
    return (t < (float)i) ? i - 1 : i;
}

static inline int8_t lerp_q(int p00, int p01, int p10, int p11, int fx, int fy)
{
    const int top = p00 * (256 - fx) + p01 * fx;
    const int bot = p10 * (256 - fx) + p11 * fx;
    return (int8_t)(((top * (256 - fy) + bot * fy + 32768) >> 16) - 128);
}

/* One output row's in-frame pixels from an RGB565 frame (pixels whose 2 x 2 source block leaves the
 * frame are skipped: the caller fills them).  Integer-exact rewrite of lerp_q: the bilinear sum
 *     R00 gx gy + R01 fx gy + R10 gx fy + R11 fx fy = (R00 gx + R01 fx) gy + (R10 gx + R11 fx) fy
 * is evaluated with two 16-bit lanes per 32-bit word: each source column's top and bottom pixel
 * are packed (top << 16 | bottom), one channel extracted for both lanes with one mask, and the
 * horizontal pass (x gx + x' fx <= 252 * 256 < 2^16, so the lanes never carry into each other)
 * gives the top and bottom sums of a channel with two multiplies.  Bit-identical to the
 * per-channel form (dms/compact_pipeline.py), ~2.5x faster.  px: per output pixel {X, Y, output
 * offset} (one pointer walks the row: fewer live registers, fewer spills per pixel). */
static inline __attribute__((always_inline)) void row565_body(const uint16_t *frame, int W, unsigned xmax, unsigned ymax, const int *px,
                                                              int n, int8_t *orow, const int check)
{
    const uint16_t *const below = frame + W;   /* the next source row */
    const int *const end = px + 3 * n;
    for (; px < end; px += 3) {
        const int X = px[0], Y = px[1];
        const unsigned x0 = (unsigned)(X >> 8), y0 = (unsigned)(Y >> 8);
        if (check && (x0 >= xmax || y0 >= ymax)) continue;
        const uint32_t fx = (uint32_t)X & 255u, fy = (uint32_t)Y & 255u, gx = 256u - fx, gy = 256u - fy;
        const unsigned off = y0 * (unsigned)W + x0;
        const uint16_t *a = frame + off, *c = below + off;
        /* the camera's big-endian RGB565 read as little-endian words: hb = v & 0xff, lb = v >> 8 */
        const uint32_t pl = (uint32_t)a[0] << 16 | c[0];   /* left column: top | bottom */
        const uint32_t pr = (uint32_t)a[1] << 16 | c[1];   /* right column */
        /* R = hb & 0xF8, B = (v >> 5) & 0xF8, G = (hb & 7) << 5 | (lb >> 3) & 0x1C, per lane
         * ((v & 7) << 5 is taken as (v << 5) & 0xE0: the same bits) */
        const uint32_t rl = pl & 0x00F800F8u, rr = pr & 0x00F800F8u;
        const uint32_t bl = (pl >> 5) & 0x00F800F8u, br = (pr >> 5) & 0x00F800F8u;
        const uint32_t gl = ((pl << 5) & 0x00E000E0u) | ((pl >> 11) & 0x001C001Cu);
        const uint32_t gr = ((pr << 5) & 0x00E000E0u) | ((pr >> 11) & 0x001C001Cu);
        const uint32_t r = rl * gx + rr * fx, g = gl * gx + gr * fx, b = bl * gx + br * fx;   /* top << 16 | bottom */
        int8_t *o = orow + px[2];
        /* (sum + 32768) >> 16 is the 8-bit value v; v - 128 as int8 is the low byte of v + 128 */
        o[0] = (int8_t)(((r >> 16) * gy + (r & 0xFFFFu) * fy + 0x808000u) >> 16);
        o[1] = (int8_t)(((g >> 16) * gy + (g & 0xFFFFu) * fy + 0x808000u) >> 16);
        o[2] = (int8_t)(((b >> 16) * gy + (b & 0xFFFFu) * fy + 0x808000u) >> 16);
    }
}

static __attribute__((noinline)) void row565(const uint16_t *frame, int W, unsigned xmax, unsigned ymax, const int *px, int n, int8_t *orow)
{
    row565_body(frame, W, xmax, ymax, px, n, orow, 1);
}

/* the same for a row whose samples are all inside the frame (no bounds test) */
static __attribute__((noinline)) void row565_inside(const uint16_t *frame, int W, const int *px, int n, int8_t *orow)
{
    row565_body(frame, W, 0, 0, px, n, orow, 0);
}

/* static, not on the stack: a 5-KB frame puts every spilled local out of reach of the load / store
 * immediates (l32r + add per access) and slows the pixel loop ~4x.  One caller at a time (the
 * pipeline task); a second task crops with its own workspace (mp_crop_compact_ws / _rows) */
static mp_crop_ws_t s_ws;

int mp_crop_compact(const mp_image_t *img, const mp_rect_t *r, int out_w, int out_h, int s2d, int8_t *out)
{
    return mp_crop_compact_rows(img, r, out_w, out_h, s2d, out, NULL, 0, out_h);
}

int mp_crop_compact_ws(const mp_image_t *img, const mp_rect_t *r, int out_w, int out_h, int s2d, int8_t *out, mp_crop_ws_t *ws)
{
    return mp_crop_compact_rows(img, r, out_w, out_h, s2d, out, ws, 0, out_h);
}

int mp_crop_compact_rows(const mp_image_t *img, const mp_rect_t *r, int out_w, int out_h, int s2d, int8_t *out, mp_crop_ws_t *ws, int v0,
                         int v1)
{
    if (out_w > MP_CROP_MAX_COLS || v0 < 0 || v1 > out_h || v0 > v1) return -1;
    if (!ws) ws = &s_ws;
    const float c = (float)cos((double)r->rotation), s = (float)sin((double)r->rotation);
    const float fw = (float)out_w, fh = (float)out_h, rw = r->w, rh = r->h, cx = r->cx, cy = r->cy;
    const int W = img->width, H = img->height, bw = out_w / s2d;
    const int fast565 = img->format != MP_PIX_RGB888 && (((uintptr_t)img->data & 1u) == 0);
    const uint16_t *frame = (const uint16_t *)(const void *)img->data;
    /* per column: the first float operation of each coordinate, cx + c qx and cy + s qx (the same
     * float operations as per pixel: the reference adds them first), and the space-to-depth output
     * offsets - no divide in the pixel loop (the FPU has none) */
    float *const axy = ws->axy;
    int *const px = ws->px;
    for (int u = 0; u < out_w; ++u) {
        const float uu = r->flip ? (float)(out_w - 1) - (float)u : (float)u;
        const float qx = (uu / fw - 0.5f) * rw;
        const float cqx = c * qx, sqx = s * qx;
        axy[2 * u] = cx + cqx;
        axy[2 * u + 1] = cy + sqx;
        px[3 * u + 2] = ((u / s2d) * s2d * s2d + (u % s2d)) * 3;
    }
    for (int v = v0; v < v1; ++v) {
        const float qy = ((float)v / fh - 0.5f) * rh;
        const float sqy = s * qy, cqy = c * qy;
        int8_t *orow = out + ((size_t)(v / s2d) * bw * s2d * s2d + (size_t)(v % s2d) * s2d) * 3;
        /* two passes per row - the float coordinates, then the integer sampling - so each loop keeps
         * its values in registers (one loop doing both spilled ~40 times per pixel) */
        for (int u = 0; u < out_w; ++u) {
            const float sx = axy[2 * u] - sqy, sy = axy[2 * u + 1] + cqy;   /* (cx + c qx) - s qy, (cy + s qx) + c qy */
            px[3 * u] = ifloorf(sx * 256.0f);
            px[3 * u + 1] = ifloorf(sy * 256.0f);
        }
        if (fast565) {
            /* the sample coordinates are monotonic in u (each a chain of monotonic float operations),
             * so the row's two ends are its extreme samples: both inside the frame, all are */
            const int *const last = px + 3 * (out_w - 1);
            if ((unsigned)(px[0] >> 8) < (unsigned)(W - 1) && (unsigned)(px[1] >> 8) < (unsigned)(H - 1) &&
                (unsigned)(last[0] >> 8) < (unsigned)(W - 1) && (unsigned)(last[1] >> 8) < (unsigned)(H - 1)) {
                row565_inside(frame, W, px, out_w, orow);
                continue;
            }
            row565(frame, W, (unsigned)(W - 1), (unsigned)(H - 1), px, out_w, orow);
        }
        for (int u = 0; u < out_w; ++u) {
            const int X = px[3 * u], Y = px[3 * u + 1];
            const int x0 = X >> 8, y0 = Y >> 8, fx = X & 255, fy = Y & 255;
            int8_t *o = orow + px[3 * u + 2];
            if (fast565 && (unsigned)x0 < (unsigned)(W - 1) && (unsigned)y0 < (unsigned)(H - 1)) {
                continue;   /* done by row565 */
            } else if (x0 < -1 || x0 >= W || y0 < -1 || y0 >= H) {
                /* the whole 2 x 2 block outside the frame (a letterbox's padding rows): four zero taps,
                 * lerp_q(0, 0, 0, 0) = -128 */
                o[0] = o[1] = o[2] = -128;
            } else {
                int p00[3], p01[3], p10[3], p11[3];
                src_pixel(img, x0, y0, p00);
                src_pixel(img, x0 + 1, y0, p01);
                src_pixel(img, x0, y0 + 1, p10);
                src_pixel(img, x0 + 1, y0 + 1, p11);
                for (int k = 0; k < 3; ++k) o[k] = lerp_q(p00[k], p01[k], p10[k], p11[k], fx, fy);
            }
        }
    }
    return 0;
}

void mp_eye_rects(const float *landmarks, int width, int height, mp_rect_t out[2])
{
    const double p33x = (double)landmarks[3 * 33] * width, p33y = (double)landmarks[3 * 33 + 1] * height;
    const double p263x = (double)landmarks[3 * 263] * width, p263y = (double)landmarks[3 * 263 + 1] * height;
    const double iod = hypot(p263x - p33x, p263y - p33y);
    const double rot = atan2(p263y - p33y, p263x - p33x);
    static const int OUTER[2] = {33, 263}, INNER[2] = {133, 362};
    for (int e = 0; e < 2; ++e) {
        const double ox = (double)landmarks[3 * OUTER[e]] * width, oy = (double)landmarks[3 * OUTER[e] + 1] * height;
        const double ix = (double)landmarks[3 * INNER[e]] * width, iy = (double)landmarks[3 * INNER[e] + 1] * height;
        double w = hypot(ox - ix, oy - iy);
        if (w < 0.25 * iod) w = 0.25 * iod;
        w *= MP_EYE_SCALE;
        out[e].cx = (float)(0.5 * (ox + ix));
        out[e].cy = (float)(0.5 * (oy + iy));
        out[e].w = (float)w;
        out[e].h = (float)(0.5 * w);
        out[e].rotation = (float)rot;
        out[e].flip = e == 0;
    }
}

void mp_project_points(const float *pts, int n, int stride, const mp_rect_t *r, int out_w, int out_h, int width, int height, float *dst,
                       int dst_stride)
{
    /* x' = flip ? out_w - 1 - x : x;  qx = (x' / out_w - 0.5) w,  qy = (y / out_h - 0.5) h;
     * (cx + c qx - s qy) / width, (cy + s qx + c qy) / height: affine in (x, y).  The coefficients
     * in double once, the points in float (the ESP32-S3 has no double unit: per point in double the
     * 478 face points took ~8 ms; float stays within 1e-4 px of it). */
    const double c = cos((double)r->rotation), s = sin((double)r->rotation);
    const double fx = r->flip ? -1.0 : 1.0, fo = r->flip ? (double)(out_w - 1) : 0.0;
    const double sx = (double)r->w / out_w, sy = (double)r->h / out_h;
    const double qx0 = fo * sx - 0.5 * r->w, qy0 = -0.5 * r->h;   /* qx = fx sx x + qx0, qy = sy y + qy0 */
    const float ax = (float)(c * fx * sx / width), bx = (float)(-s * sy / width), cx = (float)((r->cx + c * qx0 - s * qy0) / width);
    const float ay = (float)(s * fx * sx / height), by = (float)(c * sy / height), cy = (float)((r->cy + s * qx0 + c * qy0) / height);
    for (int i = 0; i < n; ++i) {
        const float x = pts[i * stride], y = pts[i * stride + 1];
        dst[i * dst_stride] = ax * x + bx * y + cx;
        dst[i * dst_stride + 1] = ay * x + by * y + cy;
    }
}
