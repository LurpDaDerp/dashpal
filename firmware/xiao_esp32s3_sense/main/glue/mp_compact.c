/* The compact face / eye models' crop, eye rectangles and projections (mp_glue.h);
 * dms/compact_pipeline.py is the reference (tests/test_compact_crop.py compares the two).  Per-pixel
 * coordinates are float32 in the reference's operation order without fused multiply-adds (the file
 * is compiled with -ffp-contract=off: main/CMakeLists.txt, host/CMakeLists.txt), the bilinear
 * weights in 1/256-pixel fixed point, so the two agree bit for bit. */
#include <math.h>
#include <string.h>

#include "mp_glue.h"

#define MP_CROP_MAX_COLS 256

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

/* One output row's in-frame pixels from an RGB565 frame: a small function of its own so its loop
 * keeps the four weights and the four source words in registers (inside mp_crop_compact the same
 * code spilled ~25 values per pixel).  Pixels whose 2 x 2 source block leaves the frame are skipped
 * (the caller fills them).  The two-stage lerp expanded into four weights is exactly lerp_q:
 * every product fits 32 bits. */
static __attribute__((noinline)) void row565(const uint16_t *frame, int W, unsigned xmax, unsigned ymax, const int *xs, const int *ys,
                                             const int *col_off, int n, int8_t *orow)
{
    for (int u = 0; u < n; ++u) {
        const int X = xs[u], Y = ys[u];
        const int x0 = X >> 8, y0 = Y >> 8;
        if ((unsigned)x0 >= xmax || (unsigned)y0 >= ymax) continue;
        const int fx = X & 255, fy = Y & 255, gx = 256 - fx, gy = 256 - fy;
        const uint16_t *a = frame + y0 * W + x0;
        const unsigned v00 = a[0], v01 = a[1], v10 = a[W], v11 = a[W + 1];
        const int w00 = gx * gy, w01 = fx * gy, w10 = gx * fy, w11 = fx * fy;
        int8_t *o = orow + col_off[u];
        o[0] = (int8_t)(((R565(v00) * w00 + R565(v01) * w01 + R565(v10) * w10 + R565(v11) * w11 + 32768) >> 16) - 128);
        o[1] = (int8_t)(((G565(v00) * w00 + G565(v01) * w01 + G565(v10) * w10 + G565(v11) * w11 + 32768) >> 16) - 128);
        o[2] = (int8_t)(((B565(v00) * w00 + B565(v01) * w01 + B565(v10) * w10 + B565(v11) * w11 + 32768) >> 16) - 128);
    }
}

int mp_crop_compact(const mp_image_t *img, const mp_rect_t *r, int out_w, int out_h, int s2d, int8_t *out)
{
    if (out_w > MP_CROP_MAX_COLS) return -1;
    const float c = (float)cos((double)r->rotation), s = (float)sin((double)r->rotation);
    const float fw = (float)out_w, fh = (float)out_h, rw = r->w, rh = r->h, cx = r->cx, cy = r->cy;
    const int W = img->width, H = img->height, bw = out_w / s2d;
    const int fast565 = img->format != MP_PIX_RGB888 && (((uintptr_t)img->data & 1u) == 0);
    const uint16_t *frame = (const uint16_t *)(const void *)img->data;
    /* per column / per row: the rotated offsets (the same float operations as per pixel) and the
     * space-to-depth output offsets - no divide in the pixel loop (the FPU has none).  Static, not
     * on the stack: a 3-KB frame puts every spilled local out of reach of the load / store
     * immediates (l32r + add per access) and slows the pixel loop ~4x.  One caller at a time (the
     * pipeline task). */
    static float cqxs[MP_CROP_MAX_COLS], sqxs[MP_CROP_MAX_COLS];
    static int col_off[MP_CROP_MAX_COLS];
    for (int u = 0; u < out_w; ++u) {
        const float uu = r->flip ? (float)(out_w - 1) - (float)u : (float)u;
        const float qx = (uu / fw - 0.5f) * rw;
        cqxs[u] = c * qx;
        sqxs[u] = s * qx;
        col_off[u] = ((u / s2d) * s2d * s2d + (u % s2d)) * 3;
    }
    static int xs[MP_CROP_MAX_COLS], ys[MP_CROP_MAX_COLS];
    for (int v = 0; v < out_h; ++v) {
        const float qy = ((float)v / fh - 0.5f) * rh;
        const float sqy = s * qy, cqy = c * qy;
        int8_t *orow = out + ((size_t)(v / s2d) * bw * s2d * s2d + (size_t)(v % s2d) * s2d) * 3;
        /* two passes per row - the float coordinates, then the integer sampling - so each loop keeps
         * its values in registers (one loop doing both spilled ~40 times per pixel) */
        for (int u = 0; u < out_w; ++u) {
            float sx = cx + cqxs[u];
            sx = sx - sqy;
            float sy = cy + sqxs[u];
            sy = sy + cqy;
            xs[u] = ifloorf(sx * 256.0f);
            ys[u] = ifloorf(sy * 256.0f);
        }
        if (fast565) row565(frame, W, (unsigned)(W - 1), (unsigned)(H - 1), xs, ys, col_off, out_w, orow);
        for (int u = 0; u < out_w; ++u) {
            const int X = xs[u], Y = ys[u];
            const int x0 = X >> 8, y0 = Y >> 8, fx = X & 255, fy = Y & 255;
            int8_t *o = orow + col_off[u];
            if (fast565 && (unsigned)x0 < (unsigned)(W - 1) && (unsigned)y0 < (unsigned)(H - 1)) {
                continue;   /* done by row565 */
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
