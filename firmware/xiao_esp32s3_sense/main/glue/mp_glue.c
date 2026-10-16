/* See mp_glue.h.  Port of dms/mcu_pipeline.py; arithmetic mirrors the numpy reference
 * (double precision for the sampling coordinates so the 1/32-px rounding agrees bit for bit). */
#include "mp_glue.h"

#include <math.h>
#include <string.h>

#define MP_CROP_MAX_SIDE 256   /* the largest crop side (the mesh input) */
#define INTER_BITS 5
#define INTER_TAB_SIZE (1 << INTER_BITS)
#define INTER_REMAP_COEF_BITS 15
#define INTER_REMAP_COEF_SCALE (1 << INTER_REMAP_COEF_BITS)

#ifdef ESP_PLATFORM
#include "esp_attr.h"   /* the tables live in PSRAM on the device: internal RAM is short */
#else
#define EXT_RAM_BSS_ATTR
#endif
EXT_RAM_BSS_ATTR static float s_anchors[MP_NUM_ANCHORS * 2];
EXT_RAM_BSS_ATTR static int16_t s_bilinear[INTER_TAB_SIZE][INTER_TAB_SIZE][4];
static int s_initialised = 0;

/* --------------------------------------------------------------------------- tables */
static void build_anchors(void)
{
    /* SsdAnchorsCalculator: strides 8, 16, 16, 16; aspect ratio 1 -> 2 anchors per cell per
     * layer; layers with equal stride are merged (stride 8: 16x16x2 = 512; stride 16: 8x8x6 = 384). */
    static const int strides[4] = {8, 16, 16, 16};
    int n = 0, layer = 0;
    while (layer < 4) {
        int same = layer, count = 0;
        while (same < 4 && strides[same] == strides[layer]) { count += 2; same++; }
        int fm = (MP_DETECTOR_SIZE + strides[layer] - 1) / strides[layer];
        for (int y = 0; y < fm; y++)
            for (int x = 0; x < fm; x++)
                for (int k = 0; k < count; k++) {
                    s_anchors[2 * n] = (float)(((double)x + 0.5) / fm);
                    s_anchors[2 * n + 1] = (float)(((double)y + 0.5) / fm);
                    n++;
                }
        layer = same;
    }
}

static int16_t sat16(int v) { return (int16_t)(v < -32768 ? -32768 : (v > 32767 ? 32767 : v)); }

static void build_bilinear(void)
{
    /* OpenCV initInterTab2D for ksize 2: coefficients in float32, rounded to int16 with the sum
     * forced to INTER_REMAP_COEF_SCALE by adjusting the last element (as cv does for ksize 2). */
    for (int i = 0; i < INTER_TAB_SIZE; i++) {
        float li0 = 1.0f - (float)i / INTER_TAB_SIZE, li1 = (float)i / INTER_TAB_SIZE;
        for (int j = 0; j < INTER_TAB_SIZE; j++) {
            float lj0 = 1.0f - (float)j / INTER_TAB_SIZE, lj1 = (float)j / INTER_TAB_SIZE;
            float f[4] = {li0 * lj0, li0 * lj1, li1 * lj0, li1 * lj1};
            int vals[4], isum = 0;
            for (int k = 0; k < 4; k++) {
                vals[k] = sat16((int)lrintf(f[k] * INTER_REMAP_COEF_SCALE));
                isum += vals[k];
            }
            if (isum != INTER_REMAP_COEF_SCALE) vals[3] -= isum - INTER_REMAP_COEF_SCALE;
            for (int k = 0; k < 4; k++) s_bilinear[i][j][k] = (int16_t)vals[k];
        }
    }
}

void mp_glue_init(void)
{
    if (s_initialised) return;
    build_anchors();
    build_bilinear();
    s_initialised = 1;
}

const float *mp_anchors(void) { mp_glue_init(); return s_anchors; }

/* --------------------------------------------------------------------------- geometry */
mp_roi_t mp_letterbox_roi(int width, int height, int out_w, int out_h)
{
    double sx = (double)width / out_w, sy = (double)height / out_h;
    double scale = sx > sy ? sx : sy;
    mp_roi_t r = {width / 2.0, height / 2.0, out_w * scale, out_h * scale, 0.0};
    return r;
}

void mp_rotated_rect_corners(const mp_roi_t *roi, double c[4][2])
{
    double b = cos(roi->rotation) * 0.5, a = sin(roi->rotation) * 0.5;
    c[0][0] = roi->cx - a * roi->h - b * roi->w; c[0][1] = roi->cy + b * roi->h - a * roi->w;
    c[1][0] = roi->cx + a * roi->h - b * roi->w; c[1][1] = roi->cy - b * roi->h - a * roi->w;
    c[2][0] = 2 * roi->cx - c[0][0];             c[2][1] = 2 * roi->cy - c[0][1];
    c[3][0] = 2 * roi->cx - c[1][0];             c[3][1] = 2 * roi->cy - c[1][1];
}

static inline void unpack_pixel(const mp_image_t *img, const uint8_t *p, int rgb[3])
{
    if (img->format == MP_PIX_RGB888) {
        rgb[0] = p[0]; rgb[1] = p[1]; rgb[2] = p[2];
    } else {
        /* esp32-camera RGB565: high byte first; expansion exactly as its fmt2rgb888 (no low-bit replication) */
        int hb = p[0], lb = p[1];
        rgb[0] = hb & 0xF8;
        rgb[1] = ((hb & 0x07) << 5) | ((lb & 0xE0) >> 3);
        rgb[2] = (lb & 0x1F) << 3;
    }
}

static inline void fetch_pixel(const mp_image_t *img, int x, int y, int rgb[3])
{
    if (x < 0 || y < 0 || x >= img->width || y >= img->height) { rgb[0] = rgb[1] = rgb[2] = 0; return; }
    if (img->format == MP_PIX_RGB888) {
        const uint8_t *p = img->data + ((size_t)y * img->width + x) * 3;
        rgb[0] = p[0]; rgb[1] = p[1]; rgb[2] = p[2];
    } else {
        /* esp32-camera RGB565: high byte first; expansion exactly as its fmt2rgb888 (no low-bit replication) */
        const uint8_t *p = img->data + ((size_t)y * img->width + x) * 2;
        int hb = p[0], lb = p[1];
        rgb[0] = hb & 0xF8;
        rgb[1] = ((hb & 0x07) << 5) | ((lb & 0xE0) >> 3);
        rgb[2] = (lb & 0x1F) << 3;
    }
}

void mp_crop_rotated_rect(const mp_image_t *img, const mp_roi_t *roi, int out_w, int out_h,
                          uint8_t *out_u8, int8_t *out_i8)
{
    double c[4][2];
    mp_glue_init();
    mp_rotated_rect_corners(roi, c);
    const double p0x = c[0][0], p0y = c[0][1], p1x = c[1][0], p1y = c[1][1], p2x = c[2][0], p2y = c[2][1];
    const double dux = p2x - p1x, duy = p2y - p1y, dvx = p0x - p1x, dvy = p0y - p1y;
    /* The source coordinate is ((p1 + fu*du) + fv*dv) * 32 in double.  Scaling by 32 is exact and
     * commutes with the rounding of the addition, so per pixel one double add + lrint reproduces
     * the original bit for bit while the (p1 + fu*du) * 32 column terms are computed once per
     * crop (the per-pixel form cost ~11 libgcc double calls on the FPU-less-for-double Xtensa). */
    EXT_RAM_BSS_ATTR static double ax32[MP_CROP_MAX_SIDE];
    EXT_RAM_BSS_ATTR static double ay32[MP_CROP_MAX_SIDE];
    if (out_w > MP_CROP_MAX_SIDE) out_w = MP_CROP_MAX_SIDE;
    for (int u = 0; u < out_w; u++) {
        double fu = (double)u / out_w;
        ax32[u] = (p1x + fu * dux) * INTER_TAB_SIZE;
        ay32[u] = (p1y + fu * duy) * INTER_TAB_SIZE;
    }
    const int interior_w = img->width - 1, interior_h = img->height - 1;
    const size_t bpp = img->format == MP_PIX_RGB888 ? 3 : 2;
    if (dvx == 0.0 && duy == 0.0 && img->format == MP_PIX_RGB565_BE) {
        /* axis-aligned (the detector's letterbox): the sample column depends on u only, the row on v
         * only - (p1y + fu * 0) * 32 is p1y * 32 for every u and fv * 0 * 32 adds a zero - so the
         * same lrint values come from one table per axis, and the pixel loop is integer only */
        EXT_RAM_BSS_ATTR static int col_x0[MP_CROP_MAX_SIDE];
        EXT_RAM_BSS_ATTR static int col_fx[MP_CROP_MAX_SIDE];
        for (int u = 0; u < out_w; u++) {
            long X = lrint(ax32[u] + 0.0);
            col_x0[u] = (int)(X >> INTER_BITS);
            col_fx[u] = (int)(X & (INTER_TAB_SIZE - 1));
        }
        size_t o = 0;
        for (int v = 0; v < out_h; v++) {
            const double fv = (double)v / out_h;
            const long Y = lrint(ay32[0] + fv * dvy * INTER_TAB_SIZE);
            const int y0 = (int)(Y >> INTER_BITS), fy = (int)(Y & (INTER_TAB_SIZE - 1));
            const int row_in = y0 >= 0 && y0 < interior_h;
            const uint8_t *row0 = row_in ? img->data + (size_t)y0 * img->width * 2 : NULL;
            const uint8_t *row1 = row_in ? row0 + (size_t)img->width * 2 : NULL;
            for (int u = 0; u < out_w; u++, o += 3) {
                const int x0 = col_x0[u];
                const int16_t *w = s_bilinear[fy][col_fx[u]];
                int p00[3], p01[3], p10[3], p11[3];
                if (row_in && x0 >= 0 && x0 < interior_w) {
                    unpack_pixel(img, row0 + (size_t)x0 * 2, p00); unpack_pixel(img, row0 + (size_t)x0 * 2 + 2, p01);
                    unpack_pixel(img, row1 + (size_t)x0 * 2, p10); unpack_pixel(img, row1 + (size_t)x0 * 2 + 2, p11);
                } else {
                    fetch_pixel(img, x0, y0, p00);
                    fetch_pixel(img, x0 + 1, y0, p01);
                    fetch_pixel(img, x0, y0 + 1, p10);
                    fetch_pixel(img, x0 + 1, y0 + 1, p11);
                }
                for (int ch = 0; ch < 3; ch++) {
                    int acc = p00[ch] * w[0] + p01[ch] * w[1] + p10[ch] * w[2] + p11[ch] * w[3];
                    int val = (acc + (1 << (INTER_REMAP_COEF_BITS - 1))) >> INTER_REMAP_COEF_BITS;
                    val = val < 0 ? 0 : (val > 255 ? 255 : val);
                    if (out_u8) out_u8[o + ch] = (uint8_t)val;
                    if (out_i8) out_i8[o + ch] = (int8_t)(val - 128);
                }
            }
        }
        return;
    }
    size_t o = 0;
    for (int v = 0; v < out_h; v++) {
        double fv = (double)v / out_h;
        double bx32 = fv * dvx * INTER_TAB_SIZE, by32 = fv * dvy * INTER_TAB_SIZE;
        for (int u = 0; u < out_w; u++) {
            long X = lrint(ax32[u] + bx32), Y = lrint(ay32[u] + by32);
            int x0 = (int)(X >> INTER_BITS), y0 = (int)(Y >> INTER_BITS);   /* arithmetic shift = floor */
            int fx = (int)(X & (INTER_TAB_SIZE - 1)), fy = (int)(Y & (INTER_TAB_SIZE - 1));
            const int16_t *w = s_bilinear[fy][fx];
            int p00[3], p01[3], p10[3], p11[3];
            if (x0 >= 0 && y0 >= 0 && x0 < interior_w && y0 < interior_h) {
                /* interior: no bounds checks (99 % of the pixels) */
                const uint8_t *row0 = img->data + ((size_t)y0 * img->width + x0) * bpp;
                const uint8_t *row1 = row0 + (size_t)img->width * bpp;
                unpack_pixel(img, row0, p00); unpack_pixel(img, row0 + bpp, p01);
                unpack_pixel(img, row1, p10); unpack_pixel(img, row1 + bpp, p11);
            } else {
                fetch_pixel(img, x0, y0, p00);
                fetch_pixel(img, x0 + 1, y0, p01);
                fetch_pixel(img, x0, y0 + 1, p10);
                fetch_pixel(img, x0 + 1, y0 + 1, p11);
            }
            for (int ch = 0; ch < 3; ch++) {
                int acc = p00[ch] * w[0] + p01[ch] * w[1] + p10[ch] * w[2] + p11[ch] * w[3];
                int val = (acc + (1 << (INTER_REMAP_COEF_BITS - 1))) >> INTER_REMAP_COEF_BITS;
                val = val < 0 ? 0 : (val > 255 ? 255 : val);
                if (out_u8) out_u8[o] = (uint8_t)val;
                if (out_i8) out_i8[o] = (int8_t)(val - 128);
                o++;
            }
        }
    }
}

/* --------------------------------------------------------------------------- detector */
float mp_sigmoid_clipped(float logit)
{
    if (logit > MP_SCORE_CLIP) logit = MP_SCORE_CLIP;
    if (logit < -MP_SCORE_CLIP) logit = -MP_SCORE_CLIP;
    return 1.0f / (1.0f + expf(-logit));
}

int mp_decode_detections(const float *regressors, const float *scores, float min_score,
                         mp_detection_t *out, int max_out)
{
    mp_glue_init();
    int n = 0;
    for (int i = 0; i < MP_NUM_ANCHORS; i++) {
        float s = mp_sigmoid_clipped(scores[i]);
        if (s < min_score) continue;
        mp_detection_t d;
        const float *r = regressors + 16 * i;
        float ax = s_anchors[2 * i], ay = s_anchors[2 * i + 1];
        float cx = r[0] / MP_DETECTOR_SIZE + ax, cy = r[1] / MP_DETECTOR_SIZE + ay;
        float w = r[2] / MP_DETECTOR_SIZE, h = r[3] / MP_DETECTOR_SIZE;
        d.score = s;
        d.box[0] = cx - w / 2; d.box[1] = cy - h / 2; d.box[2] = cx + w / 2; d.box[3] = cy + h / 2;
        for (int k = 0; k < MP_NUM_KEYPOINTS; k++) {
            d.kp[k][0] = r[4 + 2 * k] / MP_DETECTOR_SIZE + ax;
            d.kp[k][1] = r[5 + 2 * k] / MP_DETECTOR_SIZE + ay;
        }
        if (n < max_out) {
            out[n++] = d;
        } else {
            /* keep the max_out best: replace the weakest if this one is stronger */
            int weakest = 0;
            for (int j = 1; j < n; j++) if (out[j].score < out[weakest].score) weakest = j;
            if (out[weakest].score < s) out[weakest] = d;
        }
    }
    return n;
}

static float iou(const float *a, const float *b)
{
    float ix = fminf(a[2], b[2]) - fmaxf(a[0], b[0]); if (ix < 0) ix = 0;
    float iy = fminf(a[3], b[3]) - fmaxf(a[1], b[1]); if (iy < 0) iy = 0;
    float inter = ix * iy;
    float uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return uni > 0 ? inter / uni : 0.0f;
}

int mp_weighted_nms(const mp_detection_t *in, int n, float iou_threshold, mp_detection_t *out, int max_out)
{
    mp_detection_t rem[MP_MAX_DETECTIONS];
    int alive[MP_MAX_DETECTIONS];
    if (n > MP_MAX_DETECTIONS) n = MP_MAX_DETECTIONS;
    memcpy(rem, in, sizeof(mp_detection_t) * (size_t)n);
    for (int i = 0; i < n; i++) alive[i] = 1;
    int count = 0;
    for (;;) {
        int best = -1;
        for (int i = 0; i < n; i++)
            if (alive[i] && (best < 0 || rem[i].score > rem[best].score)) best = i;
        if (best < 0 || count >= max_out) break;
        mp_detection_t acc;
        memset(&acc, 0, sizeof(acc));
        double total = 0.0;
        double box[4] = {0, 0, 0, 0}, kp[MP_NUM_KEYPOINTS][2] = {{0}};
        for (int i = 0; i < n; i++) {
            if (!alive[i]) continue;
            if (iou(rem[i].box, rem[best].box) > iou_threshold) {
                total += rem[i].score;
                for (int k = 0; k < 4; k++) box[k] += (double)rem[i].box[k] * rem[i].score;
                for (int k = 0; k < MP_NUM_KEYPOINTS; k++) {
                    kp[k][0] += (double)rem[i].kp[k][0] * rem[i].score;
                    kp[k][1] += (double)rem[i].kp[k][1] * rem[i].score;
                }
                alive[i] = 0;
            }
        }
        acc.score = rem[best].score;
        for (int k = 0; k < 4; k++) acc.box[k] = (float)(box[k] / total);
        for (int k = 0; k < MP_NUM_KEYPOINTS; k++) { acc.kp[k][0] = (float)(kp[k][0] / total); acc.kp[k][1] = (float)(kp[k][1] / total); }
        out[count++] = acc;
    }
    return count;
}

void mp_unletterbox(mp_detection_t *det, const mp_roi_t *pad, int width, int height)
{
    det->box[0] = (float)(((det->box[0] - 0.5) * pad->w + pad->cx) / width);
    det->box[1] = (float)(((det->box[1] - 0.5) * pad->h + pad->cy) / height);
    det->box[2] = (float)(((det->box[2] - 0.5) * pad->w + pad->cx) / width);
    det->box[3] = (float)(((det->box[3] - 0.5) * pad->h + pad->cy) / height);
    for (int k = 0; k < MP_NUM_KEYPOINTS; k++) {
        det->kp[k][0] = (float)(((det->kp[k][0] - 0.5) * pad->w + pad->cx) / width);
        det->kp[k][1] = (float)(((det->kp[k][1] - 0.5) * pad->h + pad->cy) / height);
    }
}

/* --------------------------------------------------------------------------- ROI */
static double rotation_from_points(double x0, double y0, double x1, double y1)
{
    /* DetectionsToRectsCalculator::ComputeRotation, target angle 0, NormalizeRadians */
    double r = -atan2(-(y1 - y0), x1 - x0);
    return r - 2 * M_PI * floor((r - (-M_PI)) / (2 * M_PI));
}

static mp_roi_t transform_rect(double cx, double cy, double w, double h, double rotation)
{
    double side = (w > h ? w : h) * MP_ROI_SCALE;
    mp_roi_t r = {cx, cy, side, side, rotation};
    return r;
}

mp_roi_t mp_detection_to_roi(const mp_detection_t *det, int width, int height)
{
    double x0 = (double)det->kp[MP_KP_RIGHT_EYE][0] * width, y0 = (double)det->kp[MP_KP_RIGHT_EYE][1] * height;
    double x1 = (double)det->kp[MP_KP_LEFT_EYE][0] * width, y1 = (double)det->kp[MP_KP_LEFT_EYE][1] * height;
    double cx = 0.5 * ((double)det->box[0] + det->box[2]) * width;
    double cy = 0.5 * ((double)det->box[1] + det->box[3]) * height;
    return transform_rect(cx, cy, ((double)det->box[2] - det->box[0]) * width, ((double)det->box[3] - det->box[1]) * height,
                          rotation_from_points(x0, y0, x1, y1));
}

int mp_face_ref_live(const mp_face_ref_t *ref, double t, double accept_s)
{
    if (!ref || !ref->valid || !isfinite(t) || !isfinite(ref->t)) return 0;
    const double age = t - ref->t;
    return age >= 0.0 && age <= accept_s;
}

int mp_pick_face(const mp_roi_t *rois, const float *scores, int n, const mp_face_ref_t *ref, int ref_live, double box, double ratio,
                 int width, int *keep)
{
    *keep = 1;
    if (n <= 0) return -1;
    const int test = ref_live && ref && ref->w > 0.0 && width > 0;
    int best_any = 0, best_ok = -1;
    for (int i = 0; i < n; ++i) {
        if (scores[i] > scores[best_any]) best_any = i;
        const int other = test && hypot(rois[i].cx - ref->cx, rois[i].cy - ref->cy) / (double)width > box &&
                          rois[i].w / ref->w < 1.0 - ratio;
        if (!other && (best_ok < 0 || scores[i] > scores[best_ok])) best_ok = i;
    }
    if (best_ok >= 0) return best_ok;
    *keep = 0;
    return best_any;
}

mp_roi_t mp_landmarks_to_roi(const float *landmarks, int width, int height)
{
    /* the extremes of the float coordinates, then scaled: x -> (double)x * width is monotonic, so
     * this equals the extremes of the scaled values without 478 x 4 software-double operations */
    float fxmin = 1e30f, fxmax = -1e30f, fymin = 1e30f, fymax = -1e30f;
    for (int i = 0; i < MP_NUM_LANDMARKS; i++) {
        const float x = landmarks[3 * i], y = landmarks[3 * i + 1];
        if (x < fxmin) fxmin = x;
        if (x > fxmax) fxmax = x;
        if (y < fymin) fymin = y;
        if (y > fymax) fymax = y;
    }
    const double xmin = (double)fxmin * width, xmax = (double)fxmax * width, ymin = (double)fymin * height, ymax = (double)fymax * height;
    double x0 = (double)landmarks[3 * MP_LM_RIGHT_EYE_OUTER] * width, y0 = (double)landmarks[3 * MP_LM_RIGHT_EYE_OUTER + 1] * height;
    double x1 = (double)landmarks[3 * MP_LM_LEFT_EYE_OUTER] * width, y1 = (double)landmarks[3 * MP_LM_LEFT_EYE_OUTER + 1] * height;
    return transform_rect(0.5 * (xmin + xmax), 0.5 * (ymin + ymax), xmax - xmin, ymax - ymin,
                          rotation_from_points(x0, y0, x1, y1));
}

void mp_project_landmarks(const float *raw, const mp_roi_t *roi, int width, int height, float *landmarks)
{
    double c = cos(roi->rotation), s = sin(roi->rotation);
    for (int i = 0; i < MP_NUM_LANDMARKS; i++) {
        double x = (double)raw[3 * i] / MP_MESH_SIZE - 0.5;
        double y = (double)raw[3 * i + 1] / MP_MESH_SIZE - 0.5;
        double z = (double)raw[3 * i + 2] / MP_MESH_SIZE;
        double nx = c * x - s * y, ny = s * x + c * y;
        landmarks[3 * i] = (float)((nx * roi->w + roi->cx) / width);
        landmarks[3 * i + 1] = (float)((ny * roi->h + roi->cy) / height);
        landmarks[3 * i + 2] = (float)(z * roi->w / width);
    }
}
