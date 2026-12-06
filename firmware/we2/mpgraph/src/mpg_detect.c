/* Face detector post-processing and ROI maths (note F sections 2-4): anchors, decode, weighted NMS, projection,
 * detection -> ROI, landmarks -> ROI. */
#include <float.h>
#include <string.h>

#include "mpg_internal.h"

/* SsdAnchorsCalculator with the short-range options: num_layers 4, strides 8, 16, 16, 16, aspect ratio 1 plus the
 * interpolated anchor, anchor offset 0.5, fixed anchor size (w = h = 1, so the scales do not matter). */
void mpg_anchors_blazeface_short(float anchors[MPG_NUM_ANCHORS][2])
{
    static const int strides[4] = {8, 16, 16, 16};
    int n = 0;
    int layer = 0;
    while (layer < 4) {
        int last = layer;
        int per_cell = 0;
        while (last < 4 && strides[last] == strides[layer]) {
            per_cell += 2;   /* aspect ratio 1.0 + interpolated scale */
            ++last;
        }
        const int stride = strides[layer];
        const int fm = (MPG_DET_SIZE + stride - 1) / stride;
        for (int y = 0; y < fm; ++y)
            for (int x = 0; x < fm; ++x)
                for (int a = 0; a < per_cell; ++a) {
                    anchors[n][0] = ((float)x + 0.5f) / (float)fm;
                    anchors[n][1] = ((float)y + 0.5f) / (float)fm;
                    ++n;
                }
        layer = last;
    }
}

int mpg_detector_decode(const mpg_tensor_t *reg, const mpg_tensor_t *sc, const float anchors[MPG_NUM_ANCHORS][2],
                        float min_score, mpg_detection_t *out, int max_out)
{
    if (!reg || !sc || !anchors || !out || max_out < 0 || (!reg->f && !reg->q) || (!sc->f && !sc->q)) return MPG_ERR_ARG;
    if (max_out == 0) return 0;
    int n = 0;
    int low = -1;   /* once out is full: index of its lowest score (the slot a better candidate replaces) */
    for (int i = 0; i < MPG_NUM_ANCHORS; ++i) {
        float logit = mpg_tensor_at(sc, i);
        if (!(logit == logit)) continue;
        if (logit < -100.0f) logit = -100.0f;
        if (logit > 100.0f) logit = 100.0f;
        const float score = mpg_sigmoid(logit);
        if (!(score >= min_score)) continue;   /* MediaPipe drops score < threshold */
        const int b = i * MPG_DET_COORDS;
        const float ax = anchors[i][0], ay = anchors[i][1];
        const float xc = mpg_tensor_at(reg, b + 0) / (float)MPG_DET_SIZE + ax;
        const float yc = mpg_tensor_at(reg, b + 1) / (float)MPG_DET_SIZE + ay;
        const float w = mpg_tensor_at(reg, b + 2) / (float)MPG_DET_SIZE;
        const float h = mpg_tensor_at(reg, b + 3) / (float)MPG_DET_SIZE;
        if (!(w >= 0.0f) || !(h >= 0.0f) || !isfinite(xc) || !isfinite(yc) || !isfinite(w) || !isfinite(h)) continue;
        mpg_detection_t *d;
        if (n < max_out) {
            d = &out[n++];
        } else {
            /* full: keep the max_out highest scores (a later, stronger anchor replaces the weakest kept one; on equal
             * scores the earlier anchor stays) */
            if (low < 0) {
                low = 0;
                for (int j = 1; j < n; ++j)
                    if (out[j].score < out[low].score) low = j;
            }
            if (!(score > out[low].score)) continue;
            d = &out[low];
            low = -1;
        }
        d->xmin = xc - w / 2.0f;
        d->ymin = yc - h / 2.0f;
        d->xmax = xc + w / 2.0f;
        d->ymax = yc + h / 2.0f;
        for (int k = 0; k < MPG_DET_KEYPOINTS; ++k) {
            d->kp[k][0] = mpg_tensor_at(reg, b + 4 + 2 * k) / (float)MPG_DET_SIZE + ax;
            d->kp[k][1] = mpg_tensor_at(reg, b + 5 + 2 * k) / (float)MPG_DET_SIZE + ay;
        }
        d->score = score;
    }
    return n;
}

static float iou_box(const mpg_detection_t *a, const mpg_detection_t *b)
{
    const float ix0 = a->xmin > b->xmin ? a->xmin : b->xmin;
    const float iy0 = a->ymin > b->ymin ? a->ymin : b->ymin;
    const float ix1 = a->xmax < b->xmax ? a->xmax : b->xmax;
    const float iy1 = a->ymax < b->ymax ? a->ymax : b->ymax;
    if (ix1 < ix0 || iy1 < iy0) return 0.0f;
    const float inter = (ix1 - ix0) * (iy1 - iy0);
    const float u = (a->xmax - a->xmin) * (a->ymax - a->ymin) + (b->xmax - b->xmin) * (b->ymax - b->ymin) - inter;
    return u > 0.0f ? inter / u : 0.0f;
}

int mpg_nms_weighted(mpg_detection_t *dets, int n, float thr, int *idx, mpg_detection_t *out, int max_out)
{
    if (n < 0 || (n > 0 && (!dets || !idx || !out))) return MPG_ERR_ARG;
    /* stable insertion sort of indices by score, descending */
    for (int i = 0; i < n; ++i) {
        int j = i;
        while (j > 0 && dets[idx[j - 1]].score < dets[i].score) {
            idx[j] = idx[j - 1];
            --j;
        }
        idx[j] = i;
    }
    int remaining = n;   /* idx[0 .. remaining) holds the remaining detections in score order */
    int nout = 0;
    while (remaining > 0 && nout < max_out) {
        const mpg_detection_t *top = &dets[idx[0]];
        float tw = 0.0f, x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f, kp[MPG_DET_KEYPOINTS][2];
        memset(kp, 0, sizeof kp);
        int keep = 0;
        for (int r = 0; r < remaining; ++r) {
            const mpg_detection_t *d = &dets[idx[r]];
            if (iou_box(d, top) > thr) {
                const float s = d->score;
                tw += s;
                x0 += d->xmin * s;
                y0 += d->ymin * s;
                x1 += d->xmax * s;
                y1 += d->ymax * s;
                for (int k = 0; k < MPG_DET_KEYPOINTS; ++k) {
                    kp[k][0] += d->kp[k][0] * s;
                    kp[k][1] += d->kp[k][1] * s;
                }
            } else {
                idx[keep++] = idx[r];
            }
        }
        mpg_detection_t *o = &out[nout++];
        *o = *top;
        if (tw > 0.0f) {
            o->xmin = x0 / tw;
            o->ymin = y0 / tw;
            o->xmax = x1 / tw;
            o->ymax = y1 / tw;
            for (int k = 0; k < MPG_DET_KEYPOINTS; ++k) {
                o->kp[k][0] = kp[k][0] / tw;
                o->kp[k][1] = kp[k][1] / tw;
            }
        }
        if (keep == remaining) break;   /* nothing removed */
        remaining = keep;
    }
    return nout;
}

mpg_roi_t mpg_letterbox_roi(int img_w, int img_h)
{
    mpg_roi_t r;
    r.cx = 0.5f * (float)img_w;
    r.cy = 0.5f * (float)img_h;
    float w = (float)img_w, h = (float)img_h;
    /* PadRoi with tensor aspect 1: enlarge the short side */
    if (h / w < 1.0f) h = w;
    else w = h;
    r.w = w;
    r.h = h;
    r.rotation = 0.0f;
    return r;
}

/* GetRotatedSubRectToRectTransformMatrix (no flip), normalised in and out */
static void roi_map(const mpg_roi_t *roi, int img_w, int img_h, float x, float y, float *ox, float *oy)
{
    const float a = roi->w, b = roi->h, c = cosf(roi->rotation), d = sinf(roi->rotation), e = roi->cx, f = roi->cy;
    const float W = (float)img_w, H = (float)img_h;
    *ox = (a * c / W) * x + (-b * d / W) * y + (-0.5f * a * c + 0.5f * b * d + e) / W;
    *oy = (a * d / H) * x + (b * c / H) * y + (-0.5f * b * c - 0.5f * a * d + f) / H;
}

void mpg_detection_project(const mpg_detection_t *in, const mpg_roi_t *roi, int img_w, int img_h, mpg_detection_t *out)
{
    mpg_detection_t o = *in;
    const float cx[4] = {in->xmin, in->xmax, in->xmax, in->xmin};
    const float cy[4] = {in->ymin, in->ymin, in->ymax, in->ymax};
    float x0 = FLT_MAX, y0 = FLT_MAX, x1 = -FLT_MAX, y1 = -FLT_MAX;
    for (int i = 0; i < 4; ++i) {
        float px, py;
        roi_map(roi, img_w, img_h, cx[i], cy[i], &px, &py);
        if (px < x0) x0 = px;
        if (px > x1) x1 = px;
        if (py < y0) y0 = py;
        if (py > y1) y1 = py;
    }
    o.xmin = x0;
    o.ymin = y0;
    o.xmax = x1;
    o.ymax = y1;
    for (int k = 0; k < MPG_DET_KEYPOINTS; ++k) roi_map(roi, img_w, img_h, in->kp[k][0], in->kp[k][1], &o.kp[k][0], &o.kp[k][1]);
    *out = o;
}

int mpg_detection_largest(const mpg_detection_t *dets, int n, int img_w, int img_h)
{
    int best = -1;
    float best_a = -1.0f;
    for (int i = 0; i < n; ++i) {
        const float a = (dets[i].xmax - dets[i].xmin) * (float)img_w * (dets[i].ymax - dets[i].ymin) * (float)img_h;
        if (a > best_a) {
            best_a = a;
            best = i;
        }
    }
    return best;
}

/* DetectionsToRectsCalculator (normalised, DEFAULT conversion) + RectTransformationCalculator, with a normalised box
 * (x0, y0, w, h) and the rotation keypoints in normalised image coordinates. */
static mpg_roi_t rect_from_box(float bx, float by, float bw, float bh, float sx, float sy, float ex, float ey, int square_long,
                               int img_w, int img_h)
{
    const float W = (float)img_w, H = (float)img_h;
    float xc = bx + bw / 2.0f, yc = by + bh / 2.0f;
    const float x0 = sx * W, y0 = sy * H, x1 = ex * W, y1 = ey * H;
    const float rot = mpg_normalize_radians(0.0f - atan2f(-(y1 - y0), x1 - x0));
    float w = bw, h = bh;
    if (square_long) {
        const float ls = (w * W > h * H) ? w * W : h * H;
        w = ls / W;
        h = ls / H;
    }
    w *= 1.5f;
    h *= 1.5f;
    mpg_roi_t r;
    r.cx = xc * W;
    r.cy = yc * H;
    r.w = w * W;
    r.h = h * H;
    r.rotation = rot;
    return r;
}

mpg_roi_t mpg_roi_from_detection(const mpg_detection_t *d, int img_w, int img_h)
{
    return rect_from_box(d->xmin, d->ymin, d->xmax - d->xmin, d->ymax - d->ymin, d->kp[0][0], d->kp[0][1], d->kp[1][0], d->kp[1][1],
                         0, img_w, img_h);
}

mpg_roi_t mpg_roi_from_landmarks(const float *lm, int img_w, int img_h)
{
    float x0 = FLT_MAX, y0 = FLT_MAX, x1 = FLT_MIN, y1 = FLT_MIN;   /* LandmarksToDetectionCalculator starts at float min */
    for (int i = 0; i < MPG_NUM_LANDMARKS; ++i) {
        const float x = lm[3 * i], y = lm[3 * i + 1];
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
    }
    return rect_from_box(x0, y0, x1 - x0, y1 - y0, lm[3 * 33], lm[3 * 33 + 1], lm[3 * 263], lm[3 * 263 + 1], 1, img_w, img_h);
}

mpg_roi_t mpg_roi_from_landmarks_deq(const float *lm, int img_w, int img_h, const float deq[4])
{
    float x0 = FLT_MAX, y0 = FLT_MAX, x1 = FLT_MIN, y1 = FLT_MIN;
    for (int i = 0; i < MPG_NUM_LANDMARKS; ++i) {
        const float x = lm[3 * i], y = lm[3 * i + 1];
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
    }
    {
        const float bw = x1 - x0, bh = y1 - y0;
        const float cx = 0.5f * (x0 + x1) + deq[2] * bw, cy = 0.5f * (y0 + y1) + deq[3] * bh;
        const float w = deq[0] * bw, h = deq[1] * bh;
        return rect_from_box(cx - 0.5f * w, cy - 0.5f * h, w, h, lm[3 * 33], lm[3 * 33 + 1], lm[3 * 263], lm[3 * 263 + 1], 0, img_w,
                             img_h);
    }
}

float mpg_roi_iou(const mpg_roi_t *a, const mpg_roi_t *b)
{
    mpg_detection_t da, db;
    da.xmin = a->cx - a->w / 2.0f;
    da.xmax = a->cx + a->w / 2.0f;
    da.ymin = a->cy - a->h / 2.0f;
    da.ymax = a->cy + a->h / 2.0f;
    db.xmin = b->cx - b->w / 2.0f;
    db.xmax = b->cx + b->w / 2.0f;
    db.ymin = b->cy - b->h / 2.0f;
    db.ymax = b->cy + b->h / 2.0f;
    return iou_box(&da, &db);
}

int mpg_landmarks_decode(const mpg_tensor_t *raw, const mpg_tensor_t *pl, const mpg_roi_t *roi, int img_w, int img_h, float *lm,
                         float *presence)
{
    return mpg_landmarks_decode_n(raw, pl, roi, img_w, img_h, MPG_LMK_SIZE, lm, presence);
}

int mpg_landmarks_decode_n(const mpg_tensor_t *raw, const mpg_tensor_t *pl, const mpg_roi_t *roi, int img_w, int img_h, int n,
                           float *lm, float *presence)
{
    if (!raw || !roi || !lm || (!raw->f && !raw->q) || img_w <= 0 || img_h <= 0 || n < 16 || n > 1024) return MPG_ERR_ARG;
    if (presence) *presence = (pl && (pl->f || pl->q)) ? mpg_sigmoid(mpg_tensor_at(pl, 0)) : mpg_nanf();
    const float a = roi->w, b = roi->h, c = cosf(roi->rotation), d = sinf(roi->rotation), e = roi->cx, f = roi->cy;
    const float W = (float)img_w, H = (float)img_h;
    const float m00 = a * c / W, m01 = -b * d / W, m03 = (-0.5f * a * c + 0.5f * b * d + e) / W;
    const float m10 = a * d / H, m11 = b * c / H, m13 = (-0.5f * b * c - 0.5f * a * d + f) / H;
    const float zs = sqrtf(m00 * m00 + m10 * m10);
    const float inv = 1.0f / (float)n;
    for (int i = 0; i < MPG_NUM_LANDMARKS; ++i) {
        const float x = mpg_tensor_at(raw, 3 * i) * inv, y = mpg_tensor_at(raw, 3 * i + 1) * inv, z = mpg_tensor_at(raw, 3 * i + 2) * inv;
        lm[3 * i] = m00 * x + m01 * y + m03;
        lm[3 * i + 1] = m10 * x + m11 * y + m13;
        lm[3 * i + 2] = z * zs;
    }
    return MPG_OK;
}
