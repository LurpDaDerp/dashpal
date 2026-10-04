/* Decoder of the compact int8 face detector (face_detector_compact.tflite): portable C99, no
 * dependencies.  Python twin: esd/det_decode.py (tests/test_det_decode.py checks they agree).
 *
 * The model keeps BlazeFace short-range's anchors (896: 16 x 16 x 2 at stride 8, then 8 x 8 x 6 at
 * stride 16, centres ((x + 0.5) / n, (y + 0.5) / n)) and output semantics, but its four outputs are
 * int8 and its regressors are normalized per channel:
 *   cls8  (1, 16, 16, 2)  score logits       anchor i = (y * 16 + x) * 2 + k
 *   reg8  (1, 16, 16, 32) regressors          16 per anchor
 *   cls16 (1, 8, 8, 6)    score logits       anchor i = 512 + (y * 8 + x) * 6 + k
 *   reg16 (1, 8, 8, 96)   regressors
 *   raw regressor r[c] = mean[c] + std[c] * scale * (q - zero_point)   (c = channel % 16)
 * r is BlazeFace's raw regressor in 128-px tensor units: (cx, cy, w, h) of the box relative to the
 * anchor centre, then (x, y) of 6 keypoints (right eye, left eye, nose tip, mouth centre, right
 * tragion, left tragion).  detc_decode() reproduces mp_decode_detections() on these values (score =
 * sigmoid(logit) >= min_score, at most max_out kept, the strongest when more pass) and returns
 * detections laid out exactly like mp_detection_t, so mp_weighted_nms / mp_unletterbox /
 * mp_detection_to_roi follow unchanged.  The score test is done on the int8 logit first (no
 * float work for the ~890 background anchors). */
#ifndef DET_COMPACT_H
#define DET_COMPACT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DETC_SIZE 128
#define DETC_NUM_ANCHORS 896
#define DETC_NUM_KEYPOINTS 6

typedef struct {
    const int8_t *data;
    float scale;
    int zero_point;
} detc_tensor_t;

typedef struct {
    detc_tensor_t cls8, reg8, cls16, reg16;
    const float *mean;   /* 16 */
    const float *std;    /* 16 */
} detc_outputs_t;

/* layout-compatible with mp_detection_t (mp_glue.h) */
typedef struct {
    float score;
    float box[4];                       /* xmin, ymin, xmax, ymax, tensor-normalized */
    float kp[DETC_NUM_KEYPOINTS][2];    /* tensor-normalized */
} detc_detection_t;

/* Decode the detections with sigmoid(score) >= min_score; returns their count (<= max_out). */
int detc_decode(const detc_outputs_t *o, float min_score, detc_detection_t *out, int max_out);

#ifdef __cplusplus
}
#endif
#endif /* DET_COMPACT_H */
