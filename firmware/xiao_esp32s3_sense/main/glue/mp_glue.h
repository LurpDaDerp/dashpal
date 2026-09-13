/* MediaPipe FaceLandmarker pre/post-processing glue, plain C99 (no platform headers) so the
 * same code runs on the ESP32-S3 and in the host parity test.  A line-by-line port of
 * dms/mcu_pipeline.py — every constant carries its MediaPipe origin there. */
#ifndef MP_GLUE_H
#define MP_GLUE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MP_NUM_LANDMARKS 478
#define MP_DETECTOR_SIZE 128       /* BlazeFace short-range input */
#define MP_MESH_SIZE 256           /* Face Mesh V2 input */
#define MP_NUM_ANCHORS 896
#define MP_NUM_KEYPOINTS 6         /* right eye, left eye, nose, mouth, right tragion, left tragion */
#define MP_DETECTOR_MIN_SCORE 0.5f /* FaceDetectorOptions min_detection_confidence */
#define MP_NMS_IOU 0.3f            /* NonMaxSuppressionCalculator min_suppression_threshold */
#define MP_SCORE_CLIP 100.0f       /* TensorsToDetectionsCalculator score_clipping_thresh */
#define MP_ROI_SCALE 1.5f          /* RectTransformationCalculator scale_x = scale_y, square_long */
#define MP_PRESENCE_MIN 0.5f       /* FaceLandmarkerOptions min_face_presence_confidence */
#define MP_REDETECT_EVERY 5        /* MCU policy: re-run the detector after this many tracked frames (0 = never) */
#define MP_KP_RIGHT_EYE 0
#define MP_KP_LEFT_EYE 1
#define MP_LM_RIGHT_EYE_OUTER 33
#define MP_LM_LEFT_EYE_OUTER 263
#define MP_MAX_DETECTIONS 32       /* detections above the score threshold kept before NMS (896 anchors; a single face gives < 20) */

typedef enum { MP_PIX_RGB565_BE = 0, MP_PIX_RGB888 = 1 } mp_pixfmt_t;

typedef struct {
    const uint8_t *data;
    int width, height;
    mp_pixfmt_t format;      /* RGB565 big-endian as the esp32-camera driver delivers it, or packed RGB888 */
} mp_image_t;

/* A rotated rectangle in image pixels (cv::RotatedRect conventions). */
typedef struct {
    double cx, cy, w, h, rotation;   /* rotation in radians */
} mp_roi_t;

typedef struct {
    float score;
    float box[4];                    /* xmin, ymin, xmax, ymax (normalized) */
    float kp[MP_NUM_KEYPOINTS][2];   /* normalized */
} mp_detection_t;

/* Build the anchor and bilinear tables (call once). */
void mp_glue_init(void);
const float *mp_anchors(void);   /* 896 x (cx, cy) in [0, 1] of the detector tensor */

/* ImageToTensor keep_aspect_ratio: the whole frame padded (centred) to the tensor aspect. */
mp_roi_t mp_letterbox_roi(int width, int height, int out_w, int out_h);

/* Resample the rotated rectangle to out_w x out_h RGB, OpenCV warpPerspective(INTER_LINEAR)
 * conventions with cv::BORDER_CONSTANT(0).  ``out_u8`` receives the uint8 pixels (may be
 * NULL), ``out_i8`` the same pixels minus 128 as int8 (the quantized model input; may be
 * NULL).  Both are row-major (v, u, channel). */
void mp_crop_rotated_rect(const mp_image_t *img, const mp_roi_t *roi, int out_w, int out_h,
                          uint8_t *out_u8, int8_t *out_i8);

/* TensorsToDetectionsCalculator: raw regressors (896 x 16) + raw scores (896) -> detections
 * with sigmoid score >= min_score, in tensor-normalized coordinates.  Returns the count
 * (at most max_out; the highest scores are kept when more pass). */
int mp_decode_detections(const float *regressors, const float *scores, float min_score,
                         mp_detection_t *out, int max_out);

/* NonMaxSuppressionCalculator WEIGHTED / IoU (in place on a scratch copy).  Returns the count. */
int mp_weighted_nms(const mp_detection_t *in, int n, float iou_threshold, mp_detection_t *out, int max_out);

/* Tensor-normalized -> image-normalized coordinates (letterbox removal). */
void mp_unletterbox(mp_detection_t *det, const mp_roi_t *pad, int width, int height);

/* Detection -> mesh ROI (box centre and size, rotation eye0 -> eye1, square_long, x1.5). */
mp_roi_t mp_detection_to_roi(const mp_detection_t *det, int width, int height);

/* Previous landmarks (478 x 3 normalized) -> tracking ROI (bbox, rotation 33 -> 263, square_long, x1.5). */
mp_roi_t mp_landmarks_to_roi(const float *landmarks, int width, int height);

/* Mesh output (1434 crop pixels) -> MediaPipe normalized landmarks (x/W, y/H, z/W). */
void mp_project_landmarks(const float *raw, const mp_roi_t *roi, int width, int height, float *landmarks);

/* sigmoid with the +-100 logit clip. */
float mp_sigmoid_clipped(float logit);

/* Corner points in cv::RotatedRect::points order (exposed for the parity test). */
void mp_rotated_rect_corners(const mp_roi_t *roi, double corners[4][2]);

#ifdef __cplusplus
}
#endif
#endif /* MP_GLUE_H */
