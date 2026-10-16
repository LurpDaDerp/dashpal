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

/* Driver-first re-acquisition: where the pipeline last tracked the face it kept (ROI centre and width in
 * pixels) and when (the frame time). */
typedef struct {
    int valid;
    double cx, cy, w, t;
} mp_face_ref_t;

/* The reference is live at time t: valid, t finite and 0 <= t - ref.t <= accept_s (a clock that went
 * backwards makes it stale). */
int mp_face_ref_live(const mp_face_ref_t *ref, double t, double accept_s);

/* The candidate to acquire among n ROIs (with their scores): the highest-scoring one that is not
 * "another face" against a live ref - farther than box x width from it AND narrower than (1 - ratio) x
 * its width - with *keep = 1.  When every candidate is another face, the highest-scoring one with
 * *keep = 0 (to report, not to track).  ref_live 0: the highest score, *keep = 1.  Ties keep the first.
 * Returns the index, or -1 when n <= 0. */
int mp_pick_face(const mp_roi_t *rois, const float *scores, int n, const mp_face_ref_t *ref, int ref_live, double box, double ratio,
                 int width, int *keep);

/* Mesh output (1434 crop pixels) -> MediaPipe normalized landmarks (x/W, y/H, z/W). */
void mp_project_landmarks(const float *raw, const mp_roi_t *roi, int width, int height, float *landmarks);

/* sigmoid with the +-100 logit clip. */
float mp_sigmoid_clipped(float logit);

/* ---- the compact face / eye models (mp_compact.c; dms/compact_pipeline.py is the reference) ---- */
/* the face crop's side and space-to-depth block come from the model's input shape
 * (tflm_face_size / tflm_face_s2d); the eye crop is fixed: */
#define MP_EYE_H 32                /* eye crop (2 eye widths x 1), space-to-depth 2 -> 16 x 32 x 12 */
#define MP_EYE_W 64
#define MP_EYE_S2D 4               /* likewise (tflm_eye_s2d) */
#define MP_EYE_SCALE 2.0
#define MP_EYE_POINTS 21           /* 16 lid + 5 iris points per eye */

/* A rotated rectangle (float: the reference's float32 arithmetic), optionally mirrored. */
typedef struct {
    float cx, cy, w, h, rotation;
    int flip;
} mp_rect_t;

/* The eye slots' landmark indices (the right eye's list is the mirror of the left one). */
extern const uint16_t MP_RIGHT_EYE_SLOTS[MP_EYE_POINTS];
extern const uint16_t MP_LEFT_EYE_SLOTS[MP_EYE_POINTS];

/* Crop the rectangle to out_w x out_h (out_w <= 256): bilinear in 1/256-pixel fixed point, zero
 * outside the frame, mirrored when r->flip; written space-to-depth s2d as int8 = pixel - 128.
 * (No anti-aliasing pre-filter: measured worth 0.015 deg of gaze error at ~13 ms per face crop.)
 * Returns 0. */
int mp_crop_compact(const mp_image_t *img, const mp_rect_t *r, int out_w, int out_h, int s2d, int8_t *out);
/* The crop's per-column / per-row tables: mp_crop_compact uses a static one (one caller at a time);
 * a second task cropping at the same time passes its own.  axy: per column cx + c qx, cy + s qx (the
 * first float operation of each pixel coordinate, the same for every row); px: per column the row's
 * sample position X, Y (1/256 pixel) and the column's space-to-depth output offset. */
#define MP_CROP_MAX_COLS 256
typedef struct {
    float axy[2 * MP_CROP_MAX_COLS];
    int px[3 * MP_CROP_MAX_COLS];
} mp_crop_ws_t;
int mp_crop_compact_ws(const mp_image_t *img, const mp_rect_t *r, int out_w, int out_h, int s2d, int8_t *out, mp_crop_ws_t *ws);
/* Only the output rows v0 <= v < v1 of the same crop (each row depends on nothing but the rectangle):
 * two tasks may fill disjoint row ranges of one output at the same time, each with its own ws, and
 * the result is the whole crop bit for bit.  v0 / v1 multiples of s2d keep the two ranges' bytes
 * apart.  ws NULL: mp_crop_compact's own (its caller's task only).  Returns 0, -1 for a bad size or
 * range. */
int mp_crop_compact_rows(const mp_image_t *img, const mp_rect_t *r, int out_w, int out_h, int s2d, int8_t *out, mp_crop_ws_t *ws, int v0,
                         int v1);
/* The two eye crops' rectangles (right eye first, mirrored) from normalized landmarks. */
void mp_eye_rects(const float *landmarks, int width, int height, mp_rect_t out[2]);
/* n crop-pixel points (x, y at pts[i * stride]) -> normalized (x/W, y/H) at dst[i * dst_stride]. */
void mp_project_points(const float *pts, int n, int stride, const mp_rect_t *r, int out_w, int out_h, int width, int height, float *dst,
                       int dst_stride);

/* Corner points in cv::RotatedRect::points order (exposed for the parity test). */
void mp_rotated_rect_corners(const mp_roi_t *roi, double corners[4][2]);

#ifdef __cplusplus
}
#endif
#endif /* MP_GLUE_H */
