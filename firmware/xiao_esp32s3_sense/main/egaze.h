/* egaze: the eye-appearance gaze model's float pre / post-processing (portable C99).
 *
 * Per frame, after the firmware has built the two 64 x 32 eye crops (mp_eye_rects + mp_crop_compact,
 * the right eye mirrored, int8 = pixel - 128, space-to-depth 4 -> (8, 16, 48)):
 *
 *   1. run egaze_eye_int8.tflite (TFLM) on each crop -> an int8 embedding per eye (E values);
 *   2. egaze_compute(head, emb_right, emb_left, landmarks, rects, W, H, focal_scale, gaze)
 *        - per eye: the normalized frame R_n (ray through the eye-rect centre + the rect's roll),
 *          the head rotation R_h from the face model's landmarks (non-eye points only: it does not
 *          use the eye model's points), features = first two columns of R_n R_h + the ray
 *          (mirrored for the right eye);
 *        - per eye: a 2-layer float MLP on (de-quantized embedding, features) -> (a, b, w);
 *        - q = normalize(a, b, -1) in the eye frame (a -> -a for the mirrored right eye),
 *          p = R_n^T q; the two p fused with softmax(w); output in the STORED convention.
 *
 * Output convention = gaze_worker_compute's gaze[3] / gazec_run's gaze_out: unit vector,
 * s = diag(1, 1, -1) p with p the camera-frame gaze direction (OpenCV axes: +x image right, +y
 * image down, +z away from the camera); a driver looking straight into the lens gives ~(0, 0, +1).
 *
 * Weights: "egaze_head.bin" (EGZ1 version 1, version 2 with the joint flag, or version 3 = an ensemble of
 * n_models heads whose CNNs share one TFLite graph with the embeddings concatenated; see egaze/export.py), used in
 * place (float32, 4-byte aligned).
 * Python twin: egaze/geometry.py + egaze/export.py (head_forward); tests/test_parity.py. */
#ifndef EGAZE_H
#define EGAZE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EGAZE_N_LANDMARKS 478
#define EGAZE_MAX_FEAT 8
#define EGAZE_MAX_EMB 64
#define EGAZE_MAX_HIDDEN 128
#define EGAZE_MAX_MODELS 4

enum { EGAZE_OK = 0, EGAZE_ERR_MAGIC = -1, EGAZE_ERR_CONFIG = -2, EGAZE_ERR_TRUNCATED = -3, EGAZE_ERR_ARGS = -4, EGAZE_ERR_DEGENERATE = -5 };

/* An eye crop rectangle exactly as mp_eye_rects produced it: centre / size in frame pixels,
 * rotation in radians (the face roll).  Index 0 = the subject's right eye (mirrored crop), 1 = left. */
typedef struct {
    float cx, cy, w, h, rotation;
} egaze_rect_t;

typedef struct {
    int n_emb;        /* the TFLite output length per eye = n_models x emb_per_model (checked against the .tflite at boot) */
    int n_feat, n_hidden;
    int joint;        /* head blob version 2, flag bit 0: each eye's MLP input is (own emb, own feats, other emb, other feats) */
    int head_frame;   /* flag bit 1: each eye's (a, b) is read in the head frame (p = R_h q) instead of the eye frame (p = R_n^T q) */
    float emb_scale;  /* the TFLite output tensor's quantization (also in the .tflite; checked by the call site) */
    int emb_zero_point;
    const float *w1, *b1, *w2, *b2;   /* model 0; model m's arrays are these + m * model_stride floats */
    int n_models;       /* blob version 3: an ensemble of n_models CNN + head pairs (one TFLite graph, outputs concatenated) */
    int emb_per_model;  /* E: each model's slice of the embedding (version 1 / 2: = n_emb) */
    size_t model_stride;
} egaze_head_t;

/* Validate an EGZ1 blob and point the head at its weights (no copy). */
int egaze_head_init(egaze_head_t *head, const void *blob, size_t blob_len);

/* Head rotation (3 x 3 row-major, columns = head x, y, z in camera axes) from MediaPipe-normalized
 * landmarks (x / W, y / H, z / W). */
int egaze_head_rotation(const float *landmarks, int width, int height, float rh[9]);

/* Camera -> eye-frame rotation (3 x 3 row-major, rows x_n, y_n, d) of one eye rect. */
void egaze_eye_frame(const egaze_rect_t *rect, int width, int height, float focal_scale, float rn[9]);

/* Both eyes' feature vectors (n_feat of EGAZE_MAX_FEAT used) and frames. */
int egaze_features(const float *landmarks, const egaze_rect_t rects[2], int width, int height, float focal_scale,
                   float feats[2][EGAZE_MAX_FEAT], float rn[2][9]);

/* One eye's MLP (model 0): int8 embedding (n_emb) + features -> (a, b, w).  For a joint head (head->joint)
 * emb_other / feats_other are the OTHER eye's embedding and features (ignored otherwise, may be NULL). */
void egaze_eye_head(const egaze_head_t *head, const int8_t *emb, const float *feats, const int8_t *emb_other, const float *feats_other,
                    float out[3]);

/* The same for ensemble member model (0 .. n_models - 1); emb / emb_other are the FULL per-eye embeddings
 * (n_emb values: the member reads its slice [model * emb_per_model, (model + 1) * emb_per_model)). */
void egaze_eye_head_model(const egaze_head_t *head, int model, const int8_t *emb, const float *feats, const int8_t *emb_other,
                          const float *feats_other, float out[3]);

/* Fuse the two eyes' (a, b, w) -> stored-convention unit gaze; rn[e] = the frame each eye's (a, b) is read in
 * (camera -> frame rows: R_n, or R_h^T for a head-frame head). */
int egaze_combine(const float out[2][3], const float rn[2][9], float gaze[3]);

/* Everything after the two TFLM invokes.  An ensemble head (version 3) averages its members' unit gazes and
 * renormalizes. */
int egaze_compute(const egaze_head_t *head, const int8_t *emb_right, const int8_t *emb_left, const float *landmarks,
                  const egaze_rect_t rects[2], int width, int height, float focal_scale, float gaze[3]);

#ifdef __cplusplus
}
#endif
#endif /* EGAZE_H */
