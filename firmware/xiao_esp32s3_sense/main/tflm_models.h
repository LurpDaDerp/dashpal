/* TensorFlow Lite Micro wrappers for the three int8 models (ESP-NN kernels): the BlazeFace
 * detector (face acquisition), the compact face-landmark model and the compact eye model
 * (tools/student_train.py, tools/student_train_eye.py). */
#ifndef TFLM_MODELS_H
#define TFLM_MODELS_H

#include <stddef.h>
#include <stdint.h>

#include "det_compact.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TFLM_FACE_POINTS 478
#define TFLM_EYE_POINTS 21

/* Load face_landmarks_compact.tflite, eye_landmarks_compact.tflite (+ their .norm files),
 * egaze_eye_int8.tflite and face_detector_int8.tflite from the models store; the per-frame models' arenas go to internal RAM
 * when it has room.  Returns 0 or -1 (logged: unresolved op, arena too small...). */
int tflm_models_init(void);
/* Internal RAM an arena placed there must leave free (default APP_INTERNAL_RESERVE_BYTES; plus
 * APP_BLE_INTERNAL_BUDGET with Bluetooth on).  Set it before tflm_models_init. */
void tflm_models_set_internal_reserve(size_t bytes);
/* After Bluetooth has started (or failed, or is off) and before any task runs a model: every per-frame
 * model whose arena tflm_models_init left in PSRAM (the face, eye, second eye, then the gaze model,
 * whose activations alone may move) is rebuilt in internal RAM if it fits leaving `reserve` free.
 * Bluetooth's real internal RAM use replaces the APP_BLE_INTERNAL_BUDGET estimate.  Returns how many
 * moved.  Not while the pipeline runs (it would pull an interpreter from under a running invoke). */
int tflm_models_promote(size_t reserve);

/* The int8 input tensors (write the crop directly into them). */
int8_t *tflm_detector_input(void);   /* 128 x 128 x 3, pixel - 128 */
int8_t *tflm_face_input(void);       /* size x size RGB space-to-depth s2d (128 / 4: 32 x 32 x 48; mp_crop_compact) */
int8_t *tflm_eye_input(void);        /* 32 x 64 RGB space-to-depth s2d (2: 16 x 32 x 12, 4: 8 x 16 x 48) */
/* The models' space-to-depth block (read from their input shapes). */
int tflm_face_s2d(void);
int tflm_face_size(void);            /* the face crop's side in pixels */
int tflm_eye_s2d(void);

/* Run the detector: regressors (896 x 16) and raw scores (896) as float pointers into the
 * output tensors (valid until the next invoke).  Returns 0 or -1. */
int tflm_detector_run(const float **regressors, const float **scores);
/* 1 when the detector is face_detector_compact.tflite (input: the 128-px letterbox crop in
 * space-to-depth 4 written by mp_crop_compact; outputs: int8, decoded by det_compact.c) */
int tflm_detector_compact(void);
/* Run it and hand out its four int8 outputs and the .norm (detc_decode's input).  0 or -1. */
int tflm_detector_run_compact(detc_outputs_t *o);
/* Run the face model: 478 x (x, y, z) in face-crop pixels and the face-presence logit. */
int tflm_face_run(float *landmarks_px, float *presence_logit);
/* Run the eye model: 21 x (x, y) in eye-crop pixels (16 lid points, 5 iris points; mp_glue.h slots)
 * and P(this eye is closed) from its eye-state head: output[42] = closed logit / 2, P =
 * sigmoid(2 x output[42]) (esp-eyestate INTEGRATION.md; low for open eyes looking down).  p_closed
 * is NaN with a 42-output model (no eye-state head); p_closed may be NULL. */
int tflm_eye_run(float *points_px, float *p_closed);
/* 1 when the eye model has the eye-state output */
int tflm_eye_has_closed(void);
/* The second eye interpreter (APP_EYE_ON_BOTH_CORES: the back-end core runs one eye while the
 * pipeline core runs the other): its input tensor (NULL when not loaded) and run. */
int8_t *tflm_eye2_input(void);
int tflm_eye2_run(float *points_px, float *p_closed);
/* The gaze model's eye CNN (egaze_eye_int8.tflite, run by gaze_worker.c on core 0): its input tensor
 * (the eye model's 64 x 32 crop, int8 space-to-depth), its embedding's size / quantization, and a
 * run that copies the int8 embedding out (n_emb values). */
int8_t *tflm_gaze_input(void);
int tflm_gaze_output_info(int *count, float *scale, int *zero_point);
int tflm_gaze_run(int8_t *emb, int n_emb);

/* The behaviour model (behavior_int8.tflite, phone at the ear; behavior.c on the back end): its int8
 * input tensor (96 x 96 gray, space-to-depth 4; bhv_preprocess writes it), NULL when not loaded, and
 * a run handing out the raw int8 logits (n of them, valid until the next invoke). */
int8_t *tflm_bhv_input(void);
int tflm_bhv_run(const int8_t **logits, int *n);

/* "bench": one profiled invoke of each model on its current input; one JSON line per operator
 * ({"prof":"face_landmarks_compact.tflite","op":12,"name":"CONV_2D","cyc":123456}) and a total line. */
void tflm_bench(void);
size_t tflm_face_arena_used(void);

#ifdef __cplusplus
}
#endif
#endif
