/* TensorFlow Lite Micro wrappers for the three int8 models (ESP-NN kernels): the BlazeFace
 * detector (face acquisition), the compact face-landmark model and the compact eye model
 * (tools/student_train.py, tools/student_train_eye.py). */
#ifndef TFLM_MODELS_H
#define TFLM_MODELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TFLM_FACE_POINTS 478
#define TFLM_EYE_POINTS 21

/* Load face_landmarks_compact.tflite, eye_landmarks_compact.tflite (+ their .norm files) and
 * face_detector_int8.tflite from the models store; the per-frame models' arenas go to internal RAM
 * when it has room.  Returns 0 or -1 (logged: unresolved op, arena too small...). */
int tflm_models_init(void);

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
/* Run the face model: 478 x (x, y, z) in face-crop pixels and the face-presence logit. */
int tflm_face_run(float *landmarks_px, float *presence_logit);
/* Run the eye model: 21 x (x, y) in eye-crop pixels (16 lid points, 5 iris points; mp_glue.h slots). */
int tflm_eye_run(float *points_px);

/* "bench": one profiled invoke of each model on its current input; one JSON line per operator
 * ({"prof":"face_landmarks_compact.tflite","op":12,"name":"CONV_2D","cyc":123456}) and a total line. */
void tflm_bench(void);
size_t tflm_face_arena_used(void);

#ifdef __cplusplus
}
#endif
#endif
