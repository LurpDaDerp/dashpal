/* TensorFlow Lite Micro wrappers for the two int8 MediaPipe models (ESP-NN kernels). */
#ifndef TFLM_MODELS_H
#define TFLM_MODELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Load face_detector_int8.tflite / face_landmarks_detector_int8.tflite from the models store
 * into arenas allocated in PSRAM.  Returns 0 or -1 (logged: unresolved op, arena too small...). */
int tflm_models_init(void);

/* The int8 input tensors (write the `pixel - 128` crop directly into them). */
int8_t *tflm_detector_input(void);   /* 128 x 128 x 3 */
int8_t *tflm_mesh_input(void);       /* 256 x 256 x 3 */

/* Run the detector: regressors (896 x 16) and raw scores (896) as float pointers into the
 * output tensors (valid until the next invoke).  Returns 0 or -1. */
int tflm_detector_run(const float **regressors, const float **scores);

/* Run the mesh: raw landmarks (1434 crop px) and the face-presence logit.  Returns 0 or -1. */
int tflm_mesh_run(const float **raw1434, float *presence_logit);

size_t tflm_detector_arena_used(void);
size_t tflm_mesh_arena_used(void);

#ifdef __cplusplus
}
#endif
#endif
