/*
 * TFLM glue for dashpal_vision (WE2 only): Ethos-U55 start-up, the op resolver (Ethos-U custom op and the gaze graphs'
 * int16 BATCH_MATMUL, timed; T6's CPU op set and DP_PRELU only with DPV_OPS_LEGACY=1), one interpreter per model on a
 * shared non-persistent arena with a private
 * persistent arena each, and the dpv_net_t descriptors the pipeline uses (types, shapes, scales and zero points read from
 * the .tflite flatbuffers at run time).
 */
#ifndef DPV_TFLM_H
#define DPV_TFLM_H

#include <stdint.h>

#include "dpv_pipe.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { DPV_MODEL_DET = 0, DPV_MODEL_LMK = 1, DPV_MODEL_GAZE_A = 2, DPV_MODEL_GAZE_B = 3, DPV_MODEL_COUNT = 4 };
/* F4 builds (dpv_f4.h): four more interpreter slots after the shipped models, R192 parts a, b, h and the eye network */
enum { DPV_MODEL_F4_A = 4, DPV_MODEL_F4_B = 5, DPV_MODEL_F4_H = 6, DPV_MODEL_F4_EYE = 7 };
#if defined(DPV_F4) && DPV_F4
#define DPV_TFLM_SLOTS 8
#else
#define DPV_TFLM_SLOTS DPV_MODEL_COUNT
#endif

/* Errors of dpv_tflm_load. */
enum { DPV_TFLM_OK = 0, DPV_TFLM_NO_MODEL = -1, DPV_TFLM_SCHEMA = -2, DPV_TFLM_ALLOC = -3, DPV_TFLM_IO = -4, DPV_TFLM_NPU = -5 };

/* Start the NPU (IRQ, driver). 0 on success. */
int dpv_tflm_npu_init(void);
/* Microsecond clock for the CPU-operator timing (dpv_net_t.cpu_us); NULL = not measured. */
void dpv_tflm_set_clock(uint32_t (*now_us)(void));
/* Shared non-persistent arena. */
void dpv_tflm_set_arena(uint8_t *arena, uint32_t bytes);
/* Load model `which` from its flash XIP address with its own persistent arena; fills *net. DPV_TFLM_* code. */
int dpv_tflm_load(int which, uint32_t flash_addr, uint8_t *persistent, uint32_t persistent_bytes, dpv_net_t *net);
/* Arena bytes used by a loaded model (persistent + non-persistent, from TFLM), 0 if not loaded. */
uint32_t dpv_tflm_arena_used(int which);
/* Number of operators of a loaded model and how many of them are DP_PRELU / ETHOSU (boot log). */
void dpv_tflm_op_counts(int which, uint32_t *ops, uint32_t *prelu, uint32_t *ethosu);

#ifdef __cplusplus
}
#endif

#endif /* DPV_TFLM_H */
