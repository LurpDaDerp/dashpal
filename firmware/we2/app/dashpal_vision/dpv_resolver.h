/*
 * The op resolver of dashpal_vision (C++, TFLM tag 2412), shared by the WE2 build (dpv_tflm.cc) and the host memory-plan tool
 * (host/tflm_plan.cc) so both resolve the same operators.
 *
 * Every model the firmware carries is one or more Vela command streams (custom op "ethos-u") plus, in the gaze graphs, the
 * int16 attention BATCH_MATMULs that stay on the Cortex-M55 (gaze_manifest.json "cpu_ops"; models_manifest.json lists no
 * CPU op for the detector and the landmark model). So the resolver holds exactly those two. The BATCH_MATMUL registration
 * is TFLM's CMSIS-NN int16-only one (Register_BATCH_MATMUL_INT16), wrapped by the caller to time it. Anything else is looked
 * up in an optional fallback resolver (dpv_tflm.cc with DPV_OPS_LEGACY=1: T6's set of CPU ops and DP_PRELU).
 * MicroMutableOpResolver cannot take a custom BATCH_MATMUL registration (its AddBuiltin is private), hence this class.
 * Only the kernels referenced here are linked, which keeps the ITCM budget (256 KiB of code) in hand.
 */
#ifndef DPV_RESOLVER_H
#define DPV_RESOLVER_H

#include <string.h>

#include "tensorflow/lite/core/api/flatbuffer_conversions.h"
#include "tensorflow/lite/micro/micro_op_resolver.h"
#include "tensorflow/lite/micro/tflite_bridge/flatbuffer_conversions_bridge.h"
#include "tensorflow/lite/schema/schema_generated.h"

class DpvResolver : public tflite::MicroOpResolver {
 public:
  const TFLMRegistration* ethosu = nullptr;          // custom op "ethos-u"
  const TFLMRegistration* batch_matmul = nullptr;    // builtin BATCH_MATMUL
  const tflite::MicroOpResolver* fallback = nullptr;

  // The interpreter reads builtin_code (and custom_name) from the registration, as MicroMutableOpResolver sets them.
  void Init(TFLMRegistration* ethosu_reg, TFLMRegistration* batch_matmul_reg) {
    ethosu_reg->builtin_code = tflite::BuiltinOperator_CUSTOM;
    ethosu_reg->custom_name = "ethos-u";
    batch_matmul_reg->builtin_code = tflite::BuiltinOperator_BATCH_MATMUL;
    ethosu = ethosu_reg;
    batch_matmul = batch_matmul_reg;
  }

  const TFLMRegistration* FindOp(tflite::BuiltinOperator op) const override {
    if (op == tflite::BuiltinOperator_BATCH_MATMUL && batch_matmul) return batch_matmul;
    return fallback ? fallback->FindOp(op) : nullptr;
  }
  const TFLMRegistration* FindOp(const char* op) const override {
    if (ethosu && op && strcmp(op, "ethos-u") == 0) return ethosu;
    return fallback ? fallback->FindOp(op) : nullptr;
  }
  tflite::TfLiteBridgeBuiltinParseFunction GetOpDataParser(tflite::BuiltinOperator op) const override {
    if (op == tflite::BuiltinOperator_BATCH_MATMUL && batch_matmul) return tflite::ParseBatchMatMul;
    return fallback ? fallback->GetOpDataParser(op) : nullptr;
  }
};

#endif  // DPV_RESOLVER_H
