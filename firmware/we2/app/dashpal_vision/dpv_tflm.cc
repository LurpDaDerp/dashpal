/*
 * TFLM glue for dashpal_vision: see dpv_tflm.h.
 *
 * NPU start-up follows the Himax SDK's tflm_fd_fm cvapp_fd_fm.cpp (_arm_npu_init). Memory: each interpreter gets a
 * MicroAllocator over two arenas, its own persistent arena and the shared non-persistent one, so the models' persistent
 * data never overlap while their activations share one block of SRAM (they run one after the other).
 */
#include "dpv_tflm.h"

#include <new>
#include <stdint.h>
#include <string.h>

#include "WE2_core.h"
#include "WE2_device.h"
#if defined(DPV_OPS_LEGACY) && DPV_OPS_LEGACY
#include "dp_prelu.h"
#endif
#include "ethosu_driver.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "dpv_resolver.h"

namespace tflite {
TFLMRegistration Register_BATCH_MATMUL_INT16();   // CMSIS-NN int16-only registration (kernels/cmsis_nn/batch_matmul.cc)
}

#ifdef TRUSTZONE_SEC
#define DPV_U55_BASE BASE_ADDR_APB_U55_CTRL_ALIAS
#else
#ifndef TRUSTZONE
#define DPV_U55_BASE BASE_ADDR_APB_U55_CTRL_ALIAS
#else
#define DPV_U55_BASE BASE_ADDR_APB_U55_CTRL
#endif
#endif

namespace {

struct ethosu_driver g_ethosu_drv;

#if DPV_OPS_LEGACY
/* ------------------------------------------------------------------------------------------------ DP_PRELU op */
struct PreluOpData {
  dp_prelu_params_t params;
  dp_shape4_t in_shape, alpha_shape, out_shape;
  int32_t n_outer, c;
  int layout;   // DP_PRELU_* or -1 (generic broadcast)
};

void shape_of(const TfLiteIntArray* dims, dp_shape4_t* s) {
  int32_t d[4] = {1, 1, 1, 1};
  const int n = dims->size > 4 ? 4 : dims->size;
  for (int i = 0; i < n; ++i) d[i] = dims->data[i];
  dp_shape4_extend(d, n, s);
}

void* PreluInit(TfLiteContext* context, const char* buffer, size_t length) {
  (void)buffer;
  (void)length;
  return context->AllocatePersistentBuffer(context, sizeof(PreluOpData));
}

TfLiteStatus PreluPrepare(TfLiteContext* context, TfLiteNode* node) {
  PreluOpData* d = static_cast<PreluOpData*>(node->user_data);
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* input = mc->AllocateTempInputTensor(node, 0);
  TfLiteTensor* alpha = mc->AllocateTempInputTensor(node, 1);
  TfLiteTensor* output = mc->AllocateTempOutputTensor(node, 0);
  TfLiteStatus st = kTfLiteOk;
  if (!d || !input || !alpha || !output || input->type != kTfLiteInt8 || alpha->type != kTfLiteInt8 || output->type != kTfLiteInt8) {
    st = kTfLiteError;   // DP_PRELU is the int8 kernel only; float PReLU stays the builtin PRELU
  } else {
    // tflite::CalculatePreluParams, reproduced bit for bit (host test tests/test_we2_prelu.py)
    dp_prelu_calc_params(input->params.scale, input->params.zero_point, alpha->params.scale, alpha->params.zero_point,
                         output->params.scale, output->params.zero_point, &d->params);
    shape_of(input->dims, &d->in_shape);
    shape_of(alpha->dims, &d->alpha_shape);
    shape_of(output->dims, &d->out_shape);
    d->layout = dp_prelu_pick_layout(&d->in_shape, &d->alpha_shape, &d->out_shape, &d->n_outer, &d->c);
  }
  if (input) mc->DeallocateTempTfLiteTensor(input);
  if (alpha) mc->DeallocateTempTfLiteTensor(alpha);
  if (output) mc->DeallocateTempTfLiteTensor(output);
  return st;
}

TfLiteStatus PreluEval(TfLiteContext* context, TfLiteNode* node) {
  const PreluOpData* d = static_cast<const PreluOpData*>(node->user_data);
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* alpha = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  const int8_t* x = tflite::micro::GetTensorData<int8_t>(input);
  const int8_t* a = tflite::micro::GetTensorData<int8_t>(alpha);
  int8_t* y = tflite::micro::GetTensorData<int8_t>(output);
  if (d->layout >= 0) {
    dp_prelu_s8(&d->params, x, a, y, d->n_outer, d->c, d->layout);
    return kTfLiteOk;
  }
  return dp_prelu_s8_generic(&d->params, &d->in_shape, x, &d->alpha_shape, a, &d->out_shape, y) == 0 ? kTfLiteOk : kTfLiteError;
}

TFLMRegistration g_prelu_reg;

#endif  // DPV_OPS_LEGACY

/* ------------------------------------------------------------------------------------------------ resolver
 * The firmware's models need only the Vela command streams (ETHOSU) and the gaze graphs' int16 attention BATCH_MATMULs on
 * the CPU (gaze_manifest.json "cpu_ops"; models_manifest.json lists no CPU op; tools/we2/gen_models_info.py fails the build
 * if a manifest names another one). DpvResolver (dpv_resolver.h) holds exactly those, so only their kernels are linked into
 * the 256 KiB ITCM. The BATCH_MATMUL registration is CMSIS-NN's int16 one with its Eval wrapped to time the CPU operators
 * (dpv_net_t.cpu_us, the MATMUL stage of the timing LOG). DPV_OPS_LEGACY=1 adds T6's CPU op set and the DP_PRELU custom op
 * as a fallback, for models that leave ops on the CPU (not the shipped ones). */
#ifndef DPV_OPS_LEGACY
#define DPV_OPS_LEGACY 0
#endif
TFLMRegistration g_ethosu_reg;
TFLMRegistration g_bmm_real;
TFLMRegistration g_bmm_timed;
DpvResolver g_resolver;
bool g_resolver_ready = false;
uint32_t (*g_clock_us)(void) = nullptr;
volatile uint32_t g_cpu_op_us = 0;   /* CPU-operator time of the Invoke in progress */

TfLiteStatus BatchMatMulTimed(TfLiteContext* context, TfLiteNode* node) {
  const uint32_t t0 = g_clock_us ? g_clock_us() : 0u;
  const TfLiteStatus st = g_bmm_real.invoke(context, node);
  if (g_clock_us) g_cpu_op_us += g_clock_us() - t0;
  return st;
}

#if DPV_OPS_LEGACY
tflite::MicroMutableOpResolver<9> g_legacy;
#endif

bool build_resolver() {
  if (g_resolver_ready) return true;
  bool ok = true;
  TFLMRegistration* eu = tflite::Register_ETHOSU();
  if (!eu) return false;
  g_ethosu_reg = *eu;
  g_bmm_real = tflite::Register_BATCH_MATMUL_INT16();
  g_bmm_timed = g_bmm_real;
  g_bmm_timed.invoke = BatchMatMulTimed;
  g_resolver.Init(&g_ethosu_reg, &g_bmm_timed);
#if DPV_OPS_LEGACY
  g_prelu_reg = tflite::micro::RegisterOp(PreluInit, PreluPrepare, PreluEval);
  ok &= g_legacy.AddCustom(DP_PRELU_CUSTOM_NAME, &g_prelu_reg) == kTfLiteOk;   // PReLU on the Cortex-M55 (Helium)
  ok &= g_legacy.AddPad() == kTfLiteOk;
  ok &= g_legacy.AddConv2D() == kTfLiteOk;
  ok &= g_legacy.AddDepthwiseConv2D() == kTfLiteOk;
  ok &= g_legacy.AddDequantize() == kTfLiteOk;
  ok &= g_legacy.AddQuantize() == kTfLiteOk;
  ok &= g_legacy.AddLogistic() == kTfLiteOk;
  ok &= g_legacy.AddReshape() == kTfLiteOk;
  ok &= g_legacy.AddConcatenation() == kTfLiteOk;
  g_resolver.fallback = &g_legacy;
#endif
  g_resolver_ready = ok;
  return ok;
}

/* ------------------------------------------------------------------------------------------------ interpreters */
struct Slot {
  alignas(16) uint8_t storage[sizeof(tflite::MicroInterpreter)];
  tflite::MicroInterpreter* interp;
  const tflite::Model* model;
};
Slot g_slots[DPV_MODEL_COUNT];
uint8_t* g_arena = nullptr;
uint32_t g_arena_bytes = 0;

uint8_t type_of(TfLiteType t) {
  switch (t) {
    case kTfLiteFloat32: return DPV_T_F32;
    case kTfLiteInt8: return DPV_T_I8;
    case kTfLiteInt16: return DPV_T_I16;
    case kTfLiteUInt8: return DPV_T_U8;
    case kTfLiteInt32: return DPV_T_I32;
    default: return DPV_T_OTHER;
  }
}

void fill_tensor(const TfLiteTensor* t, const char* name, dpv_tensor_t* o) {
  memset(o, 0, sizeof(*o));
  o->type = type_of(t->type);
  o->ndims = static_cast<uint8_t>(t->dims->size > 4 ? 4 : t->dims->size);
  for (int i = 0; i < o->ndims; ++i) o->dims[i] = t->dims->data[i];
  o->scale = t->params.scale;
  o->zero_point = t->params.zero_point;
  o->data = t->data.data;
  o->bytes = static_cast<uint32_t>(t->bytes);
  o->name = name;
}

const char* tensor_name(const tflite::Model* m, int32_t idx) {
  const auto* sg = m->subgraphs()->Get(0);
  if (!sg->tensors() || idx < 0 || static_cast<uint32_t>(idx) >= sg->tensors()->size()) return nullptr;
  const auto* t = sg->tensors()->Get(idx);
  return t->name() ? t->name()->c_str() : nullptr;
}

int invoke(dpv_net_t* n) {
  tflite::MicroInterpreter* it = static_cast<tflite::MicroInterpreter*>(n->impl);
  g_cpu_op_us = 0;
  const int rc = it && it->Invoke() == kTfLiteOk ? 0 : -1;
  n->cpu_us = g_cpu_op_us;
  return rc;
}

void npu_irq_handler(void) { ethosu_irq_handler(&g_ethosu_drv); }

}  // namespace

/* The NPU reads tensors the CPU wrote (DP_PRELU outputs, crops) and the CPU reads what the NPU wrote: keep the D-cache
 * coherent around every command stream (the driver calls these; their default is empty).
 *
 * Invalidation must come AFTER the NPU has finished writing. The SDK's Ethos-U driver 24.11 (ethosu_driver.c ethosu_wait,
 * not editable here) calls ethosu_invalidate_dcache for the arena base pointers BEFORE it waits for the NPU interrupt: a line
 * the CPU brought in during the wait (an interrupt touching the arena, the M55 data prefetcher) would then be served stale
 * once the job is done. So this override only records the ranges, and ethosu_inference_end, which the driver calls after
 * the wait (always, also on a timeout), invalidates them. The CPU operators inside a graph (DP_PRELU, the gaze graphs'
 * BATCH_MATMULs) run after each Ethos-U operator's wait has returned, so they read fresh data. */
namespace {
constexpr int kInvSlots = 8;
uint32_t* g_inv_p[kInvSlots];
size_t g_inv_n[kInvSlots];
int g_inv_k = 0;
bool g_inv_all = false;
}  // namespace

extern "C" void ethosu_flush_dcache(uint32_t* p, size_t bytes) {
  if (p) hx_CleanDCache_by_Addr(reinterpret_cast<volatile void*>(p), static_cast<int32_t>(bytes));
  else SCB_CleanDCache();
}
extern "C" void ethosu_invalidate_dcache(uint32_t* p, size_t bytes) {
  if (!p || g_inv_k >= kInvSlots) {
    g_inv_all = true;   // the whole cache at the end
    return;
  }
  g_inv_p[g_inv_k] = p;
  g_inv_n[g_inv_k] = bytes;
  ++g_inv_k;
}
extern "C" void ethosu_inference_end(struct ethosu_driver* drv, void* user_arg) {
  (void)drv;
  (void)user_arg;
  if (g_inv_all) {
    SCB_CleanInvalidateDCache();
  } else {
    for (int i = 0; i < g_inv_k; ++i)
      hx_InvalidateDCache_by_Addr(reinterpret_cast<volatile void*>(g_inv_p[i]), static_cast<int32_t>(g_inv_n[i]));
  }
  g_inv_k = 0;
  g_inv_all = false;
}

extern "C" int dpv_tflm_npu_init(void) {
  const IRQn_Type irq = static_cast<IRQn_Type>(U55_IRQn);
  EPII_NVIC_SetVector(irq, reinterpret_cast<uint32_t>(npu_irq_handler));
  NVIC_EnableIRQ(irq);
  void* const base = reinterpret_cast<void*>(DPV_U55_BASE);
  if (ethosu_init(&g_ethosu_drv, base, nullptr, 0, 1, 1) != 0) return -1;   // secure, privileged (as the SDK app)
  return build_resolver() ? 0 : -1;
}

extern "C" void dpv_tflm_set_clock(uint32_t (*now_us)(void)) { g_clock_us = now_us; }

extern "C" void dpv_tflm_set_arena(uint8_t* arena, uint32_t bytes) {
  g_arena = arena;
  g_arena_bytes = bytes;
}

extern "C" int dpv_tflm_load(int which, uint32_t flash_addr, uint8_t* persistent, uint32_t persistent_bytes, dpv_net_t* net) {
  if (which < 0 || which >= DPV_MODEL_COUNT || !g_arena) return DPV_TFLM_ALLOC;
  if (!g_resolver_ready) return DPV_TFLM_NPU;
  Slot& s = g_slots[which];
  memset(net, 0, sizeof(*net));
  const void* buf = reinterpret_cast<const void*>(flash_addr);
  if (!tflite::ModelBufferHasIdentifier(buf)) return DPV_TFLM_NO_MODEL;    // "TFL3" at offset 4: nothing flashed there
  s.model = tflite::GetModel(buf);
  if (s.model->version() != TFLITE_SCHEMA_VERSION || !s.model->subgraphs() || s.model->subgraphs()->size() < 1)
    return DPV_TFLM_SCHEMA;
  tflite::MicroAllocator* alloc = tflite::MicroAllocator::Create(persistent, persistent_bytes, g_arena, g_arena_bytes);
  if (!alloc) return DPV_TFLM_ALLOC;
  s.interp = new (s.storage) tflite::MicroInterpreter(s.model, g_resolver, alloc);
  if (s.interp->AllocateTensors() != kTfLiteOk) return DPV_TFLM_ALLOC;
  const auto* sg = s.model->subgraphs()->Get(0);
  const int nin = static_cast<int>(s.interp->inputs_size()), nout = static_cast<int>(s.interp->outputs_size());
  if (nin > DPV_NET_MAX_IO || nout > DPV_NET_MAX_IO) return DPV_TFLM_IO;
  net->n_in = nin;
  net->n_out = nout;
  for (int i = 0; i < nin; ++i) fill_tensor(s.interp->input(i), tensor_name(s.model, sg->inputs()->Get(i)), &net->in[i]);
  for (int i = 0; i < nout; ++i) fill_tensor(s.interp->output(i), tensor_name(s.model, sg->outputs()->Get(i)), &net->out[i]);
  net->invoke = invoke;
  net->impl = s.interp;
  net->ready = 1;
  return DPV_TFLM_OK;
}

extern "C" uint32_t dpv_tflm_arena_used(int which) {
  if (which < 0 || which >= DPV_MODEL_COUNT || !g_slots[which].interp) return 0;
  return static_cast<uint32_t>(g_slots[which].interp->arena_used_bytes());
}

extern "C" void dpv_tflm_op_counts(int which, uint32_t* ops, uint32_t* prelu, uint32_t* ethosu) {
  *ops = *prelu = *ethosu = 0;
  if (which < 0 || which >= DPV_MODEL_COUNT || !g_slots[which].model) return;
  const tflite::Model* m = g_slots[which].model;
  const auto* sg = m->subgraphs()->Get(0);
  const auto* codes = m->operator_codes();
  if (!sg->operators() || !codes) return;
  for (uint32_t i = 0; i < sg->operators()->size(); ++i) {
    const auto* op = sg->operators()->Get(i);
    const auto* oc = codes->Get(op->opcode_index());
    (*ops)++;
    if (oc->custom_code()) {
      const char* cc = oc->custom_code()->c_str();
      if (strcmp(cc, "DP_PRELU") == 0) (*prelu)++;
      if (strcmp(cc, "ethos-u") == 0) (*ethosu)++;
    }
  }
}
