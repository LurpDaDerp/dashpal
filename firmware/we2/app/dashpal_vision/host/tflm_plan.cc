/*
 * Host measurement of TFLM's memory plan for the Vela-compiled models (tests and sizing only, never built for the WE2).
 *
 * Built from the Himax SDK's own TFLM sources (tflmtag2412_u55tag2411) and CMSIS-NN 7.0.0 (portable C paths on the host),
 * with the same resolver as dpv_tflm.cc: the int16 CMSIS-NN BATCH_MATMUL and an "ethos-u" custom op whose Init and Prepare
 * make exactly the allocations of TFLM's kernels/ethos_u/ethosu.cc (its OpData and the two base-address scratch arrays);
 * its Eval does nothing (no NPU here). For each model it finds by bisection the smallest persistent arena and the smallest
 * non-persistent arena with which AllocateTensors succeeds when the interpreter is built like on the WE2
 * (MicroAllocator::Create with a private persistent arena and a non-persistent arena).
 *
 * The host has 64-bit pointers: TFLM's per-tensor and per-node structures are larger than on the 32-bit Cortex-M55, so the
 * persistent figure is an upper bound for the WE2. Tensor data (activations, the CMSIS-NN transposed-v copies) has the same
 * size on both.
 *
 * usage: tflm_plan model_vela.tflite ...   -> one JSON object per line: file, persistent_min, nonpersistent_min, ops
 */
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "dpv_resolver.h"

namespace tflite {
TFLMRegistration Register_BATCH_MATMUL_INT16();
}

namespace {

/* ethos-u stand-in: the memory requests of TFLM's kernels/ethos_u/ethosu.cc (Apache-2.0), no command stream execution */
struct EthosuOpData {
  int cms_data_size;
  int base_addr_idx;
  int base_addr_size_idx;
};

void* EthosuInit(TfLiteContext* context, const char*, size_t) {
  return context->AllocatePersistentBuffer(context, sizeof(EthosuOpData));
}

TfLiteStatus EthosuPrepare(TfLiteContext* context, TfLiteNode* node) {
  EthosuOpData* data = static_cast<EthosuOpData*>(node->user_data);
  const int num_base_addr = node->inputs->size + node->outputs->size;
  TF_LITE_ENSURE_STATUS(context->RequestScratchBufferInArena(context, num_base_addr * sizeof(uint64_t), &data->base_addr_idx));
  /* the WE2 has a 32-bit size_t: request what the device requests */
  TF_LITE_ENSURE_STATUS(context->RequestScratchBufferInArena(context, num_base_addr * 4, &data->base_addr_size_idx));
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* t = mc->AllocateTempInputTensor(node, 0);
  data->cms_data_size = t ? static_cast<int>(t->bytes) : 0;
  if (t) mc->DeallocateTempTfLiteTensor(t);
  return kTfLiteOk;
}

TfLiteStatus EthosuEval(TfLiteContext*, TfLiteNode*) { return kTfLiteOk; }

std::vector<uint8_t> read_file(const char* path) {
  std::vector<uint8_t> d;
  FILE* f = fopen(path, "rb");
  if (!f) return d;
  fseek(f, 0, SEEK_END);
  const long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  d.resize(static_cast<size_t>(n));
  if (fread(d.data(), 1, d.size(), f) != d.size()) d.clear();
  fclose(f);
  return d;
}

DpvResolver* g_res;

bool fits_here(const tflite::Model* m, size_t pers, size_t nonpers) {
  /* fresh, 16-byte aligned buffers each try */
  std::vector<uint8_t> a(pers + 16), b(nonpers + 16);
  uint8_t* pa = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(a.data()) + 15) & ~static_cast<uintptr_t>(15));
  uint8_t* pb = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(b.data()) + 15) & ~static_cast<uintptr_t>(15));
  tflite::MicroAllocator* alloc = tflite::MicroAllocator::Create(pa, pers, pb, nonpers);
  if (!alloc) return false;
  alignas(16) static uint8_t storage[sizeof(tflite::MicroInterpreter)];
  auto* it = new (storage) tflite::MicroInterpreter(m, *g_res, alloc);
  const bool ok = it->AllocateTensors() == kTfLiteOk;
  it->~MicroInterpreter();
  return ok;
}

/* Each probe runs in a child process: with some too-small arenas TFLM 2412 goes on after a failed allocation and crashes,
 * which counts as "does not fit". */
bool fits(const tflite::Model* m, size_t pers, size_t nonpers) {
  fflush(stdout);
  fflush(stderr);
  const pid_t pid = fork();
  if (pid == 0) {
    if (!freopen("/dev/null", "w", stderr)) _exit(3);
    _exit(fits_here(m, pers, nonpers) ? 0 : 1);
  }
  int st = 0;
  if (pid < 0 || waitpid(pid, &st, 0) < 0) return false;
  return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

size_t bisect(const tflite::Model* m, bool persistent, size_t other) {
  size_t lo = 1024, hi = 4u << 20;   /* 4 MiB always fits; below 1 KiB TFLM's own bookkeeping does not fit */
  if (!(persistent ? fits(m, hi, other) : fits(m, other, hi))) return 0;
  while (hi - lo > 16) {
    const size_t mid = (lo + hi) / 2;
    if (persistent ? fits(m, mid, other) : fits(m, other, mid)) hi = mid;
    else lo = mid;
  }
  return hi;
}

}  // namespace

int main(int argc, char** argv) {
  static TFLMRegistration ethosu = tflite::micro::RegisterOp(EthosuInit, EthosuPrepare, EthosuEval);
  static TFLMRegistration bmm = tflite::Register_BATCH_MATMUL_INT16();
  static DpvResolver res;
  res.Init(&ethosu, &bmm);
  g_res = &res;
  int rc = 0;
  for (int i = 1; i < argc; ++i) {
    std::vector<uint8_t> buf = read_file(argv[i]);
    if (buf.empty()) {
      printf("{\"file\": \"%s\", \"error\": \"unreadable\"}\n", argv[i]);
      rc = 1;
      continue;
    }
    const tflite::Model* m = tflite::GetModel(buf.data());
    const size_t big = 4u << 20;
    const size_t pers = bisect(m, true, big);
    const size_t nonpers = bisect(m, false, big);
    const bool both = pers && nonpers && fits(m, pers, nonpers);
    const auto* sg = m->subgraphs()->Get(0);
    printf("{\"file\": \"%s\", \"persistent_min\": %zu, \"nonpersistent_min\": %zu, \"both_fit\": %s, \"ops\": %u}\n", argv[i], pers,
           nonpers, both ? "true" : "false", sg->operators() ? sg->operators()->size() : 0u);
    if (!both) rc = 1;
  }
  return rc;
}
