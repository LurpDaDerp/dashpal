#include "tflm_models.h"

#include <inttypes.h>
#include <new>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "app_config.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "models_store.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

static const char *TAG = "tflm";

/* TFLM's own messages ("Failed to allocate ... missing: N", "Didn't find op ...") go through
 * DebugLog to stderr, outside ESP_LOG and so outside the retained "log".  The link wraps DebugLog
 * (main/CMakeLists.txt: -Wl,--wrap=DebugLog) and this sends each line through ESP_LOGE. */
extern "C" void __wrap_DebugLog(const char *format, va_list args)
{
    static char line[256];
    static size_t len = 0;
    char part[192];
    vsnprintf(part, sizeof part, format, args);
    for (const char *c = part; *c; ++c) {
        if (*c == '\r') continue;
        if (*c != '\n' && len < sizeof line - 1) { line[len++] = *c; continue; }
        if (*c == '\n') {
            line[len] = 0;
            if (len) ESP_LOGE(TAG, "TFLM: %s", line);
            len = 0;
        }
    }
}

namespace {

/* The op set of the three graphs:
 * detector      : CONV_2D DEPTHWISE_CONV_2D ADD PAD MAX_POOL_2D DEQUANTIZE RESHAPE CONCATENATION
 * face, eye     : CONV_2D DEPTHWISE_CONV_2D RESHAPE FULLY_CONNECTED (tools/student_nets.py) */
using Resolver = tflite::MicroMutableOpResolver<9>;

struct Net {
    const char *name = nullptr;
    const tflite::Model *model = nullptr;
    tflite::MicroInterpreter *interp = nullptr;
    uint8_t *arena = nullptr;
    size_t arena_bytes = 0;
    bool internal = false;
    /* compact models: output de-normalization (tools/student_train*.py norm.pt -> <model>.norm) */
    const float *mean = nullptr, *std = nullptr;
    int n_norm = 0;
    float out_scale = 0.0f;
    int out_zp = 0;
};

Resolver *s_resolver = nullptr;
Net s_detector, s_face, s_eye;

/* Per-operator cycle counts for the "bench" command; attached to the interpreters at construction
 * (TFLM's op loop only reports to that profiler) and idle unless enabled. */
class OpProfiler : public tflite::MicroProfilerInterface {
 public:
  static constexpr int kMax = 256;
  bool enabled = false;
  int n = 0;
  const char *tags[kMax];
  uint32_t c0[kMax], c1[kMax];
  uint32_t BeginEvent(const char *tag) override
  {
    if (!enabled || n >= kMax) return 0;
    tags[n] = tag;
    c0[n] = c1[n] = esp_cpu_get_cycle_count();
    return (uint32_t)n++;
  }
  void EndEvent(uint32_t h) override
  {
    if (enabled && (int)h < n) c1[h] = esp_cpu_get_cycle_count();
  }
};
OpProfiler *s_prof = nullptr;

bool build_resolver()
{
    s_resolver = new Resolver();
    if (!s_resolver) return false;
    return s_resolver->AddConv2D() == kTfLiteOk && s_resolver->AddDepthwiseConv2D() == kTfLiteOk &&
           s_resolver->AddAdd() == kTfLiteOk && s_resolver->AddPad() == kTfLiteOk &&
           s_resolver->AddMaxPool2D() == kTfLiteOk && s_resolver->AddDequantize() == kTfLiteOk &&
           s_resolver->AddReshape() == kTfLiteOk && s_resolver->AddConcatenation() == kTfLiteOk &&
           s_resolver->AddFullyConnected() == kTfLiteOk;
}

void release(Net &net)
{
    delete net.interp;
    net.interp = nullptr;
    heap_caps_free(net.arena);
    net.arena = nullptr;
    net.arena_bytes = 0;
}

/* One interpreter on a fresh arena of arena_bytes (internal RAM when asked and it fits); false
 * (everything released) if it does not fit. */
bool build(Net &net, size_t arena_bytes, bool internal)
{
    uint32_t caps = internal ? (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) : (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    net.arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, arena_bytes, caps));
    if (!net.arena) return false;
    net.arena_bytes = arena_bytes;
    net.internal = internal;
    net.interp = new tflite::MicroInterpreter(net.model, *s_resolver, net.arena, arena_bytes, nullptr, s_prof);
    if (!net.interp || net.interp->AllocateTensors() != kTfLiteOk) {
        release(net);
        return false;
    }
    return true;
}

/* The arena is sized on the device: ESP-NN's optimized kernels request scratch buffers in the
 * arena that the host planner never sees.  A probe interpreter on a large PSRAM arena reports what
 * this build really uses; the arena is then reallocated at that size plus a margin - in internal
 * RAM when ``prefer_internal`` and it leaves APP_INTERNAL_RESERVE_BYTES free (~8 % faster). */
bool load(Net &net, const char *name, bool prefer_internal, bool copy_to_psram)
{
    models_entry_t entry;
    net.name = name;
    if (models_store_get(name, &entry) != 0) return false;
    const void *data = entry.data;
    /* a per-frame model's weights are read every invoke: from PSRAM the cache refills about twice as
     * fast as from the memory-mapped flash (measured: the face model's FC layers 8.6 -> ~4 ms) */
    if (copy_to_psram && heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM) >= entry.size + APP_PSRAM_RESERVE_BYTES) {
        void *copy = heap_caps_aligned_alloc(16, entry.size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (copy) {
            memcpy(copy, entry.data, entry.size);
            data = copy;
        }
    }
    net.model = tflite::GetModel(data);
    if (net.model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "%s: schema version %lu != %d", name, (unsigned long)net.model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }
    size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM);
    size_t probe = largest < APP_TFLM_PROBE_ARENA_BYTES ? largest & ~(size_t)15 : APP_TFLM_PROBE_ARENA_BYTES;
    if (!build(net, probe, false)) {
        ESP_LOGE(TAG, "%s: does not fit even a %u-byte arena (largest free PSRAM block %u; see the TFLM line above)", name,
                 (unsigned)probe, (unsigned)largest);
        return false;
    }
    size_t used = net.interp->arena_used_bytes();
    release(net);
    size_t arena_bytes = ((used + APP_TFLM_ARENA_MARGIN_BYTES) + 15) & ~(size_t)15;
    bool internal = prefer_internal &&
                    heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) >= arena_bytes + APP_INTERNAL_RESERVE_BYTES &&
                    build(net, arena_bytes, true);
    if (!internal && !build(net, arena_bytes, false)) {
        ESP_LOGE(TAG, "%s: AllocateTensors failed on the right-sized %u-byte arena (probe used %u)", name, (unsigned)arena_bytes,
                 (unsigned)used);
        return false;
    }
    const TfLiteTensor *in = net.interp->input(0);
    ESP_LOGI(TAG, "%s: arena %u KB in %s (%u bytes used), input %d x %d x %d %s", name, (unsigned)(arena_bytes / 1024),
             net.internal ? "internal RAM" : "PSRAM", (unsigned)net.interp->arena_used_bytes(), in->dims->data[1], in->dims->data[2],
             in->dims->data[3], in->type == kTfLiteInt8 ? "int8" : "NOT int8");
    if (in->type != kTfLiteInt8) ESP_LOGE(TAG, "%s: the input must be int8 (stale model file?)", name);
    return in->type == kTfLiteInt8;
}

/* A compact model's output de-normalization: "<model stem>.norm" = float32 mean[n] then std[n]. */
bool load_norm(Net &net, const char *norm_name, int n)
{
    models_entry_t e;
    if (models_store_get(norm_name, &e) != 0) return false;
    if (e.size != (size_t)n * 2 * sizeof(float) || ((uintptr_t)e.data & 3u)) {
        ESP_LOGE(TAG, "%s: %u bytes, expected %u", norm_name, (unsigned)e.size, (unsigned)(n * 2 * sizeof(float)));
        return false;
    }
    net.mean = (const float *)e.data;
    net.std = net.mean + n;
    net.n_norm = n;
    const TfLiteTensor *out = net.interp->output(0);
    int count = 1;
    for (int d = 0; d < out->dims->size; d++) count *= out->dims->data[d];
    if (out->type != kTfLiteInt8 || count < n) {
        ESP_LOGE(TAG, "%s: output %d values of type %d, expected >= %d int8", net.name, count, (int)out->type, n);
        return false;
    }
    net.out_scale = out->params.scale;
    net.out_zp = out->params.zero_point;
    return true;
}

/* De-quantize + de-normalize the first n_norm outputs; the remaining (count - n_norm) are only de-quantized. */
void read_outputs(const Net &net, float *dst, int count)
{
    const int8_t *q = net.interp->output(0)->data.int8;
    for (int i = 0; i < count; ++i) {
        float y = net.out_scale * (float)((int)q[i] - net.out_zp);
        dst[i] = i < net.n_norm ? net.mean[i] + net.std[i] * y : y;
    }
}

}  // namespace

extern "C" int tflm_models_init(void)
{
    if (!build_resolver()) {
        ESP_LOGE(TAG, "op resolver registration failed");
        return -1;
    }
    void *mem = heap_caps_malloc(sizeof(OpProfiler), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (mem) s_prof = new (mem) OpProfiler();
    /* the per-frame models first, so they get the internal RAM */
    if (!load(s_face, "face_landmarks_compact.tflite", true, true) || !load_norm(s_face, "face_landmarks_compact.norm", TFLM_FACE_POINTS * 3))
        return -1;
    if (!load(s_eye, "eye_landmarks_compact.tflite", true, true) || !load_norm(s_eye, "eye_landmarks_compact.norm", TFLM_EYE_POINTS * 2))
        return -1;
    if (!load(s_detector, "face_detector_int8.tflite", false, false)) return -1;
    if (!tflm_face_s2d() || !tflm_eye_s2d()) {
        ESP_LOGE(TAG, "the face / eye model input is not a space-to-depth square / 32 x 64 crop (stale models?)");
        return -1;
    }
    if (tflm_face_size() > 256) {
        ESP_LOGE(TAG, "face model input %d px: the crop handles at most 256", tflm_face_size());
        return -1;
    }
    ESP_LOGI(TAG, "face model input %d x %d px (space-to-depth %d), eye model 64 x 32 px (space-to-depth %d)", tflm_face_size(),
             tflm_face_size(), tflm_face_s2d(), tflm_eye_s2d());
    return 0;
}

/* The space-to-depth block of a compact model's input: (out_h / s2d, out_w / s2d, 3 s2d^2); 0 when the
 * input does not have that shape for the given crop size. */
static int input_s2d(const Net &net, int out_h, int out_w)
{
    if (!net.interp) return 0;
    const TfLiteTensor *in = net.interp->input(0);
    for (int s2d = 1; s2d <= 8; s2d *= 2)
        if (in->dims->size == 4 && in->dims->data[1] * s2d == out_h && in->dims->data[2] * s2d == out_w && in->dims->data[3] == 3 * s2d * s2d)
            return s2d;
    return 0;
}

/* The face model takes a square crop: (size / s2d, size / s2d, 3 s2d^2) for s2d in 1, 2, 4, 8. */
static int face_geometry(int *size)
{
    if (!s_face.interp) return 0;
    const TfLiteTensor *in = s_face.interp->input(0);
    if (in->dims->size != 4 || in->dims->data[1] != in->dims->data[2]) return 0;
    for (int s2d = 1; s2d <= 8; s2d *= 2)
        if (in->dims->data[3] == 3 * s2d * s2d) {
            if (size) *size = in->dims->data[1] * s2d;
            return s2d;
        }
    return 0;
}

extern "C" int tflm_face_s2d(void) { return face_geometry(nullptr); }
extern "C" int tflm_face_size(void)
{
    int size = 0;
    return face_geometry(&size) ? size : 0;
}
extern "C" int tflm_eye_s2d(void) { return input_s2d(s_eye, 32, 64); }

extern "C" int8_t *tflm_detector_input(void) { return s_detector.interp ? s_detector.interp->input(0)->data.int8 : nullptr; }
extern "C" int8_t *tflm_face_input(void) { return s_face.interp ? s_face.interp->input(0)->data.int8 : nullptr; }
extern "C" int8_t *tflm_eye_input(void) { return s_eye.interp ? s_eye.interp->input(0)->data.int8 : nullptr; }

extern "C" int tflm_detector_run(const float **regressors, const float **scores)
{
    if (!s_detector.interp || s_detector.interp->Invoke() != kTfLiteOk) return -1;
    *regressors = nullptr;
    *scores = nullptr;
    for (size_t i = 0; i < s_detector.interp->outputs_size(); i++) {
        TfLiteTensor *t = s_detector.interp->output(i);
        if (t->type != kTfLiteFloat32) return -1;
        int last = t->dims->data[t->dims->size - 1];
        if (last == 16) *regressors = t->data.f;
        else if (last == 1) *scores = t->data.f;
    }
    return (*regressors && *scores) ? 0 : -1;
}

extern "C" int tflm_face_run(float *landmarks_px, float *presence_logit)
{
    if (!s_face.interp || s_face.interp->Invoke() != kTfLiteOk) return -1;
    static float out[TFLM_FACE_POINTS * 3 + 1];
    read_outputs(s_face, out, TFLM_FACE_POINTS * 3 + 1);
    memcpy(landmarks_px, out, sizeof(float) * TFLM_FACE_POINTS * 3);
    *presence_logit = out[TFLM_FACE_POINTS * 3];
    return 0;
}

extern "C" int tflm_eye_run(float *points_px)
{
    if (!s_eye.interp || s_eye.interp->Invoke() != kTfLiteOk) return -1;
    read_outputs(s_eye, points_px, TFLM_EYE_POINTS * 2);
    return 0;
}

/* ---- per-operator profile ("bench" console command) ---- */
namespace {
void bench_net(Net &net)
{
  if (!net.interp || !s_prof) return;
  net.interp->Invoke();   /* warm the caches the way a running pipeline has them */
  s_prof->n = 0;
  s_prof->enabled = true;
  uint32_t t0 = esp_cpu_get_cycle_count();
  net.interp->Invoke();
  uint32_t total = esp_cpu_get_cycle_count() - t0;
  s_prof->enabled = false;
  for (int i = 0; i < s_prof->n; ++i)
    printf("{\"prof\":\"%s\",\"op\":%d,\"name\":\"%s\",\"cyc\":%" PRIu32 "}\n", net.name, i, s_prof->tags[i], s_prof->c1[i] - s_prof->c0[i]);
  printf("{\"prof_total\":\"%s\",\"ops\":%d,\"cyc\":%" PRIu32 ",\"ms\":%.2f,\"arena\":\"%s\"}\n", net.name, s_prof->n, total, total / 240000.0,
         net.internal ? "internal" : "psram");
  fflush(stdout);
}
}  // namespace

extern "C" void tflm_bench(void)
{
  bench_net(s_detector);
  bench_net(s_face);
  bench_net(s_eye);
}

extern "C" size_t tflm_face_arena_used(void) { return s_face.interp ? s_face.interp->arena_used_bytes() : 0; }
