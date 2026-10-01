#include "tflm_models.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "app_config.h"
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

/* Exactly the op set of the two shipped graphs (mcu_models_manifest.json):
 * detector: CONV_2D DEPTHWISE_CONV_2D ADD PAD MAX_POOL_2D DEQUANTIZE RESHAPE CONCATENATION
 * mesh    : CONV_2D DEPTHWISE_CONV_2D PRELU ADD MAX_POOL_2D PAD DEQUANTIZE LOGISTIC RESHAPE */
using Resolver = tflite::MicroMutableOpResolver<10>;

struct Net {
    const tflite::Model *model = nullptr;
    tflite::MicroInterpreter *interp = nullptr;
    uint8_t *arena = nullptr;
    size_t arena_bytes = 0;
};

Resolver *s_resolver = nullptr;
Net s_detector, s_mesh;

bool build_resolver()
{
    s_resolver = new Resolver();
    if (!s_resolver) return false;
    return s_resolver->AddConv2D() == kTfLiteOk && s_resolver->AddDepthwiseConv2D() == kTfLiteOk &&
           s_resolver->AddAdd() == kTfLiteOk && s_resolver->AddPad() == kTfLiteOk &&
           s_resolver->AddMaxPool2D() == kTfLiteOk && s_resolver->AddPrelu() == kTfLiteOk &&
           s_resolver->AddDequantize() == kTfLiteOk && s_resolver->AddLogistic() == kTfLiteOk &&
           s_resolver->AddReshape() == kTfLiteOk && s_resolver->AddConcatenation() == kTfLiteOk;
}

void release(Net &net)
{
    delete net.interp;
    net.interp = nullptr;
    heap_caps_free(net.arena);
    net.arena = nullptr;
    net.arena_bytes = 0;
}

/* One interpreter on a fresh arena of arena_bytes; false (everything released) if it does not fit. */
bool build(Net &net, size_t arena_bytes)
{
    net.arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, arena_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!net.arena) return false;
    net.arena_bytes = arena_bytes;
    net.interp = new tflite::MicroInterpreter(net.model, *s_resolver, net.arena, arena_bytes);
    if (!net.interp || net.interp->AllocateTensors() != kTfLiteOk) {
        release(net);
        return false;
    }
    return true;
}

/* The arena is sized on the device: ESP-NN's optimized kernels request scratch buffers in the
 * arena that the host planner (reference kernels, tools/tflm_host_check.py) never sees, so a size
 * measured on the host is too small here.  A probe interpreter on a large arena reports what this
 * build really uses; the arena is then reallocated at that size plus APP_TFLM_ARENA_MARGIN_BYTES. */
bool load(Net &net, const char *name)
{
    models_entry_t entry;
    if (models_store_get(name, &entry) != 0) return false;
    net.model = tflite::GetModel(entry.data);
    if (net.model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "%s: schema version %lu != %d", name, (unsigned long)net.model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }
    size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM);
    size_t probe = largest < APP_TFLM_PROBE_ARENA_BYTES ? largest & ~(size_t)15 : APP_TFLM_PROBE_ARENA_BYTES;
    if (!build(net, probe)) {
        ESP_LOGE(TAG, "%s: does not fit even a %u-byte arena (largest free PSRAM block %u; see the TFLM line above)", name,
                 (unsigned)probe, (unsigned)largest);
        return false;
    }
    size_t used = net.interp->arena_used_bytes();
    release(net);
    size_t arena_bytes = ((used + APP_TFLM_ARENA_MARGIN_BYTES) + 15) & ~(size_t)15;
    if (!build(net, arena_bytes)) {
        ESP_LOGE(TAG, "%s: AllocateTensors failed on the right-sized %u-byte arena (probe used %u)", name, (unsigned)arena_bytes,
                 (unsigned)used);
        return false;
    }
    const TfLiteTensor *in = net.interp->input(0);
    ESP_LOGI(TAG, "%s: arena %u KB in PSRAM (%u bytes used), input %d x %d x %d %s", name, (unsigned)(arena_bytes / 1024),
             (unsigned)net.interp->arena_used_bytes(), in->dims->data[1], in->dims->data[2], in->dims->data[3],
             in->type == kTfLiteInt8 ? "int8" : "NOT int8");
    if (in->type != kTfLiteInt8) ESP_LOGE(TAG, "%s: the input must be int8 (stale model file?)", name);
    return in->type == kTfLiteInt8;
}

}  // namespace

extern "C" int tflm_models_init(void)
{
    if (!build_resolver()) {
        ESP_LOGE(TAG, "op resolver registration failed");
        return -1;
    }
    if (!load(s_detector, "face_detector_int8.tflite")) return -1;
    if (!load(s_mesh, "face_landmarks_detector_int8.tflite")) return -1;
    return 0;
}

extern "C" int8_t *tflm_detector_input(void) { return s_detector.interp ? s_detector.interp->input(0)->data.int8 : nullptr; }
extern "C" int8_t *tflm_mesh_input(void) { return s_mesh.interp ? s_mesh.interp->input(0)->data.int8 : nullptr; }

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

extern "C" int tflm_mesh_run(const float **raw1434, float *presence_logit)
{
    if (!s_mesh.interp || s_mesh.interp->Invoke() != kTfLiteOk) return -1;
    *raw1434 = nullptr;
    bool have_logit = false;
    for (size_t i = 0; i < s_mesh.interp->outputs_size(); i++) {
        TfLiteTensor *t = s_mesh.interp->output(i);
        if (t->type != kTfLiteFloat32) return -1;
        int count = 1;
        for (int d = 0; d < t->dims->size; d++) count *= t->dims->data[d];
        if (count == 1434) {
            *raw1434 = t->data.f;
        } else if (count == 1 && t->dims->size == 4) {   /* Identity_1 [1,1,1,1] = presence logit; Identity_2 [1,1] = tongue */
            *presence_logit = t->data.f[0];
            have_logit = true;
        }
    }
    return (*raw1434 && have_logit) ? 0 : -1;
}

extern "C" size_t tflm_detector_arena_used(void) { return s_detector.interp ? s_detector.interp->arena_used_bytes() : 0; }
extern "C" size_t tflm_mesh_arena_used(void) { return s_mesh.interp ? s_mesh.interp->arena_used_bytes() : 0; }
