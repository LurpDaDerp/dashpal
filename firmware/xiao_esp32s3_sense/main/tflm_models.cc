#include "tflm_models.h"

#include "app_config.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "models_store.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

static const char *TAG = "tflm";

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

bool load(Net &net, const char *name, size_t arena_bytes)
{
    models_entry_t entry;
    if (models_store_get(name, &entry) != 0) return false;
    net.model = tflite::GetModel(entry.data);
    if (net.model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "%s: schema version %lu != %d", name, (unsigned long)net.model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }
    net.arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, arena_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!net.arena) {
        ESP_LOGE(TAG, "%s: cannot allocate a %u-byte arena in PSRAM", name, (unsigned)arena_bytes);
        return false;
    }
    net.arena_bytes = arena_bytes;
    net.interp = new tflite::MicroInterpreter(net.model, *s_resolver, net.arena, arena_bytes);
    if (!net.interp || net.interp->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "%s: AllocateTensors failed (arena %u bytes; an unresolved op or a too-small arena)", name, (unsigned)arena_bytes);
        return false;
    }
    ESP_LOGI(TAG, "%s: %u of %u arena bytes used, input %d x %d x %d %s", name, (unsigned)net.interp->arena_used_bytes(),
             (unsigned)arena_bytes, net.interp->input(0)->dims->data[1], net.interp->input(0)->dims->data[2],
             net.interp->input(0)->dims->data[3], net.interp->input(0)->type == kTfLiteInt8 ? "int8" : "not-int8");
    return net.interp->input(0)->type == kTfLiteInt8;
}

}  // namespace

extern "C" int tflm_models_init(void)
{
    if (!build_resolver()) {
        ESP_LOGE(TAG, "op resolver registration failed");
        return -1;
    }
    if (!load(s_detector, "face_detector_int8.tflite", APP_DETECTOR_ARENA_BYTES)) return -1;
    if (!load(s_mesh, "face_landmarks_detector_int8.tflite", APP_MESH_ARENA_BYTES)) return -1;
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
