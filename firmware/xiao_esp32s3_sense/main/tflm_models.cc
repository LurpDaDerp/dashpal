#include "tflm_models.h"

#include <inttypes.h>
#include <math.h>
#include <new>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "app_config.h"
#include "esp_attr.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "det_compact.h"
#include "models_store.h"
#include "tensorflow/lite/micro/arena_allocator/non_persistent_arena_buffer_allocator.h"
#include "tensorflow/lite/micro/arena_allocator/persistent_arena_buffer_allocator.h"
#include "tensorflow/lite/micro/memory_planner/greedy_memory_planner.h"
#include "tensorflow/lite/micro/micro_allocator.h"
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
 * detector      : CONV_2D DEPTHWISE_CONV_2D ADD PAD MAX_POOL_2D DEQUANTIZE RESHAPE CONCATENATION (a fully int8
 *                 detector may add QUANTIZE / LOGISTIC and give int8 outputs: tflm_detector_run de-quantizes them)
 * face, eye     : CONV_2D DEPTHWISE_CONV_2D RESHAPE FULLY_CONNECTED (tools/student_nets.py) */
using Resolver = tflite::MicroMutableOpResolver<11>;

struct Net {
    const char *name = nullptr;
    const tflite::Model *model = nullptr;
    tflite::MicroInterpreter *interp = nullptr;
    uint8_t *arena = nullptr;
    size_t arena_bytes = 0;
    bool internal = false;
    /* split arena (build_split): the activations / scratch part apart from the persistent part */
    uint8_t *np_arena = nullptr;
    size_t np_bytes = 0;
    bool np_internal = false;
    void *parts = nullptr;   /* SplitParts */
    /* compact models: output de-normalization (tools/student_train*.py norm.pt -> <model>.norm) */
    const float *mean = nullptr, *std = nullptr;
    int n_norm = 0;
    float out_scale = 0.0f;
    int out_zp = 0;
};

Resolver *s_resolver = nullptr;
Net s_detector, s_face, s_eye, s_eye2, s_gaze, s_bhv;   /* s_bhv: the behaviour model (phone at the ear, core 0) */
bool s_eye_closed = false;                        /* the eye model has output[42]: the closed logit / 2 */
bool s_det_compact = false;                       /* s_detector is face_detector_compact.tflite */
const float *s_detc_mean = nullptr, *s_detc_std = nullptr;   /* its regressor de-normalization */   /* s_gaze: the egaze eye CNN (core 0) */   /* s_eye2: a second eye interpreter (same model) for core 0 */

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
           s_resolver->AddFullyConnected() == kTfLiteOk &&
           /* a fully int8 detector (models partition face_detector_int8.tflite) may quantize its input / use a sigmoid */
           s_resolver->AddQuantize() == kTfLiteOk && s_resolver->AddLogistic() == kTfLiteOk;
}

/* A MicroAllocator over two arenas whose buffer allocators this file owns (TFLM's own two-arena
 * MicroAllocator::Create keeps them private), so the persistent and the non-persistent use can be read. */
class SplitAllocator : public tflite::MicroAllocator {
 public:
  SplitAllocator(tflite::IPersistentBufferAllocator *p, tflite::INonPersistentBufferAllocator *np, tflite::MicroMemoryPlanner *planner)
      : tflite::MicroAllocator(p, np, planner)
  {
  }
  ~SplitAllocator() override {}
  void operator delete(void *) {}   /* placement-constructed (SplitParts): never freed through delete */
};

struct SplitParts {
  tflite::PersistentArenaBufferAllocator p;
  tflite::NonPersistentArenaBufferAllocator np;
  tflite::GreedyMemoryPlanner planner;
  SplitAllocator alloc;
  SplitParts(uint8_t *p_arena, size_t p_bytes, uint8_t *np_arena, size_t np_bytes)
      : p(p_arena, p_bytes), np(np_arena, np_bytes), planner(), alloc(&p, &np, &planner)
  {
  }
};

void release(Net &net)
{
    delete net.interp;
    net.interp = nullptr;
    if (net.parts) {
        static_cast<SplitParts *>(net.parts)->~SplitParts();
        heap_caps_free(net.parts);
        net.parts = nullptr;
    }
    heap_caps_free(net.arena);
    net.arena = nullptr;
    net.arena_bytes = 0;
    heap_caps_free(net.np_arena);
    net.np_arena = nullptr;
    net.np_bytes = 0;
    net.np_internal = false;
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

/* One interpreter on a split arena: the persistent part (tensor structs, quantization parameters, op
 * data: read once per op) in PSRAM, the non-persistent part (activations and the kernels' scratch
 * buffers, the per-invoke working set) in internal RAM when np_internal.  p_used / np_used (optional):
 * what each part really uses.  false (everything released) if it does not fit. */
bool build_split(Net &net, size_t p_bytes, size_t np_bytes, bool np_internal, size_t *p_used = nullptr, size_t *np_used = nullptr)
{
    const uint32_t psram = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
    net.parts = heap_caps_aligned_alloc(16, sizeof(SplitParts), psram);
    net.arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, p_bytes, psram));
    net.np_arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, np_bytes, np_internal ? (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) : psram));
    if (!net.parts || !net.arena || !net.np_arena) {
        heap_caps_free(net.parts);
        net.parts = nullptr;
        release(net);
        return false;
    }
    net.arena_bytes = p_bytes;
    net.np_bytes = np_bytes;
    net.np_internal = np_internal;
    net.internal = false;
    SplitParts *sp = new (net.parts) SplitParts(net.arena, p_bytes, net.np_arena, np_bytes);
    net.interp = new tflite::MicroInterpreter(net.model, *s_resolver, &sp->alloc, nullptr, s_prof);
    if (!net.interp || net.interp->AllocateTensors() != kTfLiteOk) {
        release(net);
        return false;
    }
    if (p_used) *p_used = static_cast<tflite::IPersistentBufferAllocator &>(sp->p).GetPersistentUsedBytes();
    if (np_used) *np_used = static_cast<tflite::INonPersistentBufferAllocator &>(sp->np).GetNonPersistentUsedBytes();
    return true;
}

/* An arena of this size can go to internal RAM: a free block holds it and APP_INTERNAL_RESERVE_BYTES
 * stay free in all (the heap is several regions: the reserve need not be in the same block). */
static size_t s_internal_reserve = APP_INTERNAL_RESERVE_BYTES;

bool internal_fits(size_t bytes)
{
    return heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) >= bytes + 64 &&
           heap_caps_get_free_size(MALLOC_CAP_INTERNAL) >= bytes + s_internal_reserve;
}

/* The arena is sized on the device: ESP-NN's optimized kernels request scratch buffers in the
 * arena that the host planner never sees.  A probe interpreter on a large PSRAM arena reports what
 * this build really uses; the arena is then reallocated at that size plus a margin - in internal
 * RAM when ``prefer_internal`` and it leaves APP_INTERNAL_RESERVE_BYTES free (~8 % faster). */
bool load(Net &net, const char *name, bool prefer_internal, bool copy_to_psram, bool split_ok = false)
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
    /* the probe takes what PSRAM offers up to the cap, leaving the block's last 64 KB (alignment, the
     * interpreter's own allocations) */
    const size_t avail = largest > 64 * 1024 ? largest - 64 * 1024 : 0;
    size_t probe = (avail < APP_TFLM_PROBE_ARENA_BYTES ? avail : APP_TFLM_PROBE_ARENA_BYTES) & ~(size_t)15;
    if (!build(net, probe, false)) {
        ESP_LOGE(TAG, "%s: does not fit even a %u-byte arena (largest free PSRAM block %u; see the TFLM line above)", name,
                 (unsigned)probe, (unsigned)largest);
        return false;
    }
    size_t used = net.interp->arena_used_bytes();
    release(net);
    size_t arena_bytes = ((used + APP_TFLM_ARENA_MARGIN_BYTES) + 15) & ~(size_t)15;
    bool internal = prefer_internal && internal_fits(arena_bytes) && build(net, arena_bytes, true);
    /* the whole arena does not fit in internal RAM: its per-invoke working set (activations + scratch)
     * may - measure the two parts on a PSRAM split, then move the non-persistent one */
    if (!internal && prefer_internal && split_ok) {
        size_t p_used = 0, np_used = 0;
        if (build_split(net, arena_bytes, arena_bytes, false, &p_used, &np_used)) {
            release(net);
            const size_t p_bytes = (p_used + 1024 + 15) & ~(size_t)15, np_bytes = (np_used + 512 + 15) & ~(size_t)15;
            if (internal_fits(np_bytes) && build_split(net, p_bytes, np_bytes, true)) {
                const TfLiteTensor *in = net.interp->input(0);
                ESP_LOGI(TAG, "%s: split arena, activations + scratch %u KB in internal RAM (%u bytes used) + persistent %u KB in PSRAM (%u used), "
                         "input %d x %d x %d %s", name, (unsigned)(np_bytes / 1024), (unsigned)np_used, (unsigned)(p_bytes / 1024), (unsigned)p_used,
                         in->dims->data[1], in->dims->data[2], in->dims->data[3], in->type == kTfLiteInt8 ? "int8" : "NOT int8");
                return in->type == kTfLiteInt8;
            }
            ESP_LOGW(TAG, "%s: activations + scratch %u bytes do not fit in internal RAM (largest block %u, free %u): one PSRAM arena", name,
                     (unsigned)np_bytes, (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                     (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
        }
    }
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

/* A second interpreter of an already loaded model (own arena, shared weights and output scaling):
 * two tasks may then run the model at the same time (ESP-NN's scratch pointers are per task: the
 * project's esp-nn copy). */
bool load_clone(Net &net, const Net &src, const char *name, bool prefer_internal)
{
    net = Net();
    net.name = name;
    net.model = src.model;
    const size_t arena_bytes = src.arena_bytes;
    bool internal = prefer_internal && internal_fits(arena_bytes) && build(net, arena_bytes, true);
    if (!internal && !build(net, arena_bytes, false)) return false;
    net.mean = src.mean;
    net.std = src.std;
    net.n_norm = src.n_norm;
    net.out_scale = src.out_scale;
    net.out_zp = src.out_zp;
    ESP_LOGI(TAG, "%s: arena %u KB in %s", name, (unsigned)(arena_bytes / 1024), net.internal ? "internal RAM" : "PSRAM");
    return true;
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

static int input_s2d(const Net &net, int out_h, int out_w);

extern "C" void tflm_models_set_internal_reserve(size_t bytes) { s_internal_reserve = bytes; }

namespace {
/* A model whose arena (or its activations) went to PSRAM at the boot moves to internal RAM if it now
 * fits there leaving s_internal_reserve free: the whole arena, else (split_ok) its non-persistent part.
 * The new interpreter is built before the old one is released (no moment without one).  Same model,
 * same kernels: only where the arena lives changes, not one output bit. */
bool promote(Net &net, bool split_ok)
{
    if (!net.interp || net.internal || net.np_internal) return false;
    Net fresh = net;   /* the model, its output scaling / de-normalization */
    fresh.interp = nullptr;
    fresh.arena = fresh.np_arena = nullptr;
    fresh.parts = nullptr;
    fresh.arena_bytes = fresh.np_bytes = 0;
    fresh.internal = fresh.np_internal = false;
    const size_t bytes = net.arena_bytes;
    bool ok = internal_fits(bytes) && build(fresh, bytes, true);
    if (!ok && split_ok) {
        size_t p_used = 0, np_used = 0;
        if (build_split(fresh, bytes, bytes, false, &p_used, &np_used)) {   /* measure the two parts (PSRAM) */
            release(fresh);
            const size_t p_bytes = (p_used + 1024 + 15) & ~(size_t)15, np_bytes = (np_used + 512 + 15) & ~(size_t)15;
            ok = internal_fits(np_bytes) && build_split(fresh, p_bytes, np_bytes, true);
        }
    }
    if (!ok) return false;
    Net old = net;
    net = fresh;
    release(old);
    ESP_LOGI(TAG, "%s: %s now in internal RAM (%u KB), %u B internal RAM left", net.name, net.internal ? "arena" : "activations + scratch",
             (unsigned)((net.internal ? net.arena_bytes : net.np_bytes) / 1024), (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    return true;
}
}  // namespace

extern "C" int tflm_models_promote(size_t reserve)
{
    s_internal_reserve = reserve;
    int n = 0;
    /* the order of need: core 1's landmark loop (face, right eye), the left eye core 1 waits for, then core 0's gaze */
    n += promote(s_face, false);
    n += promote(s_eye, false);
    n += promote(s_eye2, false);
    n += promote(s_gaze, true);
    return n;
}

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
    {
        const TfLiteTensor *o = s_eye.interp->output(0);
        s_eye_closed = o->dims->data[o->dims->size - 1] > TFLM_EYE_POINTS * 2;
        ESP_LOGI(TAG, "eye model: %d outputs (%s)", o->dims->data[o->dims->size - 1],
                 s_eye_closed ? "21 points + the eye-state head: P(closed) per eye" : "21 points, no eye-state head");
    }
    /* the gaze model's eye CNN (core 0): it takes the eye model's very crop */
    if (!load(s_gaze, "egaze_eye_int8.tflite", true, true, true)) return -1;
    if (input_s2d(s_gaze, 32, 64) != input_s2d(s_eye, 32, 64)) {
        ESP_LOGE(TAG, "egaze_eye_int8.tflite: its input is not the eye model's 64 x 32 crop layout");
        return -1;
    }
    /* the detector (face acquisition only; PSRAM arena): the compact fully int8 one when the
     * partition has it (space-to-depth input, int8 outputs: det_compact.c), else the BlazeFace int8 */
    models_entry_t det_entry;
    if (models_store_get("face_detector_compact.tflite", &det_entry) == 0) {
        models_entry_t ne;
        if (!load(s_detector, "face_detector_compact.tflite", false, true)) return -1;
        if (models_store_get("face_detector_compact.norm", &ne) != 0 || ne.size != 32 * sizeof(float) || ((uintptr_t)ne.data & 3u) ||
            input_s2d(s_detector, 128, 128) != 4) {
            ESP_LOGE(TAG, "face_detector_compact: its .norm (32 floats) is missing or its input is not the 128-px crop in space-to-depth 4");
            return -1;
        }
        s_detc_mean = (const float *)ne.data;
        s_detc_std = s_detc_mean + 16;
        s_det_compact = true;
    } else if (!load(s_detector, "face_detector_int8.tflite", false, false)) {
        return -1;
    } else {
        /* the crop writes pixel - 128 (mp_crop_rotated_rect): the input must be int8 with that scale */
        const TfLiteTensor *in = s_detector.interp->input(0);
        const TfLiteTensor *o0 = s_detector.interp->output(0);
        ESP_LOGI(TAG, "detector input scale %.6f zero point %d (the crop feeds pixel - 128), outputs %s", (double)in->params.scale,
                 (int)in->params.zero_point, o0->type == kTfLiteInt8 ? "int8 (de-quantized after the invoke)" : "float32");
    }
#if APP_EYE_ON_BOTH_CORES
    if (!load_clone(s_eye2, s_eye, "eye model, 2nd interpreter (core 0)", APP_EYE2_ARENA_INTERNAL))
        ESP_LOGW(TAG, "no memory for the second eye interpreter: both eyes run on core 1");
#endif

    /* the behaviour model (phone at the ear; behavior.c, ~1.25 Hz on core 0): optional, PSRAM arena
     * (internal RAM is the per-frame models'), weights copied to PSRAM like the others */
    {
        models_entry_t be;
        if (models_store_get("behavior_int8.tflite", &be) != 0) {
            ESP_LOGW(TAG, "behavior_int8.tflite not in the models partition: no phone-at-ear detection");
        } else if (!load(s_bhv, "behavior_int8.tflite", false, true)) {
            ESP_LOGW(TAG, "behavior_int8.tflite failed to load: no phone-at-ear detection");
            release(s_bhv);
        } else {
            const TfLiteTensor *bi = s_bhv.interp->input(0), *bo = s_bhv.interp->output(0);
            const bool ok = bi->bytes == 96 * 96 && bo->type == kTfLiteInt8 && bo->dims->data[bo->dims->size - 1] == 9;
            if (!ok) {
                ESP_LOGE(TAG, "behavior_int8.tflite: input %u bytes / output not 9 int8 logits (stale model?): not used", (unsigned)bi->bytes);
                release(s_bhv);
            }
        }
    }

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

extern "C" int tflm_detector_compact(void) { return s_det_compact ? 1 : 0; }

extern "C" int tflm_detector_run_compact(detc_outputs_t *o)
{
    if (!s_det_compact || s_detector.interp->Invoke() != kTfLiteOk) return -1;
    memset(o, 0, sizeof *o);
    for (size_t i = 0; i < s_detector.interp->outputs_size(); i++) {
        const TfLiteTensor *t = s_detector.interp->output(i);
        if (t->type != kTfLiteInt8) return -1;
        detc_tensor_t v = {t->data.int8, t->params.scale, t->params.zero_point};
        switch (t->dims->data[t->dims->size - 1]) {   /* cls8 2, reg8 32, cls16 6, reg16 96 */
        case 2: o->cls8 = v; break;
        case 32: o->reg8 = v; break;
        case 6: o->cls16 = v; break;
        case 96: o->reg16 = v; break;
        default: return -1;
        }
    }
    o->mean = s_detc_mean;
    o->std = s_detc_std;
    return (o->cls8.data && o->reg8.data && o->cls16.data && o->reg16.data) ? 0 : -1;
}

extern "C" int8_t *tflm_detector_input(void) { return s_detector.interp ? s_detector.interp->input(0)->data.int8 : nullptr; }
extern "C" int8_t *tflm_face_input(void) { return s_face.interp ? s_face.interp->input(0)->data.int8 : nullptr; }
extern "C" int8_t *tflm_eye_input(void) { return s_eye.interp ? s_eye.interp->input(0)->data.int8 : nullptr; }

/* The detector's outputs as float: a float32 output is used in place, an int8 one (a fully int8
 * detector, no DEQUANTIZE heads) is de-quantized into these */
EXT_RAM_BSS_ATTR static float s_det_reg[896 * 16];
EXT_RAM_BSS_ATTR static float s_det_score[896];

extern "C" int tflm_detector_run(const float **regressors, const float **scores)
{
    if (!s_detector.interp || s_detector.interp->Invoke() != kTfLiteOk) return -1;
    *regressors = nullptr;
    *scores = nullptr;
    for (size_t i = 0; i < s_detector.interp->outputs_size(); i++) {
        TfLiteTensor *t = s_detector.interp->output(i);
        const int last = t->dims->data[t->dims->size - 1];
        int count = 1;
        for (int d = 0; d < t->dims->size; d++) count *= t->dims->data[d];
        if (last != 16 && last != 1) continue;
        const float **dst = last == 16 ? regressors : scores;
        if (t->type == kTfLiteFloat32) {
            *dst = t->data.f;
        } else if (t->type == kTfLiteInt8 && count <= (last == 16 ? 896 * 16 : 896)) {
            float *buf = last == 16 ? s_det_reg : s_det_score;
            const float sc = t->params.scale;
            const int zp = t->params.zero_point;
            for (int k = 0; k < count; ++k) buf[k] = sc * (float)((int)t->data.int8[k] - zp);
            *dst = buf;
        } else {
            return -1;
        }
    }
    return (*regressors && *scores) ? 0 : -1;
}

extern "C" int tflm_face_run(float *landmarks_px, float *presence_logit)
{
    if (!s_face.interp || s_face.interp->Invoke() != kTfLiteOk) return -1;
    EXT_RAM_BSS_ATTR static float out[TFLM_FACE_POINTS * 3 + 1];
    read_outputs(s_face, out, TFLM_FACE_POINTS * 3 + 1);
    memcpy(landmarks_px, out, sizeof(float) * TFLM_FACE_POINTS * 3);
    *presence_logit = out[TFLM_FACE_POINTS * 3];
    return 0;
}

extern "C" int8_t *tflm_eye2_input(void) { return s_eye2.interp ? s_eye2.interp->input(0)->data.int8 : nullptr; }
/* the eye model's outputs: 21 points (de-normalized) and P(closed) = sigmoid(2 x output[42]) */
static void eye_outputs(const Net &net, float *points_px, float *p_closed)
{
    float out[TFLM_EYE_POINTS * 2 + 1];
    read_outputs(net, out, s_eye_closed ? TFLM_EYE_POINTS * 2 + 1 : TFLM_EYE_POINTS * 2);
    memcpy(points_px, out, sizeof(float) * TFLM_EYE_POINTS * 2);
    if (p_closed) {
        if (s_eye_closed) {
            float z = 2.0f * out[TFLM_EYE_POINTS * 2];
            z = z > 30.0f ? 30.0f : (z < -30.0f ? -30.0f : z);
            *p_closed = 1.0f / (1.0f + expf(-z));
        } else {
            *p_closed = NAN;
        }
    }
}

extern "C" int tflm_eye_has_closed(void) { return s_eye_closed ? 1 : 0; }

extern "C" int tflm_eye2_run(float *points_px, float *p_closed)
{
    if (!s_eye2.interp || s_eye2.interp->Invoke() != kTfLiteOk) return -1;
    eye_outputs(s_eye2, points_px, p_closed);
    return 0;
}

extern "C" int8_t *tflm_gaze_input(void) { return s_gaze.interp ? s_gaze.interp->input(0)->data.int8 : nullptr; }

extern "C" int tflm_gaze_output_info(int *count, float *scale, int *zero_point)
{
    if (!s_gaze.interp) return -1;
    const TfLiteTensor *out = s_gaze.interp->output(0);
    int n = 1;
    for (int d = 0; d < out->dims->size; d++) n *= out->dims->data[d];
    *count = n;
    *scale = out->params.scale;
    *zero_point = out->params.zero_point;
    return out->type == kTfLiteInt8 ? 0 : -1;
}

extern "C" int tflm_gaze_run(int8_t *emb, int n_emb)
{
    if (!s_gaze.interp || s_gaze.interp->Invoke() != kTfLiteOk) return -1;
    memcpy(emb, s_gaze.interp->output(0)->data.int8, (size_t)n_emb);
    return 0;
}

extern "C" int tflm_eye_run(float *points_px, float *p_closed)
{
    if (!s_eye.interp || s_eye.interp->Invoke() != kTfLiteOk) return -1;
    eye_outputs(s_eye, points_px, p_closed);
    return 0;
}

extern "C" int8_t *tflm_bhv_input(void) { return s_bhv.interp ? s_bhv.interp->input(0)->data.int8 : nullptr; }

extern "C" int tflm_bhv_run(const int8_t **logits, int *n)
{
    if (!s_bhv.interp || s_bhv.interp->Invoke() != kTfLiteOk) return -1;
    const TfLiteTensor *o = s_bhv.interp->output(0);
    *logits = o->data.int8;
    *n = o->dims->data[o->dims->size - 1];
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
         net.internal ? "internal" : net.np_internal ? "split (activations internal)" : "psram");
  fflush(stdout);
}
}  // namespace

extern "C" void tflm_bench(void)
{
  bench_net(s_detector);
  bench_net(s_face);
  bench_net(s_eye);
  bench_net(s_gaze);
  bench_net(s_bhv);
}

extern "C" size_t tflm_face_arena_used(void) { return s_face.interp ? s_face.interp->arena_used_bytes() : 0; }
