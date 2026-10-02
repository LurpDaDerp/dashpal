/* On-chip timing of candidate models (development tool; see ../CMakeLists.txt).
 *
 * Waits for "go" on the USB console, then for every .tflite entry of the models partition: the
 * arena in PSRAM and (when it fits) in internal RAM, single core; then the same with ESP-NN's
 * dual-core split.  Per run: {"run":...,"ms":[...]} with the median of 5 invokes, then one
 * profiled invoke as {"op":...} lines.  Ends with {"bench":"done"}. */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <new>

#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_cpu.h"
#include "gazec.h"
#include <math.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_nn_multicore.h"
#include "esp_partition.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

struct __attribute__((packed)) StoreHeader {
  char magic[4];
  uint32_t version, count, header_size, entry_size, total_size;
  uint8_t reserved[40];
};
struct __attribute__((packed)) StoreEntry {
  char name[32];
  uint32_t offset, size;
  uint8_t sha256[24];
};

class Prof : public tflite::MicroProfilerInterface {
 public:
  static constexpr int kMax = 600;
  bool on = false;
  int n = 0;
  const char *tags[kMax];
  uint32_t c0[kMax], c1[kMax];
  uint32_t BeginEvent(const char *tag) override
  {
    if (!on || n >= kMax) return 0;
    tags[n] = tag;
    c0[n] = c1[n] = esp_cpu_get_cycle_count();
    return (uint32_t)n++;
  }
  void EndEvent(uint32_t h) override
  {
    if (on && (int)h < n) c1[h] = esp_cpu_get_cycle_count();
  }
};

using Resolver = tflite::MicroMutableOpResolver<24>;
Resolver *g_res;
Prof *g_prof;

void build_resolver()
{
  g_res = new Resolver();
  g_res->AddConv2D();
  g_res->AddDepthwiseConv2D();
  g_res->AddAdd();
  g_res->AddPad();
  g_res->AddMaxPool2D();
  g_res->AddAveragePool2D();
  g_res->AddMean();
  g_res->AddFullyConnected();
  g_res->AddReshape();
  g_res->AddConcatenation();
  g_res->AddLogistic();
  g_res->AddDequantize();
  g_res->AddQuantize();
  g_res->AddPrelu();
  g_res->AddHardSwish();
  g_res->AddMul();
  g_res->AddRelu();
  g_res->AddRelu6();
  g_res->AddResizeNearestNeighbor();
  g_res->AddStridedSlice();
  g_res->AddSoftmax();
  g_res->AddTranspose();
}

/* arena bytes this model really uses (a probe on a large PSRAM arena) */
size_t probe_arena(const tflite::Model *model)
{
  size_t probe = 3 * 1024 * 1024;
  uint8_t *a = (uint8_t *)heap_caps_aligned_alloc(16, probe, MALLOC_CAP_SPIRAM);
  if (!a) return 0;
  size_t used = 0;
  {
    tflite::MicroInterpreter it(model, *g_res, a, probe);
    if (it.AllocateTensors() == kTfLiteOk) used = it.arena_used_bytes();
  }
  heap_caps_free(a);
  return used;
}

void run_one(const char *name, const tflite::Model *model, size_t used, bool internal, bool dual)
{
  size_t bytes = ((used + 4096) + 15) & ~(size_t)15;
  uint32_t caps = internal ? (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) : (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  uint8_t *arena = (uint8_t *)heap_caps_aligned_alloc(16, bytes, caps);
  if (!arena) {
    printf("{\"run\":\"%s\",\"internal\":%d,\"dual\":%d,\"skip\":\"no %u-byte arena\"}\n", name, internal, dual, (unsigned)bytes);
    return;
  }
  {
    tflite::MicroInterpreter it(model, *g_res, arena, bytes, nullptr, g_prof);
    if (it.AllocateTensors() != kTfLiteOk) {
      printf("{\"run\":\"%s\",\"error\":\"AllocateTensors\"}\n", name);
    } else {
      TfLiteTensor *in = it.input(0);
      for (size_t i = 0; i < in->bytes; ++i) in->data.int8[i] = (int8_t)(esp_random() & 0xff);
      it.Invoke();
      uint32_t t[5];
      for (int r = 0; r < 5; ++r) {
        uint32_t c = esp_cpu_get_cycle_count();
        it.Invoke();
        t[r] = esp_cpu_get_cycle_count() - c;
      }
      std::sort(t, t + 5);
      g_prof->n = 0;
      g_prof->on = true;
      it.Invoke();
      g_prof->on = false;
      printf("{\"run\":\"%s\",\"internal\":%d,\"dual\":%d,\"arena\":%u,\"ms_med\":%.2f,\"ms_min\":%.2f,\"ops\":%d}\n", name, internal, dual,
             (unsigned)bytes, t[2] / 240000.0, t[0] / 240000.0, g_prof->n);
      for (int i = 0; i < g_prof->n; ++i)
        printf("{\"op\":\"%s\",\"internal\":%d,\"dual\":%d,\"i\":%d,\"name\":\"%s\",\"cyc\":%" PRIu32 "}\n", name, internal, dual, i, g_prof->tags[i],
               g_prof->c1[i] - g_prof->c0[i]);
      fflush(stdout);
    }
  }
  heap_caps_free(arena);
}

void bench_all(const uint8_t *base, const StoreHeader *hdr)
{
  const StoreEntry *e = (const StoreEntry *)(base + hdr->header_size);
  for (int dual = 0; dual < 2; ++dual) {
    if (dual) esp_nn_dual_core_enable();
    for (uint32_t k = 0; k < hdr->count; ++k) {
      if (!strstr(e[k].name, ".tflite")) continue;
      const tflite::Model *model = tflite::GetModel(base + e[k].offset);
      size_t used = probe_arena(model);
      if (!used) {
        printf("{\"run\":\"%s\",\"error\":\"probe\"}\n", e[k].name);
        continue;
      }
      run_one(e[k].name, model, used, false, dual);
      if (heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) > used + 8192) run_one(e[k].name, model, used, true, dual);
      else printf("{\"run\":\"%s\",\"internal\":1,\"dual\":%d,\"skip\":\"arena %u > largest internal block %u\"}\n", e[k].name, dual,
                  (unsigned)used, (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
    }
  }
}

/* The compact gaze network (gazec.h) on a synthetic face-like cloud: weights in flash / PSRAM /
 * internal RAM, workspace in internal RAM (or PSRAM). */
uint32_t clock_fn(void) { return esp_cpu_get_cycle_count(); }

void bench_gazec(const uint8_t *base, const StoreHeader *hdr)
{
  const StoreEntry *e = (const StoreEntry *)(base + hdr->header_size);
  for (uint32_t k = 0; k < hdr->count; ++k) {
    if (!strstr(e[k].name, "gazec")) continue;
    const uint8_t *flash = base + e[k].offset;
    size_t len = e[k].size;
    size_t ws_bytes = gazec_workspace_bytes(flash, len);
    static float cloud[478 * 3], validity[478];
    for (int i = 0; i < 478; ++i) {
      cloud[i * 3] = 0.8f * sinf(0.37f * i);
      cloud[i * 3 + 1] = 0.9f * cosf(0.23f * i);
      cloud[i * 3 + 2] = 0.1f * sinf(0.11f * i);
      validity[i] = 1.0f;
    }
    float ctx[7] = {0.0f, 0.0f, 0.3f, 0.31f, -0.02f, -0.21f, -0.9f}, gaze[3], rot[9];
    for (int wplace = 0; wplace < 3; ++wplace) {
      for (int wsplace = 0; wsplace < 2; ++wsplace) {
        const uint8_t *w = flash;
        uint8_t *copy = nullptr;
        if (wplace) {
          copy = (uint8_t *)heap_caps_aligned_alloc(16, len, wplace == 1 ? MALLOC_CAP_SPIRAM : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
          if (!copy) { printf("{\"gazec\":\"skip\",\"weights\":%d}\n", wplace); continue; }
          memcpy(copy, flash, len);
          w = copy;
        }
        void *ws = heap_caps_aligned_alloc(16, ws_bytes, wsplace ? MALLOC_CAP_SPIRAM : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        gazec_t *net = (gazec_t *)heap_caps_malloc(sizeof(gazec_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (ws && net && gazec_init(net, w, len, ws, ws_bytes) == GAZEC_OK) {
          gazec_run(net, cloud, ctx, validity, gaze, rot);
          uint32_t t[5];
          for (int r = 0; r < 5; ++r) {
            uint32_t c = esp_cpu_get_cycle_count();
            gazec_run(net, cloud, ctx, validity, gaze, rot);
            t[r] = esp_cpu_get_cycle_count() - c;
          }
          std::sort(t, t + 5);
          if (wplace == 1 && wsplace == 0) {
            memset(gazec_prof, 0, sizeof gazec_prof);
            gazec_clock = clock_fn;
            gazec_run(net, cloud, ctx, validity, gaze, rot);
            gazec_clock = nullptr;
            printf("{\"gazec_prof\":[");
            for (int i = 0; i < GAZEC_PROF_N; ++i) printf("%s%.2f", i ? "," : "", gazec_prof[i] / 240000.0);
            printf("]}\n");
          }
          printf("{\"gazec\":\"%s\",\"weights\":\"%s\",\"workspace\":\"%s\",\"ws_bytes\":%u,\"ms_med\":%.2f,\"macs\":%" PRIu32 ",\"gaze\":[%.4f,%.4f,%.4f]}\n",
                 e[k].name, wplace == 0 ? "flash" : wplace == 1 ? "psram" : "internal", wsplace ? "psram" : "internal", (unsigned)ws_bytes,
                 t[2] / 240000.0, gazec_mac_count(net), gaze[0], gaze[1], gaze[2]);
        } else {
          printf("{\"gazec\":\"init failed\",\"ws_bytes\":%u}\n", (unsigned)ws_bytes);
        }
        heap_caps_free(net);
        heap_caps_free(ws);
        heap_caps_free(copy);
        fflush(stdout);
      }
    }
  }
}

}  // namespace

extern "C" void app_main(void)
{
  usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
  usb_serial_jtag_driver_install(&cfg);
  usb_serial_jtag_vfs_use_driver();
  setvbuf(stdin, NULL, _IONBF, 0);
  build_resolver();
  void *pm = heap_caps_malloc(sizeof(Prof), MALLOC_CAP_SPIRAM);
  g_prof = new (pm) Prof();
  const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "models");
  const void *ptr = nullptr;
  esp_partition_mmap_handle_t h;
  if (!part || esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &ptr, &h) != ESP_OK) {
    for (;;) { printf("{\"bench\":\"error\",\"what\":\"no models partition\"}\n"); vTaskDelay(pdMS_TO_TICKS(2000)); }
  }
  const uint8_t *base = (const uint8_t *)ptr;
  const StoreHeader *hdr = (const StoreHeader *)base;
  char line[64];
  for (;;) {
    printf("{\"bench\":\"ready\",\"models\":%" PRIu32 ",\"internal_free\":%u,\"internal_largest\":%u}\n",
           memcmp(hdr->magic, "DMSM", 4) == 0 ? hdr->count : 0, (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
    fflush(stdout);
    if (!fgets(line, sizeof line, stdin)) { vTaskDelay(pdMS_TO_TICKS(500)); continue; }
    if (strncmp(line, "go", 2) != 0) continue;
    if (memcmp(hdr->magic, "DMSM", 4) != 0) { printf("{\"bench\":\"error\",\"what\":\"bad models partition\"}\n"); continue; }
    bench_gazec(base, hdr);
    bench_all(base, hdr);
    printf("{\"bench\":\"done\"}\n");
    fflush(stdout);
  }
}
