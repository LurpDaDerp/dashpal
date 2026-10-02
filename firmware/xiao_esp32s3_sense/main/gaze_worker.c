#include "gaze_worker.h"

#include <math.h>
#include <string.h>

#include "app_config.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "gaze_inputs.h"
#include "gazec.h"
#include "models_store.h"

static const char *TAG = "gaze";

static gazec_t *s_net = NULL;
static void *s_reserved = NULL;
static size_t s_reserved_len = 0;
static gaze_inputs_t s_gi;   /* scratch (one caller at a time: the back-end task, or "bench" while it is idle) */

void gaze_worker_reserve(size_t bytes)
{
    s_reserved = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    s_reserved_len = s_reserved ? bytes : 0;
}

int gaze_worker_init(void)
{
    models_entry_t w;
    if (models_store_get("gazec_weights.bin", &w) != 0) return -1;
    /* the weights are read every pass: a PSRAM copy refills cache lines faster than the flash mapping */
    const void *blob = w.data;
    void *copy = heap_caps_aligned_alloc(16, w.size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (copy) {
        memcpy(copy, w.data, w.size);
        blob = copy;
    }
    size_t ws_bytes = gazec_workspace_bytes(blob, w.size);
    if (!ws_bytes) {
        ESP_LOGE(TAG, "gazec_weights.bin: not a GZC1 blob (stale models partition?)");
        return -1;
    }
    const char *where = "internal RAM";
    void *ws = NULL;
    if (s_reserved && s_reserved_len >= ws_bytes) {
        ws = s_reserved;   /* the block gaze_worker_reserve took before the boot fragmented the heap */
    } else {
        heap_caps_free(s_reserved);
        if (heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) >= ws_bytes + APP_GAZE_INTERNAL_MARGIN_BYTES)
            ws = heap_caps_aligned_alloc(16, ws_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    }
    s_reserved = NULL;
    if (!ws) {
        ws = heap_caps_aligned_alloc(16, ws_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        where = "PSRAM";
    }
    s_net = heap_caps_malloc(gazec_sizeof(), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!ws || !s_net) {
        ESP_LOGE(TAG, "out of memory (workspace %u bytes)", (unsigned)ws_bytes);
        return -1;
    }
    int rc = gazec_init(s_net, blob, w.size, ws, ws_bytes);
    if (rc != GAZEC_OK) {
        ESP_LOGE(TAG, "gazec_init failed (%d)", rc);
        return -1;
    }
    ESP_LOGI(TAG, "compact gaze network: %u-byte blob (%s), face stream %d x %d on %d tokens, eye stream %d x %d, %.2f M MACs; "
                  "%u-byte workspace in %s",
             (unsigned)w.size, copy ? "copied to PSRAM" : "memory-mapped", s_net->d, s_net->depth, s_net->n_face, s_net->e, s_net->edepth,
             gazec_mac_count(s_net) / 1e6, (unsigned)ws_bytes, where);
    return 0;
}

const float *gaze_worker_training_mean(void) { return s_net ? s_net->stats_mean : NULL; }

int gaze_worker_compute(const float *landmarks, int width, int height, float focal_scale, const float stat_median[4], float gaze[3],
                        float *run_ms)
{
    if (!s_net) return 0;
    int64_t t0 = esp_timer_get_time();
    float ctx7[7];
    int ok = 0;
    if (gaze_inputs_compute(landmarks, width, height, focal_scale, &s_gi) == 0) {
        gaze_inputs_full_context(&s_gi, stat_median, ctx7);
        ok = gazec_run(s_net, s_gi.cloud, ctx7, s_gi.validity, gaze, NULL) == GAZEC_OK;
    }
    if (run_ms) *run_ms = (float)(esp_timer_get_time() - t0) * 1e-3f;
    return ok;
}

float gaze_worker_bench(void)
{
    if (!s_net) return -1.0f;
    static float cloud[478 * 3], validity[478];
    for (int i = 0; i < 478; ++i) {
        cloud[i * 3] = 0.8f * sinf(0.37f * i);
        cloud[i * 3 + 1] = 0.9f * cosf(0.23f * i);
        cloud[i * 3 + 2] = 0.1f * sinf(0.11f * i);
        validity[i] = 1.0f;
    }
    float ctx[7] = {0.0f, 0.0f, 0.3f, 0.31f, -0.02f, -0.21f, -0.9f}, gaze[3];
    int64_t t0 = esp_timer_get_time();
    gazec_run(s_net, cloud, ctx, validity, gaze, NULL);
    return (float)(esp_timer_get_time() - t0) * 1e-3f;
}
