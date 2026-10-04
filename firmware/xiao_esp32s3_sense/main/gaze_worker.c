#include "gaze_worker.h"

#include <string.h>

#include "app_config.h"
#include "egaze.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "models_store.h"
#include "tflm_models.h"

static const char *TAG = "gaze";

static egaze_head_t s_head;
static int s_ready = 0;

int gaze_worker_init(void)
{
    models_entry_t e;
    if (models_store_get("egaze_head.bin", &e) != 0) {
        ESP_LOGE(TAG, "egaze_head.bin missing from the models partition (stale partition? tools/build_models_partition.py)");
        return -1;
    }
    /* the float weights are read on every frame (round 2's joint head: 2 x 20 KB of W1 per frame): copy
     * them to PSRAM, whose cache refills are about twice as fast as the memory-mapped flash's (as the
     * TFLM models, tflm_models.cc load()); in place from the partition (16-byte aligned) if that fails */
    const void *blob = e.data;
    void *copy = heap_caps_aligned_alloc(16, e.size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (copy) {
        memcpy(copy, e.data, e.size);
        blob = copy;
    }
    int rc = egaze_head_init(&s_head, blob, e.size);
    if (rc != EGAZE_OK) {
        ESP_LOGE(TAG, "egaze_head.bin: invalid (%d)", rc);
        return -1;
    }
    int count = 0, zp = 0;
    float scale = 0.0f;
    if (tflm_gaze_output_info(&count, &scale, &zp) != 0 || count != s_head.n_emb || zp != s_head.emb_zero_point ||
        scale != s_head.emb_scale) {
        ESP_LOGE(TAG, "egaze_eye_int8.tflite output (%d values, scale %g, zero point %d) does not match egaze_head.bin (%d, %g, %d)", count,
                 (double)scale, zp, s_head.n_emb, (double)s_head.emb_scale, s_head.emb_zero_point);
        return -1;
    }
    s_ready = 1;
    ESP_LOGI(TAG, "egaze: int8 eye CNN x %d (%d-value embedding per eye, scale %g, zero point %d) + %s float head x %d (%d features, %d hidden) on core %d",
             s_head.n_models, s_head.n_emb, (double)s_head.emb_scale, s_head.emb_zero_point, s_head.joint ? "joint" : "per-eye",
             s_head.n_models, s_head.n_feat, s_head.n_hidden, APP_BACKEND_CORE);
    return 0;
}

const float *gaze_worker_training_mean(void) { return NULL; }

int gaze_worker_compute(const pipeline_result_t *r, int width, int height, float focal_scale, float gaze[3], float *run_ms)
{
    if (!s_ready) return 0;
    int64_t t0 = esp_timer_get_time();
    int ok = 0;
    int8_t emb[2][EGAZE_MAX_EMB];
    int e = 0;
    for (; e < 2; ++e) {
        memcpy(tflm_gaze_input(), r->eye_input[e], PIPELINE_EYE_INPUT_BYTES);
        if (tflm_gaze_run(emb[e], s_head.n_emb) != 0) break;
    }
    if (e == 2) {
        egaze_rect_t rc[2];
        for (int k = 0; k < 2; ++k) {
            const mp_rect_t *q = &r->eye_rect[k];
            rc[k].cx = q->cx;
            rc[k].cy = q->cy;
            rc[k].w = q->w;
            rc[k].h = q->h;
            rc[k].rotation = q->rotation;
        }
        ok = egaze_compute(&s_head, emb[0], emb[1], r->landmarks, rc, width, height, focal_scale, gaze) == EGAZE_OK;
    }
    if (run_ms) *run_ms = (float)(esp_timer_get_time() - t0) * 1e-3f;
    return ok;
}
