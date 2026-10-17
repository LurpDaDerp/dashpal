/* The setup's aiming picture encoder (view_jpeg.h). */
#include "view_jpeg.h"

#include <string.h>

#include "app_config.h"
#include "ble_gatt.h"
#include "ble_view.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/idf_additions.h"
#include "freertos/task.h"
#include "img_converters.h"

static const char *TAG = "view";

#define GRAY_BYTES (BLE_VIEW_W * BLE_VIEW_H)
#define SINK_BYTES (BLE_VIEW_MAX_JPEG + 1024u)   /* room to see an image run past the limit (it is dropped) */

static uint8_t *s_gray, *s_sink;               /* PSRAM only */
static TaskHandle_t s_task;
static volatile bool s_busy, s_wipe_pending;
static volatile uint32_t s_token;
static int s_q = BLE_VIEW_Q0;
static uint32_t s_images, s_bytes, s_dropped;  /* this stream's, for one log line at its end (no picture content) */
static int64_t s_encode_us;

typedef struct {
    size_t len;
    bool overflow;
} sink_t;

static size_t sink_cb(void *arg, size_t index, const void *data, size_t len)
{
    sink_t *s = (sink_t *)arg;
    if (index + len > SINK_BYTES) {
        s->overflow = true;
        return len;   /* the encoder runs on; the image is dropped */
    }
    memcpy(s_sink + index, data, len);
    if (index + len > s->len) s->len = index + len;
    return len;
}

static void wipe_now(void)
{
    memset(s_gray, 0, GRAY_BYTES);
    memset(s_sink, 0, SINK_BYTES);
    s_q = BLE_VIEW_Q0;
    s_wipe_pending = false;
}

static void encoder_task(void *arg)
{
    (void)arg;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        const uint32_t token = s_token;
        const int64_t t0 = esp_timer_get_time();
        sink_t sink = {0, false};
        const bool ok = fmt2jpg_cb(s_gray, GRAY_BYTES, BLE_VIEW_W, BLE_VIEW_H, PIXFORMAT_GRAYSCALE, (uint8_t)s_q, sink_cb, &sink);
        s_encode_us += esp_timer_get_time() - t0;
        const bool good = ok && !sink.overflow && sink.len > 0 && sink.len <= BLE_VIEW_MAX_JPEG;
        ble_gatt_view_put(token, good ? s_sink : NULL, good ? sink.len : 0);
        if (good) {
            s_images++;
            s_bytes += (uint32_t)sink.len;
        } else {
            s_dropped++;
        }
        s_q = ble_view_quality(s_q, sink.len, !ok || sink.overflow);
        if (s_wipe_pending) wipe_now();   /* the stream stopped while this image was being encoded */
        s_busy = false;
    }
}

int view_jpeg_init(void)
{
    if (s_task) return 0;
    if (!s_gray) s_gray = (uint8_t *)heap_caps_calloc(1, GRAY_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_sink) s_sink = (uint8_t *)heap_caps_calloc(1, SINK_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_gray || !s_sink) {
        ESP_LOGE(TAG, "no PSRAM for the aiming picture: the phone's setup cannot show it");
        return -1;
    }
    /* stack in PSRAM: the encoder never touches the flash */
    if (xTaskCreatePinnedToCoreWithCaps(encoder_task, "view", 4096, NULL, APP_VIEW_TASK_PRIORITY, &s_task, APP_VIEW_CORE,
                                        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS) {
        s_task = NULL;
        ESP_LOGE(TAG, "the aiming picture's encoder task was not created");
        return -1;
    }
    return 0;
}

bool view_jpeg_ready(void) { return s_task != NULL; }

bool view_jpeg_offer(const uint8_t *rgb565_be, int w, int h, uint32_t token)
{
    if (!s_task || s_busy || !token) return false;
    if (ble_view_downscale(rgb565_be, w, h, s_gray) != 0) return false;
    s_busy = true;
    s_token = token;
    xTaskNotifyGive(s_task);
    return true;
}

void view_jpeg_wipe(void)
{
    if (!s_gray || !s_sink) return;
    for (int i = 0; i < 10 && s_busy; ++i) vTaskDelay(pdMS_TO_TICKS(10));
    if (s_busy) s_wipe_pending = true;   /* the encoder zeroes them when it finishes */
    else wipe_now();
    if (s_images || s_dropped)
        ESP_LOGI(TAG, "aiming picture stopped: %u images, %u KB, %u dropped, %.1f ms a picture to encode", (unsigned)s_images,
                 (unsigned)(s_bytes / 1024u), (unsigned)s_dropped,
                 s_images + s_dropped ? (double)s_encode_us / 1000.0 / (double)(s_images + s_dropped) : 0.0);
    s_images = s_bytes = s_dropped = 0;
    s_encode_us = 0;
}
