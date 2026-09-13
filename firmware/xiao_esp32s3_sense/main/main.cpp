/* Driver monitoring firmware for the Seeed XIAO ESP32S3 Sense.
 *
 * camera (OV2640) -> BlazeFace int8 (TFLM + ESP-NN) -> eye-aligned ROI -> Face Mesh V2 int8 ->
 * 478 landmarks -> dms_core (gaze network in C, forward-gaze calibration, distraction and
 * drowsiness rules) -> LED / buzzer / USB-serial JSON.  See README.md. */
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "alerts.h"
#include "app_config.h"
#include "camera_xiao.h"
#include "dms_monitor.h"
#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "gazenet.h"
#include "models_store.h"
#include "pipeline.h"
#include "serial_io.h"
#include "tflm_models.h"

static const char *TAG = "dms";

static gazenet_t *s_net = nullptr;
static dms_monitor_t *s_monitor = nullptr;
static float s_vehicle_speed = -1.0f;

static void log_heap(const char *when)
{
    ESP_LOGI(TAG, "[%s] free internal %u (largest %u), free PSRAM %u", when,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

static int init_gazenet(void)
{
    models_entry_t w;
    if (models_store_get("gazenet_weights_f16.bin", &w) != 0) return -1;
    size_t ws_bytes = gazenet_workspace_bytes(GAZENET_KV_BF16);
    void *ws = heap_caps_aligned_alloc(16, ws_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    const char *where = "internal RAM";
    if (!ws) {
        ws = heap_caps_aligned_alloc(16, ws_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        where = "PSRAM (slower)";
    }
    s_net = static_cast<gazenet_t *>(heap_caps_malloc(gazenet_sizeof(), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (!ws || !s_net) {
        ESP_LOGE(TAG, "gazenet: out of memory (workspace %u bytes)", (unsigned)ws_bytes);
        return -1;
    }
    int rc = gazenet_init(s_net, w.data, w.size, ws, ws_bytes, GAZENET_KV_BF16);
    if (rc != GAZENET_OK) {
        ESP_LOGE(TAG, "gazenet_init failed (%d): stale weight blob?", rc);
        return -1;
    }
    ESP_LOGI(TAG, "gazenet: %u-byte float16 blob memory-mapped from flash, %u-byte workspace in %s, %" PRIu32 " MACs per pass",
             (unsigned)w.size, (unsigned)ws_bytes, where, gazenet_mac_count());
    return 0;
}

static void handle_commands(float t)
{
    float value = 0.0f;
    for (;;) {
        serial_cmd_t cmd = serial_io_poll(&value);
        if (cmd == CMD_NONE) break;
        switch (cmd) {
        case CMD_RESET: dms_monitor_reset(s_monitor); pipeline_reset(); printf("{\"ok\":\"reset\"}\n"); break;
        case CMD_CALIB: dms_monitor_reset_calibration(s_monitor); printf("{\"ok\":\"calibration reset\"}\n"); break;
        case CMD_ACK: dms_monitor_acknowledge(s_monitor, t); printf("{\"ok\":\"acknowledged\"}\n"); break;
        case CMD_SPEED: s_vehicle_speed = value; printf("{\"ok\":\"speed\",\"kmh\":%.1f}\n", s_vehicle_speed); break;
        case CMD_STATS: serial_io_print_stats(); break;
        default: break;
        }
    }
    if (alerts_button_pressed()) {
        dms_monitor_acknowledge(s_monitor, t);
        printf("{\"ok\":\"acknowledged (button)\"}\n");
    }
}

static void pipeline_task(void *arg)
{
    (void)arg;
    static pipeline_result_t result;   /* 6 KB: static, not on the stack */
    static dms_output_t out;
    uint32_t frame_index = 0;
    for (;;) {
        int64_t t_cap = esp_timer_get_time();
        camera_fb_t *fb = camera_xiao_capture();
        if (!fb) { vTaskDelay(pdMS_TO_TICKS(50)); continue; }
        float t = (float)((double)esp_timer_get_time() * 1e-6);
        result.times.capture_ms = (float)(esp_timer_get_time() - t_cap) * 1e-3f;
        float cap_ms = result.times.capture_ms;
        if (pipeline_process(fb, &result) != 0) {
            esp_camera_fb_return(fb);
            ESP_LOGE(TAG, "pipeline error on frame %" PRIu32, frame_index);
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }
        result.times.capture_ms = cap_ms;
        handle_commands(t);

        dms_frame_t frame;
        memset(&frame, 0, sizeof(frame));
        frame.t = t;
        frame.face_present = result.face;
        frame.landmarks = result.face ? result.landmarks : nullptr;
        frame.width = APP_FRAME_W;
        frame.height = APP_FRAME_H;
        frame.focal_scale = APP_FOCAL_SCALE;
        frame.vehicle_speed_kmh = s_vehicle_speed;
        frame.skip_gaze = (APP_GAZE_EVERY_N_FRAMES > 1) && (frame_index % APP_GAZE_EVERY_N_FRAMES != 0);
        int64_t t0 = esp_timer_get_time();
        dms_monitor_process(s_monitor, &frame, &out);
        float monitor_ms = (float)(esp_timer_get_time() - t0) * 1e-3f;
        int gaze_ran = result.face && !frame.skip_gaze;

        alerts_set_led_mode(result.face ? LED_TRACKING : LED_NO_FACE);
        for (int i = 0; i < out.n_events; i++) serial_io_print_event(&out.events[i]);
        if (out.voiced >= 0) alerts_voice((dms_event_type_t)out.voiced);
        /* the monitor runs the gaze network inside dms_monitor_process: "gaze" = its time on frames
         * where the network ran, "rules" = the same call on skip / no-face frames (rules only) */
        serial_io_print_frame(&out, &result, gaze_ran ? monitor_ms : 0.0f, gaze_ran ? 0.0f : monitor_ms, gaze_ran);
        /* the single frame buffer is returned only now: with CAMERA_GRAB_WHEN_EMPTY the driver
         * captures the next frame right after this call, so the next iteration starts on a frame
         * at most two camera periods old and nothing is copied into PSRAM while inference runs */
        esp_camera_fb_return(fb);
        frame_index++;
        vTaskDelay(1);
    }
}

extern "C" void app_main(void)
{
    esp_chip_info_t info;
    esp_chip_info(&info);
    ESP_LOGI(TAG, "XIAO ESP32S3 Sense driver monitor: %d cores, rev %d", info.cores, info.revision);
    log_heap("boot");
    if (serial_io_init() != 0) ESP_LOGW(TAG, "serial commands unavailable");
    if (alerts_init() != 0) ESP_LOGW(TAG, "alerts unavailable");
    if (models_store_init() != 0) { ESP_LOGE(TAG, "halted: models partition missing (flash models_partition.bin)"); alerts_set_led_mode(LED_NO_FACE); return; }
    if (tflm_models_init() != 0) { ESP_LOGE(TAG, "halted: TFLM models failed to load"); return; }
    if (init_gazenet() != 0) { ESP_LOGE(TAG, "halted: gaze network failed to load"); return; }
    s_monitor = static_cast<dms_monitor_t *>(heap_caps_malloc(dms_monitor_sizeof(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!s_monitor || dms_monitor_init(s_monitor, s_net) != 0) { ESP_LOGE(TAG, "halted: monitor init failed"); return; }
    ESP_LOGI(TAG, "monitor state: %u bytes in PSRAM%s", (unsigned)dms_monitor_sizeof(),
#ifdef DMS_RULES_STUB
             " (RULE ENGINE STUB: no calibration / rules in this build)"
#else
             ""
#endif
    );
    if (camera_xiao_init() != 0) { ESP_LOGE(TAG, "halted: camera init failed"); return; }
    pipeline_init();
    log_heap("after init");
    ESP_LOGI(TAG, "arenas: detector %u bytes used, mesh %u bytes used", (unsigned)tflm_detector_arena_used(), (unsigned)tflm_mesh_arena_used());
    ESP_LOGI(TAG, "frame %dx%d, focal_scale %.3f, detector every %d frame(s), gaze every %d frame(s)", APP_FRAME_W, APP_FRAME_H,
             APP_FOCAL_SCALE, APP_REDETECT_EVERY_N_FRAMES, APP_GAZE_EVERY_N_FRAMES);
    printf("{\"ready\":1,\"frame\":[%d,%d],\"commands\":[\"reset\",\"calib\",\"ack\",\"stats\",\"speed <kmh|-1>\"]}\n", APP_FRAME_W, APP_FRAME_H);
    xTaskCreatePinnedToCore(pipeline_task, "pipeline", APP_PIPELINE_STACK, nullptr, APP_PIPELINE_PRIORITY, nullptr, APP_PIPELINE_CORE);
}
