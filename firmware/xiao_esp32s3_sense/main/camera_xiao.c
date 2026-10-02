#include "camera_xiao.h"

#include <stdint.h>
#include <string.h>

#include "app_config.h"
#include "esp_cache.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "sdkconfig.h"

static const char *TAG = "camera";

/* recursive: a storage job may flush the logs, which takes it again; static: no heap needed */
static StaticSemaphore_t s_quiet_buf;
static SemaphoreHandle_t s_quiet = NULL;

void camera_quiet_init(void)
{
    if (!s_quiet) s_quiet = xSemaphoreCreateRecursiveMutexStatic(&s_quiet_buf);
}

void camera_quiet_lock(void)
{
    if (s_quiet) xSemaphoreTakeRecursive(s_quiet, portMAX_DELAY);
}

void camera_quiet_unlock(void)
{
    if (s_quiet) xSemaphoreGiveRecursive(s_quiet);
}

int camera_xiao_init(void)
{
    camera_config_t config = {0};
    config.pin_pwdn = CAM_PIN_PWDN;
    config.pin_reset = CAM_PIN_RESET;
    config.pin_xclk = CAM_PIN_XCLK;
    config.pin_sccb_sda = CAM_PIN_SIOD;
    config.pin_sccb_scl = CAM_PIN_SIOC;
    config.pin_d7 = CAM_PIN_D7;
    config.pin_d6 = CAM_PIN_D6;
    config.pin_d5 = CAM_PIN_D5;
    config.pin_d4 = CAM_PIN_D4;
    config.pin_d3 = CAM_PIN_D3;
    config.pin_d2 = CAM_PIN_D2;
    config.pin_d1 = CAM_PIN_D1;
    config.pin_d0 = CAM_PIN_D0;
    config.pin_vsync = CAM_PIN_VSYNC;
    config.pin_href = CAM_PIN_HREF;
    config.pin_pclk = CAM_PIN_PCLK;
    config.xclk_freq_hz = CAM_XCLK_HZ;
    config.ledc_timer = LEDC_TIMER_0;
    config.ledc_channel = LEDC_CHANNEL_0;
    config.pixel_format = PIXFORMAT_RGB565;
    config.frame_size = APP_FRAME_SIZE;
    config.jpeg_quality = 12;
    config.fb_count = APP_CAM_FB_COUNT;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode = CAMERA_GRAB_LATEST;       /* captures continuously (app_config.h APP_CAM_FB_COUNT) */
    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_camera_init failed: %s (check the Sense board is seated and PSRAM is enabled)", esp_err_to_name(err));
        return -1;
    }
    sensor_t *s = esp_camera_sensor_get();
    if (s) {
        if (s->id.PID == OV3660_PID && s->set_pll) {
            /* the driver's RGB565 VGA clock gives 5.5 fps; SYSCLK 30 MHz / PCLK 20 MHz gives 16.7 (app_config.h) */
            int r = s->set_pll(s, false, APP_OV3660_PLL_MULT, 1, 0, false, 2, true, APP_OV3660_PCLK_DIV);
            ESP_LOGI(TAG, "OV3660 PLL x%d, PCLK / %d: %s", APP_OV3660_PLL_MULT, APP_OV3660_PCLK_DIV, r == 0 ? "~16.7 fps at VGA" : "FAILED (5.5 fps)");
        }
        s->set_hmirror(s, APP_CAM_HMIRROR);
        s->set_vflip(s, APP_CAM_VFLIP);
        s->set_brightness(s, 0);
        s->set_saturation(s, 0);
        ESP_LOGI(TAG, "sensor PID 0x%04x, %dx%d RGB565, %d frame buffers in PSRAM", s->id.PID, APP_FRAME_W, APP_FRAME_H, APP_CAM_FB_COUNT);
    }
    return 0;
}

static int64_t frame_start_us(const camera_fb_t *fb) { return (int64_t)fb->timestamp.tv_sec * 1000000 + fb->timestamp.tv_usec; }

int camera_xiao_capture_into(camera_fb_t *dst, int64_t not_before_us)
{
    /* the camera runs continuously (app_config.h APP_CAM_FB_COUNT): the frame waiting in the
     * driver and the one being captured began before not_before_us, while PSRAM was busy - skip
     * them; the next one begins at the following VSYNC, back to back with the previous one */
    camera_fb_t *fb = esp_camera_fb_get();
    for (int i = 0; fb && i <= APP_CAM_FB_COUNT && frame_start_us(fb) < not_before_us; ++i) {
        esp_camera_fb_return(fb);
        fb = esp_camera_fb_get();
    }
    if (!fb) {
        ESP_LOGW(TAG, "esp_camera_fb_get returned NULL (frame timeout)");
        return -1;
    }
    if (fb->format != PIXFORMAT_RGB565 || fb->width != APP_FRAME_W || fb->height != APP_FRAME_H || frame_start_us(fb) < not_before_us) {
        ESP_LOGW(TAG, "unexpected frame %ux%u format %d", (unsigned)fb->width, (unsigned)fb->height, (int)fb->format);
        esp_camera_fb_return(fb);
        return -1;
    }
    /* the DMA wrote the frame straight into PSRAM, past the data cache, and the driver syncs the
     * cache only for JPEG: drop the lines left cached from this buffer's previous frame.  Whole
     * lines inside the buffer only (an M2C sync must be line-aligned; invalidating a line shared
     * with the neighbouring memory could lose its writes), so at most 63 bytes at either end keep
     * whatever was cached */
    const uintptr_t line = CONFIG_ESP32S3_DATA_CACHE_LINE_SIZE;
    const uintptr_t a = ((uintptr_t)fb->buf + line - 1) & ~(line - 1);
    const uintptr_t e = ((uintptr_t)fb->buf + fb->len) & ~(line - 1);
    if (e > a) esp_cache_msync((void *)a, e - a, ESP_CACHE_MSYNC_FLAG_DIR_M2C | ESP_CACHE_MSYNC_FLAG_TYPE_DATA);
    /* copied out and returned at once: the driver keeps a free buffer and keeps capturing */
    memcpy(dst->buf, fb->buf, (size_t)APP_FRAME_W * APP_FRAME_H * 2);
    dst->len = (size_t)APP_FRAME_W * APP_FRAME_H * 2;
    dst->width = APP_FRAME_W;
    dst->height = APP_FRAME_H;
    dst->format = PIXFORMAT_RGB565;
    dst->timestamp = fb->timestamp;
    esp_camera_fb_return(fb);
    return 0;
}
