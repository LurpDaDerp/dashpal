#include "camera_xiao.h"

#include <stdint.h>
#include <string.h>

#include "app_config.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "sdkconfig.h"

static const char *TAG = "camera";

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
    config.grab_mode = CAMERA_GRAB_LATEST;       /* captures continuously, the newest frame waits (app_config.h APP_CAM_FB_COUNT) */
    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_camera_init failed: %s (check the Sense board is seated and PSRAM is enabled)", esp_err_to_name(err));
        return -1;
    }
    sensor_t *s = esp_camera_sensor_get();
    if (s) {
        if (s->id.PID == OV3660_PID && s->set_pll) {
            /* the driver's RGB565 VGA clock gives 5.5 fps; SYSCLK = XCLK * multiplier / 8 over 2300 x 783
             * clocks a VGA frame (app_config.h) */
            int r = s->set_pll(s, false, APP_OV3660_PLL_MULT, 1, 0, false, 2, true, APP_OV3660_PCLK_DIV);
            const double fps = (double)CAM_XCLK_HZ * APP_OV3660_PLL_MULT / 8.0 / (2300.0 * 783.0);
            if (r == 0) ESP_LOGI(TAG, "OV3660 PLL x%d, PCLK / %d: ~%.1f fps at VGA", APP_OV3660_PLL_MULT, APP_OV3660_PCLK_DIV, fps);
            else ESP_LOGI(TAG, "OV3660 PLL x%d, PCLK / %d: FAILED (5.5 fps)", APP_OV3660_PLL_MULT, APP_OV3660_PCLK_DIV);
        }
        s->set_hmirror(s, APP_CAM_HMIRROR);
        s->set_vflip(s, APP_CAM_VFLIP);
        s->set_brightness(s, 0);
        s->set_saturation(s, 0);
        ESP_LOGI(TAG, "sensor PID 0x%04x, %dx%d RGB565, %d frame buffers in PSRAM", s->id.PID, APP_FRAME_W, APP_FRAME_H, APP_CAM_FB_COUNT);
    }
    return 0;
}

camera_fb_t *camera_xiao_grab(void)
{
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        uint32_t d[4];
        esp_camera_drop_counts(&d[0], &d[1], &d[2], &d[3]);
        ESP_LOGW(TAG, "esp_camera_fb_get returned NULL (frame timeout); dropped so far: %u event overflows, %u late copies, %u wrong size, %u idle",
                 (unsigned)d[0], (unsigned)d[1], (unsigned)d[2], (unsigned)d[3]);
        return NULL;
    }
    if (fb->format != PIXFORMAT_RGB565 || fb->width != APP_FRAME_W || fb->height != APP_FRAME_H || fb->len < (size_t)APP_FRAME_W * APP_FRAME_H * 2) {
        ESP_LOGW(TAG, "unexpected frame %ux%u format %d", (unsigned)fb->width, (unsigned)fb->height, (int)fb->format);
        esp_camera_fb_return(fb);
        return NULL;
    }
    return fb;
}

void camera_xiao_release(camera_fb_t *fb)
{
    if (fb) esp_camera_fb_return(fb);
}

void camera_xiao_drops(uint32_t out[4]) { esp_camera_drop_counts(&out[0], &out[1], &out[2], &out[3]); }
