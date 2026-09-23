/* Power / thermal.  Brownout detection stays enabled (sdkconfig, level 7 ~2.44 V, reset on trip):
 * cranking the engine can sag a 12 V-to-5 V adapter, and a clean reset beats running on a sagging
 * rail.  Nothing needs saving at that moment: the storage writer fsyncs every log at least every
 * 2 s, so a brownout or a pulled plug loses at most the last ~2 s of lines (plus the open clip's
 * last second).  A supercapacitor (e.g. 1-5 F, 5.5 V, behind a diode on the 5 V input) would
 * bridge short sags entirely; it is optional hardware. */
#include "power.h"

#include <math.h>

#include "alerts.h"
#include "driver/gpio.h"
#include "driver/rtc_io.h"
#include "driver/temperature_sensor.h"
#include "esp_log.h"
#include "esp_sleep.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "ir_led.h"
#include "storage.h"

static const char *TAG = "power";

static temperature_sensor_handle_t s_tsens = NULL;
static float s_temp_c = NAN;
static int64_t s_temp_us = 0;
static bool s_overheated = false;

const char *power_reset_reason_str(void)
{
    switch (esp_reset_reason()) {
    case ESP_RST_POWERON: return "power-on";
    case ESP_RST_EXT: return "external pin";
    case ESP_RST_SW: return "software restart";
    case ESP_RST_PANIC: return "panic";
    case ESP_RST_INT_WDT: return "interrupt watchdog";
    case ESP_RST_TASK_WDT: return "task watchdog";
    case ESP_RST_WDT: return "other watchdog";
    case ESP_RST_DEEPSLEEP: return "deep-sleep wake";
    case ESP_RST_BROWNOUT: return "brownout";
    case ESP_RST_SDIO: return "SDIO";
    case ESP_RST_USB: return "USB";
    case ESP_RST_JTAG: return "JTAG";
    case ESP_RST_EFUSE: return "eFuse error";
    case ESP_RST_PWR_GLITCH: return "power glitch";
    case ESP_RST_CPU_LOCKUP: return "CPU lockup";
    default: return "unknown";
    }
}

const char *power_wakeup_cause_str(void)
{
    switch (esp_sleep_get_wakeup_cause()) {
    case ESP_SLEEP_WAKEUP_EXT0: return "button";
    case ESP_SLEEP_WAKEUP_EXT1: return "motion";
    case ESP_SLEEP_WAKEUP_TIMER: return "timer";
    case ESP_SLEEP_WAKEUP_UNDEFINED: return "none";
    default: return "other";
    }
}

bool power_was_brownout(void) { return esp_reset_reason() == ESP_RST_BROWNOUT; }
bool power_woke_from_sleep(void) { return esp_reset_reason() == ESP_RST_DEEPSLEEP; }

void power_init(void)
{
    if (power_was_brownout())
        ESP_LOGW(TAG, "reset reason: BROWNOUT (supply sagged below ~2.44 V: engine cranking or a weak 12 V adapter)");
    else if (power_woke_from_sleep())
        ESP_LOGI(TAG, "reset reason: deep-sleep wake (%s)", power_wakeup_cause_str());
    else
        ESP_LOGI(TAG, "reset reason: %s", power_reset_reason_str());
    /* hold released: the outputs parked for sleep become ordinary GPIOs again */
    gpio_deep_sleep_hold_dis();
    temperature_sensor_config_t cfg = TEMPERATURE_SENSOR_CONFIG_DEFAULT(20, 100);   /* the range that matters for overheating */
    if (temperature_sensor_install(&cfg, &s_tsens) != ESP_OK || temperature_sensor_enable(s_tsens) != ESP_OK) {
        ESP_LOGW(TAG, "internal temperature sensor unavailable: overheat protection off");
        s_tsens = NULL;
    }
}

float power_temperature_c(void)
{
    if (!s_tsens) return NAN;
    int64_t now = esp_timer_get_time();
    if (s_temp_us && now - s_temp_us < 1000000) return s_temp_c;
    float c;
    if (temperature_sensor_get_celsius(s_tsens, &c) == ESP_OK) s_temp_c = c;
    s_temp_us = now;
    return s_temp_c;
}

bool power_overheated(float trip_c, float clear_c)
{
    float c = power_temperature_c();
    if (isnan(c)) return s_overheated;
    if (!s_overheated && c >= trip_c) {
        s_overheated = true;
        ESP_LOGW(TAG, "chip at %.1f C (>= %.0f): OVERHEATED", c, trip_c);
    } else if (s_overheated && c < clear_c) {
        s_overheated = false;
        ESP_LOGI(TAG, "chip at %.1f C (< %.0f): temperature normal", c, clear_c);
    }
    return s_overheated;
}

void power_deep_sleep(int wake_imu_gpio, int wake_button_gpio)
{
    ESP_LOGI(TAG, "deep sleep (wake: %s%s%s)", wake_imu_gpio >= 0 ? "IMU motion" : "", wake_imu_gpio >= 0 && wake_button_gpio >= 0 ? " / " : "",
             wake_button_gpio >= 0 ? "button" : "");
    if (storage_flush_all_blocking(2000) != 0) ESP_LOGW(TAG, "storage flush timed out");
    alerts_prepare_sleep();
    ir_led_prepare_sleep();

    if (wake_button_gpio >= 0 && rtc_gpio_is_valid_gpio(wake_button_gpio)) {
        /* ext0 needs the RTC peripherals powered, which also keeps the RTC pull-up alive */
        rtc_gpio_init(wake_button_gpio);
        rtc_gpio_set_direction(wake_button_gpio, RTC_GPIO_MODE_INPUT_ONLY);
        rtc_gpio_pullup_en(wake_button_gpio);
        rtc_gpio_pulldown_dis(wake_button_gpio);
        esp_sleep_enable_ext0_wakeup(wake_button_gpio, 0);
    }
    if (wake_imu_gpio >= 0 && rtc_gpio_is_valid_gpio(wake_imu_gpio)) {
        /* the IMU INT is push-pull active-high and latched; a weak pull-down keeps an unwired pin
         * from waking the chip */
        rtc_gpio_init(wake_imu_gpio);
        rtc_gpio_set_direction(wake_imu_gpio, RTC_GPIO_MODE_INPUT_ONLY);
        rtc_gpio_pulldown_en(wake_imu_gpio);
        rtc_gpio_pullup_dis(wake_imu_gpio);
        esp_sleep_pd_config(ESP_PD_DOMAIN_RTC_PERIPH, ESP_PD_OPTION_ON);
        esp_sleep_enable_ext1_wakeup_io(1ULL << wake_imu_gpio, ESP_EXT1_WAKEUP_ANY_HIGH);
        if (rtc_gpio_get_level(wake_imu_gpio)) ESP_LOGW(TAG, "IMU INT already high: the chip will wake at once");
    }
    esp_deep_sleep_start();
}
