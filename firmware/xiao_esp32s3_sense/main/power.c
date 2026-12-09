/* Power / thermal.  Brownout detection stays enabled (sdkconfig, level 3: reset below about 2.98 V): the in-package
 * octal PSRAM and the 3.3 V flash need VDD3P3_RTC above 3.0 V (Espressif ESP32-S3 schematic checklist), so a cold-crank
 * sag below that resets the XIAO instead of letting it run out of spec.  Nothing needs saving at that moment: the storage
 * writer fsyncs the event log within 1 s and the other logs at least every 10 s (or once 8 KB is pending; storage.c,
 * trip_log.c), and summary.json is rewritten every minute, so a brownout or a pulled plug loses at most ~1 s of events,
 * ~10 s of log lines and the last minute's summary update.  The XIAO's own temperature is read for "stats" only: only
 * the vision board's temperature pauses monitoring (we2_link.c).  The board never sleeps on its own: only turning it off
 * (the button's 3-s hold, or the "sleep" command; main.cpp power_off) reaches power_deep_sleep.  "Off" is the XIAO's deep
 * sleep with the vision board held in reset; a press of either button wakes it, a full reboot of both boards.  No
 * additional power hardware is required. */
#include "power.h"

#include <math.h>

#include "alerts.h"
#include "app_config.h"
#include "driver/gpio.h"
#include "driver/rtc_io.h"
#include "driver/temperature_sensor.h"
#include "esp_log.h"
#include "esp_sleep.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "storage.h"

static const char *TAG = "power";

static temperature_sensor_handle_t s_tsens = NULL;
static float s_temp_c = NAN;
static int64_t s_temp_us = 0;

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
    case ESP_SLEEP_WAKEUP_EXT0:
    case ESP_SLEEP_WAKEUP_EXT1: return "button";
    case ESP_SLEEP_WAKEUP_TIMER: return "timer";
    case ESP_SLEEP_WAKEUP_UNDEFINED: return "none";
    default: return "other";
    }
}

bool power_was_brownout(void) { return esp_reset_reason() == ESP_RST_BROWNOUT; }
bool power_woke_from_sleep(void) { return esp_reset_reason() == ESP_RST_DEEPSLEEP; }

/* After a deep sleep: the vision board was held in reset through it (RESETN low, app_link_hold_we2_reset).  It is let go once
 * neither button is pressed any more (at most APP_WAKE_RELEASE_WAIT_MS): D1 is also the WE2's PB11, so the vision board boots
 * with that pin at rest, not with the finger that woke the XIAO still on it.  Released, RESETN is an input again and the
 * vision board's 10 k pull-up starts it: the full reboot of both boards that "turn on" means. */
void power_release_we2(void)
{
    rtc_gpio_deinit(APP_BUTTON_GPIO);   /* the buttons were RTC inputs for the wake: digital inputs again */
    rtc_gpio_deinit(APP_EXT_BUTTON_GPIO);
    gpio_config_t btn = {.pin_bit_mask = (1ULL << APP_BUTTON_GPIO) | (1ULL << APP_EXT_BUTTON_GPIO), .mode = GPIO_MODE_INPUT,
                         .pull_up_en = 1, .intr_type = GPIO_INTR_DISABLE};
    gpio_config(&btn);
    const int64_t t0 = esp_timer_get_time();
    int quiet = power_woke_from_sleep() ? 0 : 5;   /* a wake: the press that woke it is let go first (PB11 at rest) */
    while (quiet < 5 && esp_timer_get_time() - t0 < APP_WAKE_RELEASE_WAIT_MS * 1000LL) {   /* 50 ms released in a row */
        const bool down = gpio_get_level(APP_BUTTON_GPIO) == 0 || gpio_get_level(APP_EXT_BUTTON_GPIO) == 0;
        quiet = down ? 0 : quiet + 1;
        vTaskDelay(pdMS_TO_TICKS(10));
    }
    gpio_set_direction(APP_WE2_RESETN_GPIO, GPIO_MODE_INPUT);
    gpio_set_pull_mode(APP_WE2_RESETN_GPIO, GPIO_FLOATING);
    gpio_hold_dis(APP_WE2_RESETN_GPIO);
    if (power_woke_from_sleep())
        ESP_LOGI(TAG, "vision board out of reset after %lld ms (a full reboot of both boards)", (esp_timer_get_time() - t0) / 1000);
}

void power_init(void)
{
    if (power_was_brownout())
        ESP_LOGW(TAG, "reset reason: BROWNOUT (supply sagged below ~2.98 V: engine cranking or a weak 12 V adapter)");
    else if (power_woke_from_sleep())
        ESP_LOGI(TAG, "reset reason: deep-sleep wake (%s)", power_wakeup_cause_str());
    else
        ESP_LOGI(TAG, "reset reason: %s", power_reset_reason_str());
    /* hold released: the outputs parked for sleep become ordinary GPIOs again */
    gpio_deep_sleep_hold_dis();
    power_release_we2();   /* every boot: a reset pressed while off would otherwise keep the RESETN hold */
    temperature_sensor_config_t cfg = TEMPERATURE_SENSOR_CONFIG_DEFAULT(20, 100);   /* the cabin range ("stats") */
    if (temperature_sensor_install(&cfg, &s_tsens) != ESP_OK || temperature_sensor_enable(s_tsens) != ESP_OK) {
        ESP_LOGW(TAG, "internal temperature sensor unavailable: \"stats\" shows no XIAO temperature (the vision board's temperature still pauses monitoring)");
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

/* one button as a deep-sleep wake input: an RTC input with its RTC pull-up (kept alive by the RTC peripherals' power) */
static void wake_input(int gpio)
{
    rtc_gpio_init(gpio);
    rtc_gpio_set_direction(gpio, RTC_GPIO_MODE_INPUT_ONLY);
    rtc_gpio_pullup_en(gpio);
    rtc_gpio_pulldown_dis(gpio);
}

static uint32_t s_wake_s = 0;   /* power_set_wake_timer */
void power_set_wake_timer(uint32_t seconds) { s_wake_s = seconds; }
bool power_woke_by_timer(void) { return power_woke_from_sleep() && esp_sleep_get_wakeup_cause() == ESP_SLEEP_WAKEUP_TIMER; }

void power_deep_sleep(void)
{
    ESP_LOGI(TAG, "deep sleep (wake: the D1 button, the BOOT button or a reset)");
    if (storage_flush_all_blocking(2000) != 0) ESP_LOGW(TAG, "storage flush timed out");
    alerts_prepare_sleep();

    /* either button wakes it (ext1, any low).  A button that already reads pressed now (a stuck button, or D1 pulled low by
     * its wiring) is left out, or the board would wake at once and never stay off */
    const bool ext_ok = gpio_get_level(APP_EXT_BUTTON_GPIO) != 0, boot_ok = gpio_get_level(APP_BUTTON_GPIO) != 0;
    esp_sleep_pd_config(ESP_PD_DOMAIN_RTC_PERIPH, ESP_PD_OPTION_ON);
    if (ext_ok) wake_input(APP_EXT_BUTTON_GPIO);
    if (boot_ok) wake_input(APP_BUTTON_GPIO);
    if (ext_ok && boot_ok) esp_sleep_enable_ext1_wakeup(BIT64(APP_BUTTON_GPIO) | BIT64(APP_EXT_BUTTON_GPIO), ESP_EXT1_WAKEUP_ANY_LOW);
    else if (ext_ok) esp_sleep_enable_ext1_wakeup(BIT64(APP_EXT_BUTTON_GPIO), ESP_EXT1_WAKEUP_ANY_LOW);
    else if (boot_ok) esp_sleep_enable_ext1_wakeup(BIT64(APP_BUTTON_GPIO), ESP_EXT1_WAKEUP_ANY_LOW);
    else {   /* nothing could wake it: it turns itself on again after a while rather than stay off for good */
        ESP_LOGW(TAG, "both buttons read pressed: waking by itself in %d s", APP_STUCK_WAKE_S);
        esp_sleep_enable_timer_wakeup((uint64_t)APP_STUCK_WAKE_S * 1000000ULL);
    }
    if (s_wake_s > 0 && (ext_ok || boot_ok)) {   /* "sleep <seconds>": on again by itself, the buttons still wake it */
        ESP_LOGI(TAG, "and by timer in %u s", (unsigned)s_wake_s);
        esp_sleep_enable_timer_wakeup((uint64_t)s_wake_s * 1000000ULL);
    }
    esp_deep_sleep_start();
}
