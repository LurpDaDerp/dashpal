/* Camera-only outputs: the built-in active-low LED and BOOT button.
 * Sound enums carry the unchanged engine alert tiers; there is no audio hardware.
 * One 100 Hz task on core 0 handles the LED and button independently of inference. */
#include "alerts.h"

#include "app_config.h"
#include "driver/gpio.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

static const char *TAG = "alerts";

#define TICK_MS 10
#define DEBOUNCE_TICKS 3            /* 30 ms */
#define SHORT_MAX_MS 1000
#define LONG_MS 3000
static QueueHandle_t s_button_q = NULL;
static volatile sound_t s_cont_req = SOUND_NONE;
static volatile bool s_muted = false, s_sleeping = false;
static volatile led_mode_t s_led_mode = LED_BOOT;
/* ESP32-S3 is 32-bit: protect the cross-core 64-bit LED deadline from torn reads. */
static portMUX_TYPE s_led_lock = portMUX_INITIALIZER_UNLOCKED;
static int64_t s_led_hold_until_us = 0;
static bool s_onboard_on = false;   /* GPIO21 configured as our output */
static bool s_ready = false;

/* ---- outputs (task only) ---------------------------------------------------------------- */

static void leds(bool on)
{
    if (!s_onboard_on) {
        gpio_config_t io = {.pin_bit_mask = 1ULL << APP_ONBOARD_LED_GPIO, .mode = GPIO_MODE_OUTPUT, .intr_type = GPIO_INTR_DISABLE};
        if (gpio_config(&io) != ESP_OK) return;
        s_onboard_on = true;
    }
    gpio_set_level(APP_ONBOARD_LED_GPIO, on ? 0 : 1);   /* active low */
}

/* ---- LED patterns ----------------------------------------------------------------------- */

static bool led_pattern(led_mode_t m, int64_t now_ms)
{
    switch (m) {
    case LED_BOOT: case LED_ALERT: return true;
    case LED_NO_FACE: return (now_ms % 250) < 125;
    case LED_CALIBRATING: { int64_t t = now_ms % 1000; return t < 100 || (t >= 200 && t < 300); }
    case LED_MONITORING: return (now_ms % 2000) < 80;
    case LED_LIMITED: return (now_ms % 1000) < 800;
    case LED_OVERHEAT: { int64_t t = now_ms % 2000; return t < 100 || (t >= 200 && t < 300) || (t >= 400 && t < 500); }
    default: return false;
    }
}

/* ---- the task --------------------------------------------------------------------------- */

static void alerts_task(void *arg)
{
    (void)arg;
    int btn_stable = 0, btn_last = 0, btn_count = 0;
    bool long_sent = false;
    int64_t press_us = 0;
    TickType_t wake = xTaskGetTickCount();
    for (;;) {
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(TICK_MS));
        if (s_sleeping) continue;
        int64_t now = esp_timer_get_time();

        portENTER_CRITICAL(&s_led_lock);
        int64_t hold_until = s_led_hold_until_us;
        portEXIT_CRITICAL(&s_led_lock);
        led_mode_t mode = s_led_mode;
        bool on = led_pattern(mode, now / 1000);
        if (mode != LED_SLEEP && mode != LED_OVERHEAT && !s_muted &&
            (s_cont_req != SOUND_NONE || now < hold_until)) on = true;
        leds(on);

        /* button: 3 equal samples in a row = a stable level */
        int raw = gpio_get_level(APP_BUTTON_GPIO) == 0;
        if (raw != btn_last) { btn_last = raw; btn_count = 1; }
        else if (btn_count < DEBOUNCE_TICKS) btn_count++;
        if (btn_count >= DEBOUNCE_TICKS && raw != btn_stable) {
            btn_stable = raw;
            if (raw) {
                press_us = now;
                long_sent = false;
            } else if (!long_sent && now - press_us < SHORT_MAX_MS * 1000LL) {
                button_event_t e = BUTTON_SHORT;
                xQueueSend(s_button_q, &e, 0);
            }
        }
        if (btn_stable && !long_sent && now - press_us >= LONG_MS * 1000LL) {
            button_event_t e = BUTTON_LONG;
            xQueueSend(s_button_q, &e, 0);
            long_sent = true;
        }
    }
}

int alerts_init(void)
{
    if (s_ready) return 0;
    gpio_hold_dis(APP_ONBOARD_LED_GPIO);
    leds(false);
    gpio_config_t btn = {.pin_bit_mask = 1ULL << APP_BUTTON_GPIO, .mode = GPIO_MODE_INPUT, .pull_up_en = 1, .intr_type = GPIO_INTR_DISABLE};
    gpio_config(&btn);
    s_button_q = xQueueCreate(4, sizeof(button_event_t));
    if (!s_button_q ||
        xTaskCreatePinnedToCore(alerts_task, "alerts", 3072, NULL, APP_ALERTS_TASK_PRIORITY, NULL, APP_PERIPH_CORE) != pdPASS) {
        ESP_LOGE(TAG, "alert task / queue creation failed");
        return -1;
    }
    s_ready = true;
    ESP_LOGI(TAG, "on-board LED GPIO%d, BOOT button GPIO%d (camera-only; no audio output)",
             APP_ONBOARD_LED_GPIO, APP_BUTTON_GPIO);
    return 0;
}

void alerts_set_continuous(sound_t s)
{
    if (s != SOUND_WARNING && s != SOUND_CRITICAL) s = SOUND_NONE;
    s_cont_req = s;
}

void alerts_play_once(sound_t s)
{
    if (!s_ready || s == SOUND_NONE || (unsigned)s >= SOUND_COUNT || s == SOUND_WARNING || s == SOUND_CRITICAL) return;
    if (s_cont_req == SOUND_CRITICAL) return;
    int64_t hold_until = esp_timer_get_time() + APP_ALERT_LED_HOLD_MS * 1000LL;
    portENTER_CRITICAL(&s_led_lock);
    s_led_hold_until_us = hold_until;
    portEXIT_CRITICAL(&s_led_lock);
}

void alerts_play(sound_t s)
{
    if (s == SOUND_NONE || s == SOUND_WARNING || s == SOUND_CRITICAL) alerts_set_continuous(s);
    else alerts_play_once(s);
}

sound_t alerts_continuous(void) { return s_cont_req; }
void alerts_set_muted(bool muted) { s_muted = muted; }
bool alerts_muted(void) { return s_muted; }
void alerts_set_led(led_mode_t mode) { if ((unsigned)mode < LED_MODE_COUNT) s_led_mode = mode; }

button_event_t alerts_button_poll(void)
{
    button_event_t e;
    if (s_button_q && xQueueReceive(s_button_q, &e, 0) == pdTRUE) return e;
    return BUTTON_NONE;
}

void alerts_prepare_sleep(void)
{
    s_sleeping = true;
    vTaskDelay(pdMS_TO_TICKS(2 * TICK_MS));   /* let a running tick finish */
    if (s_onboard_on) {
        gpio_set_level(APP_ONBOARD_LED_GPIO, 1);
        gpio_hold_en(APP_ONBOARD_LED_GPIO);
        gpio_deep_sleep_hold_en();
    }
}
