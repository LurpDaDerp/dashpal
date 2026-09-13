#include "alerts.h"

#include "app_config.h"
#include "driver/gpio.h"
#include "driver/ledc.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

static const char *TAG = "alerts";
static QueueHandle_t s_queue = NULL;
static volatile led_mode_t s_led_mode = LED_NO_FACE;
static volatile int64_t s_led_solid_until_us = 0;
static volatile int s_button_pressed = 0;
static volatile int64_t s_button_last_us = 0;

/* A tone step: frequency (0 = silence) and duration. */
typedef struct { uint16_t hz; uint16_t ms; } tone_t;
#define MAX_STEPS 12
typedef struct { tone_t steps[MAX_STEPS]; int n; int priority; } pattern_t;

static void led_write(int on) { gpio_set_level(APP_LED_GPIO, on ? 0 : 1); }   /* active low */

static void buzzer_set(uint16_t hz)
{
    if (hz == 0) {
        ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_1, 0);
    } else {
        ledc_set_freq(LEDC_LOW_SPEED_MODE, LEDC_TIMER_1, hz);
        ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_1, 512);   /* 50 % of 10 bits */
    }
    ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_1);
}

static pattern_t pattern_for(dms_sound_t sound, int priority)
{
    pattern_t p = {{{0, 0}}, 0, priority};
#define STEP(h, m) do { if (p.n < MAX_STEPS) { p.steps[p.n].hz = (h); p.steps[p.n].ms = (m); p.n++; } } while (0)
    switch (sound) {
    case DMS_SOUND_SIREN:       for (int i = 0; i < 4; i++) { STEP(900, 150); STEP(1200, 150); } break;
    case DMS_SOUND_TRIPLE_HIGH: STEP(2000, 120); STEP(0, 80); STEP(2000, 120); STEP(0, 80); STEP(2000, 120); break;
    case DMS_SOUND_DOUBLE_HIGH: STEP(2000, 150); STEP(0, 100); STEP(2000, 150); break;
    case DMS_SOUND_SINGLE_HIGH: STEP(2000, 250); break;
    case DMS_SOUND_SINGLE_MID:  STEP(1400, 250); break;
    case DMS_SOUND_TRIPLE_LOW:  STEP(800, 150); STEP(0, 80); STEP(800, 150); STEP(0, 80); STEP(800, 150); break;
    case DMS_SOUND_DOUBLE_LOW:  STEP(800, 200); STEP(0, 100); STEP(800, 200); break;
    case DMS_SOUND_SINGLE_LOW:  STEP(800, 300); break;
    default: break;
    }
#undef STEP
    return p;
}

static void alert_task(void *arg)
{
    (void)arg;
    pattern_t p;
    for (;;) {
        if (xQueueReceive(s_queue, &p, pdMS_TO_TICKS(50)) == pdTRUE) {
            for (int i = 0; i < p.n; i++) {
                buzzer_set(p.steps[i].hz);
                vTaskDelay(pdMS_TO_TICKS(p.steps[i].ms));
                /* a higher-priority pattern preempts this one */
                pattern_t next;
                if (xQueuePeek(s_queue, &next, 0) == pdTRUE && next.priority > p.priority) break;
            }
            buzzer_set(0);
        }
        /* LED: solid while an alert is held, else heartbeat (tracking) or fast blink (no face) */
        int64_t now = esp_timer_get_time();
        int on;
        if (now < s_led_solid_until_us) on = 1;
        else if (s_led_mode == LED_TRACKING) on = ((now / 1000) % 1000) < 60;
        else on = ((now / 1000) % 200) < 100;
        led_write(on);
    }
}

static void IRAM_ATTR button_isr(void *arg)
{
    (void)arg;
    int64_t now = esp_timer_get_time();
    if (now - s_button_last_us > 300000) {   /* 300 ms debounce */
        s_button_last_us = now;
        s_button_pressed = 1;
    }
}

int alerts_init(void)
{
    gpio_config_t led = {.pin_bit_mask = 1ULL << APP_LED_GPIO, .mode = GPIO_MODE_OUTPUT, .pull_up_en = 0, .pull_down_en = 0, .intr_type = GPIO_INTR_DISABLE};
    gpio_config(&led);
    led_write(0);
    ledc_timer_config_t timer = {.speed_mode = LEDC_LOW_SPEED_MODE, .duty_resolution = LEDC_TIMER_10_BIT, .timer_num = LEDC_TIMER_1,
                                 .freq_hz = 1000, .clk_cfg = LEDC_AUTO_CLK};
    ledc_timer_config(&timer);
    ledc_channel_config_t ch = {.gpio_num = APP_BUZZER_GPIO, .speed_mode = LEDC_LOW_SPEED_MODE, .channel = LEDC_CHANNEL_1,
                                .intr_type = LEDC_INTR_DISABLE, .timer_sel = LEDC_TIMER_1, .duty = 0, .hpoint = 0};
    ledc_channel_config(&ch);
    gpio_config_t btn = {.pin_bit_mask = 1ULL << APP_BUTTON_GPIO, .mode = GPIO_MODE_INPUT, .pull_up_en = 1, .pull_down_en = 0, .intr_type = GPIO_INTR_NEGEDGE};
    gpio_config(&btn);
    gpio_install_isr_service(0);
    gpio_isr_handler_add(APP_BUTTON_GPIO, button_isr, NULL);
    s_queue = xQueueCreate(4, sizeof(pattern_t));
    if (!s_queue || xTaskCreatePinnedToCore(alert_task, "alerts", 3072, NULL, 4, NULL, 0) != pdPASS) {
        ESP_LOGE(TAG, "alert task / queue creation failed");
        return -1;
    }
    ESP_LOGI(TAG, "LED GPIO%d (active low), buzzer GPIO%d (LEDC), BOOT button GPIO%d = acknowledge", APP_LED_GPIO, APP_BUZZER_GPIO, APP_BUTTON_GPIO);
    return 0;
}

void alerts_set_led_mode(led_mode_t mode) { s_led_mode = mode; }

void alerts_voice(dms_event_type_t type)
{
    if ((int)type < 0 || (int)type >= DMS_EVENT_COUNT) return;
    s_led_solid_until_us = esp_timer_get_time() + (int64_t)APP_ALERT_LED_HOLD_MS * 1000;
    pattern_t p = pattern_for(DMS_EVENT_SOUND[type], DMS_EVENT_PRIORITY[type]);
    if (p.n == 0 || !s_queue) return;
    if (xQueueSend(s_queue, &p, 0) != pdTRUE) {
        /* queue full: drop the oldest queued pattern if this one is more urgent */
        pattern_t old;
        if (xQueuePeek(s_queue, &old, 0) == pdTRUE && old.priority < p.priority) {
            xQueueReceive(s_queue, &old, 0);
            xQueueSend(s_queue, &p, 0);
        }
    }
}

int alerts_button_pressed(void)
{
    int v = s_button_pressed;
    s_button_pressed = 0;
    return v;
}
