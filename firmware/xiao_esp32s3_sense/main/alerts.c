/* Sound engine, LED patterns and button, one 100 Hz task on core 0.
 *
 * A passive piezo driven by a square wave is loudest at 50 % duty and gets quieter as the duty
 * drops, so "volume" here is the LEDC duty: tier 1 chimes at <= 12 %, tier 2 at 40 %, tier 3
 * starts at 25 % and steps up to 50 % every 2 s (Euro NCAP: sleep warnings must sound more urgent
 * than distraction warnings; ADDW: 50-90 dB, so tier 3 near the top).  A bare GPIO gives a
 * piezo ~3.3 V peak-to-peak; for in-car loudness drive it through an NPN / logic-level MOSFET
 * from 5 V (PERIPHERALS.md). */
#include "alerts.h"

#include "app_config.h"
#include "driver/gpio.h"
#include "driver/ledc.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "storage.h"

static const char *TAG = "alerts";

#define TICK_MS 10
#define DEBOUNCE_TICKS 3            /* 30 ms */
#define SHORT_MAX_MS 1000
#define LONG_MS 3000
#define ONCE_STALE_US 5000000LL
#define LEDC_MODE LEDC_LOW_SPEED_MODE
#define LEDC_TIMER LEDC_TIMER_1
#define LEDC_CH LEDC_CHANNEL_1
#define DUTY_BITS 10

/* one step: frequency ramp hz0 -> hz1 (0 = silence) and duty ramp (percent) over ms */
typedef struct { uint16_t hz0, hz1, ms; uint8_t duty0, duty1; } step_t;
typedef struct { const step_t *steps; uint8_t n; } pattern_t;

static const step_t P_CHIME[] = {{880, 880, 200, 12, 4}, {1320, 1320, 260, 12, 2}};
static const step_t P_WARNING[] = {{1760, 1760, 150, 40, 40}, {1320, 1320, 150, 40, 40}, {0, 0, 700, 0, 0}};
static const step_t P_CRITICAL[] = {{1500, 3000, 500, 0, 0}};   /* duty set by the escalation level */
static const step_t P_SYSTEM[] = {{660, 660, 300, 25, 25}};
static const step_t P_BOOT[] = {{1047, 1047, 90, 20, 20}, {0, 0, 20, 0, 0}, {1319, 1319, 90, 20, 20}, {0, 0, 20, 0, 0}, {1568, 1568, 160, 20, 8}};
static const step_t P_TAG_ACK[] = {{2800, 2800, 25, 30, 30}, {0, 0, 70, 0, 0}, {2800, 2800, 25, 30, 30}};
#define PAT(a) {a, sizeof(a) / sizeof(a[0])}
static const pattern_t PATTERNS[SOUND_COUNT] = {
    [SOUND_NONE] = {NULL, 0},          [SOUND_CHIME] = PAT(P_CHIME),   [SOUND_WARNING] = PAT(P_WARNING),
    [SOUND_CRITICAL] = PAT(P_CRITICAL), [SOUND_SYSTEM] = PAT(P_SYSTEM), [SOUND_BOOT] = PAT(P_BOOT),
    [SOUND_TAG_ACK] = PAT(P_TAG_ACK),
};

typedef struct { sound_t sound; int64_t t_us; } once_req_t;
typedef struct { sound_t sound; uint8_t step; uint16_t ms; } player_t;

static QueueHandle_t s_once_q = NULL, s_button_q = NULL;
static volatile sound_t s_cont_req = SOUND_NONE;
static volatile bool s_muted = false, s_sleeping = false;
static volatile led_mode_t s_led_mode = LED_BOOT;
static volatile int64_t s_led_hold_until_us = 0;
static bool s_onboard_on = false;   /* GPIO21 configured as our output */
static bool s_ready = false;

/* ---- outputs (task only) ---------------------------------------------------------------- */

static void buzzer(uint32_t hz, uint32_t duty_pct)
{
    static uint32_t cur_hz = 0, cur_duty = 0;
    if (s_muted || hz == 0) duty_pct = 0;
    if (duty_pct && hz != cur_hz) { ledc_set_freq(LEDC_MODE, LEDC_TIMER, hz); cur_hz = hz; }
    uint32_t duty = duty_pct * (1u << DUTY_BITS) / 100u;
    if (duty != cur_duty) {
        ledc_set_duty(LEDC_MODE, LEDC_CH, duty);
        ledc_update_duty(LEDC_MODE, LEDC_CH);
        cur_duty = duty;
    }
}

static void leds(bool on)
{
    gpio_set_level(APP_STATUS_LED_GPIO, on ? 1 : 0);
    /* the on-board LED is the microSD chip select: touch it only while no card owns the bus */
    if (storage_sd_bus_active()) {
        s_onboard_on = false;
        return;
    }
    if (!s_onboard_on) {
        gpio_config_t io = {.pin_bit_mask = 1ULL << APP_ONBOARD_LED_GPIO, .mode = GPIO_MODE_OUTPUT, .intr_type = GPIO_INTR_DISABLE};
        if (gpio_config(&io) != ESP_OK) return;
        s_onboard_on = true;
    }
    gpio_set_level(APP_ONBOARD_LED_GPIO, on ? 0 : 1);   /* active low */
}

/* ---- sound player ----------------------------------------------------------------------- */

/* advance p by one tick; returns false when a one-shot pattern has finished */
static bool player_tick(player_t *p, bool loop, uint32_t *hz, uint32_t *duty)
{
    const pattern_t *pat = &PATTERNS[p->sound];
    if (!pat->n) { *hz = *duty = 0; return false; }
    if (p->step >= pat->n) {
        if (!loop) { *hz = *duty = 0; return false; }
        p->step = 0;
        p->ms = 0;
    }
    const step_t *s = &pat->steps[p->step];
    float f = s->ms ? (float)p->ms / (float)s->ms : 1.0f;
    *hz = s->hz0 ? (uint32_t)(s->hz0 + (s->hz1 - s->hz0) * f) : 0;
    *duty = (uint32_t)(s->duty0 + (s->duty1 - s->duty0) * f + 0.5f);
    p->ms += TICK_MS;
    if (p->ms >= s->ms) { p->step++; p->ms = 0; }
    return true;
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
    player_t cont = {SOUND_NONE, 0, 0}, once = {SOUND_NONE, 0, 0};
    int64_t cont_start_us = 0;
    int btn_stable = 0, btn_last = 0, btn_count = 0;
    bool long_sent = false;
    int64_t press_us = 0;
    TickType_t wake = xTaskGetTickCount();
    for (;;) {
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(TICK_MS));
        if (s_sleeping) continue;
        int64_t now = esp_timer_get_time();

        /* continuous tier: restart the pattern only when the requested sound changes */
        sound_t want = s_cont_req;
        if (want != cont.sound) {
            cont.sound = want;
            cont.step = 0;
            cont.ms = 0;
            cont_start_us = now;
            if (want == SOUND_CRITICAL) {           /* nothing else is heard during tier 3 */
                once.sound = SOUND_NONE;
                xQueueReset(s_once_q);
            }
        }
        uint32_t hz = 0, duty = 0;
        if (cont.sound != SOUND_NONE) {
            once.sound = SOUND_NONE;                /* a tier sound cuts a one-shot short */
            player_tick(&cont, true, &hz, &duty);
            if (cont.sound == SOUND_CRITICAL) {
                int64_t level = (now - cont_start_us) / 2000000;
                if (level > 3) level = 3;
                duty = 25 + (uint32_t)(25 * level / 3);
            }
        } else {
            if (once.sound == SOUND_NONE) {
                once_req_t r;
                while (xQueueReceive(s_once_q, &r, 0) == pdTRUE) {
                    if (now - r.t_us <= ONCE_STALE_US) { once.sound = r.sound; once.step = 0; once.ms = 0; break; }
                }
            }
            if (once.sound != SOUND_NONE && !player_tick(&once, false, &hz, &duty)) once.sound = SOUND_NONE;
        }
        buzzer(hz, duty);

        /* LED: the mode's pattern, solid while a tier sound is audible or an alert hold runs */
        led_mode_t mode = s_led_mode;
        bool on = led_pattern(mode, now / 1000);
        if (mode != LED_SLEEP && ((cont.sound != SOUND_NONE && !s_muted) || now < s_led_hold_until_us)) on = true;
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
    gpio_hold_dis(APP_STATUS_LED_GPIO);   /* parked by alerts_prepare_sleep before a deep sleep */
    gpio_hold_dis(APP_BUZZER_GPIO);
    gpio_config_t led = {.pin_bit_mask = 1ULL << APP_STATUS_LED_GPIO, .mode = GPIO_MODE_OUTPUT, .intr_type = GPIO_INTR_DISABLE};
    gpio_config(&led);
    gpio_set_level(APP_STATUS_LED_GPIO, 0);
    ledc_timer_config_t timer = {.speed_mode = LEDC_MODE, .duty_resolution = DUTY_BITS, .timer_num = LEDC_TIMER,
                                 .freq_hz = 2000, .clk_cfg = LEDC_AUTO_CLK};
    ledc_channel_config_t ch = {.gpio_num = APP_BUZZER_GPIO, .speed_mode = LEDC_MODE, .channel = LEDC_CH,
                                .intr_type = LEDC_INTR_DISABLE, .timer_sel = LEDC_TIMER, .duty = 0, .hpoint = 0};
    if (ledc_timer_config(&timer) != ESP_OK || ledc_channel_config(&ch) != ESP_OK) ESP_LOGW(TAG, "LEDC setup failed: no buzzer");
    gpio_config_t btn = {.pin_bit_mask = 1ULL << APP_BUTTON_GPIO, .mode = GPIO_MODE_INPUT, .pull_up_en = 1, .intr_type = GPIO_INTR_DISABLE};
    gpio_config(&btn);
    s_once_q = xQueueCreate(4, sizeof(once_req_t));
    s_button_q = xQueueCreate(4, sizeof(button_event_t));
    if (!s_once_q || !s_button_q ||
        xTaskCreatePinnedToCore(alerts_task, "alerts", 3072, NULL, APP_ALERTS_TASK_PRIORITY, NULL, APP_PERIPH_CORE) != pdPASS) {
        ESP_LOGE(TAG, "alert task / queue creation failed");
        return -1;
    }
    s_ready = true;
    ESP_LOGI(TAG, "status LED GPIO%d (+ on-board GPIO%d while no card), buzzer GPIO%d (LEDC), button GPIO%d", APP_STATUS_LED_GPIO,
             APP_ONBOARD_LED_GPIO, APP_BUZZER_GPIO, APP_BUTTON_GPIO);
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
    once_req_t r = {s, esp_timer_get_time()};
    xQueueSend(s_once_q, &r, 0);   /* full: dropped */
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
    ledc_stop(LEDC_MODE, LEDC_CH, 0);
    gpio_set_level(APP_STATUS_LED_GPIO, 0);
    gpio_hold_en(APP_BUZZER_GPIO);
    gpio_hold_en(APP_STATUS_LED_GPIO);
    if (s_onboard_on && !storage_sd_bus_active()) gpio_set_level(APP_ONBOARD_LED_GPIO, 1);
}
