/* Driver-facing outputs (alerts.h): the buzzer, the built-in active-low LED and the BOOT button,
 * one 100 Hz task on core 0 independent of inference.
 *
 * Active buzzer (KY-012, device.buzzer_type 0): it sounds its own fixed tone whenever the signal
 * pin is high, so the GPIO is a plain on/off output (no PWM; a square wave on an active buzzer only
 * warbles).  The module's buzzer is fed from the signal pin itself, so the pin runs at its
 * strongest drive (~40 mA; the buzzer draws ~20-30 mA at 3.3 V).  The rhythms live in
 * buzzer_pattern.c.
 *
 * Passive buzzer (device.buzzer_type 1): it has no oscillator, the pin must carry the tone itself.
 * The passive firmware variant (CONFIG_DMS_BUZZER_PASSIVE, APP_BUZZER_FW_PASSIVE) drives it with
 * an LEDC square wave: low-speed timer APP_BUZZER_LEDC_TIMER / channel APP_BUZZER_LEDC_CHANNEL,
 * 10-bit duty fixed at 50 %; a pitch change rewrites only the timer's clock divider (the counter
 * is never reset: no runt pulse), silence is duty 0 (latched at the end of the running period), so
 * the waveform never glitches.  The tones live in buzzer_tones.c.  The active variant has no LEDC
 * code (no internal RAM for it): a passive buzzer configured there is toggled at 50 Hz while a
 * beep is on ("click drive"), an audible buzz instead of the silence a steady level gives - flash
 * the passive variant for its tones. */
#include "alerts.h"

#include "app_config.h"
#include "button_seq.h"
#include "buzzer_pattern.h"
#include "driver/gpio.h"
#include "esp_attr.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#if APP_BUZZER_FW_PASSIVE
#include "buzzer_tones.h"
#include "driver/ledc.h"
#endif

static const char *TAG = "alerts";

#define TICK_MS 10
#define DEBOUNCE_TICKS 3            /* 30 ms */
#define ONCE_STALE_US 5000000LL     /* a one-shot held behind a warning longer than this is dropped */

typedef struct { sound_t sound; int64_t t_us; } once_req_t;

static QueueHandle_t s_once_q = NULL, s_button_q = NULL;
static volatile sound_t s_cont_req = SOUND_NONE;
static volatile bool s_muted = false, s_sleeping = false;
static volatile bool s_gate = false;                 /* the continuous sound is on the phone (Bluetooth) */
static volatile sound_t s_sys_req = SOUND_NONE;      /* alerts_play_system: taken by the task */
static void (*volatile s_pair_hook)(void) = NULL;
static void (*volatile s_wipe_hook)(void) = NULL;
static volatile led_mode_t s_led_mode = LED_BOOT;
/* ESP32-S3 is 32-bit: protect the cross-core 64-bit LED deadlines from torn reads. */
static portMUX_TYPE s_led_lock = portMUX_INITIALIZER_UNLOCKED;
static int64_t s_led_hold_until_us = 0;
static led_mode_t s_led_ovr = LED_MODE_COUNT;
static int64_t s_led_ovr_until_us = 0;
static int s_buzzer_gpio = -1;
static int s_buzzer_on_level = 1;   /* KY-012: active high */
static bool s_ready = false;
static volatile bool s_typed = false;
/* how the buzzer pin is driven (PSRAM: no internal RAM; set before the task starts, read once by it) */
enum { DRIVE_ONOFF = 0, DRIVE_TONES, DRIVE_CLICK };
EXT_RAM_BSS_ATTR static int s_drive;

/* ---- outputs (task only) ---------------------------------------------------------------- */

static void buzzer(bool on)
{
    static int cur = -1;
    if (s_buzzer_gpio < 0 || (int)on == cur) return;
    gpio_set_level(s_buzzer_gpio, on ? s_buzzer_on_level : !s_buzzer_on_level);
    cur = on;
}

static void led(bool on) { gpio_set_level(APP_ONBOARD_LED_GPIO, on ? 0 : 1); }   /* active low */

#if APP_BUZZER_FW_PASSIVE
#define BZ_MODE LEDC_LOW_SPEED_MODE
#define BZ_TIMER ((ledc_timer_t)APP_BUZZER_LEDC_TIMER)
#define BZ_CHANNEL ((ledc_channel_t)APP_BUZZER_LEDC_CHANNEL)
#define BZ_HALF_DUTY (1u << (APP_BUZZER_LEDC_RES_BITS - 1))

/* the passive buzzer's tone: hz 0 = silent; *cur = the tone on the pin (the task's state) */
static void tone(uint32_t hz, uint32_t *cur)
{
    if (hz) hz = hz < BUZZER_TONE_MIN_HZ ? BUZZER_TONE_MIN_HZ : hz > BUZZER_TONE_MAX_HZ ? BUZZER_TONE_MAX_HZ : hz;
    if (s_buzzer_gpio < 0 || hz == *cur) return;
    if (hz == 0) {
        ledc_set_duty(BZ_MODE, BZ_CHANNEL, 0);
        ledc_update_duty(BZ_MODE, BZ_CHANNEL);
    } else {
        ledc_set_freq(BZ_MODE, BZ_TIMER, hz);
        if (*cur == 0) {
            ledc_set_duty(BZ_MODE, BZ_CHANNEL, BZ_HALF_DUTY);
            ledc_update_duty(BZ_MODE, BZ_CHANNEL);
        }
    }
    *cur = hz;
}

/* LEDC timer + channel on the buzzer pin, silent (duty 0: the pin rests at its "off" level) */
static bool tone_init(int gpio, bool active_low)
{
    ledc_timer_config_t t = {.speed_mode = BZ_MODE, .duty_resolution = (ledc_timer_bit_t)APP_BUZZER_LEDC_RES_BITS,
                             .timer_num = BZ_TIMER, .freq_hz = 2000, .clk_cfg = LEDC_USE_APB_CLK};
    ledc_channel_config_t c = {.gpio_num = gpio, .speed_mode = BZ_MODE, .channel = BZ_CHANNEL, .intr_type = LEDC_INTR_DISABLE,
                               .timer_sel = BZ_TIMER, .duty = 0, .hpoint = 0};
    c.flags.output_invert = active_low ? 1 : 0;
    return ledc_timer_config(&t) == ESP_OK && ledc_channel_config(&c) == ESP_OK;
}
#endif

/* one 10-ms step of a sound: the tone in Hz (DRIVE_TONES) or 1 / 0 (on / off) */
static uint32_t sound_tick(buzzer_player_t *p, int drive)
{
#if APP_BUZZER_FW_PASSIVE
    if (drive == DRIVE_TONES) return buzzer_tone_tick(p, TICK_MS);
#endif
    (void)drive;
    return (uint32_t)buzzer_player_tick(p, TICK_MS);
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
    case LED_ERROR: return (now_ms % 2000) < 1000;
    case LED_IDENTIFY: return (now_ms % 100) < 50;
    case LED_PAIRING: return (now_ms % 250) < 50;
    case LED_AIMING: { int64_t t = now_ms % 1000; return t < 600 || (t >= 750 && t < 850); }
    default: return false;
    }
}

/* ---- the task --------------------------------------------------------------------------- */

static void alerts_task(void *arg)
{
    (void)arg;
    const int drive = s_drive;
    uint32_t ticks = 0;
#if APP_BUZZER_FW_PASSIVE
    uint32_t tone_hz = 0;
#endif
    buzzer_player_t cont, once, sys;
    buzzer_player_start(&cont, SOUND_NONE, 1);
    buzzer_player_start(&once, SOUND_NONE, 0);
    buzzer_player_start(&sys, SOUND_NONE, 0);
    int btn_stable = 0, btn_last = 0, btn_count = 0;
    button_seq_t seq;
    button_seq_init(&seq);
    TickType_t wake = xTaskGetTickCount();
    for (;;) {
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(TICK_MS));
        if (s_sleeping) continue;
        int64_t now = esp_timer_get_time();
        ++ticks;

        /* continuous tier: restart the rhythm only when the requested sound changes */
        sound_t want = s_cont_req;
        if ((sound_t)cont.sound != want) {
            buzzer_player_start(&cont, want, 1);
            if (alerts_sound_is_critical(want)) xQueueReset(s_once_q);   /* nothing else is heard during tier 3 */
        }
        /* a system sound (identify, paired, a Bluetooth test sound): one pass over everything */
        const sound_t sreq = s_sys_req;
        if (sreq != SOUND_NONE) {
            s_sys_req = SOUND_NONE;
            if (!(sreq == SOUND_IDENTIFY && alerts_sound_is_critical((sound_t)cont.sound))) buzzer_player_start(&sys, sreq, 0);
        }
        /* the Bluetooth gate: the continuous sound plays on the phone, tier 3 included; its rhythm keeps
         * running here in phase (a fallback continues mid-pattern).  One-shots may sound over a gated
         * warning, never over a critical, gated or not (nothing else is heard during tier 3). */
        const bool gated = s_gate;
        const bool crit = alerts_sound_is_critical((sound_t)cont.sound);
        uint32_t beep = 0;                          /* the tone (Hz) or 1 = on */
        if (cont.sound != SOUND_NONE) {
            beep = sound_tick(&cont, drive);
            if (s_muted || gated) beep = 0;
        }
        if (cont.sound != SOUND_NONE && (!gated || crit)) {
            once.sound = SOUND_NONE;                /* an audible tier sound, or any critical, cuts a one-shot short */
        } else if (sys.sound == SOUND_NONE) {       /* one-shots wait while a system sound plays */
            if (once.sound == SOUND_NONE) {
                once_req_t r;
                while (xQueueReceive(s_once_q, &r, 0) == pdTRUE) {
                    if (now - r.t_us <= ONCE_STALE_US) { buzzer_player_start(&once, r.sound, 0); break; }
                }
            }
            if (once.sound != SOUND_NONE) {
                bool test = once.sound == SOUND_TEST || once.sound == SOUND_TEST_TYPES;   /* an explicit test sounds even when muted */
                uint32_t ob = sound_tick(&once, drive);
                if (!test && s_muted) ob = 0;
                if (!beep) beep = ob;
            }
        }
        if (sys.sound != SOUND_NONE) beep = sound_tick(&sys, drive);   /* takes the pin; also when muted */
#if APP_BUZZER_FW_PASSIVE
        if (drive == DRIVE_TONES) tone(beep, &tone_hz);
        else
#endif
        buzzer(beep && (drive != DRIVE_CLICK || (ticks & 1u)));   /* click drive: a 50 Hz square wave while on */

        /* LED: the mode's pattern, solid while a tier sound runs or a one-shot hold is active; an
         * override (identify, pairing window) wins over both while it lasts */
        portENTER_CRITICAL(&s_led_lock);
        const int64_t hold_until = s_led_hold_until_us, ovr_until = s_led_ovr_until_us;
        const led_mode_t ovr = s_led_ovr;
        portEXIT_CRITICAL(&s_led_lock);
        led_mode_t mode = s_led_mode;
        bool on = led_pattern(mode, now / 1000);
        if (mode != LED_SLEEP && mode != LED_OVERHEAT && mode != LED_ERROR && !s_muted &&
            (cont.sound != SOUND_NONE || now < hold_until)) on = true;
        if (ovr < LED_MODE_COUNT && now < ovr_until) on = led_pattern(ovr, now / 1000);
        led(on);

        /* button: 3 equal samples in a row = a stable level */
        int raw = gpio_get_level(APP_BUTTON_GPIO) == 0;
        if (raw != btn_last) { btn_last = raw; btn_count = 1; }
        else if (btn_count < DEBOUNCE_TICKS) btn_count++;
        if (btn_count >= DEBOUNCE_TICKS && raw != btn_stable) btn_stable = raw;
        /* press sequences (button_seq.h): 1 press tags, 5 open the pairing window, 10 forget every phone and open it,
         * a 3-s hold recalibrates */
        const button_seq_event_t be = button_seq_update(&seq, btn_stable, (uint32_t)(now / 1000));
        if (be == BUTTON_SEQ_SHORT || be == BUTTON_SEQ_LONG) {
            button_event_t e = be == BUTTON_SEQ_SHORT ? BUTTON_SHORT : BUTTON_LONG;
            xQueueSend(s_button_q, &e, 0);
        } else if (be == BUTTON_SEQ_PAIR) {
            void (*hook)(void) = s_pair_hook;
            if (hook) hook();
        } else if (be == BUTTON_SEQ_WIPE) {
            void (*hook)(void) = s_wipe_hook;
            if (hook) hook();
        }
    }
}

int alerts_init(int buzzer_gpio, bool buzzer_active_low, int buzzer_type)
{
    if (s_ready) return 0;
    /* both pins may still be parked by alerts_prepare_sleep from before a deep sleep */
    gpio_hold_dis(APP_ONBOARD_LED_GPIO);
    gpio_config_t io = {.pin_bit_mask = 1ULL << APP_ONBOARD_LED_GPIO, .mode = GPIO_MODE_OUTPUT, .intr_type = GPIO_INTR_DISABLE};
    gpio_config(&io);
    led(false);

    if (buzzer_gpio >= 0 && !buzzer_gpio_ok(buzzer_gpio)) {
        ESP_LOGE(TAG, "GPIO%d cannot drive the buzzer (not a free header pin): buzzer off", buzzer_gpio);
        buzzer_gpio = -1;
    }
    if (buzzer_gpio >= 0) {
        s_buzzer_on_level = buzzer_active_low ? 0 : 1;
        gpio_hold_dis(buzzer_gpio);
        gpio_set_level(buzzer_gpio, !s_buzzer_on_level);   /* latch "off" before the output driver is enabled */
        gpio_config_t bz = {.pin_bit_mask = 1ULL << buzzer_gpio, .mode = GPIO_MODE_OUTPUT, .intr_type = GPIO_INTR_DISABLE};
        if (gpio_config(&bz) == ESP_OK) {
            gpio_set_drive_capability(buzzer_gpio, GPIO_DRIVE_CAP_3);
            gpio_set_level(buzzer_gpio, !s_buzzer_on_level);
            s_buzzer_gpio = buzzer_gpio;
            s_drive = DRIVE_ONOFF;
            if (buzzer_type == 1) {
#if APP_BUZZER_FW_PASSIVE
                /* a transistor base or a piezo element: the default ~20 mA drive (PERIPHERALS.md) */
                gpio_set_drive_capability(buzzer_gpio, GPIO_DRIVE_CAP_2);
                if (tone_init(buzzer_gpio, buzzer_active_low)) {
                    s_drive = DRIVE_TONES;
                } else {
                    ESP_LOGE(TAG, "buzzer GPIO%d: LEDC setup failed: buzzer off", buzzer_gpio);
                    s_buzzer_gpio = -1;
                }
#else
                ESP_LOGE(TAG, "device.buzzer_type is passive but this is the ACTIVE-buzzer firmware: a passive buzzer only "
                              "clicks (50 Hz) - flash the passive variant (dms_xiao_esp32s3_sense_passive.bin)");
                s_drive = DRIVE_CLICK;
#endif
            }
        } else {
            ESP_LOGE(TAG, "buzzer GPIO%d setup failed: buzzer off", buzzer_gpio);
        }
    }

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
    if (s_buzzer_gpio >= 0 && s_drive == DRIVE_ONOFF)
        ESP_LOGI(TAG, "KY-012 buzzer GPIO%d (active %s), LED GPIO%d, BOOT button GPIO%d", s_buzzer_gpio,
                 s_buzzer_on_level ? "high" : "low", APP_ONBOARD_LED_GPIO, APP_BUTTON_GPIO);
    else if (s_buzzer_gpio >= 0)
        ESP_LOGI(TAG, "passive buzzer GPIO%d (%s, active %s), LED GPIO%d, BOOT button GPIO%d", s_buzzer_gpio,
                 s_drive == DRIVE_TONES ? "PWM tones" : "50 Hz clicks only", s_buzzer_on_level ? "high" : "low",
                 APP_ONBOARD_LED_GPIO, APP_BUTTON_GPIO);
    else
        ESP_LOGW(TAG, "no buzzer: alerts on the LED GPIO%d only; BOOT button GPIO%d", APP_ONBOARD_LED_GPIO, APP_BUTTON_GPIO);
    return 0;
}

int alerts_buzzer_gpio(void) { return s_buzzer_gpio; }

const char *alerts_buzzer_drive(void)
{
    if (s_buzzer_gpio < 0) return "none";
    return s_drive == DRIVE_TONES ? "tones" : s_drive == DRIVE_CLICK ? "click" : "on-off";
}

void alerts_set_continuous(sound_t s)
{
    if (!alerts_sound_is_continuous(s)) s = SOUND_NONE;
    s_cont_req = s;
}

void alerts_play_once(sound_t s)
{
    if (!s_ready || s == SOUND_NONE || (unsigned)s >= SOUND_COUNT || alerts_sound_is_continuous(s)) return;
    if (alerts_sound_is_critical(s_cont_req)) return;
    if (s == SOUND_TEST && s_typed) s = SOUND_TEST_TYPES;
    int64_t now = esp_timer_get_time();
    once_req_t r = {s, now};
    xQueueSend(s_once_q, &r, 0);   /* full: dropped */
    int64_t hold_until = now + APP_ALERT_LED_HOLD_MS * 1000LL;
    portENTER_CRITICAL(&s_led_lock);
    s_led_hold_until_us = hold_until;
    portEXIT_CRITICAL(&s_led_lock);
}

void alerts_play(sound_t s)
{
    if (s == SOUND_NONE || alerts_sound_is_continuous(s)) alerts_set_continuous(s);
    else alerts_play_once(s);
}

sound_t alerts_continuous(void) { return s_cont_req; }
void alerts_set_cont_gate(bool gated) { s_gate = gated; }
bool alerts_cont_gated(void) { return s_gate; }

void alerts_play_system(sound_t s)
{
    if (!s_ready || s == SOUND_NONE || (unsigned)s >= SOUND_COUNT) return;
    s_sys_req = s;
}

void alerts_set_led_override(led_mode_t mode, int64_t until_us)
{
    portENTER_CRITICAL(&s_led_lock);
    s_led_ovr = (unsigned)mode < LED_MODE_COUNT ? mode : LED_MODE_COUNT;
    s_led_ovr_until_us = until_us;
    portEXIT_CRITICAL(&s_led_lock);
}

void alerts_set_pair_hook(void (*hook)(void)) { s_pair_hook = hook; }
void alerts_set_wipe_hook(void (*hook)(void)) { s_wipe_hook = hook; }
void alerts_set_typed(bool typed) { s_typed = typed; }
bool alerts_typed(void) { return s_typed; }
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
    if (s_sleeping) return;                   /* both end_trip_and_sleep and power_deep_sleep call this */
    s_sleeping = true;
    vTaskDelay(pdMS_TO_TICKS(2 * TICK_MS));   /* let a running tick finish */
    if (s_buzzer_gpio >= 0) {
#if APP_BUZZER_FW_PASSIVE
        if (s_drive == DRIVE_TONES) {
            /* stop the square wave and hand the pin back to the GPIO matrix as a plain output */
            ledc_stop(BZ_MODE, BZ_CHANNEL, 0);
            gpio_set_level(s_buzzer_gpio, !s_buzzer_on_level);
            gpio_set_direction(s_buzzer_gpio, GPIO_MODE_OUTPUT);
        }
#endif
        gpio_set_level(s_buzzer_gpio, !s_buzzer_on_level);
        gpio_hold_en(s_buzzer_gpio);
    }
    gpio_set_level(APP_ONBOARD_LED_GPIO, 1);
    gpio_hold_en(APP_ONBOARD_LED_GPIO);
    gpio_deep_sleep_hold_en();
}
