/* Driver-facing outputs (alerts.h): the buzzer, the status LEDs (status_led.h: the external LED on D2 with its brightness,
 * the built-in active-low LED on / off) and the buttons (BOOT and the external one on D1, either acts; button_seq.h), one
 * 100 Hz task on core 0 independent of inference.
 *
 * Passive buzzer (device.buzzer_type 1, the default): it has no oscillator, the pin must carry the
 * tone itself.  The pin is driven with an LEDC square wave: low-speed timer APP_BUZZER_LEDC_TIMER /
 * channel APP_BUZZER_LEDC_CHANNEL, 10-bit duty.  The duty sets the loudness: 50 % is the full drive (the loudest a
 * square wave gets), 1/6 and below a quieter one (buzzer_duty_q16), chosen per 10-ms tick from the note's drive level
 * (its sound's loudness class, the volume device.buzzer_volume, the critical alerts' floor and the fades;
 * buzzer_tones.h).  A pitch change rewrites only the timer's clock divider (the counter is never reset: no runt pulse);
 * a duty change and silence (duty 0) are latched at the end of the running period, so the waveform never glitches.
 * The tones live in buzzer_tones.c.
 *
 * Active buzzer (device.buzzer_type 0, e.g. a KY-012): it sounds its own fixed tone whenever the
 * signal pin is high, so the GPIO is a plain on/off output (a square wave on an active buzzer only
 * warbles).  The rhythms live in buzzer_pattern.c; the tones keep the same timing.
 *
 * Either way the pin runs at its strongest drive (~40 mA): a module's buzzer fed straight from the
 * signal pin is loudest there, and a transistor base or a piezo behind its series resistor draws
 * what its resistor allows.
 *
 * DASHPAL_DEV_SILENT builds (dev_silent.h): none of the pin code below is compiled - the buzzer GPIO is never
 * configured, no LEDC channel is attached to it, no pad hold is set on it.  The players, the gating and the logs run as
 * in a normal build.
 *
 * Every sound is logged (sound_log.h): the task queues a record when a player starts or ends a sound (or its outcome
 * or level changes), the engine task formats them (alerts_log_drain), so the 100 Hz task never blocks on the console. */
#include "alerts.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
#include "buzzer_tones.h"
#include "dev_silent.h"
#include "led_pattern.h"
#include "sound_log.h"
#include "status_led.h"
#if !DASHPAL_DEV_SILENT
#include "driver/ledc.h"
#endif

static const char *TAG = "alerts";

#define TICK_MS 10
#define DEBOUNCE_TICKS 3            /* 30 ms */
#define ONCE_STALE_US 5000000LL     /* a one-shot held behind a warning longer than this is dropped */

typedef struct { sound_t sound; int64_t t_us; uint8_t trig; } once_req_t;

static QueueHandle_t s_once_q = NULL, s_button_q = NULL;
static volatile sound_t s_cont_req = SOUND_NONE;
static volatile bool s_muted = false, s_sleeping = false;
static volatile bool s_gate = false;                 /* the continuous sound is on the phone (Bluetooth) */
static volatile uint32_t s_sys_req = 0;             /* alerts_play_system: sound | trigger << 8 | level << 16, taken by the task */
static volatile bool s_sys_playing = false;          /* the system player has a sound (alerts_system_sound_playing) */
static volatile bool s_once_playing = false;         /* the one-shot player has a sound (alerts_sound_busy) */
static volatile int s_btn_boot = 0, s_btn_ext = 0;   /* the raw button levels, 1 = pressed (alerts_button_levels) */
static volatile led_mode_t s_led_mode = LED_BOOT;
/* ESP32-S3 is 32-bit: protect the cross-core 64-bit LED deadlines from torn reads. */
static portMUX_TYPE s_led_lock = portMUX_INITIALIZER_UNLOCKED;
static int64_t s_led_hold_until_us = 0;
static led_mode_t s_led_ovr = LED_MODE_COUNT;
static int64_t s_led_ovr_until_us = 0;
static led_mode_t s_led_btn = LED_MODE_COUNT;        /* the button's feedback: over everything */
static int64_t s_led_btn_until_us = 0;
#if !DASHPAL_DEV_SILENT
static int s_buzzer_gpio = -1;      /* the pin the task drives (-1: none); a DEV_SILENT build has no such variable */
#endif
static int s_cfg_gpio = -1;         /* the buzzer pin config.json names (alerts_buzzer_gpio): = s_buzzer_gpio unless DEV_SILENT */
static int s_buzzer_on_level = 1;   /* active high */
static bool s_ready = false;
static volatile bool s_typed = false;
static volatile int s_volume = BUZZER_VOLUME_DEFAULT;   /* device.buzzer_volume (alerts_set_volume) */
/* how the buzzer pin is driven (PSRAM: no internal RAM; set before the task starts, read once by it) */
enum { DRIVE_ONOFF = 0, DRIVE_TONES };
EXT_RAM_BSS_ATTR static int s_drive;

#if DASHPAL_DEV_SILENT
/* found by tools/hw/xiao_flash.py in the app image */
static const char k_build_flavour[] = "DASHPAL-BUILD:DEV-SILENT";
#endif

/* ---- the sound log (sound_log.h) ---------------------------------------------------------- */

#define LOG_Q_LEN 32
static QueueHandle_t s_log_q = NULL;
static volatile uint32_t s_log_dropped = 0;
/* alerts_route_begin / _end: the one-shots the Bluetooth link plays at once while the engine task hands it a frame's
 * sounds (the rest it holds for the phone) */
static volatile TaskHandle_t s_route_task = NULL;
static sound_t s_route_played[8];
static int s_route_n = 0;

static void slog(uint8_t ev, uint8_t player, int sound, uint8_t trig, uint8_t outcome, uint8_t level, uint8_t why, uint32_t dur_ms)
{
    if (!s_log_q) return;
    const sound_log_rec_t r = {ev, player, (uint8_t)sound, trig, outcome, level, why, (uint8_t)(s_drive == DRIVE_TONES), dur_ms};
    if (xQueueSend(s_log_q, &r, 0) != pdTRUE) s_log_dropped++;
}

static uint8_t outcome_now(bool exempt, bool gated)
{
    return (uint8_t)sound_log_outcome(DASHPAL_DEV_SILENT, s_cfg_gpio >= 0, s_muted, exempt, gated);
}

/* the engine's one-shots: the calibration-done beep, or an alert's */
static uint8_t engine_trig(sound_t s) { return (s == SOUND_READY || s == SOUND_SYSTEM) ? SND_TRIG_CALIB : SND_TRIG_ENGINE; }

/* ---- outputs (task only) ---------------------------------------------------------------- */

#if !DASHPAL_DEV_SILENT
static void buzzer(bool on)
{
    static int cur = -1;
    if (s_buzzer_gpio < 0 || (int)on == cur) return;
    gpio_set_level(s_buzzer_gpio, on ? s_buzzer_on_level : !s_buzzer_on_level);
    cur = on;
}

#endif

#if !DASHPAL_DEV_SILENT
#define BZ_MODE LEDC_LOW_SPEED_MODE
#define BZ_TIMER ((ledc_timer_t)APP_BUZZER_LEDC_TIMER)
#define BZ_CHANNEL ((ledc_channel_t)APP_BUZZER_LEDC_CHANNEL)

/* the duty (in LEDC counts) of a drive level: never 0 for a sounding note */
static uint32_t duty_counts(int db)
{
    const uint32_t d = (buzzer_duty_q16(db) * (1u << APP_BUZZER_LEDC_RES_BITS) + 32768u) >> 16;
    return d ? d : 1u;
}

/* the passive buzzer's tone: hz 0 = silent, db its drive level; *cur / *cur_duty = the tone and duty on the pin (the
 * task's state).  Each write takes effect at the end of the running PWM period. */
static void tone(uint32_t hz, int db, uint32_t *cur, uint32_t *cur_duty)
{
    if (hz) hz = hz < BUZZER_TONE_MIN_HZ ? BUZZER_TONE_MIN_HZ : hz > BUZZER_TONE_MAX_HZ ? BUZZER_TONE_MAX_HZ : hz;
    if (s_buzzer_gpio < 0) return;
    const uint32_t duty = hz ? duty_counts(db) : 0u;
    if (hz && hz != *cur) ledc_set_freq(BZ_MODE, BZ_TIMER, hz);
    if (duty != *cur_duty) {
        ledc_set_duty(BZ_MODE, BZ_CHANNEL, duty);
        ledc_update_duty(BZ_MODE, BZ_CHANNEL);
    }
    *cur = hz;
    *cur_duty = duty;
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

/* A tick's value (sound_tick): 0 silent; DRIVE_TONES: the tone in Hz in bits 0-15 and its attenuation (dB below the
 * full drive, 0-63) in bits 16-21; DRIVE_ONOFF: 1 on. */
#define TICK_HZ(v) ((v) & 0xFFFFu)
#define TICK_DB(v) (-(int)(((v) >> 16) & 0x3Fu))

/* the pin for this tick: the tone at its drive level (DRIVE_TONES) or on / off (an active buzzer has one loudness);
 * nothing at all in a DEV_SILENT build */
static void pin_out(int drive, uint32_t beep, uint32_t *tone_hz, uint32_t *tone_duty)
{
#if DASHPAL_DEV_SILENT
    (void)drive; (void)beep; (void)tone_hz; (void)tone_duty;
#else
    if (drive == DRIVE_TONES) tone(TICK_HZ(beep), TICK_DB(beep), tone_hz, tone_duty);
    else buzzer(beep != 0);
#endif
}

/* one 10-ms step of a sound at the volume: its tick value (above) */
static uint32_t sound_tick(buzzer_player_t *p, int drive)
{
    if (drive == DRIVE_TONES) {
        int db = 0;
        const uint32_t hz = buzzer_tone_tick_vol(p, TICK_MS, s_volume, &db);
        const uint32_t att = db >= 0 ? 0u : db <= -63 ? 63u : (uint32_t)-db;
        return hz ? (hz & 0xFFFFu) | att << 16 : 0u;
    }
    return (uint32_t)buzzer_player_tick(p, TICK_MS);
}

/* ---- the task --------------------------------------------------------------------------- */

/* what the log knows of a player's sound: the sound, what asked for it, its outcome and level, when it started */
typedef struct { int sound; uint8_t trig, out, level; int64_t t0; } track_t;

static void track_start(track_t *t, uint8_t pl, int sound, uint8_t trig, uint8_t out, uint8_t level, int64_t now)
{
    *t = (track_t){sound, trig, out, level, now};
    slog(SND_EV_START, pl, sound, trig, out, level, SND_WHY_NONE, 0);
}

static void track_stop(track_t *t, uint8_t pl, uint8_t why, int64_t now)
{
    if (t->sound == SOUND_NONE) return;
    slog(SND_EV_STOP, pl, t->sound, t->trig, t->out, t->level, why, (uint32_t)((now - t->t0) / 1000));
    t->sound = SOUND_NONE;
}

static void track_state(track_t *t, uint8_t pl, uint8_t out, uint32_t level)
{
    if (t->sound == SOUND_NONE) return;
    if (out != t->out) { t->out = out; slog(SND_EV_OUTCOME, pl, t->sound, t->trig, out, t->level, SND_WHY_NONE, 0); }
    if (level != t->level) { t->level = (uint8_t)level; slog(SND_EV_LEVEL, pl, t->sound, t->trig, t->out, t->level, SND_WHY_NONE, 0); }
}

static void alerts_task(void *arg)
{
    (void)arg;
    const int drive = s_drive;
    uint32_t tone_hz = 0, tone_duty = 0;
    buzzer_player_t cont, once, sys;
    buzzer_player_start(&cont, SOUND_NONE, 1);
    buzzer_player_start(&once, SOUND_NONE, 0);
    buzzer_player_start(&sys, SOUND_NONE, 0);
    track_t tc = {SOUND_NONE, 0, 0, 0, 0}, to = tc, ts = tc;
    bool slept = false;
    /* a button already down at the start counts as stable-pressed: button_seq ignores it until its release */
    button_shared_t d1 = {0};   /* D1 is not read while the vision board is in reset (button_seq.h) */
    int btn_stable = gpio_get_level(APP_BUTTON_GPIO) == 0 ||
                     button_shared_update(&d1, gpio_get_level(APP_EXT_BUTTON_GPIO) == 0, gpio_get_level(APP_WE2_RESETN_GPIO) == 0);
    int btn_last = btn_stable, btn_count = DEBOUNCE_TICKS;
    button_seq_t seq;
    button_seq_init(&seq);
    TickType_t wake = xTaskGetTickCount();
    for (;;) {
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(TICK_MS));
        if (s_sleeping) {
            if (!slept) {   /* the log's last word on what was sounding */
                slept = true;
                const int64_t t = esp_timer_get_time();
                track_stop(&tc, SND_PL_CONT, SND_WHY_SLEEP, t);
                track_stop(&to, SND_PL_ONCE, SND_WHY_SLEEP, t);
                track_stop(&ts, SND_PL_SYS, SND_WHY_SLEEP, t);
            }
            continue;
        }
        int64_t now = esp_timer_get_time();

        /* continuous tier: restart the rhythm only when the requested sound changes */
        sound_t want = s_cont_req;
        if ((sound_t)cont.sound != want) {
            track_stop(&tc, SND_PL_CONT, want == SOUND_NONE ? SND_WHY_STOPPED : SND_WHY_REPLACED, now);
            buzzer_player_start(&cont, want, 1);
            if (want != SOUND_NONE) track_start(&tc, SND_PL_CONT, want, SND_TRIG_ENGINE, outcome_now(false, s_gate), 0, now);
            if (alerts_sound_is_critical(want)) {   /* nothing else is heard during tier 3: the waiting one-shots go */
                once_req_t r;
                while (xQueueReceive(s_once_q, &r, 0) == pdTRUE)
                    slog(SND_EV_DROP, SND_PL_ONCE, r.sound, r.trig, 0, 0, SND_WHY_CRITICAL_STARTED, 0);
            }
        }
        /* a system sound (identify, paired, a Bluetooth test sound): one pass over everything */
        const uint32_t sr = s_sys_req;
        const sound_t sreq = (sound_t)(sr & 0xFFu);
        if (sreq != SOUND_NONE) {
            s_sys_req = 0;
            const uint8_t strig = (uint8_t)(sr >> 8), slevel = (uint8_t)(sr >> 16);
            if (!(sreq == SOUND_IDENTIFY && alerts_sound_is_critical((sound_t)cont.sound))) {
                track_stop(&ts, SND_PL_SYS, SND_WHY_REPLACED, now);
                buzzer_player_start(&sys, sreq, 0);
                sys.level = slevel;   /* 0, or the level the console's "sound" command asked for (alerts_audition) */
                track_start(&ts, SND_PL_SYS, sreq, strig, outcome_now(true, false), slevel, now);
            } else {
                slog(SND_EV_DROP, SND_PL_SYS, sreq, strig, 0, 0, SND_WHY_IDENTIFY_CRITICAL, 0);
            }
        }
        /* the Bluetooth gate: the continuous sound plays on the phone, tier 3 included; its rhythm keeps
         * running here in phase (a fallback continues mid-pattern).  One-shots may sound over a gated
         * warning, never over a critical, gated or not (nothing else is heard during tier 3). */
        const bool gated = s_gate;
        const bool crit = alerts_sound_is_critical((sound_t)cont.sound);
        uint32_t beep = 0;                          /* the tick value: the tone and its level, or 1 = on */
        if (cont.sound != SOUND_NONE) {
            beep = sound_tick(&cont, drive);
            if (s_muted || gated) beep = 0;
            track_state(&tc, SND_PL_CONT, outcome_now(false, gated), cont.level);
        }
        if (cont.sound != SOUND_NONE && (!gated || crit)) {
            once.sound = SOUND_NONE;                /* an audible tier sound, or any critical, cuts a one-shot short */
            track_stop(&to, SND_PL_ONCE, SND_WHY_CUT, now);
        } else if (sys.sound == SOUND_NONE) {       /* one-shots wait while a system sound plays */
            if (once.sound == SOUND_NONE) {
                once_req_t r;
                while (xQueueReceive(s_once_q, &r, 0) == pdTRUE) {
                    if (now - r.t_us <= ONCE_STALE_US) {
                        buzzer_player_start(&once, r.sound, 0);
                        const bool test = r.sound == SOUND_TEST || r.sound == SOUND_TEST_TYPES;
                        track_start(&to, SND_PL_ONCE, r.sound, r.trig, outcome_now(test, false), 0, now);
                        break;
                    }
                    slog(SND_EV_DROP, SND_PL_ONCE, r.sound, r.trig, 0, 0, SND_WHY_STALE, 0);
                }
            }
            if (once.sound != SOUND_NONE) {
                bool test = once.sound == SOUND_TEST || once.sound == SOUND_TEST_TYPES;   /* an explicit test sounds even when muted */
                track_state(&to, SND_PL_ONCE, outcome_now(test, false), to.level);
                uint32_t ob = sound_tick(&once, drive);
                if (!test && s_muted) ob = 0;
                if (!beep) beep = ob;
                if (once.sound == SOUND_NONE) track_stop(&to, SND_PL_ONCE, SND_WHY_DONE, now + TICK_MS * 1000);
            }
        }
        if (sys.sound != SOUND_NONE) {
            beep = sound_tick(&sys, drive);   /* takes the pin; also when muted */
            if (sys.sound == SOUND_NONE) track_stop(&ts, SND_PL_SYS, SND_WHY_DONE, now + TICK_MS * 1000);
        }
        s_sys_playing = sys.sound != SOUND_NONE || s_sys_req != 0;
        s_once_playing = once.sound != SOUND_NONE;
        pin_out(drive, beep, &tone_hz, &tone_duty);

        /* LED: the mode's pattern; the alert blink while a tier sound runs or a one-shot hold is active (not while muted);
         * the Bluetooth link's override (aiming, identify, paired / connected, the pairing window) wins over both while it
         * lasts, and the button's feedback (release to turn off, turning off) over everything */
        portENTER_CRITICAL(&s_led_lock);
        const int64_t hold_until = s_led_hold_until_us, ovr_until = s_led_ovr_until_us, btn_until = s_led_btn_until_us;
        const led_mode_t ovr = s_led_ovr, btn_led = s_led_btn;
        portEXIT_CRITICAL(&s_led_lock);
        const int64_t now_ms = now / 1000;
        const led_mode_t mode = s_led_mode;
        uint32_t level = led_level(mode, now_ms, 0);
        if (mode != LED_SLEEP && mode != LED_OVERHEAT && mode != LED_ERROR && !s_muted &&
            (cont.sound != SOUND_NONE || now < hold_until)) level = led_level(LED_ALERT, now_ms, 0);
        if (ovr < LED_MODE_COUNT && now < ovr_until) level = led_level(ovr, now_ms, (ovr_until - now) / 1000);
        if (btn_led < LED_MODE_COUNT && now < btn_until) level = led_level(btn_led, now_ms, (btn_until - now) / 1000);
        status_led_set(level);

        /* buttons: either one pressed is the button; 3 equal samples in a row = a stable level */
        /* D1 first, RESETN after it: a reset that starts between the two reads masks this sample too.  RESETN reads low
         * while the XIAO drives it (an output without its input stage reads 0) and while anything else holds it low */
        const int b0 = gpio_get_level(APP_BUTTON_GPIO) == 0, d1_raw = gpio_get_level(APP_EXT_BUTTON_GPIO) == 0;
        const int b1 = button_shared_update(&d1, d1_raw, gpio_get_level(APP_WE2_RESETN_GPIO) == 0);
        s_btn_boot = b0;
        s_btn_ext = b1;
        const int raw = b0 || b1;
        if (raw != btn_last) { btn_last = raw; btn_count = 1; }
        else if (btn_count < DEBOUNCE_TICKS) btn_count++;
        if (btn_count >= DEBOUNCE_TICKS && raw != btn_stable) btn_stable = raw;
        /* gestures (button_seq.h): a single press closes an open pairing window, a double press opens it, a 3-s hold arms
         * the power-off (its release turns off), a 10-s hold forgets every phone; the engine task acts on them
         * (alerts_button_poll) */
        button_event_t e = BUTTON_NONE;
        switch (button_seq_update(&seq, btn_stable, (uint32_t)now_ms)) {
        case BUTTON_SEQ_DOUBLE: e = BUTTON_PAIR; break;
        case BUTTON_SEQ_OFF_ARMED: e = BUTTON_OFF_ARMED; break;
        case BUTTON_SEQ_OFF: e = BUTTON_OFF; break;
        case BUTTON_SEQ_WIPE: e = BUTTON_WIPE; break;
        case BUTTON_SEQ_SINGLE: e = BUTTON_SINGLE; break;
        default: break;
        }
        if (e != BUTTON_NONE) xQueueSend(s_button_q, &e, 0);
    }
}

int alerts_init(int buzzer_gpio, bool buzzer_active_low, int buzzer_type)
{
    if (s_ready) return 0;
    status_led_init();   /* both LEDs off (and released from a deep sleep's hold) */

    if (buzzer_gpio >= 0 && !buzzer_gpio_ok(buzzer_gpio)) {
        ESP_LOGE(TAG, "GPIO%d cannot drive the buzzer (not a free header pin): buzzer off", buzzer_gpio);
        buzzer_gpio = -1;
    }
#if DASHPAL_DEV_SILENT
    /* the pin is never touched: the players and the log run as if it were there */
    if (buzzer_gpio >= 0) {
        s_buzzer_on_level = buzzer_active_low ? 0 : 1;
        s_drive = buzzer_type == 1 ? DRIVE_TONES : DRIVE_ONOFF;
        s_cfg_gpio = buzzer_gpio;
    }
#else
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
                if (tone_init(buzzer_gpio, buzzer_active_low)) {
                    s_drive = DRIVE_TONES;
                } else {
                    ESP_LOGE(TAG, "buzzer GPIO%d: LEDC setup failed: buzzer off", buzzer_gpio);
                    s_buzzer_gpio = -1;
                }
            }
        } else {
            ESP_LOGE(TAG, "buzzer GPIO%d setup failed: buzzer off", buzzer_gpio);
        }
    }
    s_cfg_gpio = s_buzzer_gpio;
#endif

    /* both buttons: inputs with the internal pull-up (the deep sleep may have left them as RTC inputs: gpio_config takes
     * them back to the digital pad) */
    gpio_config_t btn = {.pin_bit_mask = (1ULL << APP_BUTTON_GPIO) | (1ULL << APP_EXT_BUTTON_GPIO), .mode = GPIO_MODE_INPUT,
                         .pull_up_en = 1, .intr_type = GPIO_INTR_DISABLE};
    gpio_config(&btn);
    s_once_q = xQueueCreate(4, sizeof(once_req_t));
    s_button_q = xQueueCreate(4, sizeof(button_event_t));
    s_log_q = xQueueCreate(LOG_Q_LEN, sizeof(sound_log_rec_t));
    if (!s_log_q) ESP_LOGW(TAG, "no sound log queue: sounds are not logged");
    if (!s_once_q || !s_button_q ||
        xTaskCreatePinnedToCore(alerts_task, "alerts", 3072, NULL, APP_ALERTS_TASK_PRIORITY, NULL, APP_PERIPH_CORE) != pdPASS) {
        ESP_LOGE(TAG, "alert task / queue creation failed");
        return -1;
    }
    s_ready = true;
#if DASHPAL_DEV_SILENT
    ESP_LOGW(TAG, "%s", k_build_flavour);   /* also keeps the marker in the image (tools/hw/xiao_flash.py looks for it) */
    if (s_cfg_gpio >= 0)
        ESP_LOGW(TAG, "DEV-SILENT build: buzzer GPIO%d (%s) is never configured or driven; every sound is logged with outcome=dev-silent;"
                      " LED GPIO%d, BOOT button GPIO%d", s_cfg_gpio, s_drive == DRIVE_TONES ? "passive" : "active",
                 APP_ONBOARD_LED_GPIO, APP_BUTTON_GPIO);
    else
        ESP_LOGW(TAG, "DEV-SILENT build; no buzzer (device.buzzer_gpio -1): alerts on the LED GPIO%d only; BOOT button GPIO%d",
                 APP_ONBOARD_LED_GPIO, APP_BUTTON_GPIO);
#else
    if (s_buzzer_gpio >= 0 && s_drive == DRIVE_ONOFF)
        ESP_LOGI(TAG, "active buzzer GPIO%d (on/off, active %s), LED GPIO%d, BOOT button GPIO%d", s_buzzer_gpio,
                 s_buzzer_on_level ? "high" : "low", APP_ONBOARD_LED_GPIO, APP_BUTTON_GPIO);
    else if (s_buzzer_gpio >= 0)
        ESP_LOGI(TAG, "passive buzzer GPIO%d (PWM tones %u-%u Hz, active %s), LED GPIO%d, BOOT button GPIO%d", s_buzzer_gpio,
                 BUZZER_TONE_MIN_HZ, BUZZER_TONE_MAX_HZ, s_buzzer_on_level ? "high" : "low", APP_ONBOARD_LED_GPIO, APP_BUTTON_GPIO);
    else
        ESP_LOGW(TAG, "no buzzer: alerts on the LED GPIO%d only; BOOT button GPIO%d", APP_ONBOARD_LED_GPIO, APP_BUTTON_GPIO);
#endif
    ESP_LOGI(TAG, "status LED D2 (GPIO%d, PWM) and the on-board LED GPIO%d; button D1 (GPIO%d) or BOOT (GPIO%d): %s / %s now",
             APP_STATUS_LED_GPIO, APP_ONBOARD_LED_GPIO, APP_EXT_BUTTON_GPIO, APP_BUTTON_GPIO,
             gpio_get_level(APP_EXT_BUTTON_GPIO) ? "released" : "PRESSED", gpio_get_level(APP_BUTTON_GPIO) ? "released" : "PRESSED");
    return 0;
}

int alerts_buzzer_gpio(void) { return s_cfg_gpio; }
bool alerts_dev_silent(void) { return DASHPAL_DEV_SILENT != 0; }

const char *alerts_buzzer_drive(void)
{
    if (s_cfg_gpio < 0) return "none";
    if (DASHPAL_DEV_SILENT) return "dev-silent";
    return s_drive == DRIVE_TONES ? "tones" : "on-off";
}

void alerts_set_continuous(sound_t s)
{
    if (!alerts_sound_is_continuous(s)) s = SOUND_NONE;
    s_cont_req = s;
}

static void play_once(sound_t s, uint8_t trig)
{
    if (!s_ready || s == SOUND_NONE || (unsigned)s >= SOUND_COUNT || alerts_sound_is_continuous(s)) return;
    if (alerts_sound_is_critical(s_cont_req)) {
        slog(SND_EV_DROP, SND_PL_ONCE, s, trig, 0, 0, SND_WHY_CRITICAL_PLAYING, 0);
        return;
    }
    if (s == SOUND_TEST && s_typed) s = SOUND_TEST_TYPES;
    int64_t now = esp_timer_get_time();
    once_req_t r = {s, now, trig};
    if (xQueueSend(s_once_q, &r, 0) != pdTRUE)   /* full: dropped */
        slog(SND_EV_DROP, SND_PL_ONCE, s, trig, 0, 0, SND_WHY_QUEUE_FULL, 0);
    int64_t hold_until = now + APP_ALERT_LED_HOLD_MS * 1000LL;
    portENTER_CRITICAL(&s_led_lock);
    s_led_hold_until_us = hold_until;
    portEXIT_CRITICAL(&s_led_lock);
}

void alerts_play_once_t(sound_t s, sound_trig_t trig) { play_once(s, (uint8_t)trig); }

/* The plain call: inside alerts_route_begin / _end on the engine task, the frame's own sounds (app_sound_set, directly or
 * through the Bluetooth link's BLE_DO_PLAY_ONCE); otherwise the boot blip (main.cpp), the button acknowledgement
 * (main.cpp), the console "beep" (serial_io.c), or an alert one-shot the link held for the phone and now plays on the
 * buzzer (ble_gatt.c, a fallback: the link only ever plays the sounds app_sound_set handed it). */
void alerts_play_once(sound_t s)
{
    uint8_t trig;
    if (s_route_task && s_route_task == xTaskGetCurrentTaskHandle()) {
        trig = engine_trig(s);
        if (s_route_n < (int)(sizeof s_route_played / sizeof s_route_played[0])) s_route_played[s_route_n++] = s;
    } else {
        trig = s == SOUND_BOOT ? SND_TRIG_BOOT : s == SOUND_TAG_ACK ? SND_TRIG_BUTTON
             : (s == SOUND_TEST || s == SOUND_TEST_TYPES) ? SND_TRIG_CONSOLE_BEEP : SND_TRIG_BLE_FALLBACK;
    }
    play_once(s, trig);
}

void alerts_play(sound_t s)
{
    if (s == SOUND_NONE || alerts_sound_is_continuous(s)) alerts_set_continuous(s);
    else alerts_play_once(s);
}

void alerts_route_begin(void)
{
    s_route_n = 0;
    s_route_task = xTaskGetCurrentTaskHandle();
}

void alerts_route_end(const sound_t *once, int n_once)
{
    s_route_task = NULL;
    for (int i = 0; i < n_once; ++i) {
        const sound_t s = once[i];
        if (s == SOUND_NONE || (unsigned)s >= SOUND_COUNT) continue;
        int k = 0;
        while (k < s_route_n && s_route_played[k] != s) ++k;
        if (k < s_route_n) { s_route_played[k] = SOUND_NONE; continue; }   /* the link played it */
        const uint8_t trig = engine_trig(s);   /* held for the phone: it sounds there (or on the buzzer at a fallback) */
        slog(SND_EV_START, SND_PL_ONCE, s, trig, SND_OUT_GATED, 0, SND_WHY_NONE, 0);
        slog(SND_EV_STOP, SND_PL_ONCE, s, trig, SND_OUT_GATED, 0, SND_WHY_HELD, 0);
    }
}

void alerts_log_drain(void)
{
    static uint32_t s_reported_drops = 0;
    EXT_RAM_BSS_ATTR static char line[SOUND_LOG_LINE_MAX];
    sound_log_rec_t r;
    for (int i = 0; i < 16 && s_log_q && xQueueReceive(s_log_q, &r, 0) == pdTRUE; ++i) {
        sound_log_format(line, sizeof line, &r);
        ESP_LOGI("sound", "%s", line);
    }
    const uint32_t d = s_log_dropped;
    if (d != s_reported_drops) {
        ESP_LOGW("sound", "%u sound log records lost (queue full)", (unsigned)(d - s_reported_drops));
        s_reported_drops = d;
    }
}

sound_t alerts_continuous(void) { return s_cont_req; }
void alerts_set_cont_gate(bool gated) { s_gate = gated; }
bool alerts_cont_gated(void) { return s_gate; }

void alerts_play_system_t(sound_t s, sound_trig_t trig)
{
    if (!s_ready || s == SOUND_NONE || (unsigned)s >= SOUND_COUNT) return;
    s_sys_req = (uint32_t)s | ((uint32_t)trig << 8);
}

static volatile uint8_t s_next_sys_trig = SND_TRIG_UNKNOWN;
void alerts_next_system_trig(sound_trig_t trig) { s_next_sys_trig = (uint8_t)trig; }

/* the Bluetooth link's system sounds (ble_gatt.c): the trigger follows from the sound */
void alerts_play_system(sound_t s)
{
    if (s == SOUND_SYSTEM && s_next_sys_trig != SND_TRIG_UNKNOWN) {   /* named by the console just before */
        const sound_trig_t named = (sound_trig_t)s_next_sys_trig;
        s_next_sys_trig = SND_TRIG_UNKNOWN;
        alerts_play_system_t(s, named);
        return;
    }
    const sound_trig_t t = s == SOUND_IDENTIFY ? SND_TRIG_BLE_IDENTIFY : s == SOUND_PAIRED ? SND_TRIG_BLE_PAIRED
                         : s == SOUND_VIEW ? SND_TRIG_BLE_VIEW : s == SOUND_CONNECTED ? SND_TRIG_BLE_CONNECTED : SND_TRIG_BLE_TEST;
    alerts_play_system_t(s, t);
}

void alerts_set_led_override(led_mode_t mode, int64_t until_us)
{
    portENTER_CRITICAL(&s_led_lock);
    s_led_ovr = (unsigned)mode < LED_MODE_COUNT ? mode : LED_MODE_COUNT;
    s_led_ovr_until_us = until_us;
    portEXIT_CRITICAL(&s_led_lock);
}

void alerts_set_led_button(led_mode_t mode, int64_t until_us)
{
    portENTER_CRITICAL(&s_led_lock);
    s_led_btn = (unsigned)mode < LED_MODE_COUNT ? mode : LED_MODE_COUNT;
    s_led_btn_until_us = until_us;
    portEXIT_CRITICAL(&s_led_lock);
}

void alerts_button_levels(int *boot, int *ext)
{
    *boot = s_btn_boot;
    *ext = s_btn_ext;
}

bool alerts_system_sound_playing(void) { return s_sys_playing || s_sys_req != 0; }

bool alerts_sound_busy(void)
{
    return s_cont_req != SOUND_NONE || s_once_playing || alerts_system_sound_playing() ||
           (s_once_q && uxQueueMessagesWaiting(s_once_q) > 0);
}

void alerts_set_volume(int volume)
{
    s_volume = volume < BUZZER_VOLUME_MIN ? BUZZER_VOLUME_MIN : volume > BUZZER_VOLUME_MAX ? BUZZER_VOLUME_MAX : volume;
}
int alerts_volume(void) { return s_volume; }

int alerts_audition(sound_t s, uint32_t level)
{
    if (!s_ready || s == SOUND_NONE || (unsigned)s >= SOUND_COUNT || s == SOUND_TEST || s == SOUND_TEST_TYPES) return -2;
    if (alerts_sound_busy()) return -1;
    const uint32_t n = buzzer_tone_levels(s);
    if (level >= n) level = n ? n - 1u : 0u;
    if (level > 3) level = 3;   /* the active rhythms have at most 4 levels */
    s_sys_req = (uint32_t)s | ((uint32_t)SND_TRIG_CONSOLE_SOUND << 8) | (level << 16);
    return 0;
}

/* The console's "sound" command (serial_io.c): one JSON line on stdout. */
void alerts_sound_command(const char *arg)
{
    if (!arg) arg = "";
    while (*arg == ' ') ++arg;
    if (!*arg || !strcmp(arg, "list")) {
        EXT_RAM_BSS_ATTR static char item[SOUND_LOG_DESCRIBE_MAX];   /* PSRAM: internal RAM is short */
        printf("{\"ok\":\"sound list\",\"volume\":%d,\"volume_db\":%d,\"buzzer_drive\":\"%s\",\"sounds\":[", s_volume,
               buzzer_volume_db(s_volume), alerts_buzzer_drive());
        for (int i = 1; i < SOUND_COUNT; ++i) {
            sound_log_describe(i, s_volume, item, sizeof item);
            printf("%s%s", i > 1 ? "," : "", item);
        }
        printf("],\"usage\":\"sound [list | <name> [level] | volume [0-100]]\"}\n");
        return;
    }
    if (!strncmp(arg, "volume", 6) && (arg[6] == 0 || arg[6] == ' ')) {
        const char *v = arg + 6;
        while (*v == ' ') ++v;
        if (*v) {
            char *end = NULL;
            const long n = strtol(v, &end, 10);
            if (end == v || *end || n < BUZZER_VOLUME_MIN || n > BUZZER_VOLUME_MAX) {
                printf("{\"error\":\"sound volume <0-100>\",\"cmd\":\"sound\"}\n");
                return;
            }
            alerts_set_volume((int)n);
        }
        printf("{\"ok\":\"sound volume\",\"volume\":%d,\"volume_db\":%d,\"note\":\"for this session; device.buzzer_volume in config.json "
               "sets it at boot\"}\n", s_volume, buzzer_volume_db(s_volume));
        return;
    }
    char name[24];
    size_t k = 0;
    while (arg[k] && arg[k] != ' ' && k + 1 < sizeof name) { name[k] = arg[k]; ++k; }
    name[k] = 0;
    const char *rest = arg + k;
    while (*rest == ' ') ++rest;
    long level = 0;
    if (*rest) {
        char *end = NULL;
        level = strtol(rest, &end, 10);
        if (end == rest || *end || level < 0 || level > 3) {
            printf("{\"error\":\"sound <name> [level 0-3]\",\"cmd\":\"sound\"}\n");
            return;
        }
    }
    const int s = sound_log_sound_find(name);
    if (s <= SOUND_NONE || s == SOUND_TEST || s == SOUND_TEST_TYPES) {
        printf("{\"error\":\"unknown sound (\\\"sound list\\\" names them; \\\"beep\\\" plays the test)\",\"cmd\":\"sound\"}\n");
        return;
    }
    const uint32_t n = buzzer_tone_levels((sound_t)s);
    const uint32_t lv = (uint32_t)level < n ? (uint32_t)level : (n ? n - 1u : 0u);
    const int rc = alerts_audition((sound_t)s, lv);
    printf("{\"ok\":\"sound\",\"name\":\"%s\",\"level\":%u,\"played\":%d,\"volume\":%d,\"db\":%d,\"note\":\"%s\"}\n",
           sound_log_sound_name(s), (unsigned)lv, rc == 0, s_volume, buzzer_tone_db((sound_t)s, lv, s_volume),
           rc == -1 ? "refused: a sound is playing (an alert, or one asked for)"
           : rc != 0 ? "the buzzer task is not running"
           : alerts_buzzer_gpio() < 0 ? "no buzzer configured (device.buzzer_gpio)"
           : alerts_dev_silent() ? "DEV-SILENT build: logged (sound: lines), the buzzer is never driven"
           : !strcmp(alerts_buzzer_drive(), "on-off") ? "active buzzer: its rhythm at its one loudness"
           : "one pass, also when muted");
}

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
#if !DASHPAL_DEV_SILENT
    if (s_buzzer_gpio >= 0) {
        if (s_drive == DRIVE_TONES) {
            /* stop the square wave and hand the pin back to the GPIO matrix as a plain output */
            ledc_stop(BZ_MODE, BZ_CHANNEL, 0);
            gpio_set_level(s_buzzer_gpio, !s_buzzer_on_level);
            gpio_set_direction(s_buzzer_gpio, GPIO_MODE_OUTPUT);
        }
        gpio_set_level(s_buzzer_gpio, !s_buzzer_on_level);
        gpio_hold_en(s_buzzer_gpio);
    }
#endif
    status_led_prepare_sleep();
    gpio_deep_sleep_hold_en();
}
