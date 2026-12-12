/* DashPal 4.0 firmware for the Seeed XIAO ESP32-S3 (docs/rewrite/ARCHITECTURE.md).
 *
 * The vision board (Grove Vision AI V2, HX6538, called WE2) has the camera and every vision model; it sends one FRAME per
 * processed camera frame over UART (dp_link v1, docs/LINK_PROTOCOL.md). The XIAO runs:
 *   link task (app_link.c, core 1): UART RX -> dp_link decoder -> HELLO / FRAME / HEALTH / VIEW / LOG / ACK; CONTROL with
 *     ACK and retry; capture time mapped to XIAO uptime (smallest-delay filter); liveness (1 s without a FRAME = camera
 *     stall, 5 s = WE2 RESETN pulse); the HX6538 overheat pause; the mount orientation in NVS; the aiming picture
 *     reassembled and relayed to the Bluetooth view with the AIM record of the same frame;
 *   engine task (this file, core 1): each FRAME through the engine (app_engine.h: dms_engine, the C twin of dms/, its
 *     1.5 MB state in PSRAM), then the outputs: buzzer and LED (every alert sound plays on the buzzer), the Bluetooth
 *     link to the RoadWise app (STATUS, EVENTs), the re-aim flag, the trip log, the console;
 *   Bluetooth (ble_gatt.c, core 0), the buzzer / LED / button task (alerts.c, core 0), the USB console (serial_io.c).
 * The tracking gate (track_gate.h) decides whether the engine watches the driver at all: not while a pairing window is open
 * on purpose or a phone is being set up, not while a connected phone says no drive is active; with no phone answer (none
 * connected, BLE off, a drive phone gone quiet) while the vision board sees the scene move (or always, without its motion
 * level).  Standing by, the engine gets no FRAMEs (its clock ticks, paused), nothing sounds and no event goes to the phone.
 * The STATUS states that are not about the driver come from the platform: 0 booting (no HELLO yet), 5 paused (overheat,
 * aiming stream, standing by), 6 camera error (the WE2 silent, reporting a camera error, or speaking another link version); the engine
 * decides 1-4. Board setup and wiring: ../README.md. Nothing here has run on the assembled device. */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "aim_flag.h"
#include "alert_sounds.h"
#include "alerts.h"
#include "app_config.h"
#include "app_engine.h"
#include "app_link.h"
#include "app_settings.h"
#include "ble_gatt.h"
#include "bootloader_random.h"
#include "engine_clock.h"
#include "esp_attr.h"
#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_random.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "led_pattern.h"
#include "nvs_flash.h"
#include "pair_tick.h"
#include "power.h"
#include "serial_io.h"
#include "status_log.h"
#include "storage.h"
#include "track_gate.h"
#include "trip_log.h"
#include "we2_link.h"

/* the tracking gate reads the scene-motion bits of the FRAME's flags with its own copy of them */
static_assert(TRACK_FF_MOTION_SHIFT == DP_FF_MOTION_SHIFT && TRACK_FF_MOTION_MASK == DP_FF_MOTION_MASK &&
                  TRACK_FF_MOTION_OK == DP_FF_MOTION_OK, "track_gate.h's motion bits are dp_link.h's");

static const char *TAG = "dms";
#define FIRMWARE_VERSION "dms-core 4.0.0 (XIAO ESP32-S3 platform: vision on the Grove Vision AI V2 over dp_link v1 at 921600 baud; passive buzzer 2.0-4.0 kHz, Bluetooth link to the RoadWise app, on-board flash)"

EXT_RAM_BSS_ATTR static app_settings_t s_settings;
static bool s_muted = false;
static alert_sounds_t s_alert_sounds;   /* device.alert_sounds: the rhythm per alert (alert_sounds.h) */
static uint32_t s_boot_id = 1;          /* random, non-zero, every boot: the Bluetooth link's event key (boot_id, seq) */
EXT_RAM_BSS_ATTR static ble_live_t s_live;   /* STATUS "live": a blink in the last 60 s (ble_link.h) */
/* The camera's re-aim flag and its severity (aim_flag.h, STATUS bit 7 and aim_level): kept in NVS across power cycles as one
 * byte (aim_flag_stored), about the camera, not the driver */
#define AIM_NVS_NS "dms_aim"
#define AIM_NVS_KEY "need"
static aim_flag_t s_aim;

/* The tracking gate (track_gate.h): engine task only */
EXT_RAM_BSS_ATTR static track_gate_t s_track;
static bool s_tracking = true;   /* its last decision (the status line, finish_output) */
static uint8_t s_track_pending;  /* a restart's action not yet done: 1 a new trip, 2 recalibrate (at the next output) */
/* Test mode (five presses of the button, PROD_SPEC section 7): the dashcam monitors whatever the pairing window, the phones'
 * drive state, the phone's speed or the scene's motion say, and every calibration plays the test sweep; in RAM only, so it
 * lasts until the dashcam is turned off (deep sleep and every restart start from scratch).  Engine task only. */
static bool s_test_mode;

static void aim_flag_load(void)
{
    uint8_t v = 0;
    nvs_handle_t h;
    if (nvs_open(AIM_NVS_NS, NVS_READONLY, &h) == ESP_OK) {
        if (nvs_get_u8(h, AIM_NVS_KEY, &v) != ESP_OK) v = 0;
        nvs_close(h);
    }
    aim_flag_init(&s_aim, v);
    if (s_aim.needed) ESP_LOGW(TAG, "the camera needs re-aiming, level %u (kept from an earlier drive)", (unsigned)s_aim.level);
}

/* the flag or its level changed (the engine task, on a change only: a few times a drive at most) */
static void aim_flag_store(void)
{
    nvs_handle_t h;
    if (nvs_open(AIM_NVS_NS, NVS_READWRITE, &h) != ESP_OK) return;
    if (nvs_set_u8(h, AIM_NVS_KEY, aim_flag_stored(&s_aim)) == ESP_OK) nvs_commit(h);
    nvs_close(h);
    if (s_aim.needed) ESP_LOGW(TAG, "the camera needs re-aiming, level %u", (unsigned)s_aim.level);
    else ESP_LOGI(TAG, "the camera's re-aim flag cleared");
}

static void log_heap(const char *when)
{
    ESP_LOGI(TAG, "[%s] free internal %u (largest %u, lowest so far %u), free PSRAM %u", when,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

static double now_s(void) { return (double)esp_timer_get_time() * 1e-6; }

/* ---------------------------------------------------------------- sounds */
/* Every buzzer sound change goes through here.  Every engine alert sound and chime plays on the buzzer; nothing goes to a
 * phone.  The Bluetooth link sees the continuous sound first (STATUS).  monitored = 0 (monitoring paused, booting): the
 * link hears of no sound.  code: the continuous sound's alert sound code (ble_link.h BLE_SOUND_*). */
static void app_sound_set(sound_t cont, uint8_t code, const sound_t *once, int n_once, bool monitored)
{
    if (cont == SOUND_NONE) alerts_set_continuous(SOUND_NONE);   /* an ending sound stops on the buzzer first */
    ble_gatt_on_sound(monitored && cont != SOUND_NONE ? code : 0);
    for (int i = 0; i < n_once; ++i) alerts_play_engine_once(once[i]);
    alerts_set_continuous(cont);
}

static void app_sound_off(void) { app_sound_set(SOUND_NONE, 0, nullptr, 0, false); }

/* STATUS temp_c: the HX6538 temperature from the vision board's HEALTH (0 until one arrives, when it cannot read it, or
 * when the last HEALTH is more than WE2_TEMP_FRESH_US old) */
static int8_t we2_temp_c(const we2_link_status_t *st)
{
    return st->health_valid && st->health_age_us < WE2_TEMP_FRESH_US && st->health.temp_c != -128 ? st->health.temp_c : 0;
}
/* STATUS fps_x10: the vision board's processed frames per second x 10 (HEALTH), capped at 255; 0 when the last HEALTH is
 * more than WE2_HEALTH_FRESH_US old (a silent board processes nothing) */
static uint8_t we2_fps_x10(const we2_link_status_t *st)
{
    if (!st->health_valid || st->health_age_us >= WE2_HEALTH_FRESH_US) return 0;
    return (uint8_t)(st->health.fps_x10 > 255 ? 255 : st->health.fps_x10);
}

/* the Bluetooth link's view of the dashcam (STATUS state, docs/BLE_PROTOCOL.md 3.1) when the engine gives no output: at
 * boot the kept re-aim flag (bit 7) still goes out, so a phone never reads it cleared */
static void ble_state_paused(uint8_t state)
{
    we2_link_status_t st;
    app_link_status(&st);
    if (s_aim.needed) ble_gatt_set_aim_level(s_aim.level);   /* before the flag: one STATUS */
    ble_gatt_set_device(state, s_aim.needed ? BLE_SF_REAIM : 0, we2_fps_x10(&st), we2_temp_c(&st));
}

/* an engine event for events.jsonl's "unix" and the phone: its wall time once a phone has sent the time */
static double event_unix(const dms_event_t *e)
{
    int64_t ms;
    return ble_gatt_epoch_ms((uint32_t)(uint64_t)llround(e->t * 1000.0), &ms) ? (double)ms * 1e-3 : -1.0;
}

static void ble_event(const dms_event_t *e)
{
    const ble_event_rec_t r = ble_link_make_event(e->type, e->tier, e->audible, e->detail, e->t, e->t_start, e->value);
    ble_gatt_on_event(&r);
}

/* summary.json: the trip's event counts (app_engine_summary), every APP_SUMMARY_S and at sleep */
static void write_summary(double t)
{
    EXT_RAM_BSS_ATTR static dms_summary_t sum;
    app_engine_summary(t, &sum);
    trip_log_summary(&sum, &s_settings.engine);
}

/* ---------------------------------------------------------------- the platform's STATUS state */
/* 0 booting until the WE2 has said hello (or sent a FRAME), unless the liveness rule already had to reset it (then 6);
 * 6 camera error while the WE2 is silent (stall; while paused only after 3 s without even a HEALTH, so a pause is not a
 * stall), reports a camera-path error, has lost its temperature while overheated, or speaks another link version: a
 * fault of the vision board comes before a pause, so a board that dies while paused for heat is not shown as paused;
 * 5 paused while the HX6538 is too hot, the aiming stream is on (frames still flow for the AIM, the engine pauses) or the
 * tracking gate stands by (standby: no drive, a pairing window, a still scene);
 * otherwise the engine's state (1 no face, 2 calibrating, 3 monitoring, 4 limited; 6 if the engine itself sees a stall). */
static uint8_t platform_state(const we2_link_status_t *st, bool view_on, bool standby, const app_engine_out_t *eo)
{
    if (!st->hello_seen) return st->n.resets ? BLE_STATE_CAMERA_ERROR : BLE_STATE_BOOTING;
    if (st->stall || st->camera_err || st->mismatch) return BLE_STATE_CAMERA_ERROR;
    if (st->overheated || view_on || standby) return BLE_STATE_PAUSED;
    if (!eo->camera_ok) return BLE_STATE_CAMERA_ERROR;
    return eo->state <= (uint8_t)BLE_STATE_CAMERA_ERROR ? eo->state : (uint8_t)BLE_STATE_CAMERA_ERROR;
}

/* ---------------------------------------------------------------- turning off (the button's 3-s hold, the "sleep" command) */
/* Events from the XIAO itself to the phone (docs/BLE_PROTOCOL.md section 4, after the engine's ids): tier 0, never scored.
 * value: POWER_OFF 1 = the button, 2 = the "sleep" command; POWER_OFF_REFUSED = the phone's speed in km/h. */
#define EV_POWER_OFF 33
#define EV_POWER_OFF_REFUSED 34
enum { OFF_BY_BUTTON = 1, OFF_BY_CONSOLE = 2 };
static volatile bool s_engine_running = false;   /* the engine task runs (else a halted boot: nothing to end) */

static void xiao_event(int ev, double t, double value)
{
    const ble_event_rec_t r = ble_link_make_event(ev, 0, 0, nullptr, t, t, value);
    ble_gatt_on_event(&r);
}

/* Off = the XIAO's deep sleep with the vision board paused (its camera stopped, its pipeline idle).  The vision board is
 * not held in reset: in reset it pulls the D1 button's line low (button_seq.h), and the button could then not turn the
 * dashcam on.  Either button wakes it: the XIAO starts from scratch and the vision board runs again.  Does not return.
 * The button's turn-off had its cue at the 3-s mark (handle_buttons: LED dark, SOUND_POWER_OFF): the LED stays dark and
 * the sound is not played again; the "sleep" command gets the cue here (the LED's 800-ms fade and the sound). */
static void turn_off(double t, int cause)
{
    ESP_LOGW(TAG, "turning off (%s): trip end, vision board paused, deep sleep; a press of the button turns it on",
             cause == OFF_BY_BUTTON ? "button held 3 s" : "sleep command");
    const int64_t t0 = esp_timer_get_time();
    if (cause == OFF_BY_BUTTON) {
        alerts_set_led_button(LED_OFF_ARMED, t0 + 10000000LL);   /* dark to the end (deep sleep comes within ~5 s) */
    } else {
        alerts_set_led_button(LED_POWER_OFF, t0 + LED_POWER_OFF_MS * 1000LL);
        alerts_play_system_t(SOUND_POWER_OFF, SND_TRIG_POWER);   /* heard also when muted: the driver's own action */
    }
    xiao_event(EV_POWER_OFF, t, cause);
    if (s_engine_running) {
        EXT_RAM_BSS_ATTR static app_engine_out_t eo;
        app_engine_end_trip(t, &eo);
        write_summary(t);
        for (int i = 0; i < eo.out.n_events; ++i) {
            serial_io_print_event(&eo.out.events[i]);
            trip_log_event(&eo.out.events[i], event_unix(&eo.out.events[i]));
            ble_event(&eo.out.events[i]);
        }
    }
    app_sound_off();
    alerts_set_led(LED_SLEEP);
    app_link_pause(WE2_PAUSE_SLEEP, 1);   /* the vision board's camera stopped and its pipeline idle while off */
    vTaskDelay(pdMS_TO_TICKS(300));       /* the PAUSE (and its retries) and the events to a connected phone */
    while (alerts_system_sound_playing() && esp_timer_get_time() - t0 < APP_POWER_OFF_SOUND_WAIT_MS * 1000LL)
        vTaskDelay(pdMS_TO_TICKS(10));    /* the power-off sound to its end */
    ble_gatt_stop();                      /* Bluetooth off before deep sleep */
    storage_flush_all_blocking(3000);
    alerts_prepare_sleep();
    power_deep_sleep();                   /* does not return; a button wakes it */
}

/* the 3-s hold while a phone reports the car moving: not turned off; heard, and logged to the phone */
static void refuse_off(double t)
{
    double speed = NAN, local = NAN, live = 0.0;
    ble_gatt_context(&speed, &local, &live);
    ESP_LOGW(TAG, "button: turning off refused, a phone reports the car moving (%.0f km/h)", isfinite(speed) ? speed : -1.0);
    alerts_play_system_t(SOUND_REFUSED, SND_TRIG_BUTTON);
    xiao_event(EV_POWER_OFF_REFUSED, t, isfinite(speed) ? speed : 0.0);
}

/* The button's gestures (alerts.h button_event_t), from the engine task, or from a halted boot's loop (no engine). */
/* Test mode on (the button's five presses, the console's "test"): monitoring always, until the dashcam is turned off. */
static void enter_test_mode(const char *by)
{
    ESP_LOGW(TAG, "%s -> test mode%s: monitoring always (no pairing, drive, phone speed or motion "
                  "gate) until the dashcam is turned off; every calibration plays the test sweep",
             by, s_test_mode ? " (already on)" : "");
    s_test_mode = true;
    track_gate_set_test(&s_track, 1);
    alert_sounds_set_test_mode(&s_alert_sounds, 1);
    alerts_play_system_t(SOUND_TEST_MODE, SND_TRIG_BUTTON);
}

static void handle_buttons(double t)
{
    static bool off_refused = false;   /* this hold was refused at its 3-s mark: its release does nothing */
    for (button_event_t b = alerts_button_poll(); b != BUTTON_NONE; b = alerts_button_poll()) {
        switch (b) {
        case BUTTON_SINGLE:
            if (ble_gatt_window_open()) {
                int src = 0, hold = 0;
                uint32_t gen = 0;
                ble_gatt_pairing(&src, &gen, &hold);
                ESP_LOGI(TAG, "button: single press -> Bluetooth pairing window closed%s",
                         hold ? " (the phone being set up keeps it until its setup ends)" : "");
                ble_gatt_end_window();
                alerts_play_system_t(SOUND_PAIR_EXIT, SND_TRIG_BUTTON);
            } else {
                ESP_LOGI(TAG, "button: single press (no pairing window open: nothing to do)");
            }
            break;
        case BUTTON_PAIR:
            if (ble_gatt_running()) {
                ESP_LOGI(TAG, "button: double press -> Bluetooth pairing window open for 120 s");
                ble_gatt_open_window();
                alerts_play_system_t(SOUND_PAIR_OPEN, SND_TRIG_BUTTON);
            } else {
                ESP_LOGW(TAG, "button: double press, but Bluetooth is not running (device.ble 0 or failed): no pairing window");
                alerts_play_system_t(SOUND_REFUSED, SND_TRIG_BUTTON);
            }
            break;
        case BUTTON_TEST:   /* five presses or more: test mode until turned off */
            enter_test_mode("button: five presses");
            break;
        case BUTTON_OFF_ARMED:   /* the 3-s mark, still held: the turn-off cue now (LED dark, the power-off sound) */
            off_refused = ble_gatt_moving() != 0;
            if (off_refused) {
                refuse_off(t);   /* the LED unchanged; the release does nothing */
            } else {
                ESP_LOGI(TAG, "button: held 3 s -> LED dark, power-off sound; release to turn off (hold on to 10 s to "
                              "forget every phone instead)");
                alerts_set_led_button(LED_OFF_ARMED, esp_timer_get_time() + 8000000LL);   /* until the 10-s mark at most */
                alerts_play_system_t(SOUND_POWER_OFF, SND_TRIG_POWER);
            }
            break;
        case BUTTON_OFF:   /* released between 3 and 10 s */
            if (off_refused) {
                off_refused = false;
                break;
            }
            if (ble_gatt_moving()) {   /* the car started moving during the hold */
                alerts_set_led_button(LED_MODE_COUNT, 0);   /* the LED back to normal */
                refuse_off(t);
                break;
            }
            turn_off(t, OFF_BY_BUTTON);   /* no second sound: the cue was at the mark */
            break;
        case BUTTON_WIPE:
            alerts_set_led_button(LED_MODE_COUNT, 0);
            off_refused = false;
            if (ble_gatt_running()) {
                ESP_LOGW(TAG, "button: held 10 s -> every phone forgotten, pairing window open (10 minutes: no phone is paired)");
                ble_gatt_wipe_and_open();
                alerts_play_system_t(SOUND_FORGET, SND_TRIG_BUTTON);
            } else {
                ESP_LOGW(TAG, "button: held 10 s, but Bluetooth is not running: no phone forgotten");
                alerts_play_system_t(SOUND_REFUSED, SND_TRIG_BUTTON);
            }
            break;
        default: break;
        }
    }
}

/* The pairing window's tick (pair_tick.h): SOUND_PAIR_TICK every 3 s while a window somebody opened on purpose is open
 * (not the power-on window of a dashcam with no phone, not while a phone is being set up, never over another sound). */
static void pairing_tick(void)
{
    static pair_tick_t tick;   /* zeroed: no window seen yet */
    int src = 0, hold = 0;
    uint32_t gen = 0;
    const int open = ble_gatt_pairing(&src, &gen, &hold);
    const int busy = open ? (alerts_sound_busy() ? 1 : 0) : 0;
    if (pair_tick_update(&tick, (uint32_t)(esp_timer_get_time() / 1000), open, src, gen, hold, busy))
        alerts_play_system_t(SOUND_PAIR_TICK, SND_TRIG_PAIRING);
}

static void halt_poll(void)
{
    handle_buttons(now_s());
    pairing_tick();
}

static const char *const LED_TXT[LED_MODE_COUNT] = {
    "slow blink, medium = starting up (waiting for the vision board)", "solid dim = no face",
    "solid dim = calibrating (look at the road ahead)", "solid dim = monitoring",
    "solid dim = monitoring limited (camera placement)", "three flashes every 3 s = vision board overheated, paused",
    "bright fast blink = alert", "off = sleep",
    "two bright flashes every 2 s = error: the vision board is silent or reports a camera error (see the log)",
    "bright flicker = identify (Bluetooth)", "fading dim / bright = Bluetooth pairing window open",
    "dash-dot every 1 s = camera picture going to the phone (aiming)", "four bright blinks = a phone paired or connected",
    "dark = button held 3 s, release to turn off", "fading out = turning off"};

static led_mode_t led_for(uint8_t state, const we2_link_status_t *st)
{
    switch (state) {
    case BLE_STATE_BOOTING: return LED_BOOT;
    case BLE_STATE_NO_FACE: return LED_NO_FACE;
    case BLE_STATE_CALIBRATING: return LED_CALIBRATING;
    case BLE_STATE_LIMITED: return LED_LIMITED;
    case BLE_STATE_PAUSED: return st->overheated ? LED_OVERHEAT : LED_MONITORING;   /* the aiming stream shows its own dash-dot */
    case BLE_STATE_CAMERA_ERROR: return LED_ERROR;
    default: return LED_MONITORING;
    }
}

static const char *const STATE_TXT[] = {"booting", "no face", "calibrating", "monitoring", "limited", "paused", "camera error"};

/* ---------------------------------------------------------------- the engine task's state */
typedef struct {
    uint8_t state, prev_state;
    led_mode_t prev_led;
    int prev_sound;
    uint8_t prev_overheated, prev_mismatch, prev_stall, prev_temp_lost, prev_reset_held;
    uint32_t prev_overflows, prev_events_lost;   /* the engine's diagnostics as last logged */
    double status_t, summary_t;
    uint32_t frames_window;
    bool live;
} engine_state_t;

static engine_state_t s_es;
EXT_RAM_BSS_ATTR static app_engine_out_t s_eo;   /* the last output (the "status" command) */

/* the tracking gate as JSON (no braces around it): "track":{"on","why","motion":{"cap","level","frac_x100"}} */
static void track_json(char *buf, size_t cap, const we2_link_status_t *st)
{
    const uint32_t now_ms = (uint32_t)(esp_timer_get_time() / 1000);
    int n = 0;
    const int frac = track_gate_frac_x100(&s_track, now_ms, &n);
    const int mcap = st->n.hellos && (st->hello.caps & DP_CAP_MOTION) ? 1 : 0;
    snprintf(buf, cap, "\"track\":{\"on\":%d,\"why\":\"%s\",\"motion\":{\"cap\":%d,\"level\":%d,\"frac_x100\":%d}}",
             s_tracking ? 1 : 0, track_gate_why_name(s_track.why), mcap, (int)s_track.level, frac);
}

static void print_status(double t)
{
    we2_link_status_t st;
    app_link_status(&st);
    char track[128];
    track_json(track, sizeof track, &st);
    printf("{\"status\":{\"state\":%u,\"state_txt\":\"%s\",\"calibrated\":%d,\"live\":%d,\"reaim\":%d,\"aim_level\":%u,\"muted\":%d,\"t\":%.2f,"
           "\"engine\":\"%s\",\"we2\":{\"hello\":%d,\"stall\":%d,\"camera_err\":%d,\"mismatch\":%d,\"overheated\":%d,\"temp_c\":%d,"
           "\"fps\":%.1f,\"frames\":%" PRIu32 ",\"resets\":%" PRIu32 "},\"ble\":\"%s\",%s}}\n",
           s_es.state, STATE_TXT[s_es.state <= 6 ? s_es.state : 6], s_eo.out.calibrated ? 1 : 0, s_es.live ? 1 : 0, s_aim.needed ? 1 : 0,
           (unsigned)s_aim.level, s_muted ? 1 : 0, t, app_engine_name(), st.hello_seen, st.stall, st.camera_err, st.mismatch, st.overheated, we2_temp_c(&st),
           st.health_valid ? st.health.fps_x10 / 10.0 : 0.0, st.n.frames, st.n.resets, ble_gatt_state(), track);
}

static void handle_commands(double t)
{
    for (;;) {
        serial_cmd_t cmd = serial_io_poll();
        if (cmd == CMD_NONE) break;
        switch (cmd) {
        case CMD_RESET: app_engine_new_trip(); ESP_LOGI(TAG, "new trip: calibration and all trip state cleared"); printf("{\"ok\":\"new trip\"}\n"); break;
        case CMD_CALIB: app_engine_recalibrate(t); ESP_LOGI(TAG, "recalibrating: look at the road ahead"); printf("{\"ok\":\"recalibrating\"}\n"); break;
        case CMD_TAG: printf("{\"ok\":\"tag\",\"tagged\":%d}\n", app_engine_tag_last_alert(t)); break;
        case CMD_MUTE: s_muted = true; alerts_set_muted(true); ble_gatt_set_muted(true); ESP_LOGI(TAG, "muted: alerts computed and logged, buzzer silent"); printf("{\"ok\":\"muted (shadow mode)\"}\n"); break;
        case CMD_UNMUTE: s_muted = false; alerts_set_muted(false); ble_gatt_set_muted(false); ESP_LOGI(TAG, "unmuted: the buzzer sounds alerts"); printf("{\"ok\":\"unmuted\"}\n"); break;
        case CMD_SLEEP: power_set_wake_timer(serial_io_take_sleep_s()); turn_off(t, OFF_BY_CONSOLE); break;
        case CMD_STATUS: print_status(t); break;
        case CMD_TEST: enter_test_mode("console: test"); printf("{\"ok\":\"test mode\"}\n"); break;
        case CMD_STATS: {
            storage_stats_t ss;
            storage_get_stats(&ss);
            we2_link_status_t st;
            app_link_status(&st);
            char ble[160];
            ble_gatt_stats_json(ble, sizeof ble);
            char track[128];
            track_json(track, sizeof track, &st);
            app_engine_stats_t es;
            app_engine_get_stats(&es);
            int btn_boot = 0, btn_ext = 0;   /* 1 = pressed now */
            alerts_button_levels(&btn_boot, &btn_ext);
            printf("{\"stats\":{\"heap_internal\":%u,\"heap_psram\":%u,\"storage\":%d,\"trip\":%d,\"storage_kb\":%.0f,\"storage_free_kb\":%.0f,"
                   "\"storage_low\":%d,\"log_dropped\":%u,\"files_deleted\":%u,\"buzzer_gpio\":%d,\"buzzer_drive\":\"%s\",\"buzzer_volume\":%d,\"dev_silent\":%d,\"muted\":%d,"
                   "\"temp_xiao\":%.1f,\"temp_we2\":%d,\"we2_frames\":%" PRIu32 ",\"engine_queue_dropped\":%" PRIu32 ",\"engine\":\"%s\","
                   "\"engine_frames\":%" PRIu32 ",\"engine_dropped\":%" PRIu32 ",\"engine_overflows\":%" PRIu32 ",\"engine_events_lost\":%" PRIu32 ","
                   "\"engine_state_bytes\":%" PRIu32 ",\"reset\":\"%s\",\"wake\":\"%s\",\"button\":{\"d1\":%d,\"boot\":%d},\"ble\":{%s},%s}}\n",
                   (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                   ss.mounted, ss.trip_index, (double)ss.total_bytes / 1024.0, (double)ss.free_bytes / 1024.0, ss.low_space,
                   (unsigned)ss.dropped_bytes, (unsigned)ss.files_deleted, alerts_buzzer_gpio(), alerts_buzzer_drive(), alerts_volume(), alerts_dev_silent() ? 1 : 0,
                   s_muted ? 1 : 0, power_temperature_c(), we2_temp_c(&st), st.n.frames, app_link_frames_dropped(), app_engine_name(), es.frames,
                   es.engine_dropped, es.overflows, es.engine_events_lost + es.events_truncated, es.state_bytes, power_reset_reason_str(),
                   power_wakeup_cause_str(), btn_ext, btn_boot, ble, track);
            break;
        }
        default: break;
        }
    }
}

/* ---------------------------------------------------------------- one engine output to every consumer */
/* got_frame: the output is a FRAME's (else a tick's). Every output reaches the buzzer, the LED and STATUS; events reach
 * the console and the trip log always, and the phone only from monitored output (not while paused or booting). */
static void finish_output(const app_engine_out_t *eo, bool got_frame, const dp_frame_t *f, double t)
{
    const dms_output_t &out = eo->out;
    const dms_config_t *cfg = &s_settings.engine;
    we2_link_status_t st;
    app_link_status(&st);
    const bool view_on = ble_gatt_view_on();
    const uint8_t state = platform_state(&st, view_on, !s_tracking, eo);
    /* monitoring: the WE2 is up, nothing pauses the engine and the tracking gate is on: the buzzer's alerts, the phone's
     * events, the LIVE bit, the tracked-face clock and the aim watch */
    const bool monitoring = st.hello_seen && !st.overheated && !view_on && s_tracking;
    /* the aim watch's edges count only while the camera path works: a model or NPU fault is not a camera to re-aim */
    const bool aim_watched = monitoring && !st.camera_err && !st.mismatch && !st.stall;

    /* buzzer + LED: every alert sound on the buzzer, the Bluetooth link told of the continuous one (app_sound_set) */
    if (!monitoring) {
        app_sound_off();   /* nothing is monitored (booting, a hot vision board, the aiming stream, standing by): silent */
    } else {
        sound_t cont, once[ALERT_SOUNDS_MAX_ONCE];
        const int n_once = alert_sounds_select(&s_alert_sounds, &out, cfg->alerts.warning_beeps_s, &cont, once);
        app_sound_set(cont, (uint8_t)alert_sounds_phone_cont(&s_alert_sounds, &out), once, n_once, monitoring);
    }
    const led_mode_t led = led_for(state, &st);
    alerts_set_led(led);

    /* the camera's re-aim flag: the aim watch's edges on monitored output, cleared once an aiming stream stopped; that stop
     * also recalibrates (the camera may have moved), here in the engine's own task.  Its level follows the engine's
     * aim_level while the watch stays raised. */
    const int view_ended = ble_gatt_take_view_ended();
    if (view_ended) {
        app_engine_recalibrate(t);
        track_gate_note_recal(&s_track);   /* a standby that saw it needs no second recalibration when tracking resumes */
        ESP_LOGI(TAG, "the camera view stopped: recalibrating, look at the road ahead");
        printf("{\"ok\":\"recalibrating\"}\n");
    }
    if (aim_flag_update(&s_aim, aim_watched ? out.aim_state : -1, aim_watched ? eo->aim_level : -1, view_ended)) aim_flag_store();

    /* STATUS for the phone: state, detection ready, a live face (a blink in the last 60 s), re-aim; HX6538 fps and temperature */
    if (got_frame) s_es.live = monitoring && ble_live_update(&s_live, t, (f->flags & DP_FF_FACE) ? out.eyes_closed : -1);
    else if (state == BLE_STATE_CAMERA_ERROR) s_es.live = monitoring && ble_live_update(&s_live, t, -1);   /* no face: a closure in progress is dropped */
    if (s_aim.needed) ble_gatt_set_aim_level(s_aim.level);   /* STATUS aim_level, before the flag: a raise sends one STATUS */
    ble_gatt_set_device(state, (uint8_t)((out.calibrated ? BLE_SF_CALIBRATED : 0) | (s_es.live ? BLE_SF_LIVE : 0) | (s_aim.needed ? BLE_SF_REAIM : 0)),
                        we2_fps_x10(&st), we2_temp_c(&st));
    {   /* a tracked face's time: the boot pairing window closes once a driver has been watched for 5 minutes (ble_link.h) */
        static double face_prev_t = -1.0;
        if (got_frame) {
            const double dt = face_prev_t >= 0.0 ? t - face_prev_t : 0.0;
            face_prev_t = t;
            if (monitoring && (f->flags & DP_FF_FACE) && state != BLE_STATE_NO_FACE && dt > 0.0 && dt < 1.0)
                ble_gatt_note_face((uint32_t)(dt * 1000.0 + 0.5));
        }
    }
    /* the aiming picture's gate: the vision board delivers frames (the stream itself is relayed by the link task) */
    ble_gatt_view_device(st.hello_seen && !st.stall && !st.camera_err && !st.mismatch && !st.overheated ? 1 : 0, 0);

    /* state changes, in words */
    if (state != s_es.prev_state) {
        ESP_LOGI(TAG, "state: %s -> %s", STATE_TXT[s_es.prev_state <= 6 ? s_es.prev_state : 6], STATE_TXT[state <= 6 ? state : 6]);
        s_es.prev_state = state;
    }
    if (st.overheated != s_es.prev_overheated) {
        if (st.overheated) ESP_LOGW(TAG, "vision board at %d C: paused until it cools below %.0f C", we2_temp_c(&st), s_settings.device.overheat_clear_c);
        else ESP_LOGI(TAG, "vision board cooled to %d C: running again", we2_temp_c(&st));
        s_es.prev_overheated = st.overheated;
    }
    if (st.mismatch != s_es.prev_mismatch) {
        if (st.mismatch) ESP_LOGE(TAG, "link version mismatch with the vision board: camera error, no reset pulses (update one board)");
        s_es.prev_mismatch = st.mismatch;
    }
    if (st.stall != s_es.prev_stall) {
        if (st.stall) ESP_LOGW(TAG, "camera stall: no FRAME from the vision board for 1 s (RESETN pulse at 5 s)");
        else ESP_LOGI(TAG, "frames from the vision board again");
        s_es.prev_stall = st.stall;
    }
    if (st.reset_held != s_es.prev_reset_held) {
        if (st.reset_held) ESP_LOGW(TAG, "the vision board reports a camera error: no RESETN pulses, it retries its camera itself");
        s_es.prev_reset_held = st.reset_held;
    }
    if (st.temp_lost != s_es.prev_temp_lost) {
        if (st.temp_lost) ESP_LOGE(TAG, "the vision board cannot read its temperature after an overheat: camera error, kept paused");
        s_es.prev_temp_lost = st.temp_lost;
    }
    {   /* the engine's ring overflows and lost events (0 in every test; frames faster than 30 fps or a flood of calls) */
        app_engine_stats_t es;
        app_engine_get_stats(&es);
        const uint32_t lost = es.engine_events_lost + es.events_truncated;
        if (es.overflows != s_es.prev_overflows || lost != s_es.prev_events_lost) {
            ESP_LOGW(TAG, "engine: %" PRIu32 " ring overflows, %" PRIu32 " events lost since boot", es.overflows, lost);
            s_es.prev_overflows = es.overflows;
            s_es.prev_events_lost = lost;
        }
    }
    if (led != s_es.prev_led) {
        ESP_LOGI(TAG, "LED: %s", LED_TXT[led]);
        s_es.prev_led = led;
    }
    if (out.sound != s_es.prev_sound) {
        if (out.sound == DMS_SOUND_NONE) ESP_LOGI(TAG, "buzzer: %s alert stopped", DMS_SOUND_NAMES[(unsigned)s_es.prev_sound < (unsigned)DMS_SOUND_COUNT ? s_es.prev_sound : 0]);
        else ESP_LOGW(TAG, "buzzer: %s alert sounding%s", DMS_SOUND_NAMES[(unsigned)out.sound < (unsigned)DMS_SOUND_COUNT ? out.sound : 0], s_muted ? " (muted: silent)" : "");
        s_es.prev_sound = out.sound;
    }

    for (int i = 0; i < out.n_events; ++i) {
        const dms_event_t *e = &out.events[i];
        const bool known = e->type >= 0 && e->type < DMS_EVENT_COUNT;
        ESP_LOGI(TAG, "event %s: tier %d%s", known ? DMS_EVENT_NAMES[e->type] : "?", e->tier, e->audible ? ", audible" : "");
        serial_io_print_event(e);
        trip_log_event(e, event_unix(e));
        if (monitoring) ble_event(e);   /* the phone: monitored output only */
    }

    s_es.state = state;
    if (got_frame) s_es.frames_window++;
    if (t - s_es.summary_t >= APP_SUMMARY_S) {   /* summary.json once a minute: a power cut loses at most a minute of counts */
        write_summary(t);
        s_es.summary_t = t;
    }
    if (t - s_es.status_t >= APP_STATUS_LOG_S) {   /* one line every APP_STATUS_LOG_S for a person at the terminal */
        ESP_LOGI(TAG, "status: up %.0f s | %s | %" PRIu32 " frames in %.0f s | vision board %s, %.1f fps, %d C, %" PRIu32 " frames, %" PRIu32
                      " resets | link rx %" PRIu32 " packets, %" PRIu32 " CRC errors | Bluetooth %s | free RAM %u KB internal, %u KB PSRAM",
                 t, STATE_TXT[state <= 6 ? state : 6], s_es.frames_window, s_es.status_t > 0 ? t - s_es.status_t : 0.0,
                 st.hello_seen ? "up" : "not heard", st.health_valid ? st.health.fps_x10 / 10.0 : 0.0, we2_temp_c(&st), st.n.frames, st.n.resets,
                 st.rx.packets, st.rx.err_crc, ble_gatt_state(), (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
                 (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
        s_es.status_t = t;
        s_es.frames_window = 0;
    }
}

/* ---------------------------------------------------------------- per-frame debug line ("dbg frames on", serial_io.h) */
/* One JSON line per FRAME (rate-limited): the engine time, the FRAME's id, capture time and age at the engine, flags, gaze,
 * lids, head angles, presence and detector score, the vision board's own time for the frame (proc_ms) and its last
 * HEALTH stage times, the engine step's time on the XIAO, the sound and the queue drops. */
static void frame_dbg_line(const app_frame_t *af, const we2_link_status_t *st, double t, uint32_t eng_us)
{
    static char buf[480];
    const dp_frame_t *f = &af->f;
    if (!serial_io_frame_dbg_due()) return;
    const dp_health_t *h = &st->health;
    const int n = snprintf(buf, sizeof buf,
        "{\"fdbg\":{\"t\":%.3f,\"id\":%" PRIu32 ",\"t_cap_us\":%" PRIu64 ",\"age_ms\":%" PRId64 ",\"flags\":\"0x%04x\","
        "\"gaze\":[%.4f,%.4f,%.4f],\"lid\":[%.3f,%.3f],\"ypr\":[%.1f,%.1f,%.1f],\"pres\":%.2f,\"det\":%.2f,\"iod_px\":%.1f,"
        "\"proc_ms\":%u,\"we2_ms\":{\"det\":%.1f,\"lm\":%.1f,\"gaze\":%.1f,\"fps\":%.1f},\"eng_us\":%" PRIu32 ",\"dropped\":%u,"
        "\"sound\":%d,\"q_dropped\":%" PRIu32 ",\"crc\":%" PRIu32 "}}\n",
        t, f->frame_id, f->t_cap_us, (esp_timer_get_time() - af->t_us) / 1000, (unsigned)f->flags, (double)f->gaze[0], (double)f->gaze[1],
        (double)f->gaze[2], (double)f->lid[0], (double)f->lid[1], (double)f->head_ypr_deg[0], (double)f->head_ypr_deg[1],
        (double)f->head_ypr_deg[2], (double)f->presence, (double)f->det_score, (double)f->iod_px, (unsigned)f->proc_ms,
        st->health_valid ? h->t_det_x10 / 10.0 : 0.0, st->health_valid ? h->t_lm_x10 / 10.0 : 0.0,
        st->health_valid ? h->t_gaze_x10 / 10.0 : 0.0, st->health_valid ? h->fps_x10 / 10.0 : 0.0, eng_us, (unsigned)s_eo.dropped,
        (int)s_eo.out.sound, app_link_frames_dropped(), st->rx.err_crc);
    if (n > 0) serial_io_write_raw(buf, (size_t)n < sizeof buf ? (size_t)n : sizeof buf - 1);
}

/* ---------------------------------------------------------------- the tracking gate */
static void track_init(void)
{
    track_cfg_t c;
    track_cfg_defaults(&c);
    const app_track_t *k = &s_settings.track;
    c.motion_min_level = k->motion_min_level;
    c.motion_on_frac = k->motion_on_frac;
    c.motion_window_ms = (uint32_t)(k->motion_window_s * 1000.0 + 0.5);
    c.motion_hold_ms = (uint32_t)(k->motion_hold_s * 1000.0 + 0.5);
    c.new_trip_idle_ms = (uint32_t)(k->new_trip_idle_s * 1000.0 + 0.5);
    track_gate_init(&s_track, &c);
    track_gate_set_test(&s_track, s_test_mode ? 1 : 0);
}

/* One decision of the gate (every loop of the engine task): pairing (a window opened on purpose, or a phone being set
 * up), the phones' drive state, the vision board's motion capability.  On a change the log gets one line, turning off
 * silences the buzzer at once, and turning on leaves its restart action for
 * the next engine output (track_restart). */
static void track_decide(const we2_link_status_t *st, uint32_t now_ms)
{
    int src = 0, hold = 0;
    uint32_t gen = 0;
    const int open = ble_gatt_pairing(&src, &gen, &hold);
    const int pairing = open && (src != BLE_WSRC_BOOT || hold);
    const int d = ble_gatt_drive_state();
    const int drive = d == BLE_DRIVE_ACTIVE ? TRACK_DRIVE_ACTIVE : d == BLE_DRIVE_IDLE ? TRACK_DRIVE_IDLE : TRACK_DRIVE_NONE;
    const int cap = st->n.hellos && (st->hello.caps & DP_CAP_MOTION) ? 1 : 0;
    track_step_t ts;
    track_gate_update(&s_track, now_ms, pairing, drive, cap, &ts);
    if (ts.changed) {
        s_tracking = ts.on != 0;
        if (ts.on) ESP_LOGI(TAG, "tracking: on (%s)%s", track_gate_why_name(ts.why),
                            ts.new_trip ? ", a new trip" : ts.recalibrate ? ", recalibrating after the pairing pause" : "");
        else ESP_LOGI(TAG, "tracking: standing by (%s)", track_gate_why_name(ts.why));
        if (!ts.on) app_sound_off();   /* at once: an alert sounding now stops on both outputs */
        s_track_pending = !ts.on ? 0 : ts.new_trip ? 1 : ts.recalibrate ? 2 : 0;
    }
}

/* a restart's action, before the engine's next output (engine time t) */
static void track_restart(double t)
{
    if (s_track_pending == 1) app_engine_new_trip();
    else if (s_track_pending == 2) app_engine_recalibrate(t);
    s_track_pending = 0;
}

/* ---------------------------------------------------------------- the engine task */
/* Each FRAME through the engine while the tracking gate is on; without one for APP_ENGINE_TICK_MS a tick (the engine's
 * stall clock and critical steps keep running; standing by, every output is a tick, paused).  Every FRAME that is not an
 * aiming frame is a motion sample, tracked or not. Console commands are served at least every APP_BACKEND_POLL_MS. */
static void engine_task(void *arg)
{
    (void)arg;
    engine_clock_t clk;
    engine_clock_init(&clk, now_s());
    esp_task_wdt_add(NULL);   /* the task watchdog: this loop runs at least every APP_BACKEND_POLL_MS */
    for (;;) {
        esp_task_wdt_reset();
        app_frame_t af;
        const bool got = app_link_take_frame(&af, APP_BACKEND_POLL_MS) != 0;
        const double now = now_s();
        app_link_service();   /* the link task's NVS write of a locked mount orientation */
        handle_commands(now);
        handle_buttons(now);  /* at least every APP_BACKEND_POLL_MS: the button's feedback stays prompt */
        pairing_tick();
        alerts_log_drain();   /* the sound log lines (sound_log.h), formatted here: never in the 100 Hz alerts task */
        we2_link_status_t st;
        app_link_status(&st);
        const uint32_t now_ms = (uint32_t)(esp_timer_get_time() / 1000);
        if (got && !(af.f.flags & DP_FF_AIM)) track_gate_sample(&s_track, now_ms, track_gate_level_of(af.f.flags));
        track_decide(&st, now_ms);
        app_engine_ctx_t ctx;
        ctx.speed_kmh = NAN;
        ctx.local_min = NAN;
        ctx.phone_live = 0.0;
        ble_gatt_context(&ctx.speed_kmh, &ctx.local_min, &ctx.phone_live);   /* optional input: NaN / 0 without a phone */
        if (s_test_mode) ctx.speed_kmh = NAN;   /* test mode: no speed source, the camera-only policy (no speed gate) */
        ctx.paused = st.overheated || ble_gatt_view_on() || !s_tracking;
        ctx.hello = st.hello_seen;   /* no mute in the context: shadow mode is read by app_engine_init (app_engine.h) */
        /* a vision board that reports a camera-path error (or speaks another link version) sends FRAMEs without a usable
         * front end (flags 0): they are not an absent driver. The engine is not stepped with them; its ticks then report a
         * camera stall after status.camera_stall_s (no face-lost rule, no aim watch), as for a silent board. */
        const bool fault = st.camera_err || st.mismatch;
        if (got && !fault && s_tracking) {
            /* capture time in XIAO uptime seconds (link_clock.h), never earlier than a tick's output (engine_clock.h) */
            const double t = engine_clock_frame(&clk, (double)af.t_us * 1e-6, now);
            track_restart(t);
            const int64_t t_eng0 = esp_timer_get_time();
            app_engine_frame(&af.f, t, &ctx, &s_eo);
            const uint32_t eng_us = (uint32_t)(esp_timer_get_time() - t_eng0);
            /* a FRAME dropped by the engine's time rule is finished at the engine's held time (the last accepted one,
             * s_eo.out.t), never at XIAO now: the next FRAME's mapped time is earlier than now, and the LIVE bit
             * (ble_live_update) and the tracked-face clock (note_face) must not see time run backwards */
            if (s_eo.dropped) engine_clock_dropped(&clk, s_eo.out.t);
            finish_output(&s_eo, true, &af.f, s_eo.dropped ? s_eo.out.t : t);
            frame_dbg_line(&af, &st, t, eng_us);   /* prints only when dbg frames is on and due (rate limit) */
        } else {
            double t;
            if (engine_clock_tick(&clk, now, APP_ENGINE_TICK_MS * 1e-3, &t)) {   /* on the FRAMEs' time base */
                track_restart(t);
                app_engine_tick(t, &ctx, &s_eo);
                finish_output(&s_eo, false, nullptr, t);
            }
        }
    }
}

/* ---------------------------------------------------------------- boot */
#define BOOT_STEPS 7

extern "C" void app_main(void)
{
    /* the boot id first, while nothing uses the RF or the ADC: the hardware RNG on the SAR ADC's noise */
    bootloader_random_enable();
    while (!s_boot_id || s_boot_id == 1) esp_fill_random(&s_boot_id, sizeof s_boot_id);
    bootloader_random_disable();
    status_log_init();   /* first: every later line is also kept for the "log" command */
    power_init();
    esp_chip_info_t info;
    esp_chip_info(&info);
    ESP_LOGI(TAG, "DashPal XIAO ESP32-S3, %s: %d cores, rev %d, reset %s, wake %s", FIRMWARE_VERSION, info.cores, info.revision,
             power_reset_reason_str(), power_wakeup_cause_str());
    log_heap("boot");

    status_log_boot_step(1, BOOT_STEPS, "USB console");
    if (serial_io_init() != 0) ESP_LOGW(TAG, "serial commands unavailable");

    status_log_boot_step(2, BOOT_STEPS, "flash file system and settings");
    {   /* NVS: the paired phones (dp_pair), the re-aim flag (dms_aim), the mount orientation (dp_we2) */
        esp_err_t e = nvs_flash_init();
        if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) {
            ESP_LOGW(TAG, "NVS: %s - erasing it (the paired phones are forgotten)", esp_err_to_name(e));
            if (nvs_flash_erase() == ESP_OK) e = nvs_flash_init();
        }
        if (e != ESP_OK) ESP_LOGE(TAG, "NVS unavailable (%s): paired phones will not survive a reboot", esp_err_to_name(e));
    }
    aim_flag_load();
    if (storage_init(nullptr) != 0) ESP_LOGW(TAG, "no flash storage: default settings, no trip logs (monitoring still runs)");
    app_settings_defaults(&s_settings);
    app_settings_load(&s_settings);
    storage_reserve_trip_space();   /* after the settings: its deletions may keep the flash writer busy for a few seconds */
    const app_device_t *dev = &s_settings.device;
    s_muted = s_settings.engine.alerts.shadow_mode != 0.0;

    status_log_boot_step(3, BOOT_STEPS, "buzzer, status LED and button");
    alerts_set_muted(s_muted);   /* before the task starts: a shadow-mode boot never beeps (the power-on sound is the driver's own) */
    alerts_set_typed(dev->alert_sounds != 0);
    alert_sounds_init(&s_alert_sounds, dev->alert_sounds, s_settings.engine.alerts.calib_done_beep != 0.0);
    if (alerts_init(dev->buzzer_gpio, dev->buzzer_active_low != 0, dev->buzzer_type) != 0) ESP_LOGW(TAG, "alerts unavailable");
    alerts_set_volume(dev->buzzer_volume);
    alerts_set_led(LED_BOOT);
    status_log_set_halt_poll(halt_poll);   /* a halted boot still turns off with the button */
    if (power_woke_from_sleep() && !power_woke_by_timer())
        alerts_play_system_t(SOUND_POWER_ON, SND_TRIG_POWER);   /* a press turned it on (not "sleep <seconds>"'s timer) */
    if (alerts_dev_silent()) ESP_LOGW(TAG, "DEV-SILENT build active: the buzzer is never driven (sounds are logged only)");
    if (s_muted) ESP_LOGI(TAG, "shadow_mode is on: alerts are logged, the buzzer stays silent");
    ble_live_init(&s_live);

    status_log_boot_step(4, BOOT_STEPS, "driver-monitoring engine");
    /* A failed engine does not halt here: the boot goes on through the trip log and Bluetooth, so the app reads STATUS 6
     * (camera error) and the trip.json boot line exists, and halts after step 6. config.json cannot cause it (the engine
     * runs its built-in defaults). */
    const int engine_rc = app_engine_init(&s_settings);
    track_init();
    const char *engine_fail = engine_rc == APP_ENGINE_ERR_NOMEM
                                  ? "step 4, engine init failed: no PSRAM for its 1.5 MB state (is the PSRAM enabled and working? see the heap line at boot)"
                              : engine_rc != 0 ? "step 4, engine init failed: the engine refused its built-in configuration (a firmware build fault)"
                                               : nullptr;
    if (engine_fail) ESP_LOGE(TAG, "%s", engine_fail);
    else ESP_LOGI(TAG, "engine: %s", app_engine_name());

    status_log_boot_step(5, BOOT_STEPS, "trip log");
    char boot[384];
    snprintf(boot, sizeof boot,
             "{\"firmware\":\"%s\",\"reset\":\"%s\",\"wake\":\"%s\",\"brownout\":%s,\"config_keys\":%d,\"config_ignored\":%d,"
             "\"config_rejected\":%d,\"engine\":\"%s\",\"ble\":%d,\"boot_id\":\"%08x\"}\n",
             "dms-core 4.0.0", power_reset_reason_str(), power_wakeup_cause_str(), power_was_brownout() ? "true" : "false",
             /* config_keys: only the keys that act in firmware 4.0; config_ignored: accepted but without effect (the engine
              * runs its built-in defaults until it has a settings loader, app_settings.c key_has_effect) */
             s_settings.keys_applied - s_settings.keys_ignored, s_settings.keys_ignored, s_settings.keys_rejected, app_engine_name(),
             dev->ble, (unsigned)s_boot_id);
    /* features.csv stays closed (log_features 0 here, whatever device.log_features says): its columns are the 3.x
     * engine's inputs, and firmware 4.0 has no feature row to write (trip_log_frame is not called), so opening it would
     * leave a header-only CSV in every trip folder. A new per-frame log is for the cleanup track (T8b open issue 2). */
    trip_log_open(0, s_settings.engine.log.feature_rate_hz, boot);

    /* the Bluetooth link's state before anything can sound (STATUS follows every continuous sound); the radio next */
    status_log_boot_step(6, BOOT_STEPS, "Bluetooth");
    if (dev->ble) {
        const ble_gatt_config_t bc = {s_boot_id, dev->alert_sounds, dev->ble_idle_drop_s > 0 ? dev->ble_idle_drop_s : -1};
        if (ble_gatt_prepare(&bc) == 0) {
            ble_gatt_set_muted(s_muted);
        }
    } else {
        ESP_LOGI(TAG, "Bluetooth off (device.ble 0): alerts on the buzzer only");
    }
    if (dev->ble && ble_gatt_prepared()) {   /* only with enough internal RAM; any failure leaves the buzzer in charge */
        log_heap("before Bluetooth");
        if (ble_gatt_start(APP_BLE_INTERNAL_BUDGET, APP_BLE_INTERNAL_FLOOR) == 0) {
            log_heap("after Bluetooth");
            ble_state_paused(BLE_STATE_BOOTING);   /* booting, with the kept re-aim flag, until the vision board says hello */
        }
    }
    if (engine_fail) {   /* the engine cannot run: the app shows camera error (with the kept re-aim flag), then the boot halts */
        if (s_aim.needed) ble_gatt_set_aim_level(s_aim.level);
        ble_gatt_set_device(BLE_STATE_CAMERA_ERROR, s_aim.needed ? BLE_SF_REAIM : 0, 0, 0);
        status_log_halt(engine_fail);
    }

    /* the vision board link last: its frames go to the engine task created right after it */
    status_log_boot_step(7, BOOT_STEPS, "vision board link and engine task");
    if (app_link_start(&s_settings) != 0) status_log_halt("the vision board link could not start (UART1 / memory)");
    s_es.prev_state = BLE_STATE_BOOTING;
    s_es.prev_led = LED_BOOT;
    s_es.prev_sound = DMS_SOUND_NONE;
    static StackType_t engine_stack[APP_ENGINE_STACK / sizeof(StackType_t)];
    static StaticTask_t engine_tcb;
    if (!xTaskCreateStaticPinnedToCore(engine_task, "engine", APP_ENGINE_STACK, nullptr, APP_ENGINE_PRIORITY, engine_stack, &engine_tcb,
                                       APP_ENGINE_CORE))
        status_log_halt("engine task creation failed");
    s_engine_running = true;
    status_log_boot_done();
    serial_io_print_ready(storage_mounted() ? 1 : 0, storage_trip_index());
    alerts_play_once(SOUND_BOOT);
    log_heap("after boot");
    heap_caps_monitor_local_minimum_free_size_start();
}
