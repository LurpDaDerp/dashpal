/* See serial_io.h. */
#include "serial_io.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "alerts.h"
#include "app_config.h"
#include "app_link.h"
#include "app_settings.h"
#include "ble_gatt.h"
#include "console_fs.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "status_log.h"
#include "storage.h"
#include "sdkconfig.h"
#include "dev_silent.h"

#if DASHPAL_DEV_SILENT && defined(CONFIG_BT_NIMBLE_ROLE_OBSERVER) && CONFIG_BT_NIMBLE_ROLE_OBSERVER
#define DEV_BLE_SCAN 1
int ble_gatt_console_scan(char *js, size_t n);   /* ble_gatt.c: the diagnostic build's receive check */
#endif

static const char *TAG = "serial";
typedef struct { serial_cmd_t cmd; } cmd_msg_t;
static volatile uint32_t s_sleep_s = 0;   /* "sleep <seconds>": the timer wake of the queued CMD_SLEEP (0 = none) */

uint32_t serial_io_take_sleep_s(void)
{
    const uint32_t s = s_sleep_s;
    s_sleep_s = 0;
    return s;
}
static QueueHandle_t s_cmds = NULL;

static const char ENGINE_COMMANDS[] = "\"status\",\"stats\",\"reset\",\"calib\",\"tag\",\"mute\",\"unmute\",\"test\",\"beep\",\"sound [list|<name> [level]|volume [0-100]]\",\"sleep [seconds]\",\"reboot\",\"log\",\"ble [pair|unpair|on|off|selftest]\",\"we2 [health|reset|orient <0-3|auto>|view test [on|off]]\",\"dbg [frames on|off|every <N>|rx [reset]]\"";

/* ---- "dbg": per-frame debug lines and the FRAME receive window (serial_io.h) ---- */
static volatile int s_fdbg_every = 0;        /* 0 off */
static volatile uint32_t s_fdbg_count = 0, s_fdbg_lines = 0, s_fdbg_dropped = 0;
static int64_t s_fdbg_last_us = 0;

bool serial_io_frame_dbg_due(void)
{
    const int every = s_fdbg_every;
    if (every <= 0) return false;
    if (++s_fdbg_count % (uint32_t)every) return false;
    const int64_t now = esp_timer_get_time();
    if (now - s_fdbg_last_us < SERIAL_FDBG_MIN_MS * 1000LL) return false;
    s_fdbg_last_us = now;
    return true;
}

void serial_io_write_raw(const char *buf, size_t n)
{
    const int w = usb_serial_jtag_write_bytes(buf, n, 0);
    if (w != (int)n) s_fdbg_dropped++;
    else s_fdbg_lines++;
}

static void dbg_command(const char *arg)
{
    if (!strncmp(arg, "frames", 6)) {
        const char *v = arg[6] ? arg + 7 : "";
        int every = -1;
        if (!strcmp(v, "on")) every = 1;
        else if (!strcmp(v, "off")) every = 0;
        else if (!strncmp(v, "every ", 6)) { every = atoi(v + 6); if (every < 1 || every > 1000) every = -1; }
        if (every < 0 && *v) { printf("{\"error\":\"usage: dbg frames on|off|every <1-1000>\",\"cmd\":\"dbg\"}\n"); return; }
        if (every >= 0) { s_fdbg_count = 0; s_fdbg_every = every; }
        printf("{\"ok\":\"dbg frames\",\"every\":%d,\"max_per_s\":%d,\"lines\":%" PRIu32 ",\"dropped\":%" PRIu32 "}\n", s_fdbg_every,
               1000 / SERIAL_FDBG_MIN_MS, s_fdbg_lines, s_fdbg_dropped);
    } else if (!strncmp(arg, "rx", 2)) {
        /* the FRAME receive window: frames received, frame_id span and gaps, CRC / length errors since "dbg rx reset" (or boot) */
        static we2_link_status_t base;
        static int64_t base_us = 0;
        static uint32_t base_q = 0;
        we2_link_status_t st;
        app_link_status(&st);
        app_link_rx_window_t w;
        app_link_rx_window(&w);
        if (!strcmp(arg, "rx reset")) {
            base = st;
            base_us = esp_timer_get_time();
            base_q = app_link_frames_dropped();
            app_link_rx_window_reset();
            printf("{\"ok\":\"dbg rx reset\"}\n");
            return;
        }
        printf("{\"dbg_rx\":{\"window_s\":%.1f,\"frames\":%" PRIu32 ",\"first_id\":%" PRIu32 ",\"last_id\":%" PRIu32 ",\"id_span\":%" PRIu32
               ",\"id_missing\":%" PRIu32 ",\"id_back\":%" PRIu32 ",\"packets\":%" PRIu32 ",\"crc\":%" PRIu32 ",\"len\":%" PRIu32 ",\"ver\":%" PRIu32
               ",\"engine_queue_dropped\":%" PRIu32 ",\"total_frames\":%" PRIu32 ",\"total_crc\":%" PRIu32 "}}\n",
               (double)(esp_timer_get_time() - base_us) * 1e-6, w.frames, w.first_id, w.last_id, w.frames ? w.last_id - w.first_id + 1 : 0,
               w.id_missing, w.id_back, st.rx.packets - base.rx.packets, st.rx.err_crc - base.rx.err_crc, st.rx.err_len - base.rx.err_len,
               st.rx.err_ver - base.rx.err_ver, app_link_frames_dropped() - base_q, st.n.frames, st.rx.err_crc);
    } else {
        printf("{\"error\":\"usage: dbg [frames on|off|every <N>|rx [reset]]\",\"cmd\":\"dbg\"}\n");
    }
}

/* ---- the file / settings console on the flash file system (console_fs.c) ---- */
static void con_out(void *user, const char *line) { (void)user; printf("%s\n", line); }
static int con_run(void *user, void (*fn)(void *), void *arg) { (void)user; return storage_run_sync(fn, arg, 15000); }
static int con_check(void *user, const char *key, const cJSON *value, char *canon, size_t cc, char *err, size_t ec)
{
    (void)user;
    return app_settings_check(key, value, canon, cc, err, ec);
}
static int con_space(void *user, uint64_t *total, uint64_t *used) { (void)user; return storage_space(total, used); }
static int con_busy(void *user, const char *rel) { (void)user; return storage_is_current_trip(rel); }
static void *con_alloc(size_t n) { return heap_caps_malloc(n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT); }

static const console_env_t CONSOLE_ENV = {
    .root = APP_DATA_MOUNT_POINT,
    .user = NULL,
    .out = con_out,
    .run = con_run,
    .check = con_check,
    .canon = app_settings_canonical,
    .space = con_space,
    .busy = con_busy,
    .alloc = con_alloc,
    .release = heap_caps_free,
};

/* ---- "we2": the vision board link (app_link.h) ---- */
static void we2_command(const char *arg)
{
    if (!*arg || !strcmp(arg, "health")) {
        char *js = (char *)heap_caps_malloc(2048, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!js) { printf("{\"error\":\"out of memory\",\"cmd\":\"we2\"}\n"); return; }
        app_link_health_json(js, 2048);
        printf("{\"we2\":%s}\n", js);
        heap_caps_free(js);
    } else if (!strcmp(arg, "reset")) {
        const int rc = app_link_reset_we2();
        printf("{\"ok\":\"we2 reset\",\"queued\":%d}\n", rc == 0);
    } else if (!strncmp(arg, "orient", 6)) {
        const char *v = arg[6] ? arg + 7 : "";
        int k = -1;
        if (!strcmp(v, "auto")) k = DP_ORIENT_AUTO;
        else if (v[0] >= '0' && v[0] <= '3' && !v[1]) k = v[0] - '0';
        if (k < 0) { printf("{\"error\":\"usage: we2 orient <0-3|auto>\",\"cmd\":\"we2\"}\n"); return; }
        const int rc = app_link_set_orient((uint8_t)k);
        printf("{\"ok\":\"we2 orient\",\"k\":%d,\"queued\":%d,\"note\":\"stored in NVS and sent as SET_ORIENT\"}\n", k, rc == 0);
    } else if (!strncmp(arg, "view test", 9)) {
        const char *v = arg[9] ? arg + 10 : "on";
        const int on = strcmp(v, "off") != 0;
        if (on && ble_gatt_view_on()) { printf("{\"error\":\"the phone's aiming picture is on\",\"cmd\":\"we2\"}\n"); return; }
        const int rc = app_link_view_test(on);
        printf("{\"ok\":\"we2 view test\",\"on\":%d,\"queued\":%d,\"note\":\"pictures are counted (\\\"we2 health\\\" view_test), never sent, kept or logged\"}\n",
               on, rc == 0);
    } else {
        printf("{\"error\":\"usage: we2 [health|reset|orient <0-3|auto>|view test [on|off]]\",\"cmd\":\"we2\"}\n");
    }
}

static void reader_task(void *arg)
{
    (void)arg;
    char *line = (char *)heap_caps_malloc(CONSOLE_FS_LINE_MAX, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!line) { ESP_LOGE(TAG, "no memory for the console"); vTaskDelete(NULL); return; }
    for (;;) {
        if (!fgets(line, CONSOLE_FS_LINE_MAX, stdin)) { vTaskDelay(pdMS_TO_TICKS(20)); continue; }
        size_t n = strlen(line);
        if (n == CONSOLE_FS_LINE_MAX - 1 && line[n - 1] != '\n') {
            /* longer than any command: drain the rest of the line and refuse it */
            int c;
            while ((c = fgetc(stdin)) != EOF && c != '\n') {}
            printf("{\"error\":\"line too long\"}\n");
            continue;
        }
        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r' || line[n - 1] == ' ')) line[--n] = 0;
        if (!n) continue;
        if (!strcmp(line, "ble") || !strncmp(line, "ble ", 4)) {
            /* the Bluetooth link (ble_gatt.h): here, so it works while the engine task is busy */
            const char *arg = line[3] ? line + 4 : "";
            if (!*arg) {
                char *js = (char *)heap_caps_malloc(3072, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);   /* the longest status is about 2.2 KB */
                if (js) {
                    ble_gatt_status_json(js, 3072);
                    printf("%s\n", js);
                    heap_caps_free(js);
                } else {
                    printf("{\"error\":\"out of memory\",\"cmd\":\"ble\"}\n");
                }
            } else if (!strcmp(arg, "pair")) {
                const bool up = !strcmp(ble_gatt_state(), "running");
                if (up) {
                    alerts_next_system_trig(SND_TRIG_CONSOLE_BLE_PAIR);
                    alerts_play_system(SOUND_SYSTEM);   /* the console is the power port: the owner hears it */
                    ble_gatt_console_pair();
                }
                printf("{\"ok\":\"ble pair\",\"window_s\":%d,\"state\":\"%s\"}\n", up ? 120 : 0, ble_gatt_state());
            } else if (!strcmp(arg, "unpair")) {
                const bool up = !strcmp(ble_gatt_state(), "running");
                if (up) {
                    alerts_next_system_trig(SND_TRIG_CONSOLE_BLE_UNPAIR);
                    alerts_play_system(SOUND_SYSTEM);
                    ble_gatt_unpair_all();
                }
                printf("{\"ok\":\"ble unpair\",\"done\":%d,\"window_s\":%d,\"state\":\"%s\"}\n", up ? 1 : 0, up ? 120 : 0, ble_gatt_state());
#ifdef DEV_BLE_SCAN
            } else if (!strcmp(arg, "scan")) {   /* diagnostic build only: a 5 s passive scan, then off */
                char js[320];
                ble_gatt_console_scan(js, sizeof js);
                printf("%s\n", js);
#endif
            } else if (!strcmp(arg, "selftest")) {   /* the cryptography check */
                char js[192];
                ble_gatt_selftest_json(js, sizeof js);
                printf("%s\n", js);
            } else if (!strcmp(arg, "on") || !strcmp(arg, "off")) {
                char set[32];   /* = "set device.ble 1|0": config.json, applied after "reboot" */
                snprintf(set, sizeof set, "set device.ble %d", !strcmp(arg, "on"));
                console_fs_handle(&CONSOLE_ENV, set);
            } else {
                printf("{\"error\":\"usage: ble [pair|unpair|on|off|selftest]\",\"cmd\":\"ble\"}\n");
            }
            continue;
        }
        if (!strcmp(line, "dbg") || !strncmp(line, "dbg ", 4)) {
            dbg_command(line[3] ? line + 4 : "");
            continue;
        }
        if (!strcmp(line, "sound") || !strncmp(line, "sound ", 6)) {
            alerts_sound_command(line[5] ? line + 6 : "");   /* here: the audition works while the engine task is busy */
            continue;
        }
        if (!strcmp(line, "we2") || !strncmp(line, "we2 ", 4)) {
            we2_command(line[3] ? line + 4 : "");
            continue;
        }
        /* "sleep [seconds]" is read before console_fs_handle, which cuts the line at its first space: read after it,
         * "sleep 20" was a bare "sleep" and the dashcam stayed off with no timer */
        int sleep_cmd = 0;
        if (!strcmp(line, "sleep")) {
            sleep_cmd = 1;
            s_sleep_s = 0;
        } else if (!strncmp(line, "sleep ", 6)) {   /* off, and also on again by itself after that long */
            char *end = NULL;
            const long s = strtol(line + 6, &end, 10);
            if (end == line + 6 || *end || s < 1 || s > SERIAL_SLEEP_MAX_S) {
                printf("{\"error\":\"sleep [seconds]: seconds 1..%d\"}\n", SERIAL_SLEEP_MAX_S);
                continue;
            }
            sleep_cmd = 1;
            s_sleep_s = (uint32_t)s;
        }
        if (!sleep_cmd && console_fs_handle(&CONSOLE_ENV, line)) continue;
        cmd_msg_t m = {CMD_NONE};
        if (sleep_cmd) m.cmd = CMD_SLEEP;
        else if (!strcmp(line, "reset")) m.cmd = CMD_RESET;
        else if (!strcmp(line, "calib")) m.cmd = CMD_CALIB;
        else if (!strcmp(line, "tag")) m.cmd = CMD_TAG;
        else if (!strcmp(line, "stats")) m.cmd = CMD_STATS;
        else if (!strcmp(line, "mute")) m.cmd = CMD_MUTE;
        else if (!strcmp(line, "unmute")) m.cmd = CMD_UNMUTE;
        else if (!strcmp(line, "status")) m.cmd = CMD_STATUS;
        else if (!strcmp(line, "test")) m.cmd = CMD_TEST;
        else if (!strcmp(line, "log")) {
            /* here, not in the engine task: replays the boot even while it is busy */
            status_log_dump();
            continue;
        }
        else if (!strcmp(line, "beep")) {
            /* here, not in the engine task: the wiring check works while it is busy */
            int gpio = alerts_buzzer_gpio();
            sound_t cont = alerts_continuous();
            if (gpio >= 0 && cont == SOUND_NONE) alerts_play_once(SOUND_TEST);
            const char *drive = alerts_buzzer_drive();
            const bool tones = !strcmp(drive, "tones");
            printf("{\"ok\":\"beep\",\"buzzer_gpio\":%d,\"buzzer_drive\":\"%s\",\"played\":%d,\"note\":\"%s\"}\n", gpio, drive,
                   gpio >= 0 && cont == SOUND_NONE,
                   gpio < 0 ? "no buzzer configured (device.buzzer_gpio)"
                   : cont != SOUND_NONE ? "an alert is sounding: that is the buzzer"
                   : alerts_dev_silent() ? "DEV-SILENT build: the test sound runs and is logged (sound: lines), the buzzer is never driven"
                   : tones && alerts_typed() ? "passive tones: boot, looking away, drowsy, eyes closed (4 levels), no face, unsafe behaviour, detection ready, button over ~21 s (also when muted)"
                   : tones ? "passive tones: tier 1, tier 2, tier 3 over ~5 s (also when muted)"
                   : alerts_typed() ? "active buzzer: looking away, drowsy, no face, unsafe behaviour, detection ready over ~13 s (also when muted)"
                   : "active buzzer: tier 1, tier 2, tier 3 over ~5 s (also when muted)");
            continue;
        }
        else if (!strcmp(line, "reboot")) {
            /* here, not in the engine task: it must work while it is busy */
            printf("{\"ok\":\"rebooting\"}\n");
            storage_flush_all_blocking(3000);
            fflush(stdout);
            vTaskDelay(pdMS_TO_TICKS(200));
            esp_restart();
        }
        else {
            if (strcmp(line, "help") != 0) {
                for (char *p = line; *p; ++p) if (*p == '"' || *p == '\\' || (unsigned char)*p < 32) *p = '?';
                if (n > 60) line[60] = 0;
                printf("{\"error\":\"unknown command\",\"line\":\"%s\",", line);
            } else {
                printf("{");
            }
            printf("\"commands\":[%s,%s]}\n", ENGINE_COMMANDS, console_fs_commands_json());
            continue;
        }
        ESP_LOGI(TAG, "command '%s' received", line);
        if (xQueueSend(s_cmds, &m, 0) != pdTRUE && m.cmd == CMD_SLEEP) s_sleep_s = 0;   /* not queued: no timer either */
    }
}

void serial_io_print_ready(int storage_ok, int trip)
{
    printf("{\"ready\":1,\"storage\":%d,\"trip\":%d,\"commands\":[%s,%s]}\n", storage_ok, trip, ENGINE_COMMANDS, console_fs_commands_json());
}

int serial_io_init(void)
{
    usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    cfg.rx_buffer_size = 4096;   /* a whole upload chunk ("pd <offset> <4096 base64 characters>") */
    cfg.tx_buffer_size = 4096;
    esp_err_t err = usb_serial_jtag_driver_install(&cfg);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        ESP_LOGW(TAG, "usb_serial_jtag_driver_install: %s (commands unavailable)", esp_err_to_name(err));
    } else {
        usb_serial_jtag_vfs_use_driver();
    }
    setvbuf(stdin, NULL, _IONBF, 0);
    setvbuf(stdout, NULL, _IOLBF, 512);
    s_cmds = xQueueCreate(4, sizeof(cmd_msg_t));
    if (!s_cmds || xTaskCreatePinnedToCore(reader_task, "console", 8192, NULL, APP_CONSOLE_TASK_PRIORITY, NULL, APP_PERIPH_CORE) != pdPASS) return -1;
    return 0;
}

int serial_io_inject(serial_cmd_t cmd)
{
    cmd_msg_t m = {cmd};
    return (s_cmds && xQueueSend(s_cmds, &m, 0) == pdTRUE) ? 0 : -1;
}

serial_cmd_t serial_io_poll(void)
{
    cmd_msg_t m;
    if (s_cmds && xQueueReceive(s_cmds, &m, 0) == pdTRUE) { return m.cmd; }
    return CMD_NONE;
}

void serial_io_print_event(const dms_event_t *e)
{
    const char *name = (e->type >= 0 && e->type < DMS_EVENT_COUNT) ? DMS_EVENT_NAMES[e->type] : "?";
    printf("{\"event\":\"%s\",\"id\":%d,\"t\":%.2f,\"t_start\":%.2f,\"value\":%.3g,\"detail\":\"%s\",\"tier\":%d,\"audible\":%d}\n",
           name, e->type, e->t, e->t_start, isfinite(e->value) ? e->value : 0.0, e->detail, e->tier, e->audible);
}
