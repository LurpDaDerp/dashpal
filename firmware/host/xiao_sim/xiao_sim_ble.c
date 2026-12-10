/* xiao_sim, the Bluetooth side: firmware/host/ble_sim.c (the real ble_link.c / ble_auth.c / ble_proto.c behind the line
 * protocol of docs/BLE_PROTOCOL.md section 9) compiled with its extension hook, plus
 *   - the device's ble_gatt.h API over the same link state (what main.cpp calls: sounds, events, STATUS, context, the
 *     tracked face, the aiming-stream gates), as ble_gatt.c does it on the board, minus NimBLE and the tasks;
 *   - one simulation clock (XIAO uptime) for the link, the vision-board link and the engine task: T / TU move it in
 *     20 ms steps, and every step ticks the vision-board link and the Bluetooth link, runs the engine task while its
 *     wait is over, and sends what the link queued (the board's ble_link task sends at least every 50 ms);
 *   - extra lines (README.md): WE2 (vision-board bytes at a time), CMD (console), BTN (button), LINKQ, TRIPLOG, SIMQ. */
#define BLE_SIM_EXT 1
/* the link's side effects also reach the alerts stand-in, as ble_gatt.c's on_do does on the board (the sound log) */
#define ble_link_init xsim_ble_link_init_hooked
#include "../ble_sim.c"
#undef ble_link_init

#include "alert_sounds.h"
#include "alerts.h"

/* the real one (ble_link.c): ble_link.h declared it under the macro's name */
void ble_link_init(ble_link_t *L, const ble_link_config_t *cfg, ble_link_cb_t cb, void *user, uint32_t now);

static ble_link_cb_t s_inner_do;

static void xsim_on_do(void *user, ble_do_t what, uint16_t conn, int arg)
{
    s_inner_do(user, what, conn, arg);
    switch (what) {   /* ble_gatt.c on_do */
    case BLE_DO_GATE: alerts_set_cont_gate(arg != 0); break;
    case BLE_DO_PLAY_ONCE: alerts_play_once((sound_t)arg); break;
    case BLE_DO_PAIRED_CHIME: alerts_play_system(SOUND_PAIRED); break;
    case BLE_DO_IDENTIFY: alerts_play_system(SOUND_IDENTIFY); break;
    case BLE_DO_TEST_SOUND: {
        const sound_t s = alert_sounds_test_sound(alerts_typed() ? 1 : 0, arg);
        if (s != SOUND_NONE) alerts_play_system(s);
        break;
    }
    case BLE_DO_VIEW: if (arg == BLE_VIEW_KIND_REAIM) alerts_play_system(SOUND_VIEW); break;
    default: break;
    }
}

void xsim_ble_link_init_hooked(ble_link_t *L_, const ble_link_config_t *cfg, ble_link_cb_t cb, void *user, uint32_t now)
{
    s_inner_do = cb;
    ble_link_init(L_, cfg, xsim_on_do, user, now);
}

#include "serial_io.h"
#include "xiao_sim.h"

const char *trip_log_host_log(const char *name);
const char *trip_log_host_file(const char *path);

#define XS_STEP_US 20000

static int64_t s_now_us;
static int s_view_was_on;
static int s_view_ended;

int64_t xsim_now_us(void) { return s_now_us; }

static void set_now(int64_t us)
{
    s_now_us = us;
    now_ms = (uint32_t)(us / 1000);
}

static void view_follow(void)
{
    ble_view_info_t vi;
    ble_link_view_info(L, now_ms, &vi);
    if (s_view_was_on && !vi.on) s_view_ended = 1;   /* BLE_DO_VIEW 0 on the board */
    s_view_was_on = vi.on;
}

static void advance_to(int64_t target)
{
    while (s_now_us < target) {
        int64_t next = (s_now_us / XS_STEP_US + 1) * XS_STEP_US;
        const int64_t dl = xsim_engine_deadline();
        if (dl > s_now_us && dl < next) next = dl;
        if (next > target) next = target;
        set_now(next);
        xsim_link_tick();
        ble_link_tick(L, now_ms);
        view_follow();
        xsim_engine_service();
        flush_tx();
    }
}

/* ---------------------------------------------------------------- ble_gatt.h on the host */
int ble_gatt_prepare(const ble_gatt_config_t *cfg) { (void)cfg; return 0; }
int ble_gatt_start(size_t internal_budget, size_t internal_floor) { (void)internal_budget; (void)internal_floor; return 0; }
void ble_gatt_stop(void) {}
bool ble_gatt_prepared(void) { return true; }
bool ble_gatt_running(void) { return true; }
int ble_gatt_moving(void) { return ble_link_moving(L, now_ms); }
int ble_gatt_drive_state(void) { return ble_link_drive_state(L, now_ms); }
int ble_gatt_buzzer_off(void) { return ble_link_buzzer_off(L, now_ms); }
const char *ble_gatt_state(void) { return "running"; }
const char *ble_gatt_reason(void) { return ""; }

int ble_gatt_on_sound(uint8_t sound, uint8_t tier, uint8_t level, const ble_once_t *once, int n_once)
{
    cont_code = sound;   /* ble_sim's PLAY / STOP lines: what the buzzer audibly plays, after the gate */
    cont_tier = tier;
    cont_level = level;
    const int g = ble_link_on_sound(L, now_ms, sound, tier, level, once, n_once);
    view_follow();
    return g;
}

void ble_gatt_on_event(const ble_event_rec_t *e) { ble_link_on_event(L, now_ms, e); }

void ble_gatt_set_device(uint8_t state, uint8_t dev_flags, uint8_t fps_x10, int8_t temp_c)
{
    ble_link_set_device(L, now_ms, state, dev_flags, fps_x10, temp_c);
}

void ble_gatt_set_muted(bool m)
{
    muted = m;
    ble_link_set_muted(L, now_ms, m);
}

void ble_gatt_context(double *speed_kmh, double *local_min, double *phone_live)
{
    *speed_kmh = NAN;
    *local_min = NAN;
    ble_link_context(L, now_ms, speed_kmh, local_min);
    *phone_live = ble_link_phone_live(L, now_ms) ? 1.0 : 0.0;
}

int ble_gatt_epoch_ms(uint32_t uptime_ms, int64_t *epoch_ms) { return ble_link_epoch_ms(L, uptime_ms, epoch_ms); }

void ble_gatt_note_face(uint32_t ms)
{
    if (ms) ble_link_note_face(L, now_ms, ms);
}

bool ble_gatt_view_on(void)
{
    ble_view_info_t vi;
    ble_link_view_info(L, now_ms, &vi);
    return vi.on != 0;
}

int ble_gatt_take_view_ended(void)
{
    view_follow();
    const int r = s_view_ended;
    s_view_ended = 0;
    return r;
}

void ble_gatt_view_device(int camera_ok, int usb_busy)
{
    static int shown_cam = -1, shown_usb = -1;
    if (camera_ok == shown_cam && usb_busy == shown_usb) return;
    shown_cam = camera_ok;
    shown_usb = usb_busy;
    ble_link_view_device(L, now_ms, camera_ok, usb_busy, 1);
}

void ble_gatt_aim_put(const ble_view_aim_t *a) { ble_link_view_aim(L, now_ms, a); }
void ble_gatt_view_offer(const uint8_t *jpeg, size_t len, uint8_t orient_k) { (void)jpeg; (void)len; (void)orient_k; }
int ble_gatt_view_put(uint32_t token, const uint8_t *jpeg, size_t len) { (void)token; (void)jpeg; (void)len; return 0; }
void ble_gatt_open_window(void) { ble_link_open_window(L, now_ms, BLE_WINDOW_MS, BLE_WSRC_BUTTON); }
void ble_gatt_console_pair(void) { ble_link_open_window(L, now_ms, BLE_WINDOW_MS, BLE_WSRC_CONSOLE); }
void ble_gatt_unpair_all(void)   /* as ble_gatt.c service_pending: forget, the window (console), then the no-phone window */
{
    ble_auth_forget_all(A, now_ms);
    ble_link_open_window(L, now_ms, BLE_WINDOW_MS, BLE_WSRC_CONSOLE);
    ble_link_no_phone_window(L, now_ms, BLE_WINDOW_BOOT_MS);
}
void ble_gatt_end_window(void) { ble_link_end_window(L, now_ms); }
bool ble_gatt_window_open(void) { return ble_link_window_open(L, now_ms) != 0; }
int ble_gatt_pairing(int *src, uint32_t *gen, int *hold)
{
    const int open = ble_link_window_open(L, now_ms);
    *src = open ? ble_link_window_src(L) : 0;
    *gen = open ? ble_link_window_gen(L) : 0;
    *hold = open ? ble_link_hold_live(L) : 0;
    return open;
}
void ble_gatt_wipe_and_open(void)
{
    ble_auth_forget_all(A, now_ms);
    ble_link_open_window(L, now_ms, BLE_WINDOW_MS, BLE_WSRC_BUTTON);
    ble_link_no_phone_window(L, now_ms, BLE_WINDOW_BOOT_MS);
}
void ble_gatt_status_json(char *buf, size_t cap) { snprintf(buf, cap, "{}"); }
void ble_gatt_stats_json(char *buf, size_t cap) { snprintf(buf, cap, "\"state\":\"running\""); }
void ble_gatt_selftest_json(char *buf, size_t cap) { snprintf(buf, cap, "{}"); }

/* ---------------------------------------------------------------- the extension */
static int ble_sim_ext_init(int argc, char **argv)
{
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--trace")) xsim_trace = 1;
    set_now(0);
    app_main();   /* main.cpp's boot, Bluetooth included; it returns once the engine task waits for its first FRAME */
    flush_tx();
    fflush(stdout);
    return 0;
}

static void print_lines(const char *prefix, const char *text)
{
    if (!text) return;
    const char *p = text;
    while (*p) {
        const char *e = strchr(p, '\n');
        const size_t n = e ? (size_t)(e - p) : strlen(p);
        printf("%s %.*s\n", prefix, (int)n, p);
        p += n + (e ? 1 : 0);
    }
}

static int ble_sim_ext_line(char *line)
{
    char cmd[16] = "";
    if (sscanf(line, "%15s", cmd) != 1) return -1;
    long long a = 0;
    if (!strcmp(cmd, "T") || !strcmp(cmd, "TU")) {
        if (sscanf(line + strlen(cmd), "%lld", &a) != 1 || a < 0) { printf("ERR time\n"); return 0; }
        const int64_t us = !strcmp(cmd, "T") ? (int64_t)a * 1000 : (int64_t)a;
        if (us < s_now_us) { printf("ERR time\n"); return 0; }
        advance_to(us);
        return 0;
    }
    if (!strcmp(cmd, "WE2")) {   /* WE2 <t_us> <hex>: vision-board bytes arriving at t_us (one packet, then a quiet line) */
        static uint8_t buf[1200];
        static char hexs[2500];
        size_t n = 0;
        if (sscanf(line, "WE2 %lld %2499s", &a, hexs) != 2 || a < s_now_us || parse_hex(hexs, buf, sizeof buf, &n)) { printf("ERR we2\n"); return 0; }
        advance_to((int64_t)a);
        xsim_link_rx(buf, n);
        xsim_link_tick();         /* the link task finishes its loop (timers, snapshot) before the engine task runs */
        xsim_engine_service();
        flush_tx();
        return 0;
    }
    if (!strcmp(cmd, "CMD")) {
        char what[16] = "";
        unsigned secs = 0;
        if (sscanf(line, "CMD %15s %u", what, &secs) < 1) { printf("ERR cmd\n"); return 0; }
        if (!strcmp(what, "blepair")) {   /* the console's "ble pair" (serial_io.c, not built here) */
            ble_gatt_console_pair();
            return 0;
        }
        if (!strcmp(what, "sleep")) {     /* "sleep [seconds]" */
            extern uint32_t xsim_sleep_s;
            xsim_sleep_s = secs;
        }
        static const char *const names[] = {"", "reset", "calib", "tag", "stats", "mute", "unmute", "sleep", "status"};
        for (int i = 1; i < (int)(sizeof names / sizeof names[0]); ++i)
            if (!strcmp(what, names[i])) {
                serial_io_inject((serial_cmd_t)i);
                return 0;
            }
        printf("ERR cmd\n");
        return 0;
    }
    if (!strcmp(cmd, "BTN")) {
        char what[16] = "";
        /* the gestures as button_seq reports them: pair (double press), hold (3 s reached), off (released after it), wipe
         * (10 s), single (one press) */
        static const char *const btn[] = {"", "pair", "hold", "off", "wipe", "single"};
        static const button_event_t ev[] = {BUTTON_NONE, BUTTON_PAIR, BUTTON_OFF_ARMED, BUTTON_OFF, BUTTON_WIPE, BUTTON_SINGLE};
        if (sscanf(line, "BTN %15s", what) == 1)
            for (int i = 1; i < (int)(sizeof btn / sizeof btn[0]); ++i)
                if (!strcmp(what, btn[i])) {
                    xsim_button(ev[i]);
                    return 0;
                }
        printf("ERR btn\n");
        return 0;
    }
    if (!strcmp(cmd, "LINKQ")) {
        xsim_link_query();
        return 0;
    }
    if (!strcmp(cmd, "SIMQ")) {
        printf("SIM %lld\n", (long long)s_now_us);
        return 0;
    }
    if (!strcmp(cmd, "TRIPLOG")) {   /* the trip log as the board would have written it (events.jsonl, summary.json) */
        print_lines("JL", trip_log_host_log("events.jsonl"));
        print_lines("JS", trip_log_host_file("/data/dms/trip_0001/summary.json"));
        printf("TRIPLOG end\n");
        return 0;
    }
    return -1;
}
