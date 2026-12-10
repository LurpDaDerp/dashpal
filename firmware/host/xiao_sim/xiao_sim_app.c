/* xiao_sim: the platform around the XIAO app's own main.cpp on the host.
 *
 * main.cpp, app_engine.c, app_engine_dms.c, dms_engine, we2_link.c, link_clock.c, alert_sounds.c, app_settings.c,
 * trip_log.c and the Bluetooth link cores run as they are. This file stands in for what needs the board:
 *   app_link.h   the link task: the real we2_link.c, fed by the simulation's WE2 lines; FRAMEs queue for the engine task
 *   the engine task (main.cpp engine_task, unchanged) on a host thread, run in lockstep with the simulation clock:
 *                app_link_take_frame hands it a queued FRAME at once, or blocks until the clock passes its wait
 *   alerts.h     the buzzer, LED and button: BZ / BZ1 / LED lines, the sound log (SND lines), the button from BTN lines
 *   serial_io.h  console commands from CMD lines; events printed to stderr
 *   power.h, status_log.h, storage.h, nvs: stubs (storage: the in-memory stand-in of firmware/host/trip_log_host.c)
 * With --trace every engine call prints one ENG line (its inputs and outputs) so a test can run dms on exactly the
 * same calls (tests/test_xiao_sim.py). */
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "alerts.h"
#include "app_engine.h"
#include "buzzer_tones.h"
#include "dev_silent.h"
#include "sound_log.h"
#include "app_link.h"
#include "freertos/task.h"
#include "nvs_flash.h"
#include "power.h"
#include "serial_io.h"
#include "status_log.h"
#include "storage.h"
#include "we2_link.h"
#include "xiao_sim.h"

/* ------------------------------------------------------------------ lockstep between the clock and the engine task */
#define XS_FRAMES 64
static pthread_mutex_t s_mx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t s_cv = PTHREAD_COND_INITIALIZER;
static app_frame_t s_q[XS_FRAMES];
static int s_qh, s_qn;
static uint32_t s_q_dropped;
static int s_engine_idle;          /* the engine task waits in app_link_take_frame */
static int64_t s_engine_deadline;  /* ... until this clock time (or a FRAME) */
static int s_engine_go;            /* the clock passed the deadline: return 0 */
static int s_engine_started;
int xsim_trace;

static we2_link_t s_link;
static we2_link_status_t s_snap;   /* the link state as the link task last published it */
static const app_settings_t *s_settings;

int app_link_take_frame(app_frame_t *out, uint32_t wait_ms)
{
    pthread_mutex_lock(&s_mx);
    if (s_qn == 0) {
        s_engine_deadline = xsim_now_us() + (int64_t)wait_ms * 1000;
        s_engine_go = 0;
        s_engine_idle = 1;
        pthread_cond_broadcast(&s_cv);
        while (s_qn == 0 && !s_engine_go) pthread_cond_wait(&s_cv, &s_mx);
        s_engine_idle = 0;
    }
    int got = 0;
    if (s_qn > 0) {
        *out = s_q[s_qh];
        s_qh = (s_qh + 1) % XS_FRAMES;
        s_qn--;
        got = 1;
    }
    pthread_mutex_unlock(&s_mx);
    return got;
}

/* run the engine task until it waits again (a queued FRAME, or its wait over) */
void xsim_engine_service(void)
{
    pthread_mutex_lock(&s_mx);
    while (s_engine_started && !s_engine_idle) pthread_cond_wait(&s_cv, &s_mx);
    while (s_engine_started && (s_qn > 0 || xsim_now_us() >= s_engine_deadline)) {
        s_engine_go = 1;
        s_engine_idle = 0;
        pthread_cond_broadcast(&s_cv);
        while (!s_engine_idle) pthread_cond_wait(&s_cv, &s_mx);
    }
    pthread_mutex_unlock(&s_mx);
}

int64_t xsim_engine_deadline(void) { return s_engine_started ? s_engine_deadline : INT64_MAX; }

typedef struct {
    TaskFunction_t fn;
    void *arg;
} task_start_t;

static void *task_trampoline(void *p)
{
    task_start_t t = *(task_start_t *)p;
    free(p);
    t.fn(t.arg);
    return NULL;
}

TaskHandle_t xTaskCreateStaticPinnedToCore(TaskFunction_t fn, const char *name, uint32_t stack_bytes, void *arg, unsigned prio,
                                           StackType_t *stack, StaticTask_t *tcb, int core)
{
    (void)name; (void)stack_bytes; (void)prio; (void)stack; (void)core;
    task_start_t *t = (task_start_t *)malloc(sizeof *t);
    if (!t) return NULL;
    t->fn = fn;
    t->arg = arg;
    static pthread_t th;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 1u << 20);
    if (pthread_create(&th, &at, task_trampoline, t) != 0) return NULL;
    pthread_detach(th);
    pthread_mutex_lock(&s_mx);
    s_engine_started = 1;
    while (!s_engine_idle) pthread_cond_wait(&s_cv, &s_mx);   /* until it waits for its first FRAME */
    pthread_mutex_unlock(&s_mx);
    return (TaskHandle_t)tcb;
}

void vTaskDelay(TickType_t ticks) { (void)ticks; }

/* ------------------------------------------------------------------ app_link.h over the real we2_link.c */
static void op_write(void *u, const uint8_t *buf, size_t n)
{
    (void)u;
    if (n >= 5 && buf[3] == DP_T_CONTROL && n > 7) printf("W2X ctl %u seq %u\n", (unsigned)buf[7], (unsigned)buf[4]);
}

static uint32_t s_aim_frames;
static void op_frame(void *u, const dp_frame_t *f, int64_t t_us)
{
    (void)u;
    if (f->flags & DP_FF_AIM) {   /* app_link.c cb_frame: an aiming frame never reaches the engine */
        s_aim_frames++;
        printf("AIMFRAME %u\n", (unsigned)f->frame_id);
        return;
    }
    pthread_mutex_lock(&s_mx);
    if (s_qn == XS_FRAMES) {   /* the device's queue drops its oldest */
        s_qh = (s_qh + 1) % XS_FRAMES;
        s_qn--;
        s_q_dropped++;
    }
    app_frame_t *a = &s_q[(s_qh + s_qn) % XS_FRAMES];
    a->f = *f;
    a->t_us = t_us;
    s_qn++;
    pthread_mutex_unlock(&s_mx);
}

static void op_reset(void *u, const char *why)
{
    (void)u;
    printf("W2RESET %s\n", why ? why : "");
    we2_link_note_reset(&s_link, xsim_now_us());
}

static void op_orient(void *u, uint8_t k) { (void)u; (void)k; }

int app_link_start(const app_settings_t *settings)
{
    s_settings = settings;
    we2_link_ops_t ops;
    memset(&ops, 0, sizeof ops);
    ops.write = op_write;
    ops.on_frame = op_frame;
    ops.on_reset = op_reset;
    ops.on_orient = op_orient;
    we2_link_init(&s_link, &ops, xsim_now_us(), DP_ORIENT_AUTO, NULL, settings->device.overheat_c, settings->device.overheat_clear_c);
    we2_link_status(&s_link, xsim_now_us(), &s_snap);
    return 0;
}

void xsim_link_rx(const uint8_t *data, size_t n)
{
    we2_link_rx(&s_link, xsim_now_us(), data, n);
    we2_link_rx_idle(&s_link, xsim_now_us());   /* one packet per line: the line goes quiet after it */
}

/* the link task's loop end on the board: timers, then the snapshot the other tasks read (app_link_status) */
void xsim_link_tick(void)
{
    we2_link_tick(&s_link, xsim_now_us());
    we2_link_status(&s_link, xsim_now_us(), &s_snap);
}

void app_link_status(we2_link_status_t *st) { *st = s_snap; }

int app_link_pause(uint8_t reason, int on)
{
    we2_link_pause(&s_link, xsim_now_us(), reason, on);   /* on the board a request the link task serves at its next loop */
    return 0;
}

int app_link_reset_we2(void) { return 0; }
int app_link_set_orient(uint8_t k) { (void)k; return 0; }
int app_link_view_test(int on) { (void)on; return 0; }
void app_link_health_json(char *buf, size_t cap) { snprintf(buf, cap, "{}"); }
uint32_t app_link_frames_dropped(void) { return s_q_dropped; }
uint32_t app_link_aim_frames(void) { return s_aim_frames; }
void app_link_service(void) {}

void xsim_link_query(void)
{
    we2_link_status_t st;
    we2_link_status(&s_link, xsim_now_us(), &st);
    printf("LINKQ hello %u stall %u camera_err %u frames %" PRIu32 " resets %" PRIu32 " offset %" PRId64 " overheated %u\n", st.hello_seen,
           st.stall, st.camera_err, st.n.frames, st.n.resets, st.clock_offset_us, st.overheated);
}

/* ------------------------------------------------------------------ the engine calls, traced (ld --wrap) */
void __real_app_engine_frame(const dp_frame_t *f, double t_s, const app_engine_ctx_t *ctx, app_engine_out_t *o);
void __real_app_engine_tick(double t_s, const app_engine_ctx_t *ctx, app_engine_out_t *o);
void __real_app_engine_recalibrate(double t_s);
int __real_app_engine_tag_last_alert(double t_s);
void __real_app_engine_new_trip(void);

static void trace_out(char kind, uint32_t frame_id, double t_s, const app_engine_ctx_t *c, const app_engine_out_t *o)
{
    if (!xsim_trace) return;
    const dms_output_t *x = &o->out;
    printf("ENG %c %" PRIu32 " %.17g %" PRId64 " %.17g %.17g %u %u | %u %u %u %u %u %d %u %u %d", kind, frame_id, t_s, xsim_now_us(), c->speed_kmh,
           c->phone_live, c->paused, c->hello, o->state, o->camera_ok, x->sound, x->chime, x->critical_level, x->eyes_closed, x->aim_state,
           x->calibrated, x->n_events);
    for (int i = 0; i < x->n_events; ++i) {
        const dms_event_t *e = &x->events[i];
        printf(" %d,%u,%u,%s,%.17g,%.17g,%.17g", e->type, e->tier, e->audible, e->detail[0] ? e->detail : "-", e->t, e->t_start, e->value);
    }
    printf(" | %u\n", o->dropped);
}

void __wrap_app_engine_frame(const dp_frame_t *f, double t_s, const app_engine_ctx_t *ctx, app_engine_out_t *o)
{
    __real_app_engine_frame(f, t_s, ctx, o);
    trace_out('f', f->frame_id, t_s, ctx, o);
}

void __wrap_app_engine_tick(double t_s, const app_engine_ctx_t *ctx, app_engine_out_t *o)
{
    __real_app_engine_tick(t_s, ctx, o);
    trace_out('k', 0, t_s, ctx, o);
}

void __wrap_app_engine_recalibrate(double t_s)
{
    if (xsim_trace) printf("ENG r 0 %.17g %" PRId64 "\n", t_s, xsim_now_us());
    __real_app_engine_recalibrate(t_s);
}

void __wrap_app_engine_new_trip(void)   /* not an ENG line: the replay harness parses those */
{
    if (xsim_trace) printf("NEWTRIP %" PRId64 "\n", xsim_now_us());
    __real_app_engine_new_trip();
}

int __wrap_app_engine_tag_last_alert(double t_s)
{
    const int r = __real_app_engine_tag_last_alert(t_s);
    if (xsim_trace) printf("ENG g 0 %.17g %" PRId64 " %d\n", t_s, xsim_now_us(), r);
    return r;
}

/* ------------------------------------------------------------------ alerts.h: the buzzer, the LED, the button
 * (alerts_sound_is_continuous / _critical are buzzer_pattern.c's, linked as they are)
 *
 * BZ <sound> / BZ1 <sound> / BZGATE <0|1>: the requests as they reach the buzzer (unchanged lines), and the sound log as
 * the board prints it (sound_log.h), prefixed "SND ": START / STOP / OUTCOME / DROP with the sound's name, its tones,
 * what asked for it and its outcome (played, muted, gated-to-phone, dev-silent).  The host has no 100 Hz player: a
 * one-shot's STOP follows its START at once with after_ms = one pass (buzzer_tone_ms), a continuous sound stops when
 * the next request replaces it, and the one-shot queue / cut rules of alerts.c are not modelled (a one-shot asked for
 * during a critical sound is logged as dropped, as there). */
static sound_t s_cont = SOUND_NONE;
static led_mode_t s_led = LED_MODE_COUNT;
static int s_muted_buz;
static int s_gate_buz;
static uint8_t s_cont_out, s_cont_trig;
static int64_t s_cont_t0;
static int s_route_on, s_route_n;
static sound_t s_route_played[8];
static button_event_t s_btn[16];
static int s_btn_n;

static void snd_line(uint8_t ev, uint8_t pl, int s, uint8_t trig, uint8_t out, uint8_t why, uint32_t dur_ms)
{
    const sound_log_rec_t r = {ev, pl, (uint8_t)s, trig, out, 0, why, 1, dur_ms};
    char b[SOUND_LOG_LINE_MAX];
    sound_log_format(b, sizeof b, &r);
    printf("SND %s\n", b);
}
static uint8_t snd_out(int exempt, int gated) { return (uint8_t)sound_log_outcome(DASHPAL_DEV_SILENT, 1, s_muted_buz, exempt, gated); }
static uint8_t snd_engine_trig(sound_t s) { return (s == SOUND_READY || s == SOUND_SYSTEM) ? SND_TRIG_CALIB : SND_TRIG_ENGINE; }
static void snd_cont_check(void)   /* a mute or gate change mid-sound */
{
    if (s_cont == SOUND_NONE) return;
    const uint8_t o = snd_out(0, s_gate_buz);
    if (o != s_cont_out) { s_cont_out = o; snd_line(SND_EV_OUTCOME, SND_PL_CONT, s_cont, s_cont_trig, o, 0, 0); }
}
static void snd_pass(uint8_t pl, sound_t s, uint8_t trig, int exempt)
{
    const uint8_t o = snd_out(exempt, 0);
    snd_line(SND_EV_START, pl, s, trig, o, 0, 0);
    snd_line(SND_EV_STOP, pl, s, trig, o, SND_WHY_DONE, buzzer_tone_ms(s));
}

int alerts_init(int buzzer_gpio, bool buzzer_active_low, int buzzer_type) { (void)buzzer_gpio; (void)buzzer_active_low; (void)buzzer_type; return 0; }
int alerts_buzzer_gpio(void) { return 1; }
const char *alerts_buzzer_drive(void) { return DASHPAL_DEV_SILENT ? "dev-silent" : "host"; }
bool alerts_dev_silent(void) { return DASHPAL_DEV_SILENT != 0; }
void alerts_set_typed(bool typed) { (void)typed; }
bool alerts_typed(void) { return true; }
void alerts_set_continuous(sound_t s)
{
    if (s == s_cont) return;
    printf("BZ %d\n", (int)s);   /* the buzzer's continuous request (before the Bluetooth gate) */
    const int64_t now = xsim_now_us();
    if (s_cont != SOUND_NONE)
        snd_line(SND_EV_STOP, SND_PL_CONT, s_cont, s_cont_trig, s_cont_out, s == SOUND_NONE ? SND_WHY_STOPPED : SND_WHY_REPLACED,
                 (uint32_t)((now - s_cont_t0) / 1000));
    s_cont = s;
    if (s != SOUND_NONE) {
        s_cont_trig = SND_TRIG_ENGINE;
        s_cont_out = snd_out(0, s_gate_buz);
        s_cont_t0 = now;
        snd_line(SND_EV_START, SND_PL_CONT, s, s_cont_trig, s_cont_out, 0, 0);
    }
}
static void snd_once(sound_t s, uint8_t trig)
{
    printf("BZ1 %d\n", (int)s);
    if (s == SOUND_NONE || (unsigned)s >= SOUND_COUNT || alerts_sound_is_continuous(s)) return;
    if (alerts_sound_is_critical(s_cont)) { snd_line(SND_EV_DROP, SND_PL_ONCE, s, trig, 0, SND_WHY_CRITICAL_PLAYING, 0); return; }
    if (s == SOUND_TEST) s = SOUND_TEST_TYPES;   /* alerts_typed() */
    snd_pass(SND_PL_ONCE, s, trig, s == SOUND_TEST_TYPES);
}
void alerts_play_once_t(sound_t s, sound_trig_t trig) { snd_once(s, (uint8_t)trig); }
void alerts_play_once(sound_t s)
{
    uint8_t trig;
    if (s_route_on) {
        trig = snd_engine_trig(s);
        if (s_route_n < 8) s_route_played[s_route_n++] = s;
    } else {
        trig = s == SOUND_BOOT ? SND_TRIG_BOOT : s == SOUND_TAG_ACK ? SND_TRIG_BUTTON
             : (s == SOUND_TEST || s == SOUND_TEST_TYPES) ? SND_TRIG_CONSOLE_BEEP : SND_TRIG_BLE_FALLBACK;
    }
    snd_once(s, trig);
}
void alerts_play(sound_t s) { alerts_play_once(s); }
void alerts_route_begin(void) { s_route_on = 1; s_route_n = 0; }
void alerts_route_end(const sound_t *once, int n_once)
{
    s_route_on = 0;
    for (int i = 0; i < n_once; ++i) {
        const sound_t s = once[i];
        if (s == SOUND_NONE || (unsigned)s >= SOUND_COUNT) continue;
        int k = 0;
        while (k < s_route_n && s_route_played[k] != s) ++k;
        if (k < s_route_n) { s_route_played[k] = SOUND_NONE; continue; }
        snd_line(SND_EV_START, SND_PL_ONCE, s, snd_engine_trig(s), SND_OUT_GATED, 0, 0);
        snd_line(SND_EV_STOP, SND_PL_ONCE, s, snd_engine_trig(s), SND_OUT_GATED, SND_WHY_HELD, 0);
    }
}
void alerts_log_drain(void) {}
sound_t alerts_continuous(void) { return s_cont; }
void alerts_set_muted(bool muted) { s_muted_buz = muted; snd_cont_check(); }
static int s_volume = BUZZER_VOLUME_DEFAULT;
void alerts_set_volume(int v) { s_volume = v < 0 ? 0 : v > 100 ? 100 : v; }
int alerts_volume(void) { return s_volume; }
bool alerts_muted(void) { return s_muted_buz; }
void alerts_set_cont_gate(bool gated) { printf("BZGATE %d\n", gated ? 1 : 0); s_gate_buz = gated; snd_cont_check(); }
bool alerts_cont_gated(void) { return false; }
void alerts_play_system_t(sound_t s, sound_trig_t trig)
{
    printf("BZ1 %d\n", (int)s);
    if (s == SOUND_NONE || (unsigned)s >= SOUND_COUNT) return;
    if (s == SOUND_IDENTIFY && alerts_sound_is_critical(s_cont)) {
        snd_line(SND_EV_DROP, SND_PL_SYS, s, (uint8_t)trig, 0, SND_WHY_IDENTIFY_CRITICAL, 0);
        return;
    }
    snd_pass(SND_PL_SYS, s, (uint8_t)trig, 1);
}
static volatile uint8_t s_next_sys_trig = SND_TRIG_UNKNOWN;
void alerts_next_system_trig(sound_trig_t trig) { s_next_sys_trig = (uint8_t)trig; }

void alerts_play_system(sound_t s)
{
    if (s == SOUND_SYSTEM && s_next_sys_trig != SND_TRIG_UNKNOWN) {   /* named by the console just before */
        const sound_trig_t named = (sound_trig_t)s_next_sys_trig;
        s_next_sys_trig = SND_TRIG_UNKNOWN;
        alerts_play_system_t(s, named);
        return;
    }
    alerts_play_system_t(s, s == SOUND_IDENTIFY ? SND_TRIG_BLE_IDENTIFY : s == SOUND_PAIRED ? SND_TRIG_BLE_PAIRED
                            : s == SOUND_VIEW ? SND_TRIG_BLE_VIEW : SND_TRIG_BLE_TEST);
}
void alerts_set_led(led_mode_t mode)
{
    if (mode == s_led) return;
    s_led = mode;
    printf("LED %d\n", (int)mode);
}
void alerts_set_led_override(led_mode_t mode, int64_t until_us) { (void)mode; (void)until_us; }
void alerts_set_led_button(led_mode_t mode, int64_t until_us)
{
    (void)until_us;
    if (mode < LED_MODE_COUNT) printf("LEDBTN %d\n", (int)mode);
}
void alerts_button_levels(int *boot, int *ext) { *boot = 0; *ext = 0; }
bool alerts_system_sound_playing(void) { return false; }   /* the host does not wait for the power-off sound */
/* the host's sounds take no time: only a continuous sound (an alert) keeps the buzzer busy */
bool alerts_sound_busy(void) { return s_cont != SOUND_NONE; }
button_event_t alerts_button_poll(void)
{
    if (!s_btn_n) return BUTTON_NONE;
    const button_event_t b = s_btn[0];
    memmove(s_btn, s_btn + 1, (size_t)(--s_btn_n) * sizeof s_btn[0]);
    return b;
}
void alerts_prepare_sleep(void) {}

void xsim_button(button_event_t e)
{
    if (s_btn_n < 16) s_btn[s_btn_n++] = e;
}

/* ------------------------------------------------------------------ serial_io.h: the console */
static serial_cmd_t s_cmd[16];
static int s_cmd_n;

int serial_io_init(void) { return 0; }
void serial_io_print_ready(int storage_ok, int trip) { (void)storage_ok; (void)trip; }
serial_cmd_t serial_io_poll(void)
{
    if (!s_cmd_n) return CMD_NONE;
    const serial_cmd_t c = s_cmd[0];
    memmove(s_cmd, s_cmd + 1, (size_t)(--s_cmd_n) * sizeof s_cmd[0]);
    return c;
}
int serial_io_inject(serial_cmd_t cmd)
{
    if (s_cmd_n >= 16) return -1;
    s_cmd[s_cmd_n++] = cmd;
    return 0;
}
bool serial_io_frame_dbg_due(void) { return false; }   /* "dbg frames" is a board console command: off here */
void serial_io_write_raw(const char *buf, size_t n) { fwrite(buf, 1, n, stderr); }
void serial_io_print_event(const dms_event_t *e) { fprintf(stderr, "event %d t %.3f detail %s\n", e->type, e->t, e->detail); }

/* ------------------------------------------------------------------ power.h, status_log.h, the rest of storage.h */
void power_init(void) {}
const char *power_reset_reason_str(void) { return "host"; }
const char *power_wakeup_cause_str(void) { return "host"; }
bool power_was_brownout(void) { return false; }
bool power_woke_from_sleep(void) { return false; }
bool power_woke_by_timer(void) { return false; }
static uint32_t s_wake_s = 0;
void power_set_wake_timer(uint32_t seconds) { s_wake_s = seconds; }
uint32_t xsim_sleep_s = 0;   /* the simulator's "CMD sleep <seconds>" */
uint32_t serial_io_take_sleep_s(void)
{
    const uint32_t s = xsim_sleep_s;
    xsim_sleep_s = 0;
    return s;
}
float power_temperature_c(void) { return 40.0f; }
void power_deep_sleep(void)
{
    if (s_wake_s) printf("WAKETIMER %u\n", (unsigned)s_wake_s);
    printf("DEEPSLEEP\n");
    fflush(stdout);
    exit(0);
}

void status_log_init(void) {}
void status_log_boot_step(int n, int total, const char *what) { (void)n; (void)total; (void)what; }
void status_log_boot_done(void) {}
void status_log_halt(const char *reason)
{
    printf("HALT %s\n", reason);
    fflush(stdout);
    exit(3);
}
void status_log_set_halt_poll(void (*poll)(void)) { (void)poll; }
void status_log_stage(const char *stage) { (void)stage; }
void status_log_frame_done(uint32_t frame_index) { (void)frame_index; }
void status_log_dump(void) {}

int storage_init(const storage_config_t *cfg) { (void)cfg; return 0; }
int storage_trip_index(void) { return 1; }
void storage_get_stats(storage_stats_t *out) { memset(out, 0, sizeof *out); out->mounted = true; out->trip_index = 1; }
int storage_load_config(storage_cfg_num_cb num_cb, storage_cfg_str_cb str_cb, void *user) { (void)num_cb; (void)str_cb; (void)user; return -1; }
int storage_flush_all_blocking(uint32_t timeout_ms) { (void)timeout_ms; return 0; }
void storage_reserve_trip_space(void) {}

/* ------------------------------------------------------------------ NVS (nvs_flash.h shim): one table in memory */
static struct {
    char key[32];
    uint8_t v;
} s_nvs[8];
static int s_nvs_n;

esp_err_t nvs_flash_init(void) { return ESP_OK; }
esp_err_t nvs_flash_erase(void) { s_nvs_n = 0; return ESP_OK; }
esp_err_t nvs_open(const char *ns, nvs_open_mode_t mode, nvs_handle_t *h) { (void)ns; (void)mode; *h = 1; return ESP_OK; }
esp_err_t nvs_get_u8(nvs_handle_t h, const char *key, uint8_t *v)
{
    (void)h;
    for (int i = 0; i < s_nvs_n; ++i)
        if (!strcmp(s_nvs[i].key, key)) {
            *v = s_nvs[i].v;
            return ESP_OK;
        }
    return ESP_ERR_NVS_NOT_FOUND;
}
esp_err_t nvs_set_u8(nvs_handle_t h, const char *key, uint8_t v)
{
    (void)h;
    for (int i = 0; i < s_nvs_n; ++i)
        if (!strcmp(s_nvs[i].key, key)) {
            s_nvs[i].v = v;
            return ESP_OK;
        }
    if (s_nvs_n >= 8) return ESP_FAIL;
    snprintf(s_nvs[s_nvs_n].key, sizeof s_nvs[0].key, "%s", key);
    s_nvs[s_nvs_n++].v = v;
    printf("NVS %s %u\n", key, (unsigned)v);
    return ESP_OK;
}
esp_err_t nvs_commit(nvs_handle_t h) { (void)h; return ESP_OK; }
void nvs_close(nvs_handle_t h) { (void)h; }
const char *esp_err_to_name(esp_err_t e) { return e == ESP_OK ? "ESP_OK" : "ESP_FAIL"; }
