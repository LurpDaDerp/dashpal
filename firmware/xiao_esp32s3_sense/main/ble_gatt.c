/* The DashPal Bluetooth link on NimBLE (ble_gatt.h, docs/BLE_PROTOCOL.md sections 2 and 5).
 *
 * Who runs what:
 *   - NimBLE host task (core 0, internal stack): GAP / GATT callbacks.  They update the pure cores (ble_link.c, ble_auth.c)
 *     under s_lock - short, non-blocking calls; a committed setup writes NVS - so a verdict is the AUTH read value before
 *     the next ATT request of the same link is served, and they "kick" the ble_link task.  There is no Bluetooth pairing
 *     or bonding (CONFIG_BT_NIMBLE_SECURITY_ENABLE off): all security is the AUTH handshakes and the sealed frames.
 *   - ble_link task (core 0, internal stack, APP_BLE_TASK_PRIORITY): ticks the core (<= 50 ms), seals and notifies its
 *     frames (one mbuf built per attempt: ble_gatts_notify_custom consumes it even on failure; one counter per attempt), then
 *     the aiming picture's VIEW records (after every TX frame, while NimBLE keeps BLE_VIEW_MSYS_FREE_MIN mbufs free, at most
 *     BLE_VIEW_BURST a round and the next round at once; a record held back for mbufs is tried again every VIEW_HELD_WAIT_MS),
 *     advertising (the service ble_link_adv_uuid names), disconnects, forgetting phones, connection parameters, the LED override.
 *   - ble_auth worker (core 0, PSRAM stack, APP_BLE_AUTH_PRIORITY): a pairing's X25519 and key derivation, outside the
 *     lock, and the window's next key pair.
 *   - everyone else (back end, pipeline, alerts task, console): ble_gatt_* wrappers, the cores under s_lock; never NimBLE.
 * The cores' callbacks (on_do, on_auth, save_records, post_job) run with s_lock held: they only set flags, queue buzzer
 * sounds (non-blocking), post to queues, or write the records to NVS. */
#include "ble_gatt.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "alert_sounds.h"
#include "alerts.h"
#include "app_config.h"
#include "ble_auth.h"
#include "ble_crypto.h"
#include "ble_selftest.h"
#include "esp_bt.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "led_pattern.h"
#include "freertos/FreeRTOS.h"
#include "freertos/idf_additions.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "host/ble_hs.h"
#include "host/util/util.h"
#include "nimble/nimble_port.h"
#include "nimble/nimble_port_freertos.h"
#include "nvs.h"
#include "sdkconfig.h"
#include "dev_silent.h"
#include "serial_io.h"
#include "view_relay.h"
#include "services/dis/ble_svc_dis.h"
#include "services/gap/ble_svc_gap.h"
#include "services/gatt/ble_svc_gatt.h"

static const char *TAG = "ble";

#define PAIR_NVS_NS "dp_pair"           /* the paired phones' records (ble_auth_serialize) */
#define PAIR_NVS_KEY "phones"
#define OLD_BOND_NVS_NS "nimble_bond"   /* NimBLE's bond store of firmware that bonded: erased with every phone */
#define SELFTEST_CONN 0xFFFFu           /* a job no link owns: ble selftest times the worker with it */

/* ---- state ------------------------------------------------------------------------------------- */

enum { ST_OFF = 0, ST_PREPARED, ST_STARTING, ST_RUNNING, ST_FAILED, ST_STOPPED };
static const char *const STATE_TXT[] = {"off", "prepared", "starting", "running", "failed", "stopped"};
static const char *const TERM_TXT[] = {"not authenticated in time", "too many bad frames", "wrong proof", "refused key",
                                       "setup claim ended or setup undone", "forgotten", "the same phone connected again",
                                       "silent while both connections were taken"};
#define TERM_IDLE 7   /* the glue's own reason, after the core's BLE_TERM_* (0-6): device.ble_idle_drop_s */
static const char *const SRC_TXT[] = {"none", "boot", "button", "console", "command"};
static const char *const UNDO_TXT[] = {"-", "cancelled", "its phone away 60 s", "10 minutes passed", "the window opened or closed",
                                       "every phone forgotten"};

static ble_link_t *s_L;
static ble_auth_t *s_A;
static SemaphoreHandle_t s_lock;
static QueueHandle_t s_q;
static QueueHandle_t s_jobq;        /* a token per job for the worker (depth 1): never the job itself */
static ble_auth_job_t *s_slot;      /* the job waiting for the worker (PSRAM, under s_lock; wiped when taken) */
static bool s_slot_full;            /* under s_lock */
static SemaphoreHandle_t s_stopped_sem;
static ble_gatt_config_t s_cfg;
static volatile int s_state = ST_OFF;
static char s_reason[96] = "";
static volatile bool s_window_open, s_synced, s_kick_pending, s_stopping, s_worker_ok;
static uint8_t s_own_addr_type;
static uint8_t s_addr_msb[6];
static char s_name[16] = "DashPal";
static uint16_t s_tx_handle;
static uint16_t s_view_handle;      /* the aiming stream's VIEW characteristic */
static volatile bool s_view_on;     /* the aiming stream is on (the LED's dash-dot) */
static int s_view_ended;            /* an aiming stream that was on stopped (ble_gatt_take_view_ended; atomics) */
static uint8_t *s_view_img;         /* its image buffer (PSRAM; the view core zeroes it at every stop) */
static uint32_t s_view_notify_fail;   /* VIEW notifies NimBLE refused */
static uint32_t s_view_no_mbuf;       /* VIEW records held back: the mbuf floor, or no mbuf for the record */
static uint32_t s_run_notify_fail, s_run_no_mbuf;   /* the same for the current (or last) stream: zeroed at its start */
static volatile bool s_view_held;     /* the last VIEW record was held back for mbufs: the link task looks again soon */
#define VIEW_HELD_WAIT_MS 2           /* ... this soon (NimBLE reports no event when the controller frees its buffers) */
/* the link as the controller reports it (the stream's diagnosis: "ble stats" view.itvl_x100 / phy / dl_tx) */
static volatile uint16_t s_last_itvl_x100, s_last_dl_tx;
static volatile uint8_t s_last_phy;
#ifndef CONFIG_BT_NIMBLE_MSYS_2_BLOCK_COUNT
#define CONFIG_BT_NIMBLE_MSYS_2_BLOCK_COUNT 0
#endif
/* A notification's mbufs always come from the first (smallest) msys pool (ble_hs_mbuf_from_flat: os_msys_get_pkthdr(0, 0)),
 * while os_msys_num_free counts both pools: the second pool's blocks are counted as free, so BLE_VIEW_MSYS_FREE_MIN stays
 * free in the first, for the alerts */
#define VIEW_MSYS_FLOOR (CONFIG_BT_NIMBLE_MSYS_2_BLOCK_COUNT + BLE_VIEW_MSYS_FREE_MIN)
static volatile int64_t s_identify_until_us, s_paired_until_us, s_fast_adv_until_us, s_job_done_us;
/* the connected moment (CONNECTED_QUIET_US): when a phone was last seen authenticated (the ble_link task's turns), when the
 * paired chime last played */
#define CONNECTED_QUIET_US 30000000LL
static volatile int64_t s_any_up_us, s_paired_sound_us;
static volatile int s_bond_count;   /* phones paired and stored (ble_auth_count) */
static uint16_t s_adv_itvl, s_adv_uuid;
static uint32_t s_notify_fail, s_queue_drops;
static size_t s_heap_before, s_heap_after;
static TaskHandle_t s_task, s_worker;
static TaskHandle_t s_host;         /* NimBLE's host task while it runs (under s_lock): its stack high-water mark */

/* connections as NimBLE sees them (under s_lock), with the work the ble_link task owes each one: flags, never queue
 * messages, so a full queue loses nothing and a reused handle inherits nothing (the slot is cleared at its DISCONNECT) */
#define PARAMS_FAST_MIN 12    /* the stream's connection interval request: 15 ms exactly (1.25 ms units). An iPhone refuses a
                               * request whose minimum is under 15 ms and keeps its 30 ms; 15-15 is the fastest it grants */
#define PARAMS_FAST_MAX 12
#define TERM_RETRY_MS 2000u   /* a terminate is repeated this often until NimBLE reports the DISCONNECT (design choice:
                               * EALREADY while it is under way is harmless; an HCI error sends nothing and nothing retries) */
typedef struct {
    bool used;
    uint16_t conn;
    bool term_want;           /* the core ended the link: ble_gap_terminate until its DISCONNECT */
    bool forget_want;         /* COMMAND 4: its phone's record goes (on the ble_link task, or at its DISCONNECT) */
    bool params_want;         /* its first session, a stream's start or end: the connection parameter request ... */
    bool params_fast;         /* ... the stream's short interval (PARAMS_FAST_*), else the normal one */
    bool dlen_want;           /* the aiming stream started on it: the data length and 2M PHY requests */
    uint8_t term_reason;      /* BLE_TERM_* (TERM_TXT) */
    uint8_t view_kind;        /* BLE_VIEW_KIND_* of the stream that started */
    uint8_t term_tries;
    uint32_t term_at;         /* ms of the last attempt */
    uint32_t rx_ms;           /* its connect, then its last sealed frame that opened (device.ble_idle_drop_s) */
} gconn_t;
static gconn_t s_conns[BLE_LINK_MAX_LINKS + 1];

/* the controls and the stream's stop, for the ble_link task (atomics): set, then a kick; its 50 ms turn finds them anyway */
enum { P_STOP = 1u, P_UNPAIR = 2u, P_OPEN = 4u, P_VIEW_WIPE = 8u, P_END_WINDOW = 16u };
static uint32_t s_pending;
static volatile int s_open_src;   /* P_OPEN's source (BLE_WSRC_*) */
static uint32_t s_term_retries;   /* terminates repeated (the status) */
static volatile bool s_sync_retry;   /* a sync found no identity address: the ble_link task tries again */
static volatile bool s_nvs_dirty;    /* the last records write failed: the ble_link task writes RAM's records again */
static uint32_t s_nvs_fail;          /* records writes that failed (the status) */
static volatile uint32_t s_sync_try_at, s_worker_try_at, s_nvs_try_at;
static uint32_t s_idle_drop_ms;      /* device.ble_idle_drop_s in ms, 0 = off */
static uint32_t s_idle_drops;        /* links ended by it (the status) */

enum { M_KICK = 1 };
typedef struct {
    uint8_t type;
    uint8_t arg;
    uint16_t conn;
} msg_t;

enum { CHR_INFO = 1, CHR_IDENTIFY, CHR_TX, CHR_RX, CHR_AUTH, CHR_VIEW };

static const ble_uuid128_t UUID_SVC = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_SVC));
static const ble_uuid128_t UUID_PAIRING = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_PAIRING));
static const ble_uuid128_t UUID_PAIRING_SETUP = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_PAIRING_SETUP));
static const ble_uuid128_t UUID_PAIRING_OPEN = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_PAIRING_OPEN));
static const ble_uuid128_t UUID_INFO = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_INFO));
static const ble_uuid128_t UUID_IDENTIFY = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_IDENTIFY));
static const ble_uuid128_t UUID_TX = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_TX));
static const ble_uuid128_t UUID_RX = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_RX));
static const ble_uuid128_t UUID_AUTH = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_AUTH));
static const ble_uuid128_t UUID_VIEW = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_VIEW));

static uint32_t now_ms(void) { return (uint32_t)(esp_timer_get_time() / 1000); }
static void lock(void) { xSemaphoreTake(s_lock, portMAX_DELAY); }
static void unlock(void) { xSemaphoreGive(s_lock); }

/* wake the ble_link task; a full queue only delays the work to its 50 ms turn (counted: queue_drops) */
static void kick(void)
{
    if (s_kick_pending) return;
    s_kick_pending = true;
    const msg_t m = {M_KICK, 0, 0};
    if (!s_q || xQueueSend(s_q, &m, 0) != pdTRUE) {
        s_kick_pending = false;
        s_queue_drops++;
    }
}

static void pend(uint32_t what)
{
    __atomic_or_fetch(&s_pending, what, __ATOMIC_SEQ_CST);
    kick();
}

static void identify(void)
{
    alerts_play_system(SOUND_IDENTIFY);
    s_identify_until_us = esp_timer_get_time() + 3000000;
    kick();
}

static gconn_t *conn_slot(uint16_t conn, bool add);

/* the link core's side effects (s_lock held: flags and queues only) */
static void on_do(void *user, ble_do_t what, uint16_t conn, int arg)
{
    (void)user;
    switch (what) {
    case BLE_DO_GATE: alerts_set_cont_gate(arg != 0); break;
    case BLE_DO_PLAY_ONCE: alerts_play_once((sound_t)arg); break;
    case BLE_DO_PAIRED_CHIME:
        alerts_play_system(SOUND_PAIRED);
        s_paired_until_us = esp_timer_get_time() + LED_PAIRED_MS * 1000LL;   /* the four bright blinks */
        s_paired_sound_us = esp_timer_get_time();
        kick();
        break;
    case BLE_DO_IDENTIFY: identify(); break;
    case BLE_DO_TEST_SOUND: {
        const sound_t s = alert_sounds_test_sound(s_cfg.typed_sounds, arg);
        if (s != SOUND_NONE) alerts_play_system(s);
        break;
    }
    case BLE_DO_RECALIBRATE: serial_io_inject(CMD_CALIB); break;
    case BLE_DO_FORGET: {   /* COMMAND 4: the ble_link task forgets it, or its DISCONNECT does if that comes first */
        gconn_t *c = conn_slot(conn, false);
        if (c) c->forget_want = true;
        kick();
        break;
    }
    case BLE_DO_TERMINATE: {   /* sent, and repeated, by the ble_link task until NimBLE reports the DISCONNECT */
        gconn_t *c = conn_slot(conn, false);
        if (c && !c->term_want) {
            c->term_want = true;
            c->term_reason = (uint8_t)arg;
            c->term_tries = 0;
        }
        kick();
        break;
    }
    case BLE_DO_WINDOW:
        s_window_open = arg != 0;
        kick();   /* advertising follows on the ble_link task's turn */
        break;
    case BLE_DO_UNDO:   /* the setup hold undone: the provisional phone forgotten, the window as the link core left it */
        ESP_LOGW(TAG, "setup undone (%s)", arg > 0 && arg < (int)(sizeof UNDO_TXT / sizeof UNDO_TXT[0]) ? UNDO_TXT[arg] : "?");
        kick();
        break;
    case BLE_DO_VIEW: { /* the aiming stream started (1 setup, 2 re-aim) / stopped: the LED, the link's data length, the encoder's wipe */
        s_view_on = arg != 0;
        if (arg) s_run_notify_fail = s_run_no_mbuf = 0;   /* the new stream's own counts */
        s_view_held = false;
        if (arg == BLE_VIEW_KIND_REAIM) alerts_play_system(SOUND_VIEW);   /* a paired phone opened the camera view: heard */
        if (!arg)   /* the camera may have moved: the back end recalibrates and clears the re-aim flag (never lost to a full queue) */
            __atomic_store_n(&s_view_ended, 1, __ATOMIC_SEQ_CST);
        gconn_t *c = conn_slot(conn, false);
        if (c && arg) {   /* streaming: the longest LL packets, the 2M PHY and a short interval */
            c->dlen_want = true;
            c->view_kind = (uint8_t)arg;
        }
        if (c) {          /* stopped: the normal interval again */
            c->params_want = true;
            c->params_fast = arg != 0;
        }
        if (!arg) pend(P_VIEW_WIPE);
        kick();
        break;
    }
    }
}

/* ---- the auth core's callbacks (s_lock held) --------------------------------------------------- */

static void rand_fill(void *user, uint8_t *out, size_t n)
{
    (void)user;
    esp_fill_random(out, n);   /* true random while the radio is on (Bluetooth running) */
}

static int save_records(void *user, const uint8_t *blob, size_t n)
{
    (void)user;
    nvs_handle_t h;
    if (nvs_open(PAIR_NVS_NS, NVS_READWRITE, &h) != ESP_OK) return -1;
    esp_err_t e = nvs_set_blob(h, PAIR_NVS_KEY, blob, n);
    if (e == ESP_OK) e = nvs_commit(h);
    nvs_close(h);
    if (e != ESP_OK) ESP_LOGE(TAG, "pairing records not stored: %s", esp_err_to_name(e));
    s_nvs_dirty = e != ESP_OK;   /* a forget's failed write is not reported to the auth core: retried from RAM */
    if (e != ESP_OK) s_nvs_fail++;
    return e == ESP_OK ? 0 : -1;
}

/* Hand a job to the worker (s_lock held): the job, with its secret (a precomputed private key), goes into
 * the one slot, which the worker copies out and wipes under the lock; the queue carries only a token, so no secret
 * stays in its storage.  -1 while the slot is taken (the worker has not picked up the last job yet). */
static int put_job(const ble_auth_job_t *job)
{
    if (!s_worker_ok || !s_jobq || !s_slot || s_slot_full) return -1;
    memcpy(s_slot, job, sizeof *s_slot);
    s_slot_full = true;
    const uint8_t token = 1;
    if (xQueueSend(s_jobq, &token, 0) != pdTRUE) {
        bc_wipe(s_slot, sizeof *s_slot);
        s_slot_full = false;
        return -1;
    }
    return 0;
}

static int post_job(void *user, const ble_auth_job_t *job)
{
    (void)user;
    return put_job(job);
}

static void on_auth(void *user, int what, uint16_t conn, const uint8_t *id)
{
    (void)user;
    (void)id;
    if (what == BLE_AUTH_EV_UP) {   /* the first session: interval 15-30 ms */
        gconn_t *c = conn_slot(conn, false);
        if (c) c->params_want = true;
        /* the connected moment: the connected sound and the four bright blinks, when no phone had been connected for 30 s
         * (a phone moving in and out of range, or a second phone joining, stays quiet) and the paired chime did not just
         * play for this very phone */
        const int64_t now = esp_timer_get_time();
        const bool quiet = !s_any_up_us || now - s_any_up_us > CONNECTED_QUIET_US;
        const bool just_paired = s_paired_sound_us && now - s_paired_sound_us < 5000000LL;
        if (quiet && !just_paired) {
            alerts_play_system(SOUND_CONNECTED);
            s_paired_until_us = now + LED_PAIRED_MS * 1000LL;
            ESP_LOGI(TAG, "conn %u: a paired phone connected (the connected sound and blinks)", conn);
        }
        s_any_up_us = now;
    }
    if (what == BLE_AUTH_EV_PAIRED) ESP_LOGI(TAG, "conn %u: a phone paired, held until its setup finishes", conn);
    if (what == BLE_AUTH_EV_COMMITTED) {
        s_bond_count = ble_auth_count(s_A);
        ESP_LOGI(TAG, "conn %u: its setup finished, the phone stored (%d paired)", conn, s_bond_count);
    }
    kick();   /* the advertised state may have changed: the ble_link task's turn updates it */
}

/* ---- connections ------------------------------------------------------------------------------- */

static gconn_t *conn_slot(uint16_t conn, bool add)
{
    gconn_t *freeslot = NULL;
    for (size_t i = 0; i < sizeof s_conns / sizeof s_conns[0]; ++i) {
        if (s_conns[i].used && s_conns[i].conn == conn) return &s_conns[i];
        if (!s_conns[i].used && !freeslot) freeslot = &s_conns[i];
    }
    if (!add || !freeslot) return NULL;
    memset(freeslot, 0, sizeof *freeslot);
    freeslot->used = true;
    freeslot->conn = conn;
    return freeslot;
}

static int conn_count(void)
{
    int n = 0;
    for (size_t i = 0; i < sizeof s_conns / sizeof s_conns[0]; ++i) n += s_conns[i].used;
    return n;
}

/* No phone paired: the pairing window stays open until BLE_WINDOW_BOOT_MS after since - the boot (ble_gatt_start), the
 * forget that left no phone (forgotten), every phone forgotten (service_pending) - source boot, so it also closes after
 * BLE_WINDOW_FACE_CLOSE_MS of a tracked face (counted anew for this window).  A deliberate window, a setup claim or a hold
 * under way keeps the dashcam meanwhile; the no-phone window goes on after them (ble_link_no_phone_window).  s_lock held. */
static void open_no_phone_window(uint32_t now, uint32_t since)
{
    const uint32_t up = now - since;
    if (up < BLE_WINDOW_BOOT_MS) ble_link_no_phone_window(s_L, now, BLE_WINDOW_BOOT_MS - up);
}

/* After a COMMAND 4 forget (s_lock held): the bond count, and the no-phone window when it was the last phone (a setup under
 * way is not undone: the window goes on after its commit or undo) */
static void forgotten(uint32_t now, uint16_t conn, int before, const char *when)
{
    s_bond_count = ble_auth_count(s_A);
    ESP_LOGW(TAG, "conn %u: its phone forgotten%s (%d paired)", conn, when, s_bond_count);
    if (before <= 0 || s_bond_count != 0) return;
    open_no_phone_window(now, now);
    ESP_LOGW(TAG, "no phone paired: pairing open for %u s", (unsigned)(BLE_WINDOW_BOOT_MS / 1000));
}

/* device.ble_idle_drop_s (s_lock held): while both connections are taken, the authenticated link silent longest - not the
 * routing target, not the aiming stream's - is ended once its last opened frame is older than s_idle_drop_ms, through the
 * core's terminate (its alerts and stream handled there; the glue repeats the terminate until the DISCONNECT) */
static void idle_drop(uint32_t now)
{
    if (!s_idle_drop_ms || conn_count() < BLE_LINK_MAX_LINKS) return;
    const int vc = ble_view_conn(ble_link_view(s_L));
    gconn_t *old = NULL;
    for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i) {
        ble_link_info_t li;
        ble_link_link_info(s_L, now, i, &li);
        if (!li.used || !li.authorized || li.target || (int)li.conn == vc) continue;
        gconn_t *c = conn_slot(li.conn, false);
        if (!c || c->term_want || now - c->rx_ms <= s_idle_drop_ms) continue;
        if (!old || (int32_t)(c->rx_ms - old->rx_ms) < 0) old = c;
    }
    if (!old) return;
    ESP_LOGW(TAG, "conn %u: silent %u s while both connections are taken", old->conn, (unsigned)((now - old->rx_ms) / 1000));
    s_idle_drops++;
    ble_link_terminate(s_L, now, old->conn, TERM_IDLE);
}

/* ---- advertising ----------------------------------------------------------------------------- */

static int gap_event(struct ble_gap_event *event, void *arg);

/* The service ble_link_adv_uuid names (0001 closed, 00f0 open with no phone paired, 00f1 being set up, 00f2 open with phones
 * paired); 20 ms (32 units) for 30 s after boot / a disconnect and while the window is open or a setup claim or hold is
 * live; 152.5 ms (244) otherwise; 1022.5 ms (1636) while one phone is connected; none at 2 */
static void adv_update(void)
{
    if (!s_synced || s_stopping) return;
    lock();
    const int n = conn_count();
    const uint16_t uuid = ble_link_adv_uuid(s_L, now_ms());
    unlock();
    if (n >= BLE_LINK_MAX_LINKS) {
        if (ble_gap_adv_active()) ble_gap_adv_stop();
        s_adv_itvl = 0;
        return;
    }
    const bool pairing = uuid != BLE_UUID_SVC;
    const uint16_t itvl = (pairing || esp_timer_get_time() < s_fast_adv_until_us) ? 32 : n ? 1636 : 244;
    if (ble_gap_adv_active()) {
        if (itvl == s_adv_itvl && uuid == s_adv_uuid) return;
        ble_gap_adv_stop();
    }
    struct ble_hs_adv_fields f;
    memset(&f, 0, sizeof f);
    f.flags = BLE_HS_ADV_F_DISC_GEN | BLE_HS_ADV_F_BREDR_UNSUP;
    f.uuids128 = uuid == BLE_UUID_PAIRING_SETUP ? &UUID_PAIRING_SETUP : uuid == BLE_UUID_PAIRING_OPEN ? &UUID_PAIRING_OPEN
                 : uuid == BLE_UUID_PAIRING      ? &UUID_PAIRING : &UUID_SVC;
    f.num_uuids128 = 1;
    f.uuids128_is_complete = 1;
    int rc = ble_gap_adv_set_fields(&f);
    struct ble_hs_adv_fields r;
    memset(&r, 0, sizeof r);
    r.name = (uint8_t *)s_name;
    r.name_len = (uint8_t)strlen(s_name);
    r.name_is_complete = 1;
    if (!rc) rc = ble_gap_adv_rsp_set_fields(&r);
    struct ble_gap_adv_params p;
    memset(&p, 0, sizeof p);
    p.conn_mode = BLE_GAP_CONN_MODE_UND;
    p.disc_mode = BLE_GAP_DISC_MODE_GEN;
    p.itvl_min = p.itvl_max = itvl;
    if (!rc) rc = ble_gap_adv_start(s_own_addr_type, NULL, BLE_HS_FOREVER, &p, gap_event, NULL);
    if (rc) {
        ESP_LOGW(TAG, "advertising failed (rc %d)", rc);
        s_adv_itvl = 0;
        return;
    }
    if (uuid != s_adv_uuid || !s_adv_itvl)
        ESP_LOGI(TAG, "advertising %04x (%s) as %s every %.1f ms", uuid,
                 uuid == BLE_UUID_PAIRING_SETUP ? "being set up" : uuid == BLE_UUID_PAIRING_OPEN ? "pairing open, phones paired"
                 : uuid == BLE_UUID_PAIRING      ? "pairing open, no phone paired" : "pairing closed",
                 s_name, itvl * 0.625);
    s_adv_itvl = itvl;
    s_adv_uuid = uuid;
}

/* ---- GAP / GATT (NimBLE host task) ----------------------------------------------------------- */

static int gap_event(struct ble_gap_event *event, void *arg)
{
    (void)arg;
    struct ble_gap_conn_desc d;
    switch (event->type) {
    case BLE_GAP_EVENT_CONNECT:
        if (event->connect.status == 0) {
            const uint16_t conn = event->connect.conn_handle;
            lock();
            gconn_t *c = conn_slot(conn, true);
            if (c) c->rx_ms = now_ms();
            ble_link_on_connect(s_L, now_ms(), conn);
            ble_link_set_mtu(s_L, now_ms(), conn, ble_att_mtu(conn));
            ble_auth_on_connect(s_A, now_ms(), conn);   /* this link's Nc */
            unlock();
            ESP_LOGI(TAG, "phone connected (conn %u)", conn);
        }
        kick();
        return 0;
    case BLE_GAP_EVENT_DISCONNECT: {
        const uint16_t conn = event->disconnect.conn.conn_handle;
        lock();
        gconn_t *c = conn_slot(conn, false);
        if (c && c->forget_want) {   /* COMMAND 4 not yet carried out: now, while the link's keys still name its phone */
            const int before = ble_auth_count(s_A);
            ble_auth_forget(s_A, now_ms(), conn);
            forgotten(now_ms(), conn, before, " at its disconnect");
        }
        if (c) memset(c, 0, sizeof *c);       /* nothing owed to this handle carries over to its next owner */
        ble_auth_on_disconnect(s_A, conn);   /* every secret of the link wiped */
        ble_link_on_disconnect(s_L, now_ms(), conn);
        unlock();
        s_fast_adv_until_us = esp_timer_get_time() + 30000000;
        ESP_LOGI(TAG, "phone disconnected (conn %u, reason 0x%x)", conn, event->disconnect.reason);
        kick();
        return 0;
    }
    case BLE_GAP_EVENT_MTU:
        ESP_LOGI(TAG, "conn %u MTU %u", event->mtu.conn_handle, event->mtu.value);
        lock();
        ble_link_set_mtu(s_L, now_ms(), event->mtu.conn_handle, event->mtu.value);   /* the aiming picture's record size */
        unlock();
        kick();
        return 0;
    case BLE_GAP_EVENT_CONN_UPDATE:
        if (ble_gap_conn_find(event->conn_update.conn_handle, &d) == 0) {
            ESP_LOGI(TAG, "conn %u parameters: interval %.2f ms, latency %u, supervision timeout %u ms", d.conn_handle, d.conn_itvl * 1.25,
                     d.conn_latency, d.supervision_timeout * 10u);
            s_last_itvl_x100 = (uint16_t)(d.conn_itvl * 125u);
        }
        return 0;
    case BLE_GAP_EVENT_PHY_UPDATE_COMPLETE:
        ESP_LOGI(TAG, "conn %u PHY: tx %u, rx %u (status %d)", event->phy_updated.conn_handle, event->phy_updated.tx_phy,
                 event->phy_updated.rx_phy, event->phy_updated.status);
        if (event->phy_updated.status == 0) s_last_phy = event->phy_updated.tx_phy;
        return 0;
    case BLE_GAP_EVENT_DATA_LEN_CHG:
        ESP_LOGI(TAG, "conn %u data length: tx %u B / %u us, rx %u B", event->data_len_chg.conn_handle, event->data_len_chg.max_tx_octets,
                 event->data_len_chg.max_tx_time, event->data_len_chg.max_rx_octets);
        s_last_dl_tx = event->data_len_chg.max_tx_octets;
        return 0;
    case BLE_GAP_EVENT_SUBSCRIBE:
    case BLE_GAP_EVENT_NOTIFY_TX: kick(); return 0;
    case BLE_GAP_EVENT_ADV_COMPLETE: kick(); return 0;
    default: return 0;
    }
}

/* Every status returned here is 0, 0x80, BLE_ATT_ERR_UNLIKELY (0x0E) or BLE_ATT_ERR_INSUFFICIENT_RES (0x11): never 5, 15 or
 * 0x89, which Android's stack and ble-manager treat as their own (docs/BLE_PROTOCOL.md section 2.2). */
static int chr_access(uint16_t conn, uint16_t attr, struct ble_gatt_access_ctxt *ctxt, void *arg)
{
    (void)attr;
    const int which = (int)(intptr_t)arg;
    switch (which) {
    case CHR_INFO: {
        if (ctxt->op != BLE_GATT_ACCESS_OP_READ_CHR) return BLE_ATT_ERR_UNLIKELY;
        uint8_t out[BLE_INFO_LEN_V2];
        lock();
        ble_auth_info(s_A, now_ms(), conn, out);   /* proto 3, the phone count, flags (window, another link's claim or hold), Nc */
        unlock();
        return os_mbuf_append(ctxt->om, out, sizeof out) == 0 ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES;
    }
    case CHR_IDENTIFY:
        if (ctxt->op != BLE_GATT_ACCESS_OP_WRITE_CHR) return BLE_ATT_ERR_UNLIKELY;
        return 0x80;   /* kept so the handles stay put; an authenticated phone beeps the dashcam with COMMAND 1 */
    case CHR_TX:
        return 0;      /* the read returns the empty value; frames go out as notifications, sealed */
    case CHR_RX: {
        if (ctxt->op != BLE_GATT_ACCESS_OP_WRITE_CHR) return BLE_ATT_ERR_UNLIKELY;
        uint8_t buf[64], plain[64];
        uint16_t n = OS_MBUF_PKTLEN(ctxt->om);
        if (n > sizeof buf) n = sizeof buf;   /* longer than any sealed frame: it does not open */
        if (os_mbuf_copydata(ctxt->om, 0, n, buf) != 0) return BLE_ATT_ERR_UNLIKELY;
        lock();
        const uint32_t now = now_ms();
        const int m = ble_auth_open(s_A, now, conn, buf, n, plain, sizeof plain);   /* opened, or dropped and counted */
        if (m > 0) {
            gconn_t *c = conn_slot(conn, false);
            if (c) c->rx_ms = now;   /* heard from (device.ble_idle_drop_s) */
            ble_link_on_rx(s_L, now, conn, plain, (size_t)m);
        }
        else if (m == BLE_AUTH_E_NOT_UP) ble_link_on_rx(s_L, now, conn, NULL, 0);    /* counted as unauthorized */
        unlock();
        bc_wipe(plain, sizeof plain);
        kick();
        return 0;
    }
    case CHR_AUTH: {
        if (ctxt->op == BLE_GATT_ACCESS_OP_READ_CHR) {
            uint8_t out[BLE_AUTH_PAIR_RESP_LEN];
            lock();
            const size_t n = ble_auth_read(s_A, conn, out, sizeof out);
            unlock();
            const int rc = os_mbuf_append(ctxt->om, out, (uint16_t)n) == 0 ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES;
            bc_wipe(out, sizeof out);
            return rc;
        }
        if (ctxt->op != BLE_GATT_ACCESS_OP_WRITE_CHR) return BLE_ATT_ERR_UNLIKELY;
        uint8_t buf[BLE_AUTH_PAIR_OPEN_LEN];
        const uint16_t n = OS_MBUF_PKTLEN(ctxt->om);
        if (n > sizeof buf) return 0x80;   /* longer than any AUTH write: malformed */
        if (os_mbuf_copydata(ctxt->om, 0, n, buf) != 0) return BLE_ATT_ERR_UNLIKELY;
        const uint16_t mtu = ble_att_mtu(conn);
        lock();
        const int rc = ble_auth_write(s_A, now_ms(), conn, mtu, buf, n);   /* 0 (the verdict is the read value) or 0x80 */
        const int st = ble_auth_link_state(s_A, conn);
        unlock();
        ESP_LOGI(TAG, "conn %u AUTH 0x%02x (%u bytes, MTU %u): %s, link %s", conn, n ? buf[0] : 0, n, mtu, rc ? "malformed" : "answered",
                 ble_auth_state_name(st));
        bc_wipe(buf, sizeof buf);
        kick();
        return rc;
    }
    default: return BLE_ATT_ERR_UNLIKELY;
    }
}

static const struct ble_gatt_svc_def SVCS[] = {
    {
        .type = BLE_GATT_SVC_TYPE_PRIMARY,
        .uuid = &UUID_SVC.u,
        .characteristics = (struct ble_gatt_chr_def[]){
            {.uuid = &UUID_INFO.u, .access_cb = chr_access, .arg = (void *)(intptr_t)CHR_INFO, .flags = BLE_GATT_CHR_F_READ},
            {.uuid = &UUID_IDENTIFY.u, .access_cb = chr_access, .arg = (void *)(intptr_t)CHR_IDENTIFY, .flags = BLE_GATT_CHR_F_WRITE},
            {.uuid = &UUID_TX.u, .access_cb = chr_access, .arg = (void *)(intptr_t)CHR_TX, .val_handle = &s_tx_handle,
             .flags = BLE_GATT_CHR_F_READ | BLE_GATT_CHR_F_NOTIFY},
            {.uuid = &UUID_RX.u, .access_cb = chr_access, .arg = (void *)(intptr_t)CHR_RX,
             .flags = BLE_GATT_CHR_F_WRITE | BLE_GATT_CHR_F_WRITE_NO_RSP},
            {.uuid = &UUID_AUTH.u, .access_cb = chr_access, .arg = (void *)(intptr_t)CHR_AUTH,   /* appended: no handle moves */
             .flags = BLE_GATT_CHR_F_WRITE | BLE_GATT_CHR_F_READ},
            {.uuid = &UUID_VIEW.u, .access_cb = chr_access, .arg = (void *)(intptr_t)CHR_VIEW, .val_handle = &s_view_handle,
             .flags = BLE_GATT_CHR_F_NOTIFY},   /* the aiming stream, appended last after AUTH */
            {0},
        },
    },
    {
        .type = BLE_GATT_SVC_TYPE_PRIMARY,   /* the pairing services: no characteristics, only advertised */
        .uuid = &UUID_PAIRING.u,
        .characteristics = NULL,
    },
    {
        .type = BLE_GATT_SVC_TYPE_PRIMARY,
        .uuid = &UUID_PAIRING_SETUP.u,
        .characteristics = NULL,
    },
    {
        .type = BLE_GATT_SVC_TYPE_PRIMARY,
        .uuid = &UUID_PAIRING_OPEN.u,
        .characteristics = NULL,
    },
    {0},
};

static void on_sync(void)
{
    if (ble_hs_util_ensure_addr(0) != 0 || ble_hs_id_infer_auto(0, &s_own_addr_type) != 0) {
        ESP_LOGE(TAG, "no Bluetooth identity address: tried again in 1 s");
        s_sync_retry = true;   /* NimBLE syncs only once: the ble_link task calls this again */
        return;
    }
    uint8_t a[6] = {0};
    if (ble_hs_id_copy_addr(BLE_ADDR_PUBLIC, a, NULL) != 0) ble_hs_id_copy_addr(s_own_addr_type, a, NULL);
    for (int i = 0; i < 6; ++i) s_addr_msb[i] = a[5 - i];   /* NimBLE keeps it least significant byte first */
    lock();
    ble_auth_set_mac(s_A, s_addr_msb);   /* INFO's mac and every proof's */
    unlock();
    snprintf(s_name, sizeof s_name, "DashPal-%02X%02X", a[1], a[0]);
    ble_svc_gap_device_name_set(s_name);
    ESP_LOGI(TAG, "Bluetooth up: %s, address %02x:%02x:%02x:%02x:%02x:%02x", s_name, s_addr_msb[0], s_addr_msb[1], s_addr_msb[2],
             s_addr_msb[3], s_addr_msb[4], s_addr_msb[5]);
    s_synced = true;
    kick();   /* advertising starts on the ble_link task's turn */
}

static void on_reset(int reason)
{
    ESP_LOGW(TAG, "NimBLE host reset (reason %d)", reason);
    s_synced = false;
    s_sync_retry = false;   /* NimBLE syncs again by itself */
}

static void host_task(void *param)
{
    (void)param;
    lock();
    s_host = xTaskGetCurrentTaskHandle();   /* the GATT callbacks (the AUTH handshakes, every RX open) run on this stack */
    unlock();
    nimble_port_run();   /* returns after nimble_port_stop */
    lock();
    s_host = NULL;       /* before the task deletes itself, so the status never reads a deleted task */
    unlock();
    nimble_port_freertos_deinit();
}

/* ---- the pairing worker -------------------------------------------------------------------------- */

/* the worker's buffers (PSRAM, the worker only): a job copied out of the slot, the window's next key pair */
static ble_auth_job_t *s_wjob;
static uint8_t *s_wpair;

/* the worker's start: its buffers, or false (pairing refused) */
static bool worker_begin(void)
{
    s_wjob = (ble_auth_job_t *)heap_caps_calloc(1, sizeof *s_wjob, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_wpair = (uint8_t *)heap_caps_calloc(1, 64, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_wjob || !s_wpair) {
        ESP_LOGE(TAG, "no memory for the pairing worker: pairing is refused");
        heap_caps_free(s_wjob);
        heap_caps_free(s_wpair);
        s_wjob = NULL;
        s_wpair = NULL;
        s_worker_try_at = now_ms();   /* started again WORKER_RETRY_MS from now */
        s_worker_ok = false;
        return false;
    }
    return true;
}

/* one turn of the worker: a job (its token waited for up to wait), then the window's next key pair */
static void worker_round(TickType_t wait)
{
    ble_auth_job_t *job = s_wjob;
    uint8_t *pair = s_wpair;
    uint8_t token;
    if (xQueueReceive(s_jobq, &token, wait) == pdTRUE) {
        lock();   /* the slot: copied out and wiped at once */
        const bool have = s_slot_full;
        if (have) {
            memcpy(job, s_slot, sizeof *job);
            bc_wipe(s_slot, sizeof *s_slot);
            s_slot_full = false;
        }
        unlock();
        if (have) {
            ble_auth_compute(s_A, job);   /* the X25519 and the derivation, outside the lock */
            s_job_done_us = esp_timer_get_time();
            lock();
            ble_auth_install(s_A, now_ms(), job);   /* only for the same link and request; wiped either way */
            unlock();
            bc_wipe(job, sizeof *job);
            kick();
        }
    }
    if (s_stopping) return;
    lock();
    const int want = ble_auth_wants_pair(s_A, now_ms());
    unlock();
    if (want && ble_auth_make_pair(s_A, pair, pair + 32) == 0) {   /* the window's next key pair */
        lock();
        ble_auth_give_pair(s_A, pair, pair + 32);
        unlock();
    }
    bc_wipe(pair, 64);
}

static void worker_task(void *arg)
{
    (void)arg;
    if (!worker_begin()) {   /* the ble_link task starts it again in WORKER_RETRY_MS */
        vTaskDeleteWithCaps(NULL);   /* its PSRAM stack and TCB freed (plain vTaskDelete would leak them) */
        return;
    }
    for (;;) worker_round(pdMS_TO_TICKS(500));
}

/* ---- the ble_link task ----------------------------------------------------------------------- */

static void drain_tx(void)
{
    unsigned skip = 0;
    ble_tx_t tx;
    uint8_t wire[BLE_SEALED_MAX];
    for (int sent = 0; sent < 48; ++sent) {
        lock();
        const uint32_t now = now_ms();
        const int have = ble_link_tx_next(s_L, now, skip, &tx);
        /* sealed just before the notify, one counter per attempt; a link not authenticated gets nothing in clear */
        const int n = have ? ble_auth_seal(s_A, now, tx.conn, tx.buf, tx.len, wire, sizeof wire) : 0;
        if (have && n < 0) ble_link_tx_done(s_L, now, &tx, 1);
        unlock();
        if (!have) return;
        if (n < 0) continue;
        int rc = BLE_HS_ENOMEM;
        struct os_mbuf *om = ble_hs_mbuf_from_flat(wire, (uint16_t)n);   /* a fresh mbuf for every attempt */
        if (om) rc = ble_gatts_notify_custom(tx.conn, s_tx_handle, om);  /* consumes om, also on failure */
        lock();
        ble_link_tx_done(s_L, now_ms(), &tx, rc == 0);
        unlock();
        if (rc) {
            s_notify_fail++;
            skip |= 1u << tx.slot;   /* that phone waits (retried on its NOTIFY_TX or the next tick), the other goes on */
        }
    }
    kick();   /* more to send: come back right away */
}

/* The aiming picture's VIEW records, after every TX frame waiting for their phone: sealed in direction 3 just before the
 * notify (one counter per attempt), while NimBLE keeps BLE_VIEW_MSYS_FREE_MIN mbufs free, at most BLE_VIEW_BURST a round
 * (then a kick: the next round runs at once, its TX frames first) */
static void drain_view(void)
{
    static uint8_t rec[BLE_VIEW_REC_MAX], wire[BLE_VIEW_REC_MAX + 20];   /* this task only */
    s_view_held = false;
    for (int n = 0; n < BLE_VIEW_BURST; ++n) {
        uint16_t conn = 0;
        int len = 0, sealed = -1;
        lock();
        const uint32_t now = now_ms();
        ble_view_t *V = ble_link_view(s_L);
        const int vc = ble_view_conn(V);
        if (vc >= 0 && ble_link_tx_pending(s_L, (uint16_t)vc) == 0) len = ble_view_next(V, now, rec, sizeof rec, &conn);
        if (len > 0) sealed = ble_auth_seal_view(s_A, now, conn, rec, (size_t)len, wire, sizeof wire);
        unlock();
        bc_wipe(rec, sizeof rec);   /* the picture's bytes in clear: never kept */
        if (len <= 0 || sealed < 0) return;   /* nothing, or the link not up (the core stops the stream) */
        int rc = BLE_HS_ENOMEM;
        struct os_mbuf *om = NULL;
        if (os_msys_num_free() >= VIEW_MSYS_FLOOR) om = ble_hs_mbuf_from_flat(wire, (uint16_t)sealed);
        if (om) rc = ble_gatts_notify_custom(conn, s_view_handle, om);   /* consumes om, also on failure */
        lock();
        ble_view_sent(ble_link_view(s_L), now_ms(), rc == 0);   /* refused: offered again under the next counter */
        unlock();
        if (rc) {
            if (om) {
                s_view_notify_fail++;
                s_run_notify_fail++;
            } else {
                s_view_no_mbuf++;   /* the controller has not sent the queued records yet */
                s_run_no_mbuf++;
            }
            s_view_held = true;
            return;   /* retried on NOTIFY_TX or within VIEW_HELD_WAIT_MS */
        }
    }
    kick();
}

static void erase_ns(const char *ns)
{
    nvs_handle_t h;
    if (nvs_open(ns, NVS_READWRITE, &h) != ESP_OK) return;
    nvs_erase_all(h);
    nvs_commit(h);
    nvs_close(h);
}

static void handle(const msg_t *m)
{
    if (m->type == M_KICK) s_kick_pending = false;   /* a wake-up: the work itself is in the flags */
}

/* ble_gatt_stop: advertising off, every link dropped, the host stopped */
static void do_stop(void)
{
    s_stopping = true;
    if (ble_gap_adv_active()) ble_gap_adv_stop();
    lock();
    uint16_t conns[sizeof s_conns / sizeof s_conns[0]];
    int n = 0;
    for (size_t i = 0; i < sizeof s_conns / sizeof s_conns[0]; ++i)
        if (s_conns[i].used) conns[n++] = s_conns[i].conn;
    unlock();
    for (int i = 0; i < n; ++i) ble_gap_terminate(conns[i], BLE_ERR_REM_USER_CONN_TERM);
    vTaskDelay(pdMS_TO_TICKS(100));
    nimble_port_stop();
    s_state = ST_STOPPED;
    xSemaphoreGive(s_stopped_sem);
}

/* the controls, in this order: stop; every phone forgotten and every link ended; the window's end (a single press), the
 * window (its source); the stream's wipe */
static void service_pending(void)
{
    const uint32_t p = __atomic_exchange_n(&s_pending, 0u, __ATOMIC_SEQ_CST);
    if (p & P_STOP) {
        do_stop();
        return;
    }
    if (s_stopping) return;   /* the host is (being) stopped: no more NimBLE calls */
    if (p & P_UNPAIR) {
        lock();
        ble_auth_forget_all(s_A, now_ms());   /* every record and a setup's provisional phone (persisted empty), every link ended */
        s_bond_count = 0;
        for (size_t i = 0; i < sizeof s_conns / sizeof s_conns[0]; ++i)
            if (s_conns[i].used && !s_conns[i].term_want) {   /* also a link the auth core does not track */
                s_conns[i].term_want = true;
                s_conns[i].term_reason = BLE_TERM_FORGET;
                s_conns[i].term_tries = 0;
            }
        unlock();
        erase_ns(PAIR_NVS_NS);
        erase_ns(OLD_BOND_NVS_NS);
        ESP_LOGW(TAG, "every phone forgotten");
    }
    if (p & P_END_WINDOW) {   /* the single press: the window's time is up now (a setup in progress goes on) */
        lock();
        ble_link_end_window(s_L, now_ms());
        unlock();
    }
    if (p & P_OPEN) {   /* the source: the double press or the 10-s hold: button; "ble pair" / "ble unpair": console */
        lock();
        ble_link_open_window(s_L, now_ms(), BLE_WINDOW_MS, s_open_src);
        unlock();
    }
    if (p & P_UNPAIR) {   /* no phone left: the window of a device with none (open_no_phone_window), as after a boot; the
                           * source just opened (button / console) keeps it for its 120 s, the silent window goes on after */
        lock();
        if (s_bond_count == 0) open_no_phone_window(now_ms(), now_ms());
        unlock();
    }
    if (p & P_VIEW_WIPE) {
        view_relay_wipe();   /* the link task wipes the reassembler and the decoder (the view core zeroed its image already) */
        ESP_LOGI(TAG, "the aiming picture stopped");
    }
}

/* what each connection is owed: its forget, its parameter and data length requests, its terminate (repeated every
 * TERM_RETRY_MS until the DISCONNECT clears the slot) */
static void service_conns(void)
{
    enum { N = sizeof s_conns / sizeof s_conns[0] };
    uint16_t par[N], dl[N], term[N];
    uint8_t dkind[N], treason[N], ttries[N], pfast[N];
    int np = 0, nd = 0, nt = 0;
    lock();
    const uint32_t now = now_ms();
    for (size_t i = 0; i < N; ++i) {
        gconn_t *c = &s_conns[i];
        if (!c->used) continue;
        if (c->forget_want) {   /* COMMAND 4: that phone's record goes (persisted), then the core ends its link */
            c->forget_want = false;
            const int before = ble_auth_count(s_A);
            ble_auth_forget(s_A, now, c->conn);
            forgotten(now, c->conn, before, "");
        }
        if (c->params_want) {
            c->params_want = false;
            pfast[np] = c->params_fast;
            par[np++] = c->conn;
        }
        if (c->dlen_want) {
            c->dlen_want = false;
            dkind[nd] = c->view_kind;
            dl[nd++] = c->conn;
        }
        if (c->term_want && (c->term_tries == 0 || now - c->term_at >= TERM_RETRY_MS)) {
            c->term_at = now;
            if (c->term_tries < 255) c->term_tries++;
            ttries[nt] = c->term_tries;
            treason[nt] = c->term_reason;
            term[nt++] = c->conn;
        }
    }
    unlock();
    for (int i = 0; i < np; ++i) {
        /* normal: Apple's rules, interval 15-30 ms, latency 0, supervision timeout 6 s; streaming: 15 ms exactly (a phone that
         * refuses it keeps its interval); the central decides */
        const struct ble_gap_upd_params p = {.itvl_min = pfast[i] ? PARAMS_FAST_MIN : 12, .itvl_max = pfast[i] ? PARAMS_FAST_MAX : 24,
                                             .latency = 0, .supervision_timeout = 600, .min_ce_len = 0, .max_ce_len = 0};
        const int rc = ble_gap_update_params(par[i], &p);
        if (rc) ESP_LOGW(TAG, "conn %u: parameter request failed (rc %d)", par[i], rc);
    }
    for (int i = 0; i < nd; ++i) {
        ESP_LOGI(TAG, "conn %u: the aiming picture is on (%s)", dl[i], dkind[i] == BLE_VIEW_KIND_REAIM ? "re-aim" : "setup");
        int rc = ble_gap_set_data_len(dl[i], 251, 2120);   /* the longest LL packets, once per stream */
        if (rc) ESP_LOGW(TAG, "conn %u: data length request failed (rc %d)", dl[i], rc);
        rc = ble_gap_set_prefered_le_phy(dl[i], BLE_GAP_LE_PHY_2M_MASK, BLE_GAP_LE_PHY_2M_MASK, BLE_GAP_LE_PHY_CODED_ANY);   /* 2M PHY */
        if (rc) ESP_LOGW(TAG, "conn %u: 2M PHY request failed (rc %d)", dl[i], rc);
    }
    for (int i = 0; i < nt; ++i) {
        if (ttries[i] == 1)
            ESP_LOGW(TAG, "conn %u: disconnecting (%s)", term[i], treason[i] < sizeof TERM_TXT / sizeof TERM_TXT[0] ? TERM_TXT[treason[i]] : "?");
        else s_term_retries++;
        const int rc = ble_gap_terminate(term[i], BLE_ERR_REM_USER_CONN_TERM);
        if (rc && rc != BLE_HS_EALREADY) ESP_LOGW(TAG, "conn %u: disconnect failed (rc %d, attempt %u): retried", term[i], rc, ttries[i]);
    }
}

/* the slow repairs: a sync that found no address (every 1 s), a pairing worker that is gone (every 10 s), pairing records
 * whose NVS write failed (every 5 s, RAM being the truth) */
#define SYNC_RETRY_MS 1000u
#define WORKER_RETRY_MS 10000u
#define NVS_RETRY_MS 5000u
static void on_sync(void);
static void worker_task(void *arg);

static void maintain(void)
{
    const uint32_t now = now_ms();
    if (s_sync_retry && !s_synced && now - s_sync_try_at >= SYNC_RETRY_MS) {
        s_sync_try_at = now;
        s_sync_retry = false;
        on_sync();   /* NimBLE calls it only after a reset: tried again here (it sets s_sync_retry again on failure) */
    }
    if (!s_worker_ok && now - s_worker_try_at >= WORKER_RETRY_MS) {
        s_worker_try_at = now;
        s_worker_ok = true;
        if (xTaskCreatePinnedToCoreWithCaps(worker_task, "ble_auth", APP_BLE_AUTH_STACK, NULL, APP_BLE_AUTH_PRIORITY, &s_worker, APP_PERIPH_CORE,
                                            MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS)
            s_worker_ok = false;
        else ESP_LOGW(TAG, "the pairing worker started again");
    }
    if (s_nvs_dirty && now - s_nvs_try_at >= NVS_RETRY_MS) {
        s_nvs_try_at = now;
        uint8_t blob[BLE_AUTH_BLOB_MAX];
        lock();
        const size_t n = ble_auth_serialize(s_A, blob, sizeof blob);
        if (save_records(NULL, blob, n) == 0) ESP_LOGW(TAG, "pairing records stored on a retry");
        unlock();
        bc_wipe(blob, sizeof blob);
    }
}

/* LED: the aiming picture's dash-dot while it goes to the phone (first: no other pattern hides it), identify's flicker (3 s),
 * a new pairing's or a connection's four bright blinks, the pairing window's fade while it is open (a setup hold keeps it) */
static void led_update(void)
{
    static led_mode_t shown = LED_MODE_COUNT;
    const int64_t now = esp_timer_get_time();
    led_mode_t want = LED_MODE_COUNT;
    int64_t until = 0;
    if (s_view_on) { want = LED_AIMING; until = now + 300000; }   /* renewed every tick */
    else if (now < s_identify_until_us) { want = LED_IDENTIFY; until = s_identify_until_us; }
    else if (now < s_paired_until_us) { want = LED_PAIRED; until = s_paired_until_us; }
    else if (s_window_open) { want = LED_PAIRING; until = now + 300000; }   /* renewed every tick: lapses if this task stalls */
    if (want != LED_MODE_COUNT || shown != LED_MODE_COUNT) alerts_set_led_override(want, until);
    shown = want;
}

/* one turn of the ble_link task: its messages (the first waited for up to wait), the tick, the frames, advertising, the LED */
static void link_round(TickType_t wait)
{
    static bool prev_window = false;
    msg_t m;
    if (xQueueReceive(s_q, &m, wait) == pdTRUE) {
        do {
            handle(&m);
        } while (xQueueReceive(s_q, &m, 0) == pdTRUE);
    }
    service_pending();   /* the controls, also when their wake-up found the queue full */
    if (s_stopping) return;
    s_kick_pending = false;
    service_conns();     /* forgets, requests, terminates (a terminate the tick decides goes out on the next turn: kicked) */
    lock();
    ble_link_tick(s_L, now_ms());
    idle_drop(now_ms());
    for (size_t i = 0; i < sizeof s_conns / sizeof s_conns[0]; ++i)   /* a phone still connected: no connected sound yet */
        if (s_conns[i].used && ble_link_authorized(s_L, s_conns[i].conn)) {
            s_any_up_us = esp_timer_get_time();
            break;
        }
    unlock();
    drain_tx();
    drain_view();   /* TX frames first, always */
    if (s_window_open != prev_window) {
        prev_window = s_window_open;
        ESP_LOGI(TAG, "pairing window %s", prev_window ? "OPEN: a new phone can pair now" : "closed");
    }
    maintain();
    adv_update();   /* the fast period's end, a missed restart */
    led_update();
}

/* the link task's wait for its next turn, in ms.  Streaming: a record held back for mbufs is tried again within
 * VIEW_HELD_WAIT_MS (the controller frees them as it sends, with no event); a picture, an acknowledgement or a NOTIFY_TX
 * kicks the task at once, the 10 ms is the safety net */
static uint32_t link_wait_ms(void) { return s_view_on ? (s_view_held ? VIEW_HELD_WAIT_MS : 10u) : 50u; }

static void link_task(void *arg)
{
    (void)arg;
    for (;;) link_round(pdMS_TO_TICKS(link_wait_ms()));
}

/* ---- public ------------------------------------------------------------------------------------ */

int ble_gatt_prepare(const ble_gatt_config_t *cfg)
{
    if (s_L) return 0;
    s_cfg = *cfg;
    s_L = (ble_link_t *)heap_caps_calloc(1, ble_link_sizeof(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);   /* 4 KB event ring: PSRAM */
    s_A = (ble_auth_t *)heap_caps_calloc(1, ble_auth_sizeof(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_lock = xSemaphoreCreateMutex();
    s_q = xQueueCreate(32, sizeof(msg_t));
    s_jobq = xQueueCreate(1, sizeof(uint8_t));
    s_slot = (ble_auth_job_t *)heap_caps_calloc(1, sizeof *s_slot, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_stopped_sem = xSemaphoreCreateBinary();
    s_view_img = (uint8_t *)heap_caps_calloc(1, BLE_VIEW_MAX_JPEG, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);   /* the aiming picture */
    if (!s_L || !s_A || !s_lock || !s_q || !s_jobq || !s_slot || !s_stopped_sem) {
        snprintf(s_reason, sizeof s_reason, "out of memory for the link state");
        s_state = ST_FAILED;
        heap_caps_free(s_L);
        heap_caps_free(s_A);
        heap_caps_free(s_slot);
        s_L = NULL;
        s_A = NULL;
        s_slot = NULL;
        return -1;
    }
    /* phones are counted for the window at ble_gatt_start; until then it stays closed */
    const ble_link_config_t lc = {cfg->boot_id, cfg->ack_ms, 1};
    s_idle_drop_ms = cfg->idle_drop_s < 0 ? 0u : (uint32_t)(cfg->idle_drop_s ? cfg->idle_drop_s : BLE_IDLE_DROP_S_DEFAULT) * 1000u;
    ble_link_init(s_L, &lc, on_do, NULL, now_ms());
    ble_link_set_view_buffer(s_L, s_view_img, s_view_img ? BLE_VIEW_MAX_JPEG : 0);   /* none: the stream refuses (memory) */
    ble_link_view_device(s_L, now_ms(), 1, 0, 0);   /* the encoder is set up at ble_gatt_start */
    ble_auth_config_t ac;
    memset(&ac, 0, sizeof ac);
    ac.rand = rand_fill;
    ac.save = save_records;
    ac.post_job = post_job;
    ac.notify = on_auth;
    ac.fw_major = BLE_FW_MAJOR;
    ac.fw_minor = BLE_FW_MINOR;
    esp_read_mac(ac.mac, ESP_MAC_BT);   /* NimBLE's address replaces it at sync */
    ble_auth_init(s_A, &ac, s_L);
    /* the paired phones (NVS) */
    nvs_handle_t h;
    if (nvs_open(PAIR_NVS_NS, NVS_READONLY, &h) == ESP_OK) {
        uint8_t blob[BLE_AUTH_BLOB_MAX];
        size_t n = sizeof blob;
        const esp_err_t e = nvs_get_blob(h, PAIR_NVS_KEY, blob, &n);
        nvs_close(h);
        if ((e == ESP_OK && ble_auth_load(s_A, blob, n) != 0) || e == ESP_ERR_NVS_INVALID_LENGTH)
            ESP_LOGW(TAG, "pairing records unreadable: every phone must set up again");
        bc_wipe(blob, sizeof blob);
    }
    s_bond_count = ble_auth_count(s_A);
    s_state = ST_PREPARED;
    return 0;
}

bool ble_gatt_prepared(void) { return s_L != NULL; }
const char *ble_gatt_state(void) { return STATE_TXT[s_state]; }
const char *ble_gatt_reason(void) { return s_reason; }

static int fail(const char *what, int code)
{
    snprintf(s_reason, sizeof s_reason, "%s (%d), free internal %u B", what, code, (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    ESP_LOGE(TAG, "Bluetooth off: %s - alerts stay on the buzzer", s_reason);
    s_state = ST_FAILED;
    return -1;
}

int ble_gatt_start(size_t internal_budget, size_t internal_floor)
{
    if (!s_L) return fail("not prepared", 0);
    s_state = ST_STARTING;
    s_heap_before = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    if (s_heap_before < internal_budget) return fail("not enough internal RAM to start", (int)internal_budget);
    esp_err_t e = nimble_port_init();   /* controller + host */
    if (e != ESP_OK) {
        esp_bt_controller_mem_release(ESP_BT_MODE_BLE);
        return fail("nimble_port_init failed", e);
    }
    ble_hs_cfg.reset_cb = on_reset;
    ble_hs_cfg.sync_cb = on_sync;
    ble_svc_gap_init();
    ble_svc_gatt_init();
    ble_svc_dis_init();
    ble_svc_dis_manufacturer_name_set("DashPal");
    ble_svc_dis_model_number_set("DP-1");
    static char fw[24];
    snprintf(fw, sizeof fw, "dms-core %d.%d.%d", BLE_FW_MAJOR, BLE_FW_MINOR, BLE_FW_PATCH);
    ble_svc_dis_firmware_revision_set(fw);
    int rc = ble_gatts_count_cfg(SVCS);
    if (!rc) rc = ble_gatts_add_svcs(SVCS);
    if (rc) {
        nimble_port_deinit();
        esp_bt_controller_mem_release(ESP_BT_MODE_BLE);
        return fail("GATT table rejected", rc);
    }
    ble_svc_gap_device_name_set(s_name);
    s_heap_after = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    if (s_heap_after < internal_floor) {
        nimble_port_deinit();
        esp_bt_controller_mem_release(ESP_BT_MODE_BLE);
        return fail("too little internal RAM left after Bluetooth init", (int)s_heap_after);
    }
    if (xTaskCreatePinnedToCore(link_task, "ble_link", APP_BLE_TASK_STACK, NULL, APP_BLE_TASK_PRIORITY, &s_task, APP_PERIPH_CORE) != pdPASS) {
        nimble_port_deinit();
        esp_bt_controller_mem_release(ESP_BT_MODE_BLE);
        return fail("ble_link task not created", 0);
    }
    s_worker_ok = true;
    if (xTaskCreatePinnedToCoreWithCaps(worker_task, "ble_auth", APP_BLE_AUTH_STACK, NULL, APP_BLE_AUTH_PRIORITY, &s_worker, APP_PERIPH_CORE,
                                        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS) {
        s_worker_try_at = now_ms();   /* Bluetooth runs; a PAIR_OPEN is answered R_NOT_NOW until the ble_link task starts it */
        s_worker_ok = false;
        ESP_LOGE(TAG, "the pairing worker was not created: pairing is refused, tried again in 10 s");
    }
    const int view_ok = view_relay_init() == 0;   /* the aiming picture's source: the vision board's JPEG, relayed */
    lock();
    ble_link_view_device(s_L, now_ms(), 1, 0, view_ok);
    const int phones = ble_auth_count(s_A);
    ble_link_set_bonds(s_L, now_ms(), (uint8_t)phones);
    if (phones == 0) open_no_phone_window(now_ms(), 0);   /* out of the box: pairing open for the first 10 minutes after boot */
    unlock();
    s_fast_adv_until_us = esp_timer_get_time() + 30000000;
    nimble_port_freertos_init(host_task);
    s_state = ST_RUNNING;
    ESP_LOGI(TAG, "Bluetooth started: %d phone(s) paired%s, internal RAM %u -> %u B free", phones,
             phones ? "" : ", pairing open for a new phone", (unsigned)s_heap_before, (unsigned)s_heap_after);
    return 0;
}

void ble_gatt_stop(void)
{
    if (s_state != ST_RUNNING) return;
    pend(P_STOP);
    if (xSemaphoreTake(s_stopped_sem, pdMS_TO_TICKS(1500)) != pdTRUE) ESP_LOGW(TAG, "Bluetooth did not stop in time");
}

int ble_gatt_on_sound(uint8_t cont_sound, uint8_t cont_tier, uint8_t level, const ble_once_t *once, int n_once)
{
    if (!s_L) return -1;
    lock();
    const int g = ble_link_on_sound(s_L, now_ms(), cont_sound, cont_tier, level, once, n_once);
    unlock();
    if (s_state == ST_RUNNING) kick();
    return g;
}

void ble_gatt_on_event(const ble_event_rec_t *e)
{
    if (!s_L) return;
    lock();
    ble_link_on_event(s_L, now_ms(), e);
    unlock();
    if (s_state == ST_RUNNING) kick();
}

void ble_gatt_set_device(uint8_t state, uint8_t dev_flags, uint8_t fps_x10, int8_t temp_c)
{
    if (!s_L) return;
    lock();
    ble_link_set_device(s_L, now_ms(), state, dev_flags, fps_x10, temp_c);
    unlock();
}

void ble_gatt_set_muted(bool muted)
{
    if (!s_L) return;
    lock();
    ble_link_set_muted(s_L, now_ms(), muted);
    unlock();
    if (s_state == ST_RUNNING) kick();
}

void ble_gatt_context(double *speed_kmh, double *local_min, double *phone_live)
{
    *speed_kmh = NAN;
    *local_min = NAN;
    *phone_live = 0.0;
    if (!s_L) return;
    lock();
    const uint32_t now = now_ms();
    ble_link_context(s_L, now, speed_kmh, local_min);
    *phone_live = ble_link_phone_live(s_L, now) ? 1.0 : 0.0;
    unlock();
}

int ble_gatt_drive_state(void)
{
    if (!s_L || s_state != ST_RUNNING) return BLE_DRIVE_NONE;
    lock();
    const int d = ble_link_drive_state(s_L, now_ms());
    unlock();
    return d;
}

int ble_gatt_buzzer_off(void)
{
    if (!s_L || s_state != ST_RUNNING) return 0;
    lock();
    const int off = ble_link_buzzer_off(s_L, now_ms());
    unlock();
    return off;
}

int ble_gatt_moving(void)
{
    if (!s_L || s_state != ST_RUNNING) return 0;
    lock();
    const int moving = ble_link_moving(s_L, now_ms());
    unlock();
    return moving;
}

bool ble_gatt_running(void) { return s_state == ST_RUNNING; }

int ble_gatt_epoch_ms(uint32_t uptime_ms, int64_t *epoch_ms)
{
    if (!s_L) return 0;
    lock();
    const int ok = ble_link_epoch_ms(s_L, uptime_ms, epoch_ms);
    unlock();
    return ok;
}

static void pend_open(int src)
{
    s_open_src = src;
    pend(P_OPEN);
}

void ble_gatt_open_window(void)
{
    if (s_state == ST_RUNNING) pend_open(BLE_WSRC_BUTTON);
}

void ble_gatt_console_pair(void)
{
    if (s_state == ST_RUNNING) pend_open(BLE_WSRC_CONSOLE);
}

void ble_gatt_unpair_all(void)
{
    if (s_state != ST_RUNNING) return;
    pend(P_UNPAIR);
    pend_open(BLE_WSRC_CONSOLE);   /* pairable again for 2 minutes */
}

void ble_gatt_end_window(void)
{
    if (s_state == ST_RUNNING) pend(P_END_WINDOW);
}

bool ble_gatt_window_open(void) { return s_state == ST_RUNNING && s_window_open; }

int ble_gatt_pairing(int *src, uint32_t *gen, int *hold)
{
    *src = 0;
    *gen = 0;
    *hold = 0;
    if (!s_L || s_state != ST_RUNNING || !s_window_open) return 0;   /* closed: no lock taken */
    lock();
    const uint32_t now = now_ms();
    const int open = ble_link_window_open(s_L, now);
    *src = ble_link_window_src(s_L);
    *gen = ble_link_window_gen(s_L);
    *hold = ble_link_hold_live(s_L);
    unlock();
    return open;
}

void ble_gatt_wipe_and_open(void)
{
    if (s_state != ST_RUNNING) return;
    pend(P_UNPAIR);                /* every phone forgotten and disconnected ... */
    pend_open(BLE_WSRC_BUTTON);    /* ... then the pairing window, in this order (service_pending: unpair before open) */
}

void ble_gatt_note_face(uint32_t ms)
{
    if (!s_L || !ms) return;
    lock();
    ble_link_note_face(s_L, now_ms(), ms);
    unlock();
}

/* ---- the aiming picture (the back end, the encoder) ------------------------------------------------ */

bool ble_gatt_view_on(void) { return s_view_on; }

int ble_gatt_take_view_ended(void) { return __atomic_exchange_n(&s_view_ended, 0, __ATOMIC_SEQ_CST); }

void ble_gatt_view_device(int camera_ok, int usb_busy)
{
    if (!s_L) return;
    static int shown_cam = -1, shown_usb = -1;
    if (camera_ok == shown_cam && usb_busy == shown_usb) return;   /* only a change takes the lock */
    shown_cam = camera_ok;
    shown_usb = usb_busy;
    lock();
    ble_link_view_device(s_L, now_ms(), camera_ok, usb_busy, view_relay_ready());
    unlock();
    kick();
}

void ble_gatt_aim_put(const ble_view_aim_t *a)
{
    if (!s_L || !s_view_on) return;
    lock();
    ble_link_view_aim(s_L, now_ms(), a);
    unlock();
    kick();
}

void ble_gatt_view_offer(const uint8_t *jpeg, size_t len, uint8_t orient_k)
{
    if (!s_L || !s_view_on) return;
    lock();   /* one lock: taken when the stream wants a picture, copied into the view core's buffer */
    ble_view_t *V = ble_link_view(s_L);
    const uint32_t now = now_ms();
    const uint32_t token = ble_view_begin_frame(V, now);
    const int frame = token ? ble_view_put_image_k(V, now, token, jpeg, len, orient_k <= 3u ? orient_k : -1) : 0;
    unlock();
    if (frame) kick();
}

int ble_gatt_view_put(uint32_t token, const uint8_t *jpeg, size_t len)
{
    if (!s_L) return 0;
    lock();
    const int frame = ble_view_put_image(ble_link_view(s_L), now_ms(), token, jpeg, len);   /* copied into the view core's buffer */
    unlock();
    kick();
    return frame;
}

/* ---- the console's self-test ----------------------------------------------------------------------- */

void ble_gatt_selftest_json(char *buf, size_t cap)
{
    const char *failed = ble_selftest_vectors();
    if (failed) {
        snprintf(buf, cap, "{\"ok\":false,\"failed\":\"%s\"}", failed);
        return;
    }
    /* one X25519 here, timed (RFC 7748 section 6.1's private key) */
    static const uint8_t PRIV[32] = {0x77, 0x07, 0x6d, 0x0a, 0x73, 0x18, 0xa5, 0x7d, 0x3c, 0x16, 0xc1, 0x72, 0x51, 0xb2, 0x66, 0x45,
                                     0xdf, 0x4c, 0x2f, 0x87, 0xeb, 0xc0, 0x99, 0x2a, 0xb1, 0x77, 0xfb, 0xa5, 0x1d, 0xb9, 0x2c, 0x2a};
    uint8_t pub[32];
    const int64_t t0 = esp_timer_get_time();
    const int xr = bc_x25519_public(PRIV, pub);
    const int x_ms = (int)((esp_timer_get_time() - t0 + 500) / 1000);
    if (xr != 0) {
        snprintf(buf, cap, "{\"ok\":false,\"failed\":\"x25519_timed\"}");
        return;
    }
    /* one pairing answer through the worker (a job no link owns: computed, timed, discarded), with a precomputed key pair as
     * a PAIR_OPEN in an open window has it */
    int pr_ms = -1;
    if (s_state == ST_RUNNING && s_worker_ok) {
        ble_auth_job_t job;
        memset(&job, 0, sizeof job);
        job.conn = SELFTEST_CONN;
        memcpy(job.mac, s_addr_msb, 6);
        esp_fill_random(job.nc, sizeof job.nc);
        job.req[0] = BLE_AUTH_PAIR_OPEN;
        job.req[1] = BLE_AUTH_VERSION;
        memcpy(job.req + 34, pub, 32);   /* a valid phone key */
        if (ble_auth_make_pair(s_A, job.b, job.B) == 0) job.have_pair = 1;
        s_job_done_us = 0;
        const int64_t t1 = esp_timer_get_time();
        int posted = -1;
        for (int i = 0; i < 20 && posted != 0; ++i) {   /* the slot may hold a pairing for up to 200 ms */
            lock();
            posted = put_job(&job);
            unlock();
            if (posted != 0) vTaskDelay(pdMS_TO_TICKS(10));
        }
        if (posted == 0) {
            for (int i = 0; i < 300 && s_job_done_us < t1; ++i) vTaskDelay(pdMS_TO_TICKS(10));
            if (s_job_done_us >= t1) pr_ms = (int)((s_job_done_us - t1 + 500) / 1000);
        }
        bc_wipe(&job, sizeof job);
    }
    if (pr_ms < 0) snprintf(buf, cap, "{\"ok\":true,\"x25519_ms\":%d,\"pair_resp_ms\":null,\"note\":\"Bluetooth or the worker not running\"}", x_ms);
    else snprintf(buf, cap, "{\"ok\":true,\"x25519_ms\":%d,\"pair_resp_ms\":%d}", x_ms, pr_ms);
}

/* ---- status ------------------------------------------------------------------------------------- */

void ble_gatt_stats_json(char *buf, size_t cap)
{
    ble_link_stats_t st;
    memset(&st, 0, sizeof st);
    int links = 0;
    if (s_L) {
        lock();
        ble_link_stats(s_L, now_ms(), &st);
        links = conn_count();
        unlock();
    }
    snprintf(buf, cap, "\"state\":\"%s\",\"phones\":%d,\"links\":%d,\"target\":%d,\"window_open\":%d", STATE_TXT[s_state], s_bond_count, links,
             st.target, st.window_open);
}

static uint32_t refused_total(const ble_view_stats_t *v)
{
    uint32_t n = 0;
    for (int i = 0; i < BLE_VIEW_R_COUNT; ++i) n += v->refused[i];
    return n;
}

void ble_gatt_status_json(char *buf, size_t cap)
{
    ble_link_stats_t st;
    ble_auth_stats_t as;
    ble_link_info_t li[BLE_LINK_MAX_LINKS];
    int auth_st[BLE_LINK_MAX_LINKS];
    memset(&st, 0, sizeof st);
    memset(&as, 0, sizeof as);
    memset(li, 0, sizeof li);
    for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i) auth_st[i] = -1;
    ble_link_hold_info_t hold;
    memset(&hold, 0, sizeof hold);
    hold.conn = -1;
    ble_view_info_t view;
    ble_view_stats_t vst;
    ble_view_run_info_t run;
    int vcompact = 0;
    memset(&run, 0, sizeof run);
    memset(&view, 0, sizeof view);
    memset(&vst, 0, sizeof vst);
    view.conn = -1;
    unsigned adv = BLE_UUID_SVC;
    int host_free = -1;   /* the NimBLE host task's stack high-water mark in bytes; -1 while it is not running */
    const int adv_active = s_state == ST_RUNNING && ble_gap_adv_active();   /* "adv" is what it would advertise; this, whether it does */
    const uint32_t now = now_ms();
    if (s_L) {
        lock();
        ble_link_stats(s_L, now, &st);
        ble_auth_stats(s_A, &as);
        ble_link_hold_info(s_L, now, &hold);
        ble_link_view_info(s_L, now, &view);
        vst = ble_link_view(s_L)->st;
        ble_view_run_info(ble_link_view(s_L), now, &run);
        vcompact = ble_link_view(s_L)->compact;
        adv = ble_link_adv_uuid(s_L, now);
        if (s_host) host_free = (int)uxTaskGetStackHighWaterMark(s_host);
        for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i) {
            ble_link_link_info(s_L, now, i, &li[i]);
            if (li[i].used) auth_st[i] = ble_auth_link_state(s_A, li[i].conn);
        }
        unlock();
    }
    const int src = hold.src >= 0 && hold.src <= BLE_WSRC_COMMAND ? hold.src : 0;
    size_t o = 0;
#define OUT(...) do { if (o < cap) o += (size_t)snprintf(buf + o, cap - o, __VA_ARGS__); } while (0)
    OUT("{\"ble\":{\"state\":\"%s\",\"reason\":\"%s\",\"name\":\"%s\",\"addr\":\"%02x:%02x:%02x:%02x:%02x:%02x\",\"boot_id\":\"%08x\","
        "\"phones\":%d,\"window_open\":%d,\"window_left_s\":%u,\"adv\":\"%04x\",\"adv_active\":%d,\"synced\":%d,\"worker_ok\":%d,"
        "\"nvs_fail\":%u,\"claim\":%d,"
        "\"hold\":{\"live\":%d,\"link\":%d,\"src\":\"%s\",\"left_s\":%u},"
        "\"view\":{\"on\":%d,\"link\":%d,\"unacked\":%u,\"left_s\":%u,\"used_s\":%u,\"starts\":%u,\"refused\":%u,\"images\":%u,"
        "\"records\":%u,\"kb\":%u,\"lost\":%u,\"dropped\":%u,\"notify_failed\":%u,\"no_mbuf\":%u,\"itvl_x100\":%u,\"phy\":%u,"
        "\"dl_tx\":%u,\"whole\":%u,\"compact\":%u,\"hdr_saved_kb\":%u,\"replaced\":%u,"
        "\"run\":{\"on\":%d,\"compact_mode\":%d,\"mtu\":%u,\"dur_s\":%u,\"offered\":%u,\"gated\":%u,\"busy\":%u,\"taken\":%u,"
        "\"replaced\":%u,\"credit_waits\":%u,\"sent\":%u,\"acked\":%u,\"lost\":%u,\"whole\":%u,\"compact\":%u,"
        "\"whole_mean_b\":%u,\"compact_mean_b\":%u,\"rec_x10\":%u,\"hdr_saved\":%u,\"ack_ms_mean\":%u,\"no_mbuf\":%u,"
        "\"notify_failed\":%u,\"fps5_x10\":%u,\"fps_x10\":%u}},\"ack_ms\":%u,\"idle_drop_s\":%u,\"heap_internal_before\":%u,"
        "\"heap_internal_after\":%u,\"nimble_stack_free\":%d,\"next_seq\":%u,\"oldest_seq\":%u,\"time_synced\":%d,\"primary\":%d,\"target\":%d,"
        "\"gate\":%d,\"links\":[",
        STATE_TXT[s_state], s_reason, s_name, s_addr_msb[0], s_addr_msb[1], s_addr_msb[2], s_addr_msb[3], s_addr_msb[4], s_addr_msb[5],
        (unsigned)s_cfg.boot_id, s_bond_count, st.window_open, (unsigned)(st.window_left_ms / 1000), adv, adv_active, (int)s_synced,
        (int)s_worker_ok, (unsigned)s_nvs_fail,
        st.claim >= 0 && st.claim < BLE_LINK_MAX_LINKS && li[st.claim].used ? (int)li[st.claim].conn : -1, hold.live, hold.conn,
        SRC_TXT[src], (unsigned)(hold.left_ms / 1000), view.on, view.conn, view.unacked, (unsigned)view.left_s,
        (unsigned)(view.used_ms / 1000), (unsigned)vst.starts, (unsigned)refused_total(&vst), (unsigned)vst.images, (unsigned)vst.records,
        (unsigned)(vst.bytes / 1024), (unsigned)vst.lost, (unsigned)vst.dropped, (unsigned)s_view_notify_fail, (unsigned)s_view_no_mbuf,
        (unsigned)s_last_itvl_x100, (unsigned)s_last_phy, (unsigned)s_last_dl_tx, (unsigned)vst.whole, (unsigned)vst.compact,
        (unsigned)(vst.hdr_saved / 1024), (unsigned)vst.replaced, run.on, vcompact, (unsigned)run.r.mtu,
        (unsigned)(run.dur_ms / 1000), (unsigned)run.r.offered, (unsigned)run.r.gated, (unsigned)run.r.busy, (unsigned)run.r.taken,
        (unsigned)run.r.replaced, (unsigned)run.r.credit_waits, (unsigned)run.r.sent, (unsigned)run.r.acked, (unsigned)run.r.lost,
        (unsigned)run.r.whole, (unsigned)run.r.compact, (unsigned)run.whole_mean_b, (unsigned)run.compact_mean_b, (unsigned)run.rec_x10,
        (unsigned)run.r.hdr_saved, (unsigned)run.ack_ms_mean, (unsigned)s_run_no_mbuf, (unsigned)s_run_notify_fail, (unsigned)run.fps5_x10,
        (unsigned)run.fps_x10, (unsigned)s_cfg.ack_ms,
        (unsigned)(s_idle_drop_ms / 1000),
        (unsigned)s_heap_before, (unsigned)s_heap_after, host_free, (unsigned)st.next_seq, (unsigned)st.oldest_seq, st.time_synced, st.primary, st.target,
        st.gate);
    int first = 1;
    for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i) {
        if (!li[i].used) continue;
        struct ble_gap_conn_desc d;
        memset(&d, 0, sizeof d);
        const int have = s_state == ST_RUNNING && ble_gap_conn_find(li[i].conn, &d) == 0;
        const unsigned mtu = have ? ble_att_mtu(li[i].conn) : 0u;
        OUT("%s{\"conn\":%u,\"auth\":\"%s\",\"authorized\":%d,\"synced\":%d,\"primary\":%d,\"target\":%d,\"state_age_ms\":%d,\"state_flags\":%u,"
            "\"unacked\":%u,\"queued\":%u,\"interval_ms\":%.2f,\"latency\":%u,\"timeout_ms\":%u,\"mtu\":%u}",
            first ? "" : ",", li[i].conn, ble_auth_state_name(auth_st[i]), li[i].authorized, li[i].synced, li[i].primary, li[i].target,
            li[i].state_age_ms == 0xFFFFFFFFu ? -1 : (int)li[i].state_age_ms, li[i].state_flags, (unsigned)li[i].unacked, (unsigned)li[i].queued,
            have ? d.conn_itvl * 1.25 : 0.0, have ? d.conn_latency : 0, have ? d.supervision_timeout * 10u : 0u, mtu);
        first = 0;
    }
    OUT("],\"counters\":{\"rx_frames\":%u,\"rx_bad\":%u,\"rx_unauthorized\":%u,\"rx_ack_ignored\":%u,\"cmd_ignored\":%u,\"tx_frames\":%u,"
        "\"tx_retries\":%u,\"tx_dropped\":%u,\"notify_failed\":%u,\"events\":%u,\"event_skips\":%u,\"alerts\":%u,\"alerts_routed\":%u,"
        "\"alerts_confirmed\":%u,\"fallback_no_ack\":%u,\"fallback_cannot\":%u,\"fallback_lost\":%u,\"fallback_quiet\":%u,\"terminated\":%u,"
        "\"setup_busy\":%u,\"hold_commit\":%u,\"hold_undo\":%u,\"queue_drops\":%u,\"term_retries\":%u,\"idle_drops\":%u,\"auth_ok\":%u,\"auth_fail\":%u,\"pair_ok\":%u,\"seal_fail\":%u,"
        "\"rx_replay\":%u,\"rekey_ok\":%u},"
        "\"ack_latency\":{\"n\":%u,\"min_ms\":%u,\"max_ms\":%u,\"sum_ms\":%u,\"mean_ms\":%u,\"late\":%u,\"late_max_ms\":%u,\"no_ack\":%u}}}",
        (unsigned)st.rx_frames, (unsigned)st.rx_bad, (unsigned)st.rx_unauthorized, (unsigned)st.rx_ack_ignored, (unsigned)st.cmd_ignored,
        (unsigned)st.tx_frames, (unsigned)st.tx_retries, (unsigned)st.tx_dropped, (unsigned)s_notify_fail, (unsigned)st.events,
        (unsigned)st.event_skips, (unsigned)st.alerts, (unsigned)st.alerts_routed, (unsigned)st.alerts_confirmed, (unsigned)st.fallbacks[1],
        (unsigned)st.fallbacks[2], (unsigned)st.fallbacks[3], (unsigned)st.fallback_quiet, (unsigned)st.terminated, (unsigned)st.claim_busy,
        (unsigned)st.hold_commit, (unsigned)st.hold_undo, (unsigned)s_queue_drops, (unsigned)s_term_retries, (unsigned)s_idle_drops, (unsigned)as.auth_ok, (unsigned)as.auth_fail, (unsigned)as.pair_ok, (unsigned)as.seal_fail,
        (unsigned)as.rx_replay, (unsigned)as.rekey_ok, (unsigned)st.ack_n, (unsigned)st.ack_min_ms, (unsigned)st.ack_max_ms,
        (unsigned)st.ack_sum_ms, (unsigned)(st.ack_n ? st.ack_sum_ms / st.ack_n : 0u), (unsigned)st.ack_late, (unsigned)st.ack_late_max_ms,
        (unsigned)st.fallbacks[BLE_FB_NO_ACK]);
#undef OUT
}

#if DASHPAL_DEV_SILENT && defined(CONFIG_BT_NIMBLE_ROLE_OBSERVER) && CONFIG_BT_NIMBLE_ROLE_OBSERVER
/* ble_gatt_console_scan: the receive check of the development diagnostic build only (sdkconfig.dev_scan on top of
 * sdkconfig.dev_silent; never in a product image, which has no observer role).  One passive scan of 5 s while advertising
 * goes on, then off again: how many advertisers the radio heard, the strongest three signal levels, and the transmit
 * power the controller is set to (read only, never changed). */
#define SCAN_MAX 64
static struct { uint8_t addr[6]; int8_t rssi; } s_scan[SCAN_MAX];
static volatile int s_scan_n, s_scan_reports;
static volatile bool s_scan_done;

static int scan_cb(struct ble_gap_event *ev, void *arg)
{
    (void)arg;
    if (ev->type == BLE_GAP_EVENT_DISC) {
        s_scan_reports++;
        const uint8_t *a = ev->disc.addr.val;
        const int8_t r = ev->disc.rssi;
        for (int i = 0; i < s_scan_n; ++i) {
            if (!memcmp(s_scan[i].addr, a, 6)) {
                if (r > s_scan[i].rssi) s_scan[i].rssi = r;
                return 0;
            }
        }
        if (s_scan_n < SCAN_MAX) {
            memcpy(s_scan[s_scan_n].addr, a, 6);
            s_scan[s_scan_n].rssi = r;
            s_scan_n++;
        }
    } else if (ev->type == BLE_GAP_EVENT_DISC_COMPLETE) {
        s_scan_done = true;
    }
    return 0;
}

int ble_gatt_console_scan(char *js, size_t n)
{
    const int adv_lvl = (int)esp_ble_tx_power_get(ESP_BLE_PWR_TYPE_ADV);
    const int def_lvl = (int)esp_ble_tx_power_get(ESP_BLE_PWR_TYPE_DEFAULT);
    if (!s_synced) return snprintf(js, n, "{\"error\":\"not synced\",\"cmd\":\"ble scan\"}");
    s_scan_n = 0;
    s_scan_reports = 0;
    s_scan_done = false;
    struct ble_gap_disc_params p;
    memset(&p, 0, sizeof p);
    p.passive = 1;
    p.filter_duplicates = 0;
    p.itvl = 0x50;     /* 50 ms */
    p.window = 0x30;   /* 30 ms */
    const int rc = ble_gap_disc(BLE_OWN_ADDR_PUBLIC, 5000, &p, scan_cb, NULL);
    if (rc) return snprintf(js, n, "{\"error\":\"ble_gap_disc rc %d\",\"cmd\":\"ble scan\"}", rc);
    for (int i = 0; i < 70 && !s_scan_done; ++i) vTaskDelay(pdMS_TO_TICKS(100));
    if (!s_scan_done) ble_gap_disc_cancel();   /* scanning never stays on */
    int top[3] = {-128, -128, -128};
    for (int i = 0; i < s_scan_n; ++i) {
        int r = s_scan[i].rssi;
        for (int k = 0; k < 3; ++k) {
            if (r > top[k]) {
                const int t = top[k];
                top[k] = r;
                r = t;
            }
        }
    }
    return snprintf(js, n,
                    "{\"scan\":{\"s\":5,\"passive\":1,\"advertisers\":%d,\"reports\":%d,\"rssi_top3\":[%d,%d,%d],\"done\":%d,"
                    "\"adv_active\":%d,\"tx_power_adv_dbm\":%d,\"tx_power_default_dbm\":%d}}",
                    s_scan_n, s_scan_reports, top[0], top[1], top[2], (int)s_scan_done, (int)ble_gap_adv_active(),
                    -24 + 3 * adv_lvl, -24 + 3 * def_lvl);
}
#endif
