/* The DashPal Bluetooth link on NimBLE (ble_gatt.h, docs/BLE_PROTOCOL.md sections 2 and 5).
 *
 * Who runs what:
 *   - NimBLE host task (core 0, internal stack): GAP / GATT callbacks.  They update the pure link core
 *     (ble_link.c) under s_lock - short, non-blocking calls - so authorization is decided before the
 *     next ATT request of the same link is served (an iOS read right after pairing must see it), and
 *     they "kick" the ble_link task.  Repeat-pairing and bond-store-full decisions are answered here.
 *   - ble_link task (core 0, internal stack, APP_BLE_TASK_PRIORITY): ticks the core (<= 50 ms), notifies
 *     its frames (one mbuf built per attempt: ble_gatts_notify_custom consumes it even on failure),
 *     advertising, disconnects, bond deletion, connection parameters, the LED override.
 *   - everyone else (back end, pipeline, alerts task, console): ble_gatt_* wrappers, the core under
 *     s_lock; never NimBLE.
 * The core's callback (on_do) runs with s_lock held: it only sets flags, queues buzzer sounds (non-
 * blocking) or posts to the ble_link task. */
#include "ble_gatt.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "alert_sounds.h"
#include "alerts.h"
#include "app_config.h"
#include "esp_bt.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "host/ble_hs.h"
#include "host/ble_store.h"
#include "host/util/util.h"
#include "nimble/nimble_port.h"
#include "nimble/nimble_port_freertos.h"
#include "serial_io.h"
#include "services/dis/ble_svc_dis.h"
#include "services/gap/ble_svc_gap.h"
#include "services/gatt/ble_svc_gatt.h"

static const char *TAG = "ble";

void ble_store_config_init(void);   /* NimBLE's NVS-backed bond store (no public header) */

/* ---- state ------------------------------------------------------------------------------------- */

enum { ST_OFF = 0, ST_PREPARED, ST_STARTING, ST_RUNNING, ST_FAILED, ST_STOPPED };
static const char *const STATE_TXT[] = {"off", "prepared", "starting", "running", "failed", "stopped"};

static ble_link_t *s_L;
static SemaphoreHandle_t s_lock;
static QueueHandle_t s_q;
static SemaphoreHandle_t s_stopped_sem;
static ble_gatt_config_t s_cfg;
static volatile int s_state = ST_OFF;
static char s_reason[96] = "";
static volatile bool s_window_open, s_synced, s_kick_pending, s_stopping;
static uint8_t s_own_addr_type;
static uint8_t s_addr_msb[6];
static char s_name[16] = "DashPal";
static uint16_t s_tx_handle;
static volatile int64_t s_identify_until_us, s_paired_until_us, s_fast_adv_until_us;
static volatile int s_bond_count;
static uint16_t s_adv_itvl, s_adv_uuid;
static uint32_t s_notify_fail, s_queue_drops;
static size_t s_heap_before, s_heap_after;
static TaskHandle_t s_task;

/* connections as NimBLE sees them (under s_lock): new-pairing flags, MTU */
typedef struct {
    bool used, new_pairing;
    uint16_t conn, mtu;
} gconn_t;
static gconn_t s_conns[BLE_LINK_MAX_LINKS + 1];

enum { M_KICK = 1, M_ADV, M_TERMINATE, M_UNPAIR, M_OPEN_WINDOW, M_UNPAIR_ALL, M_CONN_PARAMS, M_BONDS, M_STOP };
typedef struct {
    uint8_t type;
    uint16_t conn;
} msg_t;

enum { CHR_INFO = 1, CHR_IDENTIFY, CHR_TX, CHR_RX };

static const ble_uuid128_t UUID_SVC = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_SVC));
static const ble_uuid128_t UUID_PAIRING = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_PAIRING));
static const ble_uuid128_t UUID_INFO = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_INFO));
static const ble_uuid128_t UUID_IDENTIFY = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_IDENTIFY));
static const ble_uuid128_t UUID_TX = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_TX));
static const ble_uuid128_t UUID_RX = BLE_UUID128_INIT(BLE_DASHPAL_UUID_BYTES(BLE_UUID_RX));

static uint32_t now_ms(void) { return (uint32_t)(esp_timer_get_time() / 1000); }
static void lock(void) { xSemaphoreTake(s_lock, portMAX_DELAY); }
static void unlock(void) { xSemaphoreGive(s_lock); }

static void post(uint8_t type, uint16_t conn)
{
    const msg_t m = {type, conn};
    if (!s_q || xQueueSend(s_q, &m, 0) != pdTRUE) s_queue_drops++;
}

static void kick(void)
{
    if (s_kick_pending) return;
    s_kick_pending = true;
    const msg_t m = {M_KICK, 0};
    if (!s_q || xQueueSend(s_q, &m, 0) != pdTRUE) s_kick_pending = false;   /* the 50-ms tick drains anyway */
}

static void identify(void)
{
    alerts_play_system(SOUND_IDENTIFY);
    s_identify_until_us = esp_timer_get_time() + 3000000;
    kick();
}

/* the core's side effects (s_lock held: flags and queues only) */
static void on_do(void *user, ble_do_t what, uint16_t conn, int arg)
{
    (void)user;
    switch (what) {
    case BLE_DO_GATE: alerts_set_cont_gate(arg != 0); break;
    case BLE_DO_PLAY_ONCE: alerts_play_once((sound_t)arg); break;
    case BLE_DO_PAIRED_CHIME:
        alerts_play_system(SOUND_PAIRED);
        s_paired_until_us = esp_timer_get_time() + 1500000;
        kick();
        break;
    case BLE_DO_IDENTIFY: identify(); break;
    case BLE_DO_TEST_SOUND: {
        const sound_t s = alert_sounds_test_sound(s_cfg.typed_sounds, arg);
        if (s != SOUND_NONE) alerts_play_system(s);
        break;
    }
    case BLE_DO_RECALIBRATE: serial_io_inject(CMD_CALIB); break;
    case BLE_DO_FORGET:
    case BLE_DO_UNPAIR_TERMINATE: post(M_UNPAIR, conn); break;
    case BLE_DO_TERMINATE: post(M_TERMINATE, conn); break;
    case BLE_DO_WINDOW:
        s_window_open = arg != 0;
        post(M_ADV, 0);
        break;
    }
}

/* ---- connections and bonds ------------------------------------------------------------------- */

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
    freeslot->mtu = BLE_ATT_MTU_DFLT;
    return freeslot;
}

static int conn_count(void)
{
    int n = 0;
    for (size_t i = 0; i < sizeof s_conns / sizeof s_conns[0]; ++i) n += s_conns[i].used;
    return n;
}

static bool peer_in_store(const ble_addr_t *addr)
{
    ble_addr_t peers[MYNEWT_VAL(BLE_STORE_MAX_BONDS)];
    int n = 0;
    if (ble_store_util_bonded_peers(peers, &n, MYNEWT_VAL(BLE_STORE_MAX_BONDS)) != 0) return false;
    for (int i = 0; i < n; ++i)
        if (ble_addr_cmp(&peers[i], addr) == 0) return true;
    return false;
}

static void refresh_bonds(void)
{
    int n = 0;
    if (ble_store_util_count(BLE_STORE_OBJ_TYPE_PEER_SEC, &n) != 0) return;
    s_bond_count = n;
    lock();
    ble_link_set_bonds(s_L, now_ms(), (uint8_t)n);
    unlock();
}

/* A new bond: NimBLE writes the peer's keys (PEER_SEC) into the store exactly when a pairing with bonding
 * completes - after BLE_GAP_EVENT_PARING_COMPLETE (which NimBLE also reports, status 0, for a plain
 * encryption restore with existing keys, so it cannot tell a new bond) and before ENC_CHANGE.  The hook
 * marks the link; ENC_CHANGE then lets the core accept it (only on the link holding the setup claim: chime, the
 * window closes) or refuse it. */
static ble_store_write_fn *s_store_write;

static int store_write_hook(int obj_type, const union ble_store_value *val)
{
    if (obj_type == BLE_STORE_OBJ_TYPE_PEER_SEC && val) {
        struct ble_gap_conn_desc d;
        if (ble_gap_conn_find_by_addr(&val->sec.peer_addr, &d) == 0) {
            lock();
            gconn_t *c = conn_slot(d.conn_handle, false);
            if (c) c->new_pairing = true;
            unlock();
        }
    }
    return s_store_write ? s_store_write(obj_type, val) : BLE_HS_ENOTSUP;
}

/* 1 when conn holds the setup claim (ble_link.h): the only link whose pairing may change the bond store */
static bool holds_claim(uint16_t conn)
{
    lock();
    const bool held = ble_link_holds_claim(s_L, now_ms(), conn) != 0;
    unlock();
    return held;
}

/* Bond store full.  FULL comes with a pairing request when the store has no room for one more bond: only the link
 * holding the setup claim goes on; any other pairing is refused right there, before a key is exchanged or a bond
 * deleted.  OVERFLOW comes when the claimant's keys are written: the oldest bond whose phone is not connected is
 * deleted (only for the claimant's keys; anything else is refused, as no other new bond is accepted anyway). */
static int store_status(struct ble_store_status_event *event, void *arg)
{
    (void)arg;
    if (event->event_code == BLE_STORE_EVENT_FULL) return holds_claim(event->full.conn_handle) ? 0 : BLE_HS_ESTORE_CAP;
    if (event->event_code != BLE_STORE_EVENT_OVERFLOW) return BLE_HS_EUNKNOWN;
    if ((event->overflow.obj_type != BLE_STORE_OBJ_TYPE_PEER_SEC && event->overflow.obj_type != BLE_STORE_OBJ_TYPE_OUR_SEC) ||
        !event->overflow.value)
        return BLE_HS_ESTORE_CAP;
    struct ble_gap_conn_desc w;
    if (ble_gap_conn_find_by_addr(&event->overflow.value->sec.peer_addr, &w) != 0 || !holds_claim(w.conn_handle))
        return BLE_HS_ESTORE_CAP;
    ble_addr_t peers[MYNEWT_VAL(BLE_STORE_MAX_BONDS)];
    int n = 0;
    if (ble_store_util_bonded_peers(peers, &n, MYNEWT_VAL(BLE_STORE_MAX_BONDS)) != 0) return BLE_HS_ESTORE_CAP;
    for (int i = 0; i < n; ++i) {   /* oldest first */
        struct ble_gap_conn_desc d;
        if (ble_gap_conn_find_by_addr(&peers[i], &d) == 0) continue;   /* connected: kept */
        ESP_LOGW(TAG, "bond store full: deleting the oldest bond of a phone that is not connected");
        return ble_gap_unpair(&peers[i]);
    }
    return BLE_HS_ESTORE_CAP;
}

/* ---- advertising ----------------------------------------------------------------------------- */

static int gap_event(struct ble_gap_event *event, void *arg);

/* 20 ms (32 units) for 30 s after boot / a disconnect and while the window is open; 152.5 ms (244)
 * otherwise; 1022.5 ms (1636) while one phone is connected; none at 2 */
static void adv_update(void)
{
    if (!s_synced || s_stopping) return;
    lock();
    const int n = conn_count();
    const bool window = ble_link_window_open(s_L, now_ms());
    unlock();
    if (n >= BLE_LINK_MAX_LINKS) {
        if (ble_gap_adv_active()) ble_gap_adv_stop();
        s_adv_itvl = 0;
        return;
    }
    const uint16_t itvl = (window || esp_timer_get_time() < s_fast_adv_until_us) ? 32 : n ? 1636 : 244;
    const uint16_t uuid = window ? BLE_UUID_PAIRING : BLE_UUID_SVC;
    if (ble_gap_adv_active()) {
        if (itvl == s_adv_itvl && uuid == s_adv_uuid) return;
        ble_gap_adv_stop();
    }
    struct ble_hs_adv_fields f;
    memset(&f, 0, sizeof f);
    f.flags = BLE_HS_ADV_F_DISC_GEN | BLE_HS_ADV_F_BREDR_UNSUP;
    f.uuids128 = window ? &UUID_PAIRING : &UUID_SVC;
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
        ESP_LOGI(TAG, "advertising %s as %s every %.1f ms", window ? "the PAIRING service (window open)" : "the DashPal service", s_name,
                 itvl * 0.625);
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
            conn_slot(conn, true);
            ble_link_on_connect(s_L, now_ms(), conn);
            unlock();
            ESP_LOGI(TAG, "phone connected (conn %u)", conn);
        }
        post(M_ADV, 0);
        kick();
        return 0;
    case BLE_GAP_EVENT_DISCONNECT: {
        const uint16_t conn = event->disconnect.conn.conn_handle;
        lock();
        gconn_t *c = conn_slot(conn, false);
        if (c) c->used = false;
        ble_link_on_disconnect(s_L, now_ms(), conn);
        unlock();
        s_fast_adv_until_us = esp_timer_get_time() + 30000000;
        ESP_LOGI(TAG, "phone disconnected (conn %u, reason 0x%x)", conn, event->disconnect.reason);
        post(M_ADV, 0);
        kick();
        return 0;
    }
    case BLE_GAP_EVENT_PARING_COMPLETE:   /* (NimBLE's spelling; also sent for an encryption restore: see store_write_hook) */
        if (event->pairing_complete.status != 0)
            ESP_LOGW(TAG, "pairing failed (conn %u, status %d)", event->pairing_complete.conn_handle, event->pairing_complete.status);
        return 0;
    case BLE_GAP_EVENT_ENC_CHANGE: {
        const uint16_t conn = event->enc_change.conn_handle;
        if (event->enc_change.status != 0 || ble_gap_conn_find(conn, &d) != 0) {
            /* e.g. the phone kept a bond this dashcam lost (a reflash): it stays unauthorized and is dropped */
            ESP_LOGW(TAG, "encryption failed (conn %u, status %d)", conn, event->enc_change.status);
            return 0;
        }
        const bool stored = peer_in_store(&d.peer_id_addr);
        lock();
        gconn_t *c = conn_slot(conn, false);
        const bool new_bond = c && c->new_pairing;
        if (c) c->new_pairing = false;
        const int ok = new_bond ? ble_link_on_bonded(s_L, now_ms(), conn) : 1;
        const int auth = ok && d.sec_state.encrypted && d.sec_state.bonded && stored;
        ble_link_on_security(s_L, now_ms(), conn, auth);
        unlock();
        ESP_LOGI(TAG, "conn %u encrypted%s: %s", conn, new_bond ? " (new bond)" : "",
                 auth ? "authorized" : new_bond && !ok ? "bond refused (no setup claim)" : "not authorized");
        if (auth) post(M_CONN_PARAMS, conn);
        post(M_BONDS, 0);
        kick();
        return 0;
    }
    case BLE_GAP_EVENT_REPEAT_PAIRING:
        /* the phone lost its keys: a new pairing only for the link holding the setup claim (the phone that made the
         * dashcam beep); any other repeat pairing is ignored, so it can never delete a bond */
        if (holds_claim(event->repeat_pairing.conn_handle) && ble_gap_conn_find(event->repeat_pairing.conn_handle, &d) == 0) {
            ble_store_util_delete_peer(&d.peer_id_addr);
            return BLE_GAP_REPEAT_PAIRING_RETRY;
        }
        return BLE_GAP_REPEAT_PAIRING_IGNORE;
    case BLE_GAP_EVENT_MTU:
        lock();
        {
            gconn_t *c = conn_slot(event->mtu.conn_handle, false);
            if (c) c->mtu = event->mtu.value;
        }
        unlock();
        ESP_LOGI(TAG, "conn %u MTU %u", event->mtu.conn_handle, event->mtu.value);
        return 0;
    case BLE_GAP_EVENT_CONN_UPDATE:
        if (ble_gap_conn_find(event->conn_update.conn_handle, &d) == 0)
            ESP_LOGI(TAG, "conn %u parameters: interval %.2f ms, latency %u, supervision timeout %u ms", d.conn_handle, d.conn_itvl * 1.25,
                     d.conn_latency, d.supervision_timeout * 10u);
        return 0;
    case BLE_GAP_EVENT_SUBSCRIBE:
    case BLE_GAP_EVENT_NOTIFY_TX: kick(); return 0;
    case BLE_GAP_EVENT_ADV_COMPLETE: post(M_ADV, 0); return 0;
    default: return 0;
    }
}

static int chr_access(uint16_t conn, uint16_t attr, struct ble_gatt_access_ctxt *ctxt, void *arg)
{
    (void)attr;
    const int which = (int)(intptr_t)arg;
    struct ble_gap_conn_desc d;
    switch (which) {
    case CHR_INFO: {
        if (ctxt->op != BLE_GATT_ACCESS_OP_READ_CHR) return BLE_ATT_ERR_UNLIKELY;
        ble_info_t info;
        memset(&info, 0, sizeof info);
        info.ver = BLE_INFO_VERSION;
        info.proto_min = info.proto_max = BLE_PROTO_VERSION;
        info.fw_major = BLE_FW_MAJOR;
        info.fw_minor = BLE_FW_MINOR;
        memcpy(info.mac, s_addr_msb, 6);
        info.peer_bonded = (ble_gap_conn_find(conn, &d) == 0 && peer_in_store(&d.peer_id_addr)) ? 1 : 0;
        info.bond_count = (uint8_t)s_bond_count;
        uint16_t holder = 0;
        lock();
        const bool busy = ble_link_claim_conn(s_L, now_ms(), &holder) && holder != conn;   /* another phone is setting up */
        unlock();
        info.flags = (uint8_t)((s_window_open ? BLE_INFO_FLAG_PAIRING_OPEN : 0) | (busy ? BLE_INFO_FLAG_SETUP_BUSY : 0));
        uint8_t out[BLE_INFO_LEN];
        ble_info_pack(&info, out);
        return os_mbuf_append(ctxt->om, out, sizeof out) == 0 ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES;
    }
    case CHR_IDENTIFY: {
        if (ctxt->op != BLE_GATT_ACCESS_OP_WRITE_CHR) return BLE_ATT_ERR_UNLIKELY;
        uint8_t v = 0;
        if (OS_MBUF_PKTLEN(ctxt->om) < 1 || os_mbuf_copydata(ctxt->om, 0, 1, &v) != 0) return BLE_ATT_ERR_INVALID_ATTR_VALUE_LEN;
        /* the core decides (the sound comes back through BLE_DO_IDENTIFY): a bonded phone always; any other link only
         * while the window is open and no other link holds the setup claim, and its 0x01 takes the claim */
        lock();
        const int rc = ble_link_on_identify(s_L, now_ms(), conn, v);
        unlock();
        ESP_LOGI(TAG, "conn %u identify 0x%02x: %s", conn, v,
                 rc == BLE_ID_OK ? "ok" : rc == BLE_ID_BUSY ? "refused (another phone holds the setup claim)" : "refused (pairing window closed)");
        return rc == BLE_ID_OK ? 0 : 0x80;   /* busy (another phone is setting up) or closed (the window is closed) */
    }
    case CHR_TX: {
        lock();
        const bool ok = ble_link_authorized(s_L, conn);
        unlock();
        return ok ? 0 : 0x80;   /* the value is empty: the read exists so that iOS can start pairing */
    }
    case CHR_RX: {
        if (ctxt->op != BLE_GATT_ACCESS_OP_WRITE_CHR) return BLE_ATT_ERR_UNLIKELY;
        uint8_t buf[64];
        uint16_t n = OS_MBUF_PKTLEN(ctxt->om);
        if (n > sizeof buf) n = sizeof buf;   /* longer than any v1 frame: its tail is ignored anyway */
        if (os_mbuf_copydata(ctxt->om, 0, n, buf) != 0) return BLE_ATT_ERR_UNLIKELY;
        lock();
        ble_link_on_rx(s_L, now_ms(), conn, buf, n);
        unlock();
        kick();
        return 0;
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
             .flags = BLE_GATT_CHR_F_READ | BLE_GATT_CHR_F_READ_ENC | BLE_GATT_CHR_F_NOTIFY | BLE_GATT_CHR_F_NOTIFY_INDICATE_ENC},
            {.uuid = &UUID_RX.u, .access_cb = chr_access, .arg = (void *)(intptr_t)CHR_RX,
             .flags = BLE_GATT_CHR_F_WRITE | BLE_GATT_CHR_F_WRITE_NO_RSP | BLE_GATT_CHR_F_WRITE_ENC},
            {0},
        },
    },
    {
        .type = BLE_GATT_SVC_TYPE_PRIMARY,   /* the pairing service: no characteristics, only advertised */
        .uuid = &UUID_PAIRING.u,
        .characteristics = NULL,
    },
    {0},
};

static void on_sync(void)
{
    if (ble_hs_util_ensure_addr(0) != 0 || ble_hs_id_infer_auto(0, &s_own_addr_type) != 0) {
        ESP_LOGE(TAG, "no Bluetooth identity address");
        return;
    }
    uint8_t a[6] = {0};
    if (ble_hs_id_copy_addr(BLE_ADDR_PUBLIC, a, NULL) != 0) ble_hs_id_copy_addr(s_own_addr_type, a, NULL);
    for (int i = 0; i < 6; ++i) s_addr_msb[i] = a[5 - i];   /* NimBLE keeps it least significant byte first */
    snprintf(s_name, sizeof s_name, "DashPal-%02X%02X", a[1], a[0]);
    ble_svc_gap_device_name_set(s_name);
    ESP_LOGI(TAG, "Bluetooth up: %s, address %02x:%02x:%02x:%02x:%02x:%02x", s_name, s_addr_msb[0], s_addr_msb[1], s_addr_msb[2],
             s_addr_msb[3], s_addr_msb[4], s_addr_msb[5]);
    s_synced = true;
    post(M_BONDS, 0);
    post(M_ADV, 0);
}

static void on_reset(int reason) { ESP_LOGW(TAG, "NimBLE host reset (reason %d)", reason); s_synced = false; }

static void host_task(void *param)
{
    (void)param;
    nimble_port_run();   /* returns after nimble_port_stop */
    nimble_port_freertos_deinit();
}

/* ---- the ble_link task ----------------------------------------------------------------------- */

static void drain_tx(void)
{
    unsigned skip = 0;
    ble_tx_t tx;
    for (int sent = 0; sent < 48; ++sent) {
        lock();
        const int have = ble_link_tx_next(s_L, now_ms(), skip, &tx);
        unlock();
        if (!have) return;
        int rc = BLE_HS_ENOMEM;
        struct os_mbuf *om = ble_hs_mbuf_from_flat(tx.buf, tx.len);   /* a fresh mbuf for every attempt */
        if (om) rc = ble_gatts_notify_custom(tx.conn, s_tx_handle, om);   /* consumes om, also on failure */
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

static void handle(const msg_t *m)
{
    struct ble_gap_conn_desc d;
    if (s_stopping && m->type != M_STOP) return;   /* the host is (being) stopped: no more NimBLE calls */
    switch (m->type) {
    case M_KICK: s_kick_pending = false; break;
    case M_ADV: adv_update(); break;
    case M_TERMINATE:
        ESP_LOGW(TAG, "conn %u not authorized in time: disconnecting", m->conn);
        ble_gap_terminate(m->conn, BLE_ERR_REM_USER_CONN_TERM);
        break;
    case M_UNPAIR:   /* a bond refused (no setup claim) or "forget me": delete it; NimBLE disconnects the phone */
        if (ble_gap_conn_find(m->conn, &d) == 0) {
            ESP_LOGW(TAG, "conn %u: deleting its bond", m->conn);
            if (ble_gap_unpair(&d.peer_id_addr) != 0) ble_gap_terminate(m->conn, BLE_ERR_REM_USER_CONN_TERM);
        }
        refresh_bonds();
        break;
    case M_OPEN_WINDOW:
        lock();
        ble_link_open_window(s_L, now_ms(), BLE_WINDOW_MS);
        unlock();
        break;
    case M_UNPAIR_ALL: {
        lock();
        uint16_t conns[sizeof s_conns / sizeof s_conns[0]];
        int n = 0;
        for (size_t i = 0; i < sizeof s_conns / sizeof s_conns[0]; ++i)
            if (s_conns[i].used) conns[n++] = s_conns[i].conn;
        unlock();
        for (int i = 0; i < n; ++i) ble_gap_terminate(conns[i], BLE_ERR_REM_USER_CONN_TERM);
        const int rc = ble_store_clear();
        ESP_LOGW(TAG, "every bond deleted (rc %d)", rc);
        refresh_bonds();
        break;
    }
    case M_CONN_PARAMS: {
        /* Apple's rules: interval 15-30 ms, latency 0, supervision timeout 6 s (the central decides) */
        const struct ble_gap_upd_params p = {.itvl_min = 12, .itvl_max = 24, .latency = 0, .supervision_timeout = 600,
                                             .min_ce_len = 0, .max_ce_len = 0};
        const int rc = ble_gap_update_params(m->conn, &p);
        if (rc) ESP_LOGW(TAG, "conn %u: parameter request failed (rc %d)", m->conn, rc);
        break;
    }
    case M_BONDS: refresh_bonds(); break;
    case M_STOP: {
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
        break;
    }
    default: break;
    }
}

/* LED: identify (3 s) / a new bond (1.5 s) flicker, the pairing window's flash while it is open */
static void led_update(void)
{
    static led_mode_t shown = LED_MODE_COUNT;
    const int64_t now = esp_timer_get_time();
    led_mode_t want = LED_MODE_COUNT;
    int64_t until = 0;
    if (now < s_identify_until_us) { want = LED_IDENTIFY; until = s_identify_until_us; }
    else if (now < s_paired_until_us) { want = LED_IDENTIFY; until = s_paired_until_us; }
    else if (s_window_open) { want = LED_PAIRING; until = now + 300000; }   /* renewed every tick: lapses if this task stalls */
    if (want != LED_MODE_COUNT || shown != LED_MODE_COUNT) alerts_set_led_override(want, until);
    shown = want;
}

static void link_task(void *arg)
{
    (void)arg;
    bool prev_window = false;
    for (;;) {
        msg_t m;
        if (xQueueReceive(s_q, &m, pdMS_TO_TICKS(50)) == pdTRUE) {
            do {
                handle(&m);
            } while (xQueueReceive(s_q, &m, 0) == pdTRUE);
        }
        if (s_stopping) continue;
        s_kick_pending = false;
        lock();
        ble_link_tick(s_L, now_ms());
        unlock();
        drain_tx();
        if (s_window_open != prev_window) {
            prev_window = s_window_open;
            ESP_LOGI(TAG, "pairing window %s", prev_window ? "OPEN: a new phone can pair now" : "closed");
        }
        adv_update();   /* the fast period's end, a missed restart */
        led_update();
    }
}

/* ---- public ------------------------------------------------------------------------------------ */

int ble_gatt_prepare(const ble_gatt_config_t *cfg)
{
    if (s_L) return 0;
    s_cfg = *cfg;
    s_L = (ble_link_t *)heap_caps_calloc(1, ble_link_sizeof(), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);   /* 4 KB event ring: PSRAM */
    s_lock = xSemaphoreCreateMutex();
    s_q = xQueueCreate(32, sizeof(msg_t));
    s_stopped_sem = xSemaphoreCreateBinary();
    if (!s_L || !s_lock || !s_q || !s_stopped_sem) {
        snprintf(s_reason, sizeof s_reason, "out of memory for the link state");
        s_state = ST_FAILED;
        heap_caps_free(s_L);
        s_L = NULL;
        return -1;
    }
    /* bonds are counted once the bond store is up (ble_gatt_start); until then the window stays closed */
    const ble_link_config_t lc = {cfg->boot_id, cfg->ack_ms, 1};
    ble_link_init(s_L, &lc, on_do, NULL, now_ms());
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
    ble_hs_cfg.store_status_cb = store_status;
    ble_hs_cfg.sm_io_cap = BLE_SM_IO_CAP_NO_IO;   /* LE Secure Connections "Just Works" */
    ble_hs_cfg.sm_bonding = 1;
    ble_hs_cfg.sm_mitm = 0;
    ble_hs_cfg.sm_sc = 1;
    ble_hs_cfg.sm_our_key_dist = BLE_SM_PAIR_KEY_DIST_ENC | BLE_SM_PAIR_KEY_DIST_ID;
    ble_hs_cfg.sm_their_key_dist = BLE_SM_PAIR_KEY_DIST_ENC | BLE_SM_PAIR_KEY_DIST_ID;
    ble_svc_gap_init();
    ble_svc_gatt_init();
    ble_svc_dis_init();
    ble_svc_dis_manufacturer_name_set("DashPal");
    ble_svc_dis_model_number_set("DP-1");
    static char fw[24];
    snprintf(fw, sizeof fw, "dms-core %d.%d", BLE_FW_MAJOR, BLE_FW_MINOR);
    ble_svc_dis_firmware_revision_set(fw);
    int rc = ble_gatts_count_cfg(SVCS);
    if (!rc) rc = ble_gatts_add_svcs(SVCS);
    if (rc) {
        nimble_port_deinit();
        esp_bt_controller_mem_release(ESP_BT_MODE_BLE);
        return fail("GATT table rejected", rc);
    }
    ble_svc_gap_device_name_set(s_name);
    ble_store_config_init();
    s_store_write = ble_hs_cfg.store_write_cb;   /* NimBLE's NVS store, behind the new-bond hook */
    ble_hs_cfg.store_write_cb = store_write_hook;
    int bonds = 0;
    ble_store_util_count(BLE_STORE_OBJ_TYPE_PEER_SEC, &bonds);
    s_bond_count = bonds;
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
    lock();
    ble_link_set_bonds(s_L, now_ms(), (uint8_t)bonds);
    if (bonds == 0) {   /* out of the box: pairing open for the first 10 minutes after boot */
        const uint32_t up = now_ms();
        if (up < BLE_WINDOW_BOOT_MS) ble_link_open_window(s_L, up, BLE_WINDOW_BOOT_MS - up);
    }
    unlock();
    s_fast_adv_until_us = esp_timer_get_time() + 30000000;
    nimble_port_freertos_init(host_task);
    s_state = ST_RUNNING;
    ESP_LOGI(TAG, "Bluetooth started: %d bond(s), internal RAM %u -> %u B free", bonds, (unsigned)s_heap_before, (unsigned)s_heap_after);
    return 0;
}

void ble_gatt_stop(void)
{
    if (s_state != ST_RUNNING) return;
    post(M_STOP, 0);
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

int ble_gatt_epoch_ms(uint32_t uptime_ms, int64_t *epoch_ms)
{
    if (!s_L) return 0;
    lock();
    const int ok = ble_link_epoch_ms(s_L, uptime_ms, epoch_ms);
    unlock();
    return ok;
}

void ble_gatt_open_window(void)
{
    if (s_state == ST_RUNNING) post(M_OPEN_WINDOW, 0);
}

void ble_gatt_unpair_all(void)
{
    if (s_state == ST_RUNNING) post(M_UNPAIR_ALL, 0);
}

void ble_gatt_wipe_and_open(void)
{
    if (s_state != ST_RUNNING) return;
    post(M_UNPAIR_ALL, 0);    /* every phone disconnected, every bond deleted ... */
    post(M_OPEN_WINDOW, 0);   /* ... then the pairing window, in this order (one queue, one task) */
}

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
    snprintf(buf, cap, "\"state\":\"%s\",\"bonds\":%d,\"links\":%d,\"target\":%d,\"window_open\":%d", STATE_TXT[s_state], s_bond_count, links,
             st.target, st.window_open);
}

void ble_gatt_status_json(char *buf, size_t cap)
{
    ble_link_stats_t st;
    ble_link_info_t li[BLE_LINK_MAX_LINKS];
    memset(&st, 0, sizeof st);
    memset(li, 0, sizeof li);
    const uint32_t now = now_ms();
    if (s_L) {
        lock();
        ble_link_stats(s_L, now, &st);
        for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i) ble_link_link_info(s_L, now, i, &li[i]);
        unlock();
    }
    size_t o = 0;
#define OUT(...) do { if (o < cap) o += (size_t)snprintf(buf + o, cap - o, __VA_ARGS__); } while (0)
    OUT("{\"ble\":{\"state\":\"%s\",\"reason\":\"%s\",\"name\":\"%s\",\"addr\":\"%02x:%02x:%02x:%02x:%02x:%02x\",\"boot_id\":\"%08x\","
        "\"bonds\":%d,\"window_open\":%d,\"window_left_s\":%u,\"claim\":%d,\"ack_ms\":%u,\"heap_internal_before\":%u,\"heap_internal_after\":%u,"
        "\"next_seq\":%u,\"oldest_seq\":%u,\"time_synced\":%d,\"primary\":%d,\"target\":%d,\"gate\":%d,\"links\":[",
        STATE_TXT[s_state], s_reason, s_name, s_addr_msb[0], s_addr_msb[1], s_addr_msb[2], s_addr_msb[3], s_addr_msb[4], s_addr_msb[5],
        (unsigned)s_cfg.boot_id, s_bond_count, st.window_open, (unsigned)(st.window_left_ms / 1000),
        st.claim >= 0 && st.claim < BLE_LINK_MAX_LINKS && li[st.claim].used ? (int)li[st.claim].conn : -1, (unsigned)s_cfg.ack_ms,
        (unsigned)s_heap_before, (unsigned)s_heap_after, (unsigned)st.next_seq, (unsigned)st.oldest_seq, st.time_synced, st.primary, st.target,
        st.gate);
    int first = 1;
    for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i) {
        if (!li[i].used) continue;
        struct ble_gap_conn_desc d;
        memset(&d, 0, sizeof d);
        const int have = s_state == ST_RUNNING && ble_gap_conn_find(li[i].conn, &d) == 0;
        uint16_t mtu = 0;
        lock();
        gconn_t *c = conn_slot(li[i].conn, false);
        if (c) mtu = c->mtu;
        unlock();
        OUT("%s{\"conn\":%u,\"authorized\":%d,\"synced\":%d,\"primary\":%d,\"target\":%d,\"state_age_ms\":%d,\"state_flags\":%u,\"unacked\":%u,"
            "\"queued\":%u,\"encrypted\":%d,\"bonded\":%d,\"interval_ms\":%.2f,\"latency\":%u,\"timeout_ms\":%u,\"mtu\":%u}",
            first ? "" : ",", li[i].conn, li[i].authorized, li[i].synced, li[i].primary, li[i].target,
            li[i].state_age_ms == 0xFFFFFFFFu ? -1 : (int)li[i].state_age_ms, li[i].state_flags, (unsigned)li[i].unacked, (unsigned)li[i].queued,
            have ? d.sec_state.encrypted : 0, have ? d.sec_state.bonded : 0, have ? d.conn_itvl * 1.25 : 0.0, have ? d.conn_latency : 0,
            have ? d.supervision_timeout * 10u : 0u, mtu);
        first = 0;
    }
    OUT("],\"counters\":{\"rx_frames\":%u,\"rx_bad\":%u,\"rx_unauthorized\":%u,\"rx_ack_ignored\":%u,\"cmd_ignored\":%u,\"tx_frames\":%u,"
        "\"tx_retries\":%u,\"tx_dropped\":%u,\"notify_failed\":%u,\"events\":%u,\"event_skips\":%u,\"alerts\":%u,\"alerts_routed\":%u,"
        "\"alerts_confirmed\":%u,\"fallback_no_ack\":%u,\"fallback_cannot\":%u,\"fallback_lost\":%u,\"fallback_quiet\":%u,\"terminated\":%u,"
        "\"bonds_refused\":%u,\"identify_busy\":%u,\"queue_drops\":%u},\"ack_latency\":{\"n\":%u,\"min_ms\":%u,\"max_ms\":%u,\"sum_ms\":%u,\"mean_ms\":%u,"
        "\"late\":%u,\"late_max_ms\":%u,\"no_ack\":%u}}}",
        (unsigned)st.rx_frames, (unsigned)st.rx_bad, (unsigned)st.rx_unauthorized, (unsigned)st.rx_ack_ignored, (unsigned)st.cmd_ignored,
        (unsigned)st.tx_frames, (unsigned)st.tx_retries, (unsigned)st.tx_dropped, (unsigned)s_notify_fail, (unsigned)st.events,
        (unsigned)st.event_skips, (unsigned)st.alerts, (unsigned)st.alerts_routed, (unsigned)st.alerts_confirmed, (unsigned)st.fallbacks[1],
        (unsigned)st.fallbacks[2], (unsigned)st.fallbacks[3], (unsigned)st.fallback_quiet, (unsigned)st.terminated, (unsigned)st.bonds_refused,
        (unsigned)st.identify_busy, (unsigned)s_queue_drops, (unsigned)st.ack_n, (unsigned)st.ack_min_ms, (unsigned)st.ack_max_ms, (unsigned)st.ack_sum_ms,
        (unsigned)(st.ack_n ? st.ack_sum_ms / st.ack_n : 0u), (unsigned)st.ack_late, (unsigned)st.ack_late_max_ms,
        (unsigned)st.fallbacks[BLE_FB_NO_ACK]);
#undef OUT
}
