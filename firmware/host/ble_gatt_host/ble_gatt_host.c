/* ble_gatt_host: the real firmware/xiao_esp32s3_sense/main/ble_gatt.c (the NimBLE glue) on the host, #included into this
 * translation unit over the real cores (ble_link.c, ble_auth.c, ble_proto.c, ble_view.c, ble_selftest.c, ble_crypto_mbedtls.c)
 * and these stand-ins:
 *   - a single-threaded FreeRTOS: queues are real bounded rings (a full one refuses, as on the device), the mutex aborts the
 *     run ("DEADLOCK") when taken twice, a task runs from its function until its first blocking wait (then the harness
 *     steps it through link_round / worker_round), vTaskDelete ends it, 1 tick = 1 ms on a fake clock;
 *   - a fake NimBLE controller and host: at most 2 connections (CONFIG_BT_NIMBLE_MAX_CONNECTIONS), a phone connects only
 *     while connectable advertising runs (which a connection then stops), advertising refused with BLE_HS_ENOMEM when no
 *     connection is free, ble_gap_terminate with NimBLE's return codes (ENOTCONN, EALREADY) and injectable failures, the
 *     DISCONNECT event after a successful terminate, a host reset in NimBLE's order (DISCONNECT per link, ADV_COMPLETE,
 *     reset_cb, then sync_cb), notifications captured or refused (ENOMEM, no mbuf);
 *   - a fake NVS: the dp_pair/phones blob in a file (--nvs), with injectable open / set / commit failures.
 *
 * Line protocol on stdin (one command a line; every output line starts with an upper-case word):
 *   T <ms> | T +<ms>     advance the clock (10 ms steps; each step delivers due events, runs the worker, and runs the link
 *                        task when it has a message or its wait passed: 50 ms, 10 ms streaming, 2 ms with a record held)
 *   R                    run the tasks now, without moving the clock, until nothing is left to do
 *   C <h>                a phone connects (refused unless connectable advertising runs and a connection is free)
 *   D <h> <reason hex>   the link drops (NimBLE reason: 208 supervision timeout, 213 the phone ended it, 23e failed ...)
 *   MTU <h> <v> | CU <h> <itvl> <lat> <tmo> | SUB <h> <0|1> | ENC <h> <status> | NTX <h>    GAP events
 *   INFO <h> | AR <h>    read INFO / AUTH: "INFO h rc hex", "AR h rc hex"
 *   AW <h> <hex> | RX <h> <hex> | IDW <h>     write AUTH / RX / IDENTIFY: "AW h rc", "RX h rc", "IDW h rc"
 *   NTFFAIL <h> <n>      the next n notifications to h fail with BLE_HS_ENOMEM (-1: until NTFFAIL h 0)
 *   MBUF <n>             free mbufs (0: ble_hs_mbuf_from_flat returns NULL; -1: plenty)
 *   ADVFAIL <n> <rc>     the next n ble_gap_adv_start calls return rc
 *   TERMFAIL <n> <rc>    the next n ble_gap_terminate calls return rc (an HCI error: nothing sent, nothing will come)
 *   TERMDELAY <ms>       a successful terminate's DISCONNECT comes this much later (the phone gone: the controller waits)
 *   RESET <reason> [nosync]   a host reset; SYNC: the host syncs (sync_cb)
 *   ADDRFAIL <n>         the next n ble_hs_util_ensure_addr calls fail
 *   NVSFAIL <open|set|commit> <n>   the next n of those NVS calls fail (-1: until NVSFAIL x 0)
 *   TASKFAIL <name> <n>  the next n creations of that task fail; CALLOCFAIL <n>: the next n heap_caps_calloc return NULL
 *   QFILL                fill the ble_link task's queue (as when that task is stalled)
 *   STALL <0|1>          the ble_link task stops / resumes running
 *   VOFFER <n> [k]       ble_gatt_view_offer of a stand-in JPEG of n bytes, made at k quarter turns (default unknown;
 *                        taken only when the stream wants a picture)
 *   VOFFERJ <n> <h> [s]  the same with a parseable JPEG header of h bytes (16-1024) from seed s (ble_sim's VIEWJ header)
 *   SOUND <s> <tier> <level>   ble_gatt_on_sound: the engine's continuous sound s (0 none); prints "GATE <gate>"
 *   PRESS5 | PRESS10 | PAIR | UNPAIR | STOP    ble_gatt_open_window / wipe_and_open / console_pair / unpair_all / stop
 *   STAT                 "STAT <ble_gatt_status_json>" and "FAKE <the fake's state>"
 *   PING                 "PONG" (the driver's sentinel);  Q: quit
 * Spontaneous lines: LOG <E|W|I> <text>, ADV on <uuid> <itvl> | ADV off <why>, CONN <h>, DISC <h> <reason hex>,
 * TERM <h> <rc>, NTF <h> <tx|view> <hex>, PARAMS <h> <rc>, DLEN <h>, NVS <what> <rc> lock=<0|1>, SND <sys|once> <n>,
 * GATE <n>, LED <mode>, INJECT <cmd>, VIEWWIPE, TASK <name> <created|failed|started|deleted>.
 *
 * Arguments: --nvs PATH (the fake NVS file; created by --phone when missing), --phone 16HEX:64HEX (up to 4), --boot-id HEX,
 * --idle-drop-s N (device.ble_idle_drop_s as main.cpp passes it: 0 the default, < 0 off), --seed HEX, --t0 MS (uptime at start, default 1000), --heap-before N / --heap-after N (internal RAM the start sees),
 * --nimble-init-rc N, --callocfail N (heap_caps_calloc after the prepare: the worker's buffers), --taskfail NAME:N,
 * --no-start, --no-sync. */
#define _GNU_SOURCE 1
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ble_gatt_fake.h"

#include "../../xiao_esp32s3_sense/main/ble_gatt.c"

/* ---- clock, randomness, log ---------------------------------------------------------------------------- */

static int64_t g_now_us;
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;

int64_t esp_timer_get_time(void) { return g_now_us; }

void esp_fill_random(void *buf, size_t len)
{
    uint8_t *p = (uint8_t *)buf;
    for (size_t i = 0; i < len; ++i) {
        g_rng ^= g_rng << 13;
        g_rng ^= g_rng >> 7;
        g_rng ^= g_rng << 17;
        p[i] = (uint8_t)(g_rng >> 24);
    }
}

esp_err_t esp_read_mac(uint8_t *mac, esp_mac_type_t type)
{
    (void)type;
    static const uint8_t m[6] = {0xf4, 0x12, 0xfa, 0x0c, 0x9e, 0x01};
    memcpy(mac, m, 6);
    return ESP_OK;
}

const char *esp_err_to_name(esp_err_t e)
{
    switch (e) {
    case ESP_OK: return "ESP_OK";
    case ESP_ERR_NVS_NOT_FOUND: return "ESP_ERR_NVS_NOT_FOUND";
    case ESP_ERR_NVS_NOT_ENOUGH_SPACE: return "ESP_ERR_NVS_NOT_ENOUGH_SPACE";
    case ESP_ERR_NVS_INVALID_LENGTH: return "ESP_ERR_NVS_INVALID_LENGTH";
    default: return "ESP_FAIL";
    }
}

void fake_log(char level, const char *tag, const char *fmt, ...)
{
    (void)tag;
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    printf("LOG %c %s\n", level, b);
}

/* ---- heap ------------------------------------------------------------------------------------------------- */

static size_t g_heap_before = 100000, g_heap_after = 60000;
static bool g_nimble_up;
static int g_calloc_fail;
static int g_heap_live, g_mbuf_live;   /* heap_caps blocks and mbufs alive (FAKE heap_live, mbufs_live) */

void *heap_caps_calloc(size_t n, size_t size, uint32_t caps)
{
    (void)caps;
    if (g_calloc_fail) {
        if (g_calloc_fail > 0) g_calloc_fail--;
        return NULL;
    }
    void *p = calloc(n, size);
    if (p) g_heap_live++;
    return p;
}

void heap_caps_free(void *p)
{
    if (p) g_heap_live--;
    free(p);
}

size_t heap_caps_get_free_size(uint32_t caps)
{
    (void)caps;
    return g_nimble_up ? g_heap_after : g_heap_before;
}

esp_err_t esp_bt_controller_mem_release(esp_bt_mode_t mode)
{
    (void)mode;
    g_nimble_up = false;
    return ESP_OK;
}

/* ---- FreeRTOS -------------------------------------------------------------------------------------------- */

enum { QK_QUEUE, QK_MUTEX, QK_BINARY };
struct fake_queue {
    int kind;
    size_t item, len, head, count;
    uint8_t *buf;
};

struct fake_task {
    TaskFunction_t fn;
    char name[16];
    int state;   /* 0 free, 1 created (not started), 2 running (blocked in its loop), 3 deleted */
};
static struct fake_task g_tasks[8];
static struct fake_task g_host_ctx = {NULL, "nimble_host", 2};
static struct fake_task *g_current = &g_host_ctx;
static struct fake_task *g_starting;   /* the task running from its function until its first blocking wait */
static jmp_buf g_task_jmp;
static char g_taskfail_name[16];
static int g_taskfail_n;
static bool g_link_stalled;
static int64_t g_last_link_us = -1000000;

static void task_block_point(void)
{
    if (g_starting) longjmp(g_task_jmp, 1);
}

QueueHandle_t xQueueCreate(UBaseType_t len, UBaseType_t item)
{
    struct fake_queue *q = calloc(1, sizeof *q);
    q->kind = QK_QUEUE;
    q->item = item;
    q->len = len;
    q->buf = calloc(len, item);
    return q;
}

BaseType_t xQueueSend(QueueHandle_t q, const void *item, TickType_t wait)
{
    (void)wait;   /* every caller in ble_gatt.c sends with 0 */
    if (q->count == q->len) return pdFALSE;
    memcpy(q->buf + ((q->head + q->count) % q->len) * q->item, item, q->item);
    q->count++;
    return pdTRUE;
}

BaseType_t xQueueReceive(QueueHandle_t q, void *item, TickType_t wait)
{
    if (wait && g_starting) task_block_point();   /* the task's first wait: it is running now */
    if (!q->count) return pdFALSE;                  /* nothing: a single thread never waits */
    memcpy(item, q->buf + q->head * q->item, q->item);
    q->head = (q->head + 1) % q->len;
    q->count--;
    return pdTRUE;
}

SemaphoreHandle_t xSemaphoreCreateMutex(void)
{
    struct fake_queue *q = calloc(1, sizeof *q);
    q->kind = QK_MUTEX;
    q->len = 1;
    q->count = 1;
    return q;
}

SemaphoreHandle_t xSemaphoreCreateBinary(void)
{
    struct fake_queue *q = calloc(1, sizeof *q);
    q->kind = QK_BINARY;
    q->len = 1;
    return q;
}

static void fake_yield(TickType_t ms);

BaseType_t xSemaphoreTake(SemaphoreHandle_t s, TickType_t wait)
{
    if (s->kind == QK_MUTEX) {
        if (!s->count) {
            printf("DEADLOCK the mutex taken while held\n");
            fflush(stdout);
            abort();
        }
        s->count = 0;
        return pdTRUE;
    }
    if (!s->count && wait) fake_yield(wait);   /* another task may give it meanwhile */
    if (!s->count) return pdFALSE;
    s->count = 0;
    return pdTRUE;
}

BaseType_t xSemaphoreGive(SemaphoreHandle_t s)
{
    if (s->count) return pdFALSE;
    s->count = 1;
    return pdTRUE;
}

static bool lock_held(void) { return s_lock && s_lock->count == 0; }

static BaseType_t task_create(TaskFunction_t fn, const char *name, TaskHandle_t *out)
{
    if (g_taskfail_n && !strcmp(name, g_taskfail_name)) {
        if (g_taskfail_n > 0) g_taskfail_n--;
        printf("TASK %s failed\n", name);
        return pdFAIL;
    }
    for (size_t i = 0; i < sizeof g_tasks / sizeof g_tasks[0]; ++i) {
        if (g_tasks[i].state == 0 || g_tasks[i].state == 3) {
            g_tasks[i].fn = fn;
            snprintf(g_tasks[i].name, sizeof g_tasks[i].name, "%s", name);
            g_tasks[i].state = 1;
            if (out) *out = &g_tasks[i];
            printf("TASK %s created\n", name);
            return pdPASS;
        }
    }
    return pdFAIL;
}

BaseType_t xTaskCreatePinnedToCore(TaskFunction_t fn, const char *name, uint32_t stack, void *arg, UBaseType_t prio, TaskHandle_t *out,
                                   BaseType_t core)
{
    (void)stack, (void)arg, (void)prio, (void)core;
    return task_create(fn, name, out);
}

BaseType_t xTaskCreatePinnedToCoreWithCaps(TaskFunction_t fn, const char *name, uint32_t stack, void *arg, UBaseType_t prio,
                                           TaskHandle_t *out, BaseType_t core, UBaseType_t caps)
{
    (void)caps;
    return xTaskCreatePinnedToCore(fn, name, stack, arg, prio, out, core);
}

void vTaskDelete(TaskHandle_t t)
{
    struct fake_task *k = t ? t : g_current;
    k->state = 3;
    printf("TASK %s deleted\n", k->name);
    if (k == g_starting || (!t && g_starting)) longjmp(g_task_jmp, 2);   /* vTaskDelete(NULL) does not return */
}

void vTaskDeleteWithCaps(TaskHandle_t t) { vTaskDelete(t); }

void vTaskDelay(TickType_t ticks) { g_now_us += (int64_t)ticks * 1000; }

TaskHandle_t xTaskGetCurrentTaskHandle(void) { return g_current; }

UBaseType_t uxTaskGetStackHighWaterMark(TaskHandle_t t)
{
    (void)t;
    return 1234;
}

static struct fake_task *task_named(const char *name)
{
    for (size_t i = 0; i < sizeof g_tasks / sizeof g_tasks[0]; ++i)
        if (g_tasks[i].state && !strcmp(g_tasks[i].name, name)) return &g_tasks[i];
    return NULL;
}

/* run created tasks from their function to their first blocking wait */
static void start_tasks(void)
{
    for (size_t i = 0; i < sizeof g_tasks / sizeof g_tasks[0]; ++i) {
        struct fake_task *k = &g_tasks[i];
        if (k->state != 1) continue;
        k->state = 2;
        printf("TASK %s started\n", k->name);
        struct fake_task *prev = g_current;
        g_current = k;
        g_starting = k;
        if (!setjmp(g_task_jmp)) {
            k->fn(NULL);
            k->state = 3;   /* returned (not expected) */
        }
        g_starting = NULL;
        g_current = prev;
    }
}

static bool task_running(const char *name, TaskFunction_t fn)
{
    struct fake_task *k = task_named(name);
    return k && k->state == 2 && k->fn == fn;
}

/* ---- NVS --------------------------------------------------------------------------------------------------- */

static char g_nvs_path[512];
static uint8_t g_blob[512], g_stage[512];
static size_t g_blob_n, g_stage_n;
static bool g_blob_have, g_stage_have, g_staged;
static int g_nvsfail_open, g_nvsfail_set, g_nvsfail_commit;
enum { H_PAIR_RW = 1, H_PAIR_RO, H_OTHER };

static bool take_fail(int *n)
{
    if (!*n) return false;
    if (*n > 0) (*n)--;
    return true;
}

static void nvs_load(void)
{
    FILE *f = fopen(g_nvs_path, "rb");
    g_blob_have = false;
    if (!f) return;
    g_blob_n = fread(g_blob, 1, sizeof g_blob, f);
    g_blob_have = true;
    fclose(f);
}

static void nvs_store(void)
{
    if (!g_blob_have) {
        remove(g_nvs_path);
        return;
    }
    FILE *f = fopen(g_nvs_path, "wb");
    if (!f) return;
    fwrite(g_blob, 1, g_blob_n, f);
    fclose(f);
}

esp_err_t nvs_open(const char *ns, nvs_open_mode_t mode, nvs_handle_t *out)
{
    if (take_fail(&g_nvsfail_open)) {
        printf("NVS open %d lock=%d\n", ESP_FAIL, lock_held());
        return ESP_FAIL;
    }
    if (strcmp(ns, PAIR_NVS_NS) != 0) {
        *out = H_OTHER;
        return ESP_OK;
    }
    if (mode == NVS_READONLY && !g_blob_have) return ESP_ERR_NVS_NOT_FOUND;
    *out = mode == NVS_READONLY ? H_PAIR_RO : H_PAIR_RW;
    g_staged = false;
    return ESP_OK;
}

esp_err_t nvs_get_blob(nvs_handle_t h, const char *key, void *out, size_t *len)
{
    if (h == H_OTHER || strcmp(key, PAIR_NVS_KEY) || !g_blob_have) return ESP_ERR_NVS_NOT_FOUND;
    if (*len < g_blob_n) return ESP_ERR_NVS_INVALID_LENGTH;
    memcpy(out, g_blob, g_blob_n);
    *len = g_blob_n;
    return ESP_OK;
}

esp_err_t nvs_set_blob(nvs_handle_t h, const char *key, const void *val, size_t len)
{
    if (take_fail(&g_nvsfail_set)) {
        printf("NVS set %d lock=%d\n", ESP_ERR_NVS_NOT_ENOUGH_SPACE, lock_held());
        return ESP_ERR_NVS_NOT_ENOUGH_SPACE;
    }
    if (h != H_PAIR_RW || strcmp(key, PAIR_NVS_KEY) || len > sizeof g_stage) return ESP_FAIL;
    memcpy(g_stage, val, len);
    g_stage_n = len;
    g_stage_have = true;
    g_staged = true;
    printf("NVS set 0 lock=%d n=%u\n", lock_held(), (unsigned)len);
    return ESP_OK;
}

esp_err_t nvs_erase_all(nvs_handle_t h)
{
    if (h == H_PAIR_RW) {
        g_stage_have = false;
        g_staged = true;
    }
    printf("NVS erase 0 lock=%d %s\n", lock_held(), h == H_PAIR_RW ? "dp_pair" : "other");
    return ESP_OK;
}

esp_err_t nvs_commit(nvs_handle_t h)
{
    if (take_fail(&g_nvsfail_commit)) {
        printf("NVS commit %d lock=%d\n", ESP_FAIL, lock_held());
        return ESP_FAIL;
    }
    if (h == H_PAIR_RW && g_staged) {
        g_blob_have = g_stage_have;
        memcpy(g_blob, g_stage, g_stage_n);
        g_blob_n = g_stage_have ? g_stage_n : 0;
        g_staged = false;
        nvs_store();
    }
    return ESP_OK;
}

void nvs_close(nvs_handle_t h)
{
    (void)h;
    g_staged = false;
}

/* ---- NimBLE ------------------------------------------------------------------------------------------------ */

struct ble_hs_cfg ble_hs_cfg;

typedef struct {
    bool used, terminating;
    uint16_t h, mtu, itvl, lat, tmo;
    int ntf_fail;
} fconn_t;
static fconn_t F[2];
static bool f_synced, f_adv_on, f_inited;
static uint16_t f_adv_itvl, f_adv_uuid, f_fields_uuid;
static ble_gap_event_fn *f_adv_cb;
static int f_advfail_n, f_advfail_rc, f_termfail_n, f_termfail_rc, f_addrfail_n, f_mbuf_free = -1;
static unsigned f_term_calls, f_adv_starts;
static int f_term_delay_ms;
static TaskFunction_t f_host_fn;
static const struct ble_gatt_svc_def *f_svcs;
static uint16_t f_next_handle = 0x10;
static const uint8_t F_ADDR[6] = {0x01, 0x9e, 0x0c, 0xfa, 0x12, 0xf4};   /* least significant first: f4:12:fa:0c:9e:01 */

typedef struct {
    bool used;
    uint16_t h;
    int reason;
    int64_t at_us;
} fev_t;
static fev_t f_ev[16];

static fconn_t *fconn(uint16_t h)
{
    for (int i = 0; i < 2; ++i)
        if (F[i].used && F[i].h == h) return &F[i];
    return NULL;
}

static int fconn_count(void) { return F[0].used + F[1].used; }

static void fake_gap(struct ble_gap_event *e)
{
    struct fake_task *prev = g_current;
    g_current = &g_host_ctx;   /* GAP and GATT callbacks run on the NimBLE host task */
    gap_event(e, NULL);
    g_current = prev;
}

/* the link is gone (NimBLE: the connection freed, then DISCONNECT to the callback) */
static void fake_disconnect(uint16_t h, int reason)
{
    fconn_t *c = fconn(h);
    if (!c) return;
    struct ble_gap_event e;
    memset(&e, 0, sizeof e);
    e.type = BLE_GAP_EVENT_DISCONNECT;
    e.disconnect.reason = reason;
    e.disconnect.conn.conn_handle = h;
    e.disconnect.conn.conn_itvl = c->itvl;
    memset(c, 0, sizeof *c);
    printf("DISC %u %x\n", h, (unsigned)reason);
    fake_gap(&e);
}

static int deliver_due(void)
{
    int n = 0;
    for (size_t i = 0; i < sizeof f_ev / sizeof f_ev[0]; ++i) {
        if (!f_ev[i].used || f_ev[i].at_us > g_now_us) continue;
        f_ev[i].used = false;
        fake_disconnect(f_ev[i].h, f_ev[i].reason);
        n++;
    }
    return n;
}

static bool events_pending(void)
{
    for (size_t i = 0; i < sizeof f_ev / sizeof f_ev[0]; ++i)
        if (f_ev[i].used && f_ev[i].at_us <= g_now_us) return true;
    return false;
}

int ble_gap_adv_active(void) { return f_adv_on; }

int ble_gap_adv_stop(void)
{
    if (!f_adv_on) return BLE_HS_EALREADY;
    f_adv_on = false;
    printf("ADV off stop\n");
    return 0;
}

int ble_gap_adv_set_fields(const struct ble_hs_adv_fields *f)
{
    f_fields_uuid = 0;
    if (f->num_uuids128 == 1 && f->uuids128) {
        const ble_uuid128_t *u = f->uuids128;
        f_fields_uuid = u == &UUID_PAIRING_SETUP ? BLE_UUID_PAIRING_SETUP : u == &UUID_PAIRING_OPEN ? BLE_UUID_PAIRING_OPEN
                        : u == &UUID_PAIRING     ? BLE_UUID_PAIRING : u == &UUID_SVC ? BLE_UUID_SVC : 0xFFFF;
    }
    return 0;
}

int ble_gap_adv_rsp_set_fields(const struct ble_hs_adv_fields *f)
{
    (void)f;
    return 0;
}

int ble_gap_adv_start(uint8_t own_addr_type, const ble_addr_t *direct, int32_t duration_ms, const struct ble_gap_adv_params *p,
                      ble_gap_event_fn *cb, void *cb_arg)
{
    (void)own_addr_type, (void)direct, (void)duration_ms, (void)cb_arg;
    int rc = 0;
    if (take_fail(&f_advfail_n)) rc = f_advfail_rc;
    else if (!f_synced) rc = BLE_HS_EDISABLED;
    else if (f_adv_on) rc = BLE_HS_EALREADY;
    else if (p->conn_mode != BLE_GAP_CONN_MODE_NON && fconn_count() >= 2) rc = BLE_HS_ENOMEM;   /* no connection free */
    if (rc) {
        printf("ADV fail %d\n", rc);
        return rc;
    }
    f_adv_on = true;
    f_adv_itvl = p->itvl_min;
    f_adv_uuid = f_fields_uuid;
    f_adv_cb = cb;
    f_adv_starts++;
    printf("ADV on %04x %u\n", f_adv_uuid, f_adv_itvl);
    return 0;
}

int ble_gap_terminate(uint16_t conn, uint8_t hci_reason)
{
    (void)hci_reason;
    f_term_calls++;
    int rc = 0;
    fconn_t *c = fconn(conn);
    if (take_fail(&f_termfail_n)) rc = f_termfail_rc;
    else if (!c) rc = BLE_HS_ENOTCONN;
    else if (c->terminating) rc = BLE_HS_EALREADY;
    else {
        c->terminating = true;
        for (size_t i = 0; i < sizeof f_ev / sizeof f_ev[0]; ++i)
            if (!f_ev[i].used) {
                f_ev[i] = (fev_t){true, conn, BLE_HS_ERR_HCI_BASE + BLE_ERR_CONN_TERM_LOCAL, g_now_us + (int64_t)f_term_delay_ms * 1000};
                break;
            }
    }
    printf("TERM %u %d\n", conn, rc);
    return rc;
}

int ble_gap_conn_find(uint16_t conn, struct ble_gap_conn_desc *out)
{
    fconn_t *c = fconn(conn);
    if (!c) return BLE_HS_ENOTCONN;
    out->conn_handle = conn;
    out->conn_itvl = c->itvl;
    out->conn_latency = c->lat;
    out->supervision_timeout = c->tmo;
    return 0;
}

int ble_gap_update_params(uint16_t conn, const struct ble_gap_upd_params *p)
{
    const int rc = fconn(conn) ? 0 : BLE_HS_ENOTCONN;
    printf("PARAMS %u %d %u %u %u %u\n", conn, rc, p->itvl_min, p->itvl_max, p->latency, p->supervision_timeout);
    return rc;
}

int ble_gap_set_data_len(uint16_t conn, uint16_t tx_octets, uint16_t tx_time)
{
    printf("DLEN %u %u %u\n", conn, tx_octets, tx_time);
    return fconn(conn) ? 0 : BLE_HS_ENOTCONN;
}

int ble_gap_set_prefered_le_phy(uint16_t conn, uint8_t tx_phys_mask, uint8_t rx_phys_mask, uint16_t phy_opts)
{
    printf("PHY %u %u %u %u\n", conn, tx_phys_mask, rx_phys_mask, phy_opts);
    return fconn(conn) ? 0 : BLE_HS_ENOTCONN;
}

uint16_t ble_att_mtu(uint16_t conn)
{
    fconn_t *c = fconn(conn);
    return c ? c->mtu : 0;
}

int os_msys_num_free(void) { return f_mbuf_free < 0 ? 12 : f_mbuf_free; }

struct os_mbuf *ble_hs_mbuf_from_flat(const void *buf, uint16_t len)
{
    if (f_mbuf_free == 0) return NULL;
    struct os_mbuf *om = calloc(1, sizeof *om);
    om->data = malloc(len ? len : 1);
    memcpy(om->data, buf, len);
    om->len = om->cap = len;
    g_mbuf_live++;
    return om;
}

static void om_free(struct os_mbuf *om)
{
    if (!om) return;
    g_mbuf_live--;
    free(om->data);
    free(om);
}

int os_mbuf_append(struct os_mbuf *om, const void *data, uint16_t len)
{
    if (om->len + len > om->cap) return BLE_HS_ENOMEM;
    memcpy(om->data + om->len, data, len);
    om->len = (uint16_t)(om->len + len);
    return 0;
}

int os_mbuf_copydata(const struct os_mbuf *om, int off, int len, void *dst)
{
    if (off < 0 || len < 0 || off + len > om->len) return -1;
    memcpy(dst, om->data + off, (size_t)len);
    return 0;
}

static void print_hex(const uint8_t *p, size_t n)
{
    for (size_t i = 0; i < n; ++i) printf("%02x", p[i]);
}

int ble_gatts_notify_custom(uint16_t conn, uint16_t chr_val_handle, struct os_mbuf *om)
{
    fconn_t *c = fconn(conn);
    int rc = 0;
    if (!c) rc = BLE_HS_ENOTCONN;
    else if (c->ntf_fail) {
        if (c->ntf_fail > 0) c->ntf_fail--;
        rc = BLE_HS_ENOMEM;
    }
    if (rc) printf("NTF %u fail %d\n", conn, rc);
    else {
        printf("NTF %u %s ", conn, chr_val_handle == s_tx_handle ? "tx" : chr_val_handle == s_view_handle ? "view" : "?");
        print_hex(om->data, om->len);
        printf("\n");
    }
    om_free(om);   /* consumed, also on failure */
    return rc;
}

int ble_gatts_count_cfg(const struct ble_gatt_svc_def *defs)
{
    (void)defs;
    return 0;
}

int ble_gatts_add_svcs(const struct ble_gatt_svc_def *defs)
{
    f_svcs = defs;
    for (const struct ble_gatt_svc_def *s = defs; s->type; ++s) {
        f_next_handle++;
        for (const struct ble_gatt_chr_def *c = s->characteristics; c && c->uuid; ++c) {
            f_next_handle += 2;
            if (c->val_handle) *c->val_handle = f_next_handle;
        }
    }
    return 0;
}

int ble_hs_util_ensure_addr(int prefer_random)
{
    (void)prefer_random;
    return take_fail(&f_addrfail_n) ? BLE_HS_ENOADDR : 0;
}

int ble_hs_id_infer_auto(int privacy, uint8_t *out_addr_type)
{
    (void)privacy;
    *out_addr_type = BLE_ADDR_PUBLIC;
    return 0;
}

int ble_hs_id_copy_addr(uint8_t id_addr_type, uint8_t *out_id_addr, int *out_is_nrpa)
{
    (void)id_addr_type;
    memcpy(out_id_addr, F_ADDR, 6);
    if (out_is_nrpa) *out_is_nrpa = 0;
    return 0;
}

void ble_svc_gap_init(void) {}
int ble_svc_gap_device_name_set(const char *name)
{
    (void)name;
    return 0;
}
void ble_svc_gatt_init(void) {}
void ble_svc_dis_init(void) {}
int ble_svc_dis_manufacturer_name_set(const char *v)
{
    (void)v;
    return 0;
}
int ble_svc_dis_model_number_set(const char *v)
{
    (void)v;
    return 0;
}
int ble_svc_dis_firmware_revision_set(const char *v)
{
    (void)v;
    return 0;
}

static esp_err_t g_nimble_init_rc = ESP_OK;

esp_err_t nimble_port_init(void)
{
    if (g_nimble_init_rc != ESP_OK) return g_nimble_init_rc;
    g_nimble_up = true;
    f_inited = true;
    return ESP_OK;
}

esp_err_t nimble_port_deinit(void)
{
    f_inited = false;
    return ESP_OK;
}

void nimble_port_run(void) { task_block_point(); }

int nimble_port_stop(void)
{
    printf("NIMBLE stop\n");
    f_synced = false;
    return 0;
}

void nimble_port_freertos_init(TaskFunction_t host_fn)
{
    f_host_fn = host_fn;
    task_create(host_fn, "nimble_host", NULL);
}

void nimble_port_freertos_deinit(void) {}

/* the host syncs with the controller */
static void fake_sync(void)
{
    f_synced = true;
    if (ble_hs_cfg.sync_cb) ble_hs_cfg.sync_cb();
}

/* a host reset (NimBLE ble_hs_reset: ble_gap_reset_state, then reset_cb, then a new sync) */
static void fake_reset(int reason, bool resync)
{
    f_synced = false;
    for (int i = 0; i < 2; ++i)
        if (F[i].used) fake_disconnect(F[i].h, reason);
    for (size_t i = 0; i < sizeof f_ev / sizeof f_ev[0]; ++i) f_ev[i].used = false;
    if (f_adv_on) {
        f_adv_on = false;
        printf("ADV off reset\n");
        struct ble_gap_event e;
        memset(&e, 0, sizeof e);
        e.type = BLE_GAP_EVENT_ADV_COMPLETE;
        e.adv_complete.reason = reason;
        if (f_adv_cb) {
            struct fake_task *prev = g_current;
            g_current = &g_host_ctx;
            f_adv_cb(&e, NULL);
            g_current = prev;
        }
    }
    if (ble_hs_cfg.reset_cb) ble_hs_cfg.reset_cb(reason);
    if (resync) fake_sync();
}

/* ---- the application's other modules ------------------------------------------------------------------------ */

void alerts_play_system(sound_t s) { printf("SND sys %d\n", (int)s); }
void alerts_play_once(sound_t s) { printf("SND once %d\n", (int)s); }
void alerts_set_cont_gate(bool gated) { printf("GATE %d\n", gated ? 1 : 0); }
void alerts_set_led_override(led_mode_t mode, int64_t until_us)
{
    static int shown = -1;
    (void)until_us;
    if ((int)mode != shown) printf("LED %d\n", (int)mode);
    shown = (int)mode;
}
sound_t alert_sounds_test_sound(int typed, int code)
{
    (void)typed;
    return (sound_t)code;
}
int serial_io_inject(serial_cmd_t cmd)
{
    printf("INJECT %d\n", (int)cmd);
    return 0;
}
int view_relay_init(void) { return 0; }
bool view_relay_ready(void) { return true; }
void view_relay_wipe(void) { printf("VIEWWIPE\n"); }

/* ---- stepping ------------------------------------------------------------------------------------------------- */

static void run_link(void)
{
    if (g_link_stalled || !task_running("ble_link", link_task)) return;
    struct fake_task *prev = g_current;
    g_current = task_named("ble_link");
    link_round(0);
    g_current = prev;
    g_last_link_us = g_now_us;
}

static void run_worker(void)
{
    if (!task_running("ble_auth", worker_task)) return;
    struct fake_task *prev = g_current;
    g_current = task_named("ble_auth");
    worker_round(0);
    g_current = prev;
}

static size_t link_queue_len(void) { return s_q ? s_q->count : 0; }

/* one moment: due events, new tasks, the worker, the link task when a message waits or its wait ran out (link_wait_ms:
 * 50 ms, 10 ms while streaming, 2 ms while a VIEW record is held back for mbufs; the clock moves in 10 ms steps) */
static void step(bool force_link)
{
    deliver_due();
    start_tasks();
    run_worker();
    if (force_link || link_queue_len() || g_now_us - g_last_link_us >= (int64_t)link_wait_ms() * 1000) run_link();
}

static void run_now(void)
{
    for (int i = 0; i < 64; ++i) {
        step(i == 0);
        if (!events_pending() && !link_queue_len() && !(s_jobq && s_jobq->count)) break;
    }
}

static void advance_to(int64_t target_us)
{
    while (g_now_us < target_us) {
        int64_t next = (g_now_us / 10000 + 1) * 10000;
        if (next > target_us) next = target_us;
        g_now_us = next;
        step(false);
    }
}

static void fake_yield(TickType_t ms)
{
    const int64_t end = g_now_us + (int64_t)ms * 1000;
    while (g_now_us < end && !(s_stopped_sem && s_stopped_sem->count)) {
        g_now_us += 10000;
        step(false);
    }
}

/* ---- the line protocol ------------------------------------------------------------------------------------------ */

static int hexbytes(const char *h, uint8_t *out, size_t cap)
{
    const size_t n = strlen(h);
    if (n % 2 || n / 2 > cap) return -1;
    for (size_t i = 0; i < n / 2; ++i) {
        unsigned v;
        if (sscanf(h + 2 * i, "%2x", &v) != 1) return -1;
        out[i] = (uint8_t)v;
    }
    return (int)(n / 2);
}

static int access(uint16_t h, int which, uint8_t op, const uint8_t *data, size_t n, uint8_t *out, size_t *out_n)
{
    struct os_mbuf om = {0};
    uint8_t buf[600];
    if (op == BLE_GATT_ACCESS_OP_WRITE_CHR) {
        memcpy(buf, data, n);
        om.data = buf;
        om.len = om.cap = (uint16_t)n;
    } else {
        om.data = buf;
        om.cap = 512;
    }
    struct ble_gatt_access_ctxt ctxt = {op, &om};
    const struct ble_gatt_chr_def *def = NULL;
    for (const struct ble_gatt_chr_def *c = f_svcs ? f_svcs[0].characteristics : NULL; c && c->uuid; ++c)
        if ((int)(intptr_t)c->arg == which) def = c;
    if (!def) return -1;
    struct fake_task *prev = g_current;
    g_current = &g_host_ctx;
    const int rc = def->access_cb(h, 0, &ctxt, def->arg);
    g_current = prev;
    if (out) {
        memcpy(out, om.data, om.len);
        *out_n = om.len;
    }
    return rc;
}

static void print_stat(void)
{
    static char b[8192];
    ble_gatt_status_json(b, sizeof b);
    printf("STAT %s\n", b);
    printf("FAKE {\"synced\":%d,\"adv\":%d,\"uuid\":\"%04x\",\"itvl\":%u,\"adv_starts\":%u,\"conns\":[", f_synced, f_adv_on, f_adv_uuid,
           f_adv_itvl, f_adv_starts);
    int first = 1;
    for (int i = 0; i < 2; ++i)
        if (F[i].used) {
            printf("%s%u", first ? "" : ",", F[i].h);
            first = 0;
        }
    printf("],\"glue_conns\":%d,\"term_calls\":%u,\"queue\":%u,\"link_task\":%d,\"worker_task\":%d,\"worker_ok\":%d,\"nvs\":\"", conn_count(),
           f_term_calls, (unsigned)link_queue_len(), task_running("ble_link", link_task), task_running("ble_auth", worker_task), s_worker_ok);
    if (g_blob_have) print_hex(g_blob, g_blob_n);
    printf("\",\"bonds\":%d,\"heap_live\":%d,\"mbufs_live\":%d,\"now_ms\":%lld}\n", s_bond_count, g_heap_live, g_mbuf_live,
           (long long)(g_now_us / 1000));
}

static int command(char *line)
{
    char *argv[8] = {0};
    int argc = 0;
    for (char *t = strtok(line, " "); t && argc < 8; t = strtok(NULL, " ")) argv[argc++] = t;
    if (!argc) return 0;
    const char *c = argv[0];
    const unsigned h = argc > 1 ? (unsigned)strtoul(argv[1], NULL, 0) : 0;
    static uint8_t data[600], out[600];
    size_t on = 0;
    if (!strcmp(c, "Q")) return 1;
    if (!strcmp(c, "PING")) printf("PONG\n");
    else if (!strcmp(c, "T") && argc > 1) {
        const int64_t ms = strtoll(argv[1][0] == '+' ? argv[1] + 1 : argv[1], NULL, 10);
        advance_to(argv[1][0] == '+' ? g_now_us + ms * 1000 : ms * 1000);
    } else if (!strcmp(c, "R")) run_now();
    else if (!strcmp(c, "C") && argc > 1) {
        if (!f_synced || !f_adv_on || fconn_count() >= 2 || fconn((uint16_t)h)) {
            printf("CONN %u refused synced=%d adv=%d conns=%d\n", h, f_synced, f_adv_on, fconn_count());
            return 0;
        }
        fconn_t *k = !F[0].used ? &F[0] : &F[1];
        *k = (fconn_t){true, false, (uint16_t)h, 23, 24, 0, 500, 0};
        f_adv_on = false;   /* a connection ends legacy advertising */
        printf("ADV off connected\nCONN %u\n", h);
        struct ble_gap_event e;
        memset(&e, 0, sizeof e);
        e.type = BLE_GAP_EVENT_CONNECT;
        e.connect.conn_handle = (uint16_t)h;
        struct fake_task *prev = g_current;
        g_current = &g_host_ctx;
        f_adv_cb(&e, NULL);
        g_current = prev;
    } else if (!strcmp(c, "D") && argc > 2) {
        fake_disconnect((uint16_t)h, (int)strtol(argv[2], NULL, 16));
    } else if (!strcmp(c, "MTU") && argc > 2) {
        fconn_t *k = fconn((uint16_t)h);
        if (k) k->mtu = (uint16_t)atoi(argv[2]);
        struct ble_gap_event e;
        memset(&e, 0, sizeof e);
        e.type = BLE_GAP_EVENT_MTU;
        e.mtu.conn_handle = (uint16_t)h;
        e.mtu.value = (uint16_t)atoi(argv[2]);
        fake_gap(&e);
    } else if (!strcmp(c, "CU") && argc > 4) {
        fconn_t *k = fconn((uint16_t)h);
        if (k) {
            k->itvl = (uint16_t)atoi(argv[2]);
            k->lat = (uint16_t)atoi(argv[3]);
            k->tmo = (uint16_t)atoi(argv[4]);
        }
        struct ble_gap_event e;
        memset(&e, 0, sizeof e);
        e.type = BLE_GAP_EVENT_CONN_UPDATE;
        e.conn_update.conn_handle = (uint16_t)h;
        fake_gap(&e);
    } else if (!strcmp(c, "SUB") || !strcmp(c, "ENC") || !strcmp(c, "NTX")) {
        struct ble_gap_event e;
        memset(&e, 0, sizeof e);
        e.type = !strcmp(c, "SUB") ? BLE_GAP_EVENT_SUBSCRIBE : !strcmp(c, "ENC") ? BLE_GAP_EVENT_ENC_CHANGE : BLE_GAP_EVENT_NOTIFY_TX;
        e.subscribe.conn_handle = (uint16_t)h;   /* the first member of each of the three */
        if (e.type == BLE_GAP_EVENT_SUBSCRIBE) e.subscribe.cur_notify = (uint8_t)(argc > 2 ? atoi(argv[2]) : 1);
        if (e.type == BLE_GAP_EVENT_ENC_CHANGE) {
            e.enc_change.conn_handle = (uint16_t)h;
            e.enc_change.status = argc > 2 ? atoi(argv[2]) : 0;
        }
        if (e.type == BLE_GAP_EVENT_NOTIFY_TX) e.notify_tx.conn_handle = (uint16_t)h;
        fake_gap(&e);
    } else if ((!strcmp(c, "INFO") || !strcmp(c, "AR")) && argc > 1) {
        const int rc = access((uint16_t)h, !strcmp(c, "INFO") ? CHR_INFO : CHR_AUTH, BLE_GATT_ACCESS_OP_READ_CHR, NULL, 0, out, &on);
        printf("%s %u %d ", c, h, rc);
        print_hex(out, on);
        printf("\n");
    } else if ((!strcmp(c, "AW") || !strcmp(c, "RX")) && argc > 2) {
        const int n = hexbytes(argv[2], data, sizeof data);
        if (n < 0) printf("ERR hex\n");
        else printf("%s %u %d\n", c, h, access((uint16_t)h, !strcmp(c, "AW") ? CHR_AUTH : CHR_RX, BLE_GATT_ACCESS_OP_WRITE_CHR, data, (size_t)n, NULL, NULL));
    } else if (!strcmp(c, "IDW") && argc > 1) {
        printf("IDW %u %d\n", h, access((uint16_t)h, CHR_IDENTIFY, BLE_GATT_ACCESS_OP_WRITE_CHR, (const uint8_t *)"\x01", 1, NULL, NULL));
    } else if (!strcmp(c, "NTFFAIL") && argc > 2) {
        fconn_t *k = fconn((uint16_t)h);
        if (k) k->ntf_fail = atoi(argv[2]);
    } else if (!strcmp(c, "MBUF") && argc > 1) f_mbuf_free = atoi(argv[1]);
    else if (!strcmp(c, "ADVFAIL") && argc > 2) {
        f_advfail_n = atoi(argv[1]);
        f_advfail_rc = atoi(argv[2]);
    } else if (!strcmp(c, "TERMFAIL") && argc > 2) {
        f_termfail_n = atoi(argv[1]);
        f_termfail_rc = atoi(argv[2]);
    } else if (!strcmp(c, "TERMDELAY") && argc > 1) f_term_delay_ms = atoi(argv[1]);
    else if (!strcmp(c, "RESET") && argc > 1) fake_reset(atoi(argv[1]), !(argc > 2 && !strcmp(argv[2], "nosync")));
    else if (!strcmp(c, "SYNC")) fake_sync();
    else if (!strcmp(c, "ADDRFAIL") && argc > 1) f_addrfail_n = atoi(argv[1]);
    else if (!strcmp(c, "NVSFAIL") && argc > 2) {
        int *p = !strcmp(argv[1], "open") ? &g_nvsfail_open : !strcmp(argv[1], "set") ? &g_nvsfail_set : &g_nvsfail_commit;
        *p = atoi(argv[2]);
    } else if (!strcmp(c, "TASKFAIL") && argc > 2) {
        snprintf(g_taskfail_name, sizeof g_taskfail_name, "%s", argv[1]);
        g_taskfail_n = atoi(argv[2]);
    } else if (!strcmp(c, "CALLOCFAIL") && argc > 1) g_calloc_fail = atoi(argv[1]);
    else if (!strcmp(c, "QFILL")) {
        const msg_t m = {M_KICK, 0, 0};
        unsigned n = 0;
        while (s_q && xQueueSend(s_q, &m, 0) == pdTRUE) n++;
        printf("QFILL %u\n", n);
    } else if (!strcmp(c, "STALL") && argc > 1) g_link_stalled = atoi(argv[1]) != 0;
    else if ((!strcmp(c, "VOFFER") && argc > 1) || (!strcmp(c, "VOFFERJ") && argc > 2)) {
        /* the vision board's picture: a stand-in JPEG of n bytes, offered.  VOFFERJ n hdr_len [seed]: its first hdr_len bytes
         * (16-1024) a parseable header (ble_sim's VIEWJ: ff d8, ff db of length hdr_len - 14, ff da 00 08 01 01 00 00 3f 00) */
        static uint8_t jpg[BLE_VIEW_MAX_JPEG + 1];
        size_t n = (size_t)strtoul(argv[1], NULL, 0);
        if (n > sizeof jpg) n = sizeof jpg;
        for (size_t k = 0; k < n; ++k) jpg[k] = (uint8_t)(k * 7u + 1u);
        uint8_t k_turns = argc > 2 ? (uint8_t)atoi(argv[2]) : 0xFFu;
        if (c[6] == 'J') {
            const size_t hl = (size_t)strtoul(argv[2], NULL, 0), dqt = hl - 14u;
            const unsigned seed = argc > 3 ? (unsigned)atoi(argv[3]) : 0u;
            k_turns = 0xFFu;
            if (hl >= 16 && hl <= 1024 && hl + 1 <= n) {
                size_t p = 0;
                jpg[p++] = 0xff; jpg[p++] = 0xd8; jpg[p++] = 0xff; jpg[p++] = 0xdb;
                jpg[p++] = (uint8_t)(dqt >> 8); jpg[p++] = (uint8_t)dqt;
                for (size_t i = 0; i + 2 < dqt; ++i) jpg[p++] = (uint8_t)((seed * 13u + i * 7u + 1u) & 0xffu);
                static const uint8_t SOS[10] = {0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00};
                memcpy(jpg + p, SOS, sizeof SOS);
            }
        }
        ble_gatt_view_offer(jpg, n, k_turns);
    }
    else if (!strcmp(c, "SOUND") && argc > 3) {   /* the engine's continuous sound (0 = none), its tier, the level */
        printf("GATE %d\n", ble_gatt_on_sound((uint8_t)atoi(argv[1]), (uint8_t)atoi(argv[2]), (uint8_t)atoi(argv[3]), NULL, 0));
    }
    else if (!strcmp(c, "PRESS5")) ble_gatt_open_window();
    else if (!strcmp(c, "PRESS10")) ble_gatt_wipe_and_open();
    else if (!strcmp(c, "PAIR")) ble_gatt_console_pair();
    else if (!strcmp(c, "UNPAIR")) ble_gatt_unpair_all();
    else if (!strcmp(c, "STOP")) {
        ble_gatt_stop();
        printf("STOPPED %s\n", ble_gatt_state());
    } else if (!strcmp(c, "STAT")) print_stat();
    else printf("ERR unknown %s\n", c);
    return 0;
}

/* --phone records (as ble_auth_serialize writes them) into the fake NVS file when it has none */
static int seed_phones(char **ph, int n)
{
    if (!n || g_blob_have) return 0;
    uint8_t blob[BLE_AUTH_BLOB_MAX];
    size_t bn = 6;
    for (int i = 0; i < n; ++i) {
        const char *colon = strchr(ph[i], ':');
        char id[17] = "";
        if (!colon || colon - ph[i] != 16) return -1;
        memcpy(id, ph[i], 16);
        if (hexbytes(id, blob + bn, 8) != 8 || hexbytes(colon + 1, blob + bn + 8, 32) != 32) return -1;
        const uint32_t order = (uint32_t)(i + 1);
        memcpy(blob + bn + 40, &order, 4);
        bn += 44;
    }
    blob[0] = BLE_AUTH_RECORD_VERSION;
    blob[1] = (uint8_t)n;
    const uint32_t counter = (uint32_t)n;
    memcpy(blob + 2, &counter, 4);
    const uint32_t crc = bc_crc32(blob, bn);
    memcpy(blob + bn, &crc, 4);
    memcpy(g_blob, blob, bn + 4);
    g_blob_n = bn + 4;
    g_blob_have = true;
    nvs_store();
    return 0;
}

int main(int argc, char **argv)
{
    char *phones[BLE_AUTH_MAX_PHONES];
    int n_phones = 0, start = 1, sync = 1, calloc_fail_at_start = 0;
    uint32_t boot_id = 0x9e3779b9u;
    int idle_drop_s = 0;   /* 0: the default (BLE_IDLE_DROP_S_DEFAULT), < 0 off */
    int64_t t0_ms = 1000;
    snprintf(g_nvs_path, sizeof g_nvs_path, "ble_gatt_host.nvs");
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(a, "--no-start")) start = 0;
        else if (!strcmp(a, "--no-sync")) sync = 0;
        else if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a); return 2; }
        else if (!strcmp(a, "--nvs")) snprintf(g_nvs_path, sizeof g_nvs_path, "%s", argv[++i]);
        else if (!strcmp(a, "--phone") && n_phones < BLE_AUTH_MAX_PHONES) { phones[n_phones++] = argv[++i]; }
        else if (!strcmp(a, "--boot-id")) { boot_id = (uint32_t)strtoul(v, NULL, 16); ++i; }
        else if (!strcmp(a, "--idle-drop-s")) { idle_drop_s = atoi(v); ++i; }
        else if (!strcmp(a, "--seed")) { g_rng ^= strtoull(v, NULL, 16) * 0x2545F4914F6CDD1Dull; ++i; }
        else if (!strcmp(a, "--t0")) { t0_ms = strtoll(v, NULL, 10); ++i; }
        else if (!strcmp(a, "--heap-before")) { g_heap_before = strtoul(v, NULL, 10); ++i; }
        else if (!strcmp(a, "--heap-after")) { g_heap_after = strtoul(v, NULL, 10); ++i; }
        else if (!strcmp(a, "--nimble-init-rc")) { g_nimble_init_rc = (esp_err_t)strtol(v, NULL, 0); ++i; }
        else if (!strcmp(a, "--callocfail")) { calloc_fail_at_start = atoi(v); ++i; }
        else if (!strcmp(a, "--taskfail")) {   /* NAME:N, as TASKFAIL, from the start */
            const char *colon = strchr(v, ':');
            if (!colon || colon - v >= (long)sizeof g_taskfail_name) { fprintf(stderr, "--taskfail NAME:N\n"); return 2; }
            memcpy(g_taskfail_name, v, (size_t)(colon - v));
            g_taskfail_n = atoi(colon + 1);
            ++i;
        }
        else { fprintf(stderr, "unknown %s\n", a); return 2; }
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    g_now_us = t0_ms * 1000;
    nvs_load();
    if (seed_phones(phones, n_phones)) { fprintf(stderr, "--phone: 16HEX:64HEX\n"); return 2; }
    const ble_gatt_config_t cfg = {boot_id, 750, 1, idle_drop_s};
    const int prc = ble_gatt_prepare(&cfg);
    printf("PREPARE %d %s\n", prc, ble_gatt_state());
    g_calloc_fail = calloc_fail_at_start;   /* after the prepare: the start's tasks see it */
    if (start) {
        const int src = ble_gatt_start(APP_BLE_INTERNAL_BUDGET, APP_BLE_INTERNAL_FLOOR);
        printf("START %d %s %s\n", src, ble_gatt_state(), ble_gatt_reason());
        start_tasks();
        if (src == 0 && sync) fake_sync();
        run_now();
    }
    printf("READY\n");
    char line[1400];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        if (command(line)) break;
        fflush(stdout);
    }
    return 0;
}
