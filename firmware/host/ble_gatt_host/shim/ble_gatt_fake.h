/* The host stand-ins for what firmware/xiao_esp32s3_sense/main/ble_gatt.c includes from ESP-IDF, FreeRTOS and NimBLE:
 * declarations only, with NimBLE's own constant values.  The definitions (a single-threaded FreeRTOS, a fake controller
 * and host, a fake NVS) live in ../ble_gatt_host.c, which #includes ble_gatt.c into the same translation unit.
 * Every other header in this directory tree (esp_bt.h, freertos/task.h, host/ble_hs.h, nvs.h, ...) includes this one file. */
#ifndef BLE_GATT_FAKE_H
#define BLE_GATT_FAKE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* ---- ESP-IDF ---------------------------------------------------------------------------------------- */
typedef int esp_err_t;
#define ESP_OK 0
#define ESP_FAIL (-1)
#define ESP_ERR_NO_MEM 0x101
#define ESP_ERR_INVALID_STATE 0x103
#define ESP_ERR_NVS_BASE 0x1100
#define ESP_ERR_NVS_NOT_FOUND (ESP_ERR_NVS_BASE + 0x02)
#define ESP_ERR_NVS_NOT_ENOUGH_SPACE (ESP_ERR_NVS_BASE + 0x05)
#define ESP_ERR_NVS_INVALID_LENGTH (ESP_ERR_NVS_BASE + 0x0c)
const char *esp_err_to_name(esp_err_t e);
int64_t esp_timer_get_time(void);
void esp_fill_random(void *buf, size_t len);
typedef enum { ESP_MAC_WIFI_STA = 0, ESP_MAC_BT = 2 } esp_mac_type_t;
esp_err_t esp_read_mac(uint8_t *mac, esp_mac_type_t type);

#define MALLOC_CAP_8BIT (1u << 2)
#define MALLOC_CAP_INTERNAL (1u << 11)
#define MALLOC_CAP_SPIRAM (1u << 10)
void *heap_caps_calloc(size_t n, size_t size, uint32_t caps);
void heap_caps_free(void *p);
size_t heap_caps_get_free_size(uint32_t caps);

void fake_log(char level, const char *tag, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
#define ESP_LOGE(tag, ...) fake_log('E', tag, __VA_ARGS__)
#define ESP_LOGW(tag, ...) fake_log('W', tag, __VA_ARGS__)
#define ESP_LOGI(tag, ...) fake_log('I', tag, __VA_ARGS__)
#define ESP_LOGD(tag, ...) ((void)0)

typedef enum { ESP_BT_MODE_IDLE = 0, ESP_BT_MODE_BLE = 1 } esp_bt_mode_t;
esp_err_t esp_bt_controller_mem_release(esp_bt_mode_t mode);

/* ---- FreeRTOS (1 tick = 1 ms) ------------------------------------------------------------------------ */
typedef uint32_t TickType_t;
typedef int BaseType_t;
typedef unsigned UBaseType_t;
#define pdTRUE 1
#define pdFALSE 0
#define pdPASS 1
#define pdFAIL 0
#define portMAX_DELAY 0xFFFFFFFFu
#define pdMS_TO_TICKS(ms) ((TickType_t)(ms))
typedef struct fake_queue *QueueHandle_t;
typedef struct fake_queue *SemaphoreHandle_t;
typedef struct fake_task *TaskHandle_t;
typedef void (*TaskFunction_t)(void *);
QueueHandle_t xQueueCreate(UBaseType_t len, UBaseType_t item);
BaseType_t xQueueSend(QueueHandle_t q, const void *item, TickType_t wait);
BaseType_t xQueueReceive(QueueHandle_t q, void *item, TickType_t wait);
SemaphoreHandle_t xSemaphoreCreateMutex(void);
SemaphoreHandle_t xSemaphoreCreateBinary(void);
BaseType_t xSemaphoreTake(SemaphoreHandle_t s, TickType_t wait);
BaseType_t xSemaphoreGive(SemaphoreHandle_t s);
BaseType_t xTaskCreatePinnedToCore(TaskFunction_t fn, const char *name, uint32_t stack, void *arg, UBaseType_t prio, TaskHandle_t *out,
                                   BaseType_t core);
BaseType_t xTaskCreatePinnedToCoreWithCaps(TaskFunction_t fn, const char *name, uint32_t stack, void *arg, UBaseType_t prio,
                                           TaskHandle_t *out, BaseType_t core, UBaseType_t caps);
void vTaskDelete(TaskHandle_t t);
void vTaskDeleteWithCaps(TaskHandle_t t);
void vTaskDelay(TickType_t ticks);
TaskHandle_t xTaskGetCurrentTaskHandle(void);
UBaseType_t uxTaskGetStackHighWaterMark(TaskHandle_t t);

/* ---- NVS --------------------------------------------------------------------------------------------- */
typedef uint32_t nvs_handle_t;
typedef enum { NVS_READONLY = 0, NVS_READWRITE = 1 } nvs_open_mode_t;
esp_err_t nvs_open(const char *ns, nvs_open_mode_t mode, nvs_handle_t *out);
esp_err_t nvs_get_blob(nvs_handle_t h, const char *key, void *out, size_t *len);
esp_err_t nvs_set_blob(nvs_handle_t h, const char *key, const void *val, size_t len);
esp_err_t nvs_commit(nvs_handle_t h);
esp_err_t nvs_erase_all(nvs_handle_t h);
void nvs_close(nvs_handle_t h);

/* ---- NimBLE (values as in esp-idf components/bt/host/nimble) ---------------------------------------- */
#define BLE_HS_FOREVER INT32_MAX
#define BLE_HS_EAGAIN 1
#define BLE_HS_EALREADY 2
#define BLE_HS_EINVAL 3
#define BLE_HS_ENOMEM 6
#define BLE_HS_ENOTCONN 7
#define BLE_HS_ECONTROLLER 12
#define BLE_HS_ETIMEOUT 13
#define BLE_HS_EBUSY 15
#define BLE_HS_ENOADDR 21
#define BLE_HS_ENOTSYNCED 22
#define BLE_HS_EDISABLED 30
#define BLE_HS_ERR_HCI_BASE 0x200
#define BLE_ERR_REM_USER_CONN_TERM 0x13
#define BLE_ERR_CONN_TERM_LOCAL 0x16
#define BLE_ADDR_PUBLIC 0
#define BLE_ADDR_RANDOM 1

typedef struct { uint8_t type; uint8_t val[6]; } ble_addr_t;
typedef struct { uint8_t type; } ble_uuid_t;
#define BLE_UUID_TYPE_128 128
typedef struct { ble_uuid_t u; uint8_t value[16]; } ble_uuid128_t;
#define BLE_UUID128_INIT(uuid128...) {.u = {.type = BLE_UUID_TYPE_128}, .value = {uuid128}}

struct os_mbuf {
    uint8_t *data;
    uint16_t len, cap;
};
#define OS_MBUF_PKTLEN(om) ((om)->len)
int os_mbuf_append(struct os_mbuf *om, const void *data, uint16_t len);
int os_mbuf_copydata(const struct os_mbuf *om, int off, int len, void *dst);
struct os_mbuf *ble_hs_mbuf_from_flat(const void *buf, uint16_t len);
int os_msys_num_free(void);

struct ble_gap_conn_desc {
    uint16_t conn_handle;
    uint16_t conn_itvl;
    uint16_t conn_latency;
    uint16_t supervision_timeout;
};
#define BLE_GAP_EVENT_CONNECT 0
#define BLE_GAP_EVENT_DISCONNECT 1
#define BLE_GAP_EVENT_CONN_UPDATE 3
#define BLE_GAP_EVENT_ADV_COMPLETE 9
#define BLE_GAP_EVENT_ENC_CHANGE 10
#define BLE_GAP_EVENT_NOTIFY_TX 13
#define BLE_GAP_EVENT_SUBSCRIBE 14
#define BLE_GAP_EVENT_MTU 15
#define BLE_GAP_EVENT_PHY_UPDATE_COMPLETE 18
#define BLE_GAP_EVENT_DATA_LEN_CHG 34
struct ble_gap_event {
    uint8_t type;
    union {
        struct { int status; uint16_t conn_handle; } connect;
        struct { int reason; struct ble_gap_conn_desc conn; } disconnect;
        struct { int status; uint16_t conn_handle; } conn_update;
        struct { int reason; } adv_complete;
        struct { int status; uint16_t conn_handle; } enc_change;
        struct { int status; uint16_t conn_handle; uint16_t attr_handle; uint8_t indication; } notify_tx;
        struct { uint16_t conn_handle; uint16_t attr_handle; uint8_t reason, prev_notify, cur_notify, prev_indicate, cur_indicate; } subscribe;
        struct { uint16_t conn_handle; uint16_t channel_id; uint16_t value; } mtu;
        struct { int status; uint16_t conn_handle; uint8_t tx_phy, rx_phy; } phy_updated;
        struct { uint16_t conn_handle, max_tx_octets, max_tx_time, max_rx_octets, max_rx_time; } data_len_chg;
    };
};
typedef int ble_gap_event_fn(struct ble_gap_event *event, void *arg);

#define BLE_GATT_ACCESS_OP_READ_CHR 0
#define BLE_GATT_ACCESS_OP_WRITE_CHR 1
#define BLE_ATT_ERR_UNLIKELY 0x0e
#define BLE_ATT_ERR_INSUFFICIENT_RES 0x11
struct ble_gatt_access_ctxt {
    uint8_t op;
    struct os_mbuf *om;
};
typedef int ble_gatt_access_fn(uint16_t conn_handle, uint16_t attr_handle, struct ble_gatt_access_ctxt *ctxt, void *arg);
#define BLE_GATT_SVC_TYPE_PRIMARY 1
#define BLE_GATT_CHR_F_READ 0x0002
#define BLE_GATT_CHR_F_WRITE_NO_RSP 0x0004
#define BLE_GATT_CHR_F_WRITE 0x0008
#define BLE_GATT_CHR_F_NOTIFY 0x0010
struct ble_gatt_chr_def {
    const ble_uuid_t *uuid;
    ble_gatt_access_fn *access_cb;
    void *arg;
    void *descriptors;
    uint16_t flags;
    uint8_t min_key_size;
    uint16_t *val_handle;
};
struct ble_gatt_svc_def {
    uint8_t type;
    const ble_uuid_t *uuid;
    const struct ble_gatt_svc_def **includes;
    const struct ble_gatt_chr_def *characteristics;
};

#define BLE_HS_ADV_F_DISC_GEN 0x02
#define BLE_HS_ADV_F_BREDR_UNSUP 0x04
struct ble_hs_adv_fields {
    uint8_t flags;
    const ble_uuid128_t *uuids128;
    uint8_t num_uuids128;
    unsigned uuids128_is_complete : 1;
    const uint8_t *name;
    uint8_t name_len;
    unsigned name_is_complete : 1;
};
#define BLE_GAP_CONN_MODE_NON 0
#define BLE_GAP_CONN_MODE_UND 2
#define BLE_GAP_DISC_MODE_GEN 2
struct ble_gap_adv_params {
    uint8_t conn_mode;
    uint8_t disc_mode;
    uint16_t itvl_min;
    uint16_t itvl_max;
    uint8_t channel_map;
    uint8_t filter_policy;
    uint8_t high_duty_cycle;
};
struct ble_gap_upd_params {
    uint16_t itvl_min, itvl_max, latency, supervision_timeout, min_ce_len, max_ce_len;
};
struct ble_hs_cfg {
    void (*reset_cb)(int reason);
    void (*sync_cb)(void);
};
extern struct ble_hs_cfg ble_hs_cfg;

int ble_gap_adv_active(void);
int ble_gap_adv_stop(void);
int ble_gap_adv_set_fields(const struct ble_hs_adv_fields *f);
int ble_gap_adv_rsp_set_fields(const struct ble_hs_adv_fields *f);
int ble_gap_adv_start(uint8_t own_addr_type, const ble_addr_t *direct, int32_t duration_ms, const struct ble_gap_adv_params *p,
                      ble_gap_event_fn *cb, void *cb_arg);
int ble_gap_terminate(uint16_t conn, uint8_t hci_reason);
int ble_gap_conn_find(uint16_t conn, struct ble_gap_conn_desc *out);
int ble_gap_update_params(uint16_t conn, const struct ble_gap_upd_params *p);
int ble_gap_set_data_len(uint16_t conn, uint16_t tx_octets, uint16_t tx_time);
#define BLE_GAP_LE_PHY_2M_MASK 0x02
#define BLE_GAP_LE_PHY_CODED_ANY 0
int ble_gap_set_prefered_le_phy(uint16_t conn, uint8_t tx_phys_mask, uint8_t rx_phys_mask, uint16_t phy_opts);
uint16_t ble_att_mtu(uint16_t conn);
int ble_gatts_notify_custom(uint16_t conn, uint16_t chr_val_handle, struct os_mbuf *om);
int ble_gatts_count_cfg(const struct ble_gatt_svc_def *defs);
int ble_gatts_add_svcs(const struct ble_gatt_svc_def *defs);
int ble_hs_util_ensure_addr(int prefer_random);
int ble_hs_id_infer_auto(int privacy, uint8_t *out_addr_type);
int ble_hs_id_copy_addr(uint8_t id_addr_type, uint8_t *out_id_addr, int *out_is_nrpa);
void ble_svc_gap_init(void);
int ble_svc_gap_device_name_set(const char *name);
void ble_svc_gatt_init(void);
void ble_svc_dis_init(void);
int ble_svc_dis_manufacturer_name_set(const char *v);
int ble_svc_dis_model_number_set(const char *v);
int ble_svc_dis_firmware_revision_set(const char *v);
esp_err_t nimble_port_init(void);
esp_err_t nimble_port_deinit(void);
void nimble_port_run(void);
int nimble_port_stop(void);
void nimble_port_freertos_init(TaskFunction_t host_fn);
void nimble_port_freertos_deinit(void);

#endif
