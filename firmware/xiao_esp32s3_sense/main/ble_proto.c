/* DashPal BLE protocol v1 codec (ble_proto.h, docs/BLE_PROTOCOL.md section 3). */
#include "ble_proto.h"

#include <string.h>

enum { F_U8 = 1, F_I8, F_U16, F_I16, F_U32, F_U64, F_RSV };

typedef struct {
    const char *name;   /* NULL for a reserved byte */
    uint8_t kind;
} field_t;

typedef struct {
    int type;
    const char *name;
    const field_t *fields;
    uint8_t n;          /* entries of fields, the reserved bytes included */
    uint8_t n_opt;      /* trailing entries a receiver may miss (a field added later: read as 0 when absent) */
} frame_t;

#define N(a) ((uint8_t)(sizeof(a) / sizeof(a[0])))

static const field_t F_HELLO[] = {{"boot_id", F_U32}, {"next_seq", F_U32}, {"oldest_seq", F_U32}, {"uptime_ms", F_U32}};
static const field_t F_STATUS[] = {{"uptime_ms", F_U32}, {"state", F_U8}, {"flags", F_U8}, {"fps_x10", F_U8}, {"temp_c", F_I8},
                                   {"bond_count", F_U8}, {"aim_level", F_U8}};
static const field_t F_EVENT[] = {{"seq", F_U32}, {"t_ms", F_U32}, {"dur_ds", F_U16}, {"ev", F_U8}, {"tier_aud", F_U8},
                                  {"detail", F_U8}, {"value_x10", F_I16}, {NULL, F_RSV}};
static const field_t F_ALERT[] = {{"alert_id", F_U16}, {"sound", F_U8}, {"tier", F_U8}, {"level", F_U8}, {"mode", F_U8},
                                  {"route", F_U8}, {NULL, F_RSV}, {"uptime_ms", F_U32}};
static const field_t F_ALERT_STOP[] = {{"alert_id", F_U16}, {"reason", F_U8}};
static const field_t F_ALERT_FALLBACK[] = {{"alert_id", F_U16}, {"cause", F_U8}};
static const field_t F_TIME_ECHO[] = {{"req_id", F_U16}, {"uptime_ms", F_U32}};
static const field_t F_PAIRED[] = {{"bond_count", F_U8}};
static const field_t F_AIM[] = {{"seq", F_U8}, {"score", F_U8}, {"hint", F_U8}, {"flags", F_U8}, {"iod", F_U8}, {"yaw", F_I8}, {"pitch", F_I8}};
static const field_t F_VIEW_STATE[] = {{"on", F_U8}, {"reason", F_U8}, {"left_s", F_U16}};
static const field_t F_SETUP_RESULT[] = {{"op", F_U8}, {"code", F_U8}, {"bond_count", F_U8}};
static const field_t F_STATE[] = {{"flags", F_U8}, {"ttl_ds", F_U8}, {"speed_cms", F_U16}, {"local_min", F_U16}, {"boot_id", F_U32},
                                  {"ack_seq", F_U32}};
static const field_t F_ACK[] = {{"boot_id", F_U32}, {"ack_seq", F_U32}};
static const field_t F_ALERT_ACK[] = {{"alert_id", F_U16}, {"outcome", F_U8}};
static const field_t F_TIME_PING[] = {{"req_id", F_U16}, {"epoch_ms", F_U64}};
static const field_t F_RESUME[] = {{"boot_id", F_U32}, {"next_seq", F_U32}};
static const field_t F_COMMAND[] = {{"op", F_U8}, {"arg", F_U8}};

static const frame_t FRAMES[] = {
    {BLE_HELLO, "HELLO", F_HELLO, N(F_HELLO), 0},
    {BLE_STATUS, "STATUS", F_STATUS, N(F_STATUS), 1},   /* aim_level: absent from firmware before 4.0 */
    {BLE_EVENT, "EVENT", F_EVENT, N(F_EVENT), 0},
    {BLE_ALERT, "ALERT", F_ALERT, N(F_ALERT), 0},
    {BLE_ALERT_STOP, "ALERT_STOP", F_ALERT_STOP, N(F_ALERT_STOP), 0},
    {BLE_ALERT_FALLBACK, "ALERT_FALLBACK", F_ALERT_FALLBACK, N(F_ALERT_FALLBACK), 0},
    {BLE_TIME_ECHO, "TIME_ECHO", F_TIME_ECHO, N(F_TIME_ECHO), 0},
    {BLE_PAIRED, "PAIRED", F_PAIRED, N(F_PAIRED), 0},
    {BLE_AIM, "AIM", F_AIM, N(F_AIM), 0},
    {BLE_VIEW_STATE, "VIEW_STATE", F_VIEW_STATE, N(F_VIEW_STATE), 0},
    {BLE_SETUP_RESULT, "SETUP_RESULT", F_SETUP_RESULT, N(F_SETUP_RESULT), 0},
    {BLE_STATE, "STATE", F_STATE, N(F_STATE), 0},
    {BLE_ACK, "ACK", F_ACK, N(F_ACK), 0},
    {BLE_ALERT_ACK, "ALERT_ACK", F_ALERT_ACK, N(F_ALERT_ACK), 0},
    {BLE_TIME_PING, "TIME_PING", F_TIME_PING, N(F_TIME_PING), 0},
    {BLE_RESUME, "RESUME", F_RESUME, N(F_RESUME), 0},
    {BLE_COMMAND, "COMMAND", F_COMMAND, N(F_COMMAND), 0},
};

static int kind_size(int kind)
{
    switch (kind) {
    case F_U16: case F_I16: return 2;
    case F_U32: return 4;
    case F_U64: return 8;
    default: return 1;
    }
}

static const frame_t *frame_of(int type)
{
    for (size_t i = 0; i < sizeof FRAMES / sizeof FRAMES[0]; ++i)
        if (FRAMES[i].type == type) return &FRAMES[i];
    return NULL;
}

int ble_frame_len(int type)
{
    const frame_t *f = frame_of(type);
    if (!f) return 0;
    int len = 2;
    for (int i = 0; i < f->n; ++i) len += kind_size(f->fields[i].kind);
    return len;
}

int ble_frame_min_len(int type)
{
    const frame_t *f = frame_of(type);
    if (!f) return 0;
    int len = 2;
    for (int i = 0; i < f->n - f->n_opt; ++i) len += kind_size(f->fields[i].kind);
    return len;
}

int ble_frame_dir(int type)
{
    if (!frame_of(type)) return -1;
    return type >= 0x80 ? BLE_DIR_RX : BLE_DIR_TX;
}

const char *ble_type_name(int type)
{
    const frame_t *f = frame_of(type);
    return f ? f->name : NULL;
}

int ble_field_count(int type)
{
    const frame_t *f = frame_of(type);
    int n = 0;
    for (int i = 0; f && i < f->n; ++i) n += f->fields[i].kind != F_RSV;
    return n;
}

const char *ble_field_name(int type, int i)
{
    const frame_t *f = frame_of(type);
    for (int k = 0; f && k < f->n; ++k) {
        if (f->fields[k].kind == F_RSV) continue;
        if (i-- == 0) return f->fields[k].name;
    }
    return NULL;
}

int ble_pack(int type, const int64_t *vals, uint8_t out[BLE_FRAME_MAX])
{
    const frame_t *f = frame_of(type);
    if (!f) return 0;
    int pos = 0, v = 0;
    out[pos++] = (uint8_t)type;
    out[pos++] = BLE_PROTO_VERSION;
    for (int i = 0; i < f->n; ++i) {
        const int size = kind_size(f->fields[i].kind);
        const uint64_t x = f->fields[i].kind == F_RSV ? 0u : (uint64_t)vals[v++];
        for (int b = 0; b < size; ++b) out[pos++] = (uint8_t)(x >> (8 * b));
    }
    return pos;
}

int ble_unpack(const uint8_t *buf, size_t len, int dir, int *type, int64_t vals[BLE_MAX_FIELDS])
{
    if (!buf || len < 2) return BLE_E_SHORT;
    const frame_t *f = frame_of(buf[0]);
    if (!f || ble_frame_dir(buf[0]) != dir) return BLE_E_TYPE;
    if (buf[1] != BLE_PROTO_VERSION) return BLE_E_VERSION;
    if (len < (size_t)ble_frame_min_len(buf[0])) return BLE_E_SHORT;
    size_t pos = 2;
    int v = 0;
    for (int i = 0; i < f->n; ++i) {
        const int kind = f->fields[i].kind, size = kind_size(kind);
        uint64_t x = 0;
        if (pos + (size_t)size <= len)   /* an optional trailing field the sender did not send reads as 0 */
            for (int b = 0; b < size; ++b) x |= (uint64_t)buf[pos + (size_t)b] << (8 * b);
        pos += (size_t)size;
        if (kind == F_RSV) continue;
        int64_t s;
        if (kind == F_I8) s = (int8_t)(uint8_t)x;
        else if (kind == F_I16) s = (int16_t)(uint16_t)x;
        else s = (int64_t)x;
        vals[v++] = s;
    }
    *type = buf[0];
    return BLE_OK;
}

void ble_uuid128_le(uint16_t short_id, uint8_t out[16])
{
    const uint8_t b[16] = {BLE_DASHPAL_UUID_BYTES(short_id)};
    memcpy(out, b, sizeof b);
}

void ble_info_pack(const ble_info_t *info, uint8_t out[BLE_INFO_LEN])
{
    out[0] = info->ver;
    out[1] = info->proto_min;
    out[2] = info->proto_max;
    out[3] = info->fw_major;
    out[4] = info->fw_minor;
    memcpy(out + 5, info->mac, 6);
    out[11] = info->peer_bonded;
    out[12] = info->bond_count;
    out[13] = info->flags;
}

int ble_info_unpack(const uint8_t *buf, size_t len, ble_info_t *info)
{
    if (!buf || len < BLE_INFO_LEN) return BLE_E_SHORT;
    if (buf[0] != BLE_INFO_VERSION) return BLE_E_VERSION;
    info->ver = buf[0];
    info->proto_min = buf[1];
    info->proto_max = buf[2];
    info->fw_major = buf[3];
    info->fw_minor = buf[4];
    memcpy(info->mac, buf + 5, 6);
    info->peer_bonded = buf[11];
    info->bond_count = buf[12];
    info->flags = buf[13];
    return BLE_OK;
}
