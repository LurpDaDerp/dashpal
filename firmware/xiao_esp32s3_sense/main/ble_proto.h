/* DashPal BLE protocol v1 codec (docs/BLE_PROTOCOL.md section 3): the frames on the TX (dashcam ->
 * phone) and RX (phone -> dashcam) characteristics and the INFO value.  Pure C99, no ESP-IDF:
 * tests/test_ble_proto.py runs it on the host against tests/ble_vectors.json.
 *
 * Table-driven: every frame type is a list of little-endian fields after [type][ver].  Values travel
 * as int64_t in field order (the reserved bytes are not fields: written 0, skipped on read).  A
 * receiver accepts a frame at least as long as its type's v1 length and ignores trailing bytes. */
#ifndef BLE_PROTO_H
#define BLE_PROTO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BLE_PROTO_VERSION 1      /* the frame version byte (byte 1 of every frame inside the seal) */
#define BLE_FRAME_MAX 20         /* a sender never sends more */
#define BLE_MAX_FIELDS 8         /* fields of the longest frame (EVENT) */
#define BLE_INFO_LEN 14          /* the INFO layout's first 14 bytes (ble_info_pack) */
#define BLE_INFO_VERSION 1

/* The link v2 (docs/BLE_PROTOCOL.md sections 2.2 and 3.3): pairing and sessions on the AUTH characteristic, every frame
 * sealed.  INFO proto_min = proto_max = BLE_LINK_VERSION; the frames inside the seal keep version 1. */
#define BLE_LINK_VERSION 2
#define BLE_INFO_LEN_V2 30       /* INFO: the 14 bytes + Nc (16), the reader's link nonce */
#define BLE_SEALED_MIN 22        /* [ctr u32][ciphertext of a frame of 2 or more bytes][tag 16] */
#define BLE_SEALED_MAX 40        /* a sealed 20-byte frame */
#define BLE_SEAL_MIN_MTU 43      /* a 40-byte notification needs an ATT MTU of 43 */
/* ADD_PHONE (phone -> dashcam, only sealed from an authenticated link): [0x88][1][code 16] opens the pairing window for
 * 120 s and arms the one-time code for it.  Handled by ble_link_on_rx before the table codec (which does not know it). */
#define BLE_RX_ADD_PHONE 0x88
#define BLE_ADD_PHONE_LEN 18

/* AUTH (docs/BLE_PROTOCOL.md section 2.2).  Writes: [type][2][...]; the read value is one record. */
#define BLE_AUTH_VERSION 2
enum { BLE_AUTH_PAIR_REQ = 0x10, BLE_AUTH_PAIR_FIN = 0x11, BLE_AUTH_PAIR_OPEN = 0x12, BLE_AUTH_SESSION_REQ = 0x20,
       BLE_AUTH_SESSION_FIN = 0x21 };
enum { BLE_AUTH_REC_PENDING = 0x00, BLE_AUTH_REC_PAIR_RESP = 0x90, BLE_AUTH_REC_SESSION_RESP = 0xA0, BLE_AUTH_REC_RESULT = 0xE0 };
#define BLE_AUTH_PAIR_REQ_LEN 98
#define BLE_AUTH_PAIR_OPEN_LEN 82
#define BLE_AUTH_PAIR_FIN_LEN 18
#define BLE_AUTH_SESSION_REQ_LEN 26
#define BLE_AUTH_SESSION_FIN_LEN 18
#define BLE_AUTH_PAIR_RESP_LEN 66
#define BLE_AUTH_SESSION_RESP_LEN 34
#define BLE_AUTH_RESULT_LEN 3
/* RESULT codes (the read value [0xE0][2][code]; never an ATT status) */
enum {
    BLE_AUTH_R_OK = 0x00,
    BLE_AUTH_R_NOT_NOW = 0x01,        /* not allowed now: window closed, wrong state, a condemned link */
    BLE_AUTH_R_UNKNOWN_PHONE = 0x02,  /* no record matches */
    BLE_AUTH_R_BUSY = 0x03,           /* another link holds the setup claim */
    BLE_AUTH_R_WRONG_PROOF = 0x04,    /* SESSION_FIN or PAIR_FIN proof wrong */
    BLE_AUTH_R_WRONG_CODE = 0x05,     /* the PAIR_REQ tag matches no armed code */
    BLE_AUTH_R_UNKEYED = 0x06,        /* the board has no pairing code */
    BLE_AUTH_R_ID_IN_USE = 0x07,      /* id_p zero or already stored */
    BLE_AUTH_R_STORE_FAILED = 0x08,   /* the records could not be persisted */
    BLE_AUTH_R_MTU = 0x09,            /* link MTU below BLE_SEAL_MIN_MTU */
    BLE_AUTH_R_BAD_KEY = 0x0A,        /* PAIR_OPEN: the phone's key refused (a low-order point, an all-zero shared secret) */
    BLE_AUTH_R_EXPIRED = 0x0B,        /* SETUP_RESULT: the setup hold ran out with the phone connected */
};

/* GATT UUIDs: d5a1xxxx-7b3e-4c8a-9f21-0c6e5a7d2b10 (docs/BLE_PROTOCOL.md section 2).  The 16 bytes in
 * the little-endian order NimBLE's BLE_UUID128_INIT takes (the big-endian text reversed), xxxx = hi lo. */
#define BLE_UUID_SVC 0x0001        /* the DashPal service: advertised while the pairing window is closed */
#define BLE_UUID_PAIRING 0x00f0    /* pairing service "new" (no characteristics): window open, no phone paired, nobody setting up */
#define BLE_UUID_PAIRING_SETUP 0x00f1   /* pairing service "setup": a setup claim or setup hold is live */
#define BLE_UUID_PAIRING_OPEN 0x00f2    /* pairing service "open": window open, phones paired, nobody setting up */
#define BLE_UUID_INFO 0x0002
#define BLE_UUID_IDENTIFY 0x0003
#define BLE_UUID_TX 0x0004
#define BLE_UUID_RX 0x0005
#define BLE_UUID_AUTH 0x0006       /* the pairing and session handshakes */
#define BLE_UUID_VIEW 0x0007       /* the aiming stream (notify only), the last characteristic */
#define BLE_DASHPAL_UUID_BYTES(short_id)                                                                       \
    0x10, 0x2b, 0x7d, 0x5a, 0x6e, 0x0c, 0x21, 0x9f, 0x8a, 0x4c, 0x3e, 0x7b, (uint8_t)((short_id) & 0xff), \
        (uint8_t)((short_id) >> 8), 0xa1, 0xd5
/* the same bytes into out (host tests) */
void ble_uuid128_le(uint16_t short_id, uint8_t out[16]);

/* frame types: dashcam -> phone (TX) below 0x80, phone -> dashcam (RX) from 0x80 */
enum {
    BLE_HELLO = 0x01,
    BLE_STATUS = 0x02,
    BLE_EVENT = 0x03,
    BLE_ALERT = 0x04,
    BLE_ALERT_STOP = 0x05,
    BLE_ALERT_FALLBACK = 0x06,
    BLE_TIME_ECHO = 0x07,
    BLE_PAIRED = 0x08,
    /* 0x09 stays unused */
    BLE_AIM = 0x0A,
    BLE_VIEW_STATE = 0x0B,
    BLE_SETUP_RESULT = 0x0C,
    BLE_STATE = 0x81,
    BLE_ACK = 0x82,
    BLE_ALERT_ACK = 0x83,
    BLE_TIME_PING = 0x84,
    BLE_RESUME = 0x85,
    BLE_COMMAND = 0x86,
};

/* field indexes: the value order of ble_pack / ble_unpack (BF_<frame>_<field>) */
enum { BF_HELLO_BOOT_ID, BF_HELLO_NEXT_SEQ, BF_HELLO_OLDEST_SEQ, BF_HELLO_UPTIME_MS };
enum { BF_STATUS_UPTIME_MS, BF_STATUS_STATE, BF_STATUS_FLAGS, BF_STATUS_FPS_X10, BF_STATUS_TEMP_C, BF_STATUS_BOND_COUNT };
enum { BF_EVENT_SEQ, BF_EVENT_T_MS, BF_EVENT_DUR_DS, BF_EVENT_EV, BF_EVENT_TIER_AUD, BF_EVENT_DETAIL, BF_EVENT_VALUE_X10 };
enum { BF_ALERT_ID, BF_ALERT_SOUND, BF_ALERT_TIER, BF_ALERT_LEVEL, BF_ALERT_MODE, BF_ALERT_ROUTE, BF_ALERT_UPTIME_MS };
enum { BF_STOP_ALERT_ID, BF_STOP_REASON };
enum { BF_FALLBACK_ALERT_ID, BF_FALLBACK_CAUSE };
enum { BF_ECHO_REQ_ID, BF_ECHO_UPTIME_MS };
enum { BF_PAIRED_BOND_COUNT };
enum { BF_AIM_SEQ, BF_AIM_SCORE, BF_AIM_HINT, BF_AIM_FLAGS, BF_AIM_IOD, BF_AIM_YAW, BF_AIM_PITCH };
enum { BF_VIEW_STATE_ON, BF_VIEW_STATE_REASON, BF_VIEW_STATE_LEFT_S };
enum { BF_SETUP_RESULT_OP, BF_SETUP_RESULT_CODE, BF_SETUP_RESULT_BOND_COUNT };
enum { BF_STATE_FLAGS, BF_STATE_TTL_DS, BF_STATE_SPEED_CMS, BF_STATE_LOCAL_MIN, BF_STATE_BOOT_ID, BF_STATE_ACK_SEQ };
enum { BF_ACK_BOOT_ID, BF_ACK_ACK_SEQ };
enum { BF_ALERT_ACK_ID, BF_ALERT_ACK_OUTCOME };
enum { BF_PING_REQ_ID, BF_PING_EPOCH_MS };
enum { BF_RESUME_BOOT_ID, BF_RESUME_NEXT_SEQ };
enum { BF_COMMAND_OP, BF_COMMAND_ARG };

/* direction of a received frame */
enum { BLE_DIR_TX = 0,   /* dashcam -> phone: what the phone receives */
       BLE_DIR_RX = 1 }; /* phone -> dashcam: what the dashcam receives */

/* ble_unpack / ble_info_unpack results, in the receiver's check order */
enum { BLE_OK = 0, BLE_E_SHORT = -1, BLE_E_TYPE = -2, BLE_E_VERSION = -3 };

/* The v1 length of a frame type (0 = unknown type), its direction (-1 unknown), its name ("HELLO" ...,
 * NULL unknown), its field count and names (the reserved bytes are not counted). */
int ble_frame_len(int type);
int ble_frame_dir(int type);
const char *ble_type_name(int type);
int ble_field_count(int type);
const char *ble_field_name(int type, int i);

/* Encode: [type][1] + the fields of vals (field order; each written as its low bytes, two's
 * complement for the signed ones).  Returns the length (<= BLE_FRAME_MAX), 0 for an unknown type. */
int ble_pack(int type, const int64_t *vals, uint8_t out[BLE_FRAME_MAX]);

/* Decode a frame received in direction dir: BLE_OK with *type and the field values (unsigned fields
 * zero-extended, signed ones sign-extended), or BLE_E_SHORT / BLE_E_TYPE / BLE_E_VERSION, checked in
 * this order: length < 2 -> short; type unknown for dir -> type; version != 1 -> version; length <
 * the type's v1 length -> short.  Trailing bytes are ignored.  Never reads past len. */
int ble_unpack(const uint8_t *buf, size_t len, int dir, int *type, int64_t vals[BLE_MAX_FIELDS]);

/* INFO (read): 14 bytes */
typedef struct {
    uint8_t ver, proto_min, proto_max, fw_major, fw_minor;
    uint8_t mac[6];          /* identity address, most significant byte first */
    uint8_t peer_bonded, bond_count, flags;
} ble_info_t;

#define BLE_INFO_FLAG_PAIRING_OPEN 0x01
#define BLE_INFO_FLAG_SETUP_BUSY 0x02    /* another link (not the reader's) holds the setup claim */
#define BLE_INFO_FLAG_KEYED 0x04         /* the board has a pairing code (eFuse) */

/* the first 14 bytes of INFO (the link v2 appends its 16-byte Nc: ble_auth_info) */
void ble_info_pack(const ble_info_t *info, uint8_t out[BLE_INFO_LEN]);
/* BLE_OK, BLE_E_SHORT (fewer than 14 bytes) or BLE_E_VERSION (ver != 1); trailing bytes ignored */
int ble_info_unpack(const uint8_t *buf, size_t len, ble_info_t *info);

#ifdef __cplusplus
}
#endif
#endif
