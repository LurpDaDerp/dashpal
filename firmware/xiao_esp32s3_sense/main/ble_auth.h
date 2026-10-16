/* DashPal link v2 authentication (docs/BLE_PROTOCOL.md sections 2.2 and 3.3): the board's pairing code, the paired phones'
 * records, the AUTH characteristic's handshakes (pairing bound to the code and a fresh dashcam nonce, X25519, HKDF; a
 * session proving the pairing key on every connection, also again on a link already up), and the sealed frames
 * (AES-128-GCM under per-connection keys, a counter per direction, a 64-frame replay window).
 *
 * Pure C99 over ble_crypto.h and ble_link.h (no ESP-IDF): time is passed in, nothing blocks, no lock is taken - the device
 * glue (ble_gatt.c) calls everything here under the same mutex as the link core, except ble_auth_compute (the worker's
 * X25519, outside the lock) and ble_auth_make_pair.  Side effects go out through the config callbacks, called with that
 * lock held: they must only copy, post or set flags (save writes NVS: rare, once per pairing or forget).
 * tests/test_ble_auth.py drives it on the host; firmware/host/ble_sim.c wraps it for the cross-repository test. */
#ifndef BLE_AUTH_H
#define BLE_AUTH_H

#include <stddef.h>
#include <stdint.h>

#include "ble_crypto.h"
#include "ble_link.h"
#include "ble_proto.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BLE_AUTH_MAX_PHONES 4
#define BLE_AUTH_SEAL_FAIL_MAX 32       /* bad seals + failed re-handshake FINs + failed PAIR_REQ tags on an up link, per session */
#define BLE_AUTH_RECORD_VERSION 1
#define BLE_AUTH_BLOB_MAX (1 + 1 + 4 + BLE_AUTH_MAX_PHONES * 44 + 4)   /* 186 */
#define BLE_AUTH_LABEL_LEN 24           /* the eFuse BLOCK_USR_DATA bytes written: "DPK1", S (16), CRC-32 LE */
#define BLE_AUTH_CODE_TEXT_LEN 35       /* "XXXX-XXXX-XXXX-XXXX-XXXX-XXXX-XXXX" + NUL */

/* the kinds of pairing code (their check bytes differ: a code text is exactly one kind) */
enum { BLE_AUTH_KIND_LABEL = 0, BLE_AUTH_KIND_ONCE = 1 };

/* per-link states (ble_auth_link_state; -1: no such link) */
enum { BLE_AUTH_ST_NONE = 0, BLE_AUTH_ST_PAIR_COMPUTING, BLE_AUTH_ST_PAIR_WAIT_FIN, BLE_AUTH_ST_SESSION_WAIT, BLE_AUTH_ST_UP,
       BLE_AUTH_ST_UP_REKEY };

/* ble_auth_seal / ble_auth_open results */
enum { BLE_AUTH_E_BAD = -1, BLE_AUTH_E_REPLAY = -2, BLE_AUTH_E_NOT_UP = -3, BLE_AUTH_E_SPENT = -4 };

/* notify events: a session came up / was re-keyed / was dropped (a PAIR_REQ on an up link), a pairing was stored (id) */
enum { BLE_AUTH_EV_UP = 1, BLE_AUTH_EV_REKEY, BLE_AUTH_EV_DROPPED, BLE_AUTH_EV_PAIRED };

/* A pairing computation (the X25519 and the key derivation), handed to the worker: inputs captured when the PAIR_REQ was
 * accepted (the Nc its tag was checked against, before the redraw; the code that matched), results filled by
 * ble_auth_compute.  Copied by value; wiped after use. */
typedef struct {
    uint16_t conn;
    uint32_t gen;                 /* the link's generation: a result for an older request is discarded */
    uint8_t mac[6], nc[16], code[16];
    uint8_t req[BLE_AUTH_PAIR_REQ_LEN];
    uint8_t have_pair;            /* b, B: the precomputed key pair (else computed in the job) */
    uint8_t b[32], B[32];
    int8_t ok;                    /* 1 done, -1 the phone's key refused (an all-zero shared secret), -2 our own failure */
    uint8_t nd[16], proof_d[16], proof_p[16], k_pair[32];
} ble_auth_job_t;

typedef struct {
    bc_rand_fn rand;              /* esp_fill_random on the device (Bluetooth running), a seeded generator on the host */
    void *rand_user;
    /* persist the records blob (ble_auth_serialize's bytes): 0 = stored.  NULL: nothing is persisted. */
    int (*save)(void *user, const uint8_t *blob, size_t n);
    /* hand a pairing computation to the worker (it calls ble_auth_compute, then ble_auth_install under the lock): 0 =
     * queued.  NULL: computed and installed at once (the host simulator). */
    int (*post_job)(void *user, const ble_auth_job_t *job);
    /* what happened on a link (BLE_AUTH_EV_*); id: the phone's id for PAIRED and UP, else NULL.  May be NULL. */
    void (*notify)(void *user, int what, uint16_t conn, const uint8_t *id);
    void *user;
    uint8_t mac[6];               /* the identity address, most significant byte first (INFO mac) */
    uint8_t fw_major, fw_minor;
} ble_auth_config_t;

typedef struct {
    uint32_t auth_ok, auth_fail, pair_ok, seal_fail, rx_replay, rekey_ok;
} ble_auth_stats_t;

typedef struct ble_auth ble_auth_t;   /* the state: caller memory (PSRAM on the device) */

size_t ble_auth_sizeof(void);
/* L: the link core this drives (claims, deadlines, authorization, the window's one-time code, the phone count) */
void ble_auth_init(ble_auth_t *A, const ble_auth_config_t *cfg, ble_link_t *L);
/* the identity address (INFO mac, and every derivation's mac), when it is known only after init (NimBLE's sync) */
void ble_auth_set_mac(ble_auth_t *A, const uint8_t mac[6]);
/* The board's pairing code S (16 bytes; NULL: unkeyed, no pairing possible).  Wipe the caller's copy after. */
void ble_auth_set_code(ble_auth_t *A, const uint8_t *S);
int ble_auth_keyed(const ble_auth_t *A);
/* 1 and S = the code when blk (the eFuse block's first 24 bytes) holds a valid label ("DPK1", S, CRC-32 LE of bytes
 * 0-19), else 0 (blank or damaged: unkeyed) */
int ble_auth_label_parse(const uint8_t blk[BLE_AUTH_LABEL_LEN], uint8_t S[16]);
void ble_auth_label_build(const uint8_t S[16], uint8_t blk[BLE_AUTH_LABEL_LEN]);

/* Records: load the persisted blob (0, or -1 when unreadable: zero records; the caller logs it), serialize (its length) */
int ble_auth_load(ble_auth_t *A, const uint8_t *blob, size_t n);
size_t ble_auth_serialize(const ble_auth_t *A, uint8_t *out, size_t cap);
int ble_auth_count(const ble_auth_t *A);
/* the id of record i (0..count-1), for the console and the simulator: 0, or -1 */
int ble_auth_record_id(const ble_auth_t *A, int i, uint8_t id[8]);

/* --- links (call beside ble_link_on_connect / ble_link_on_disconnect) --- */
void ble_auth_on_connect(ble_auth_t *A, uint32_t now, uint16_t conn);   /* draws the link's Nc */
void ble_auth_on_disconnect(ble_auth_t *A, uint16_t conn);              /* wipes every secret of the link */
/* INFO for conn (30 bytes: proto 2, fw, mac, peer_bonded 0, phones, flags window / another link's claim / keyed, Nc) */
void ble_auth_info(const ble_auth_t *A, uint32_t now, uint16_t conn, uint8_t out[BLE_INFO_LEN_V2]);

/* An AUTH write: 0 (well-formed: its verdict becomes the link's read value) or 0x80 (wrong length, type or version:
 * nothing changes).  Never any other status.  mtu: the link's ATT MTU (BLE_AUTH_R_MTU below BLE_SEAL_MIN_MTU). */
int ble_auth_write(ble_auth_t *A, uint32_t now, uint16_t conn, uint16_t mtu, const uint8_t *buf, size_t len);
/* The AUTH read value: the record of the link's last well-formed write ([0x00] while a pairing computes, or none yet) */
size_t ble_auth_read(const ble_auth_t *A, uint16_t conn, uint8_t *out, size_t cap);

/* The worker (device) - outside the lock: ble_auth_compute(job); then, under it, ble_auth_install(job).  Then, if
 * ble_auth_wants_pair: ble_auth_make_pair outside the lock and ble_auth_give_pair under it (the window's next key pair, so a
 * PAIR_REQ needs one scalar multiplication only). */
void ble_auth_compute(const ble_auth_t *A, ble_auth_job_t *job);
void ble_auth_install(ble_auth_t *A, uint32_t now, ble_auth_job_t *job);
int ble_auth_wants_pair(const ble_auth_t *A, uint32_t now);
int ble_auth_make_pair(const ble_auth_t *A, uint8_t b[32], uint8_t B[32]);
void ble_auth_give_pair(ble_auth_t *A, const uint8_t b[32], const uint8_t B[32]);

/* --- frames --- */
/* Seal a frame (2-20 bytes) for conn: the sealed length (n + 20), BLE_AUTH_E_NOT_UP (not authenticated: send nothing) or
 * BLE_AUTH_E_SPENT (its counter ran out: the link is being terminated).  Every call uses a new counter. */
int ble_auth_seal(ble_auth_t *A, uint32_t now, uint16_t conn, const uint8_t *in, size_t n, uint8_t *out, size_t cap);
/* Open an RX write: the frame's length (into out), BLE_AUTH_E_BAD (dropped and counted; the 32nd in a session ends the
 * link), BLE_AUTH_E_REPLAY (dropped, counted, link kept) or BLE_AUTH_E_NOT_UP (not authenticated: the caller hands it to
 * ble_link_on_rx with length 0 so it is counted as unauthorized). */
int ble_auth_open(ble_auth_t *A, uint32_t now, uint16_t conn, const uint8_t *buf, size_t n, uint8_t *out, size_t cap);

/* --- forgetting --- */
/* COMMAND 4: delete the record of conn's phone, persist, disconnect it (BLE_TERM_FORGET).  0, or -1 (not authenticated) */
int ble_auth_forget(ble_auth_t *A, uint32_t now, uint16_t conn);
/* every record deleted (persisted as empty), every link disconnected (BLE_TERM_FORGET) */
void ble_auth_forget_all(ble_auth_t *A, uint32_t now);

void ble_auth_stats(const ble_auth_t *A, ble_auth_stats_t *s);
int ble_auth_link_state(const ble_auth_t *A, uint16_t conn);
const char *ble_auth_state_name(int state);
/* tests only: set conn's next send counter */
void ble_auth_debug_set_tx_ctr(ble_auth_t *A, uint16_t conn, uint32_t ctr);

/* --- the code, its text and its link (docs/BLE_PROTOCOL.md section 2, "Pairing code") --- */
/* SHA-256("DashPal code v1" || S)[0] (label) or SHA-256("DashPal once v1" || S)[0] (one-time) */
uint8_t ble_auth_check_byte(const uint8_t S[16], int kind);
/* the 28 Crockford base32 characters of S || check, in 7 groups of 4 joined by '-' (dashes 0: no dashes, 28 + NUL) */
void ble_auth_code_text(const uint8_t S[16], int kind, int dashes, char out[BLE_AUTH_CODE_TEXT_LEN]);
/* parse a typed or scanned code (case-insensitive; spaces and '-' ignored; I and L read as 1, O as 0; U refused):
 * its kind with S filled, or -1 (not 28 characters, a bad character, non-zero padding, a check byte of neither kind) */
int ble_auth_code_parse(const char *text, uint8_t S[16]);
/* https://<domain>/dashpal#d=<12 hex mac>&k=<28 characters>: its length, or -1 when cap is too small */
int ble_auth_link_text(const char *domain, const uint8_t mac[6], const uint8_t S[16], int kind, char *out, size_t cap);

/* --- the derivations (pure; ble_auth.c's own and the vectors') --- */
/* tag = HMAC(code, "DPv2 pair-req" || mac || nc || req[2..82])[0..16] */
void ble_auth_pair_tag(const uint8_t code[16], const uint8_t mac[6], const uint8_t nc[16], const uint8_t *req, uint8_t tag[16]);
/* prev_proof = HMAC(k_pair, "DPv2 replace" || mac || nc || id_p)[0..16] */
void ble_auth_prev_proof(const uint8_t k_pair[32], const uint8_t mac[6], const uint8_t nc[16], const uint8_t id_p[8], uint8_t out[16]);
/* the dashcam's side of a pairing, with its key pair (b, B = X25519(b, 9)): Z = X25519(b, A), T_pair, K_pair, k_conf,
 * proof_d, proof_p.  0, -1 (the phone's key refused: an all-zero Z) or -2 (an internal error) */
int ble_auth_pair_keys(const uint8_t code[16], const uint8_t mac[6], const uint8_t nc[16], const uint8_t *req, const uint8_t b[32],
                       const uint8_t B[32], const uint8_t nd[16], uint8_t Z[32], uint8_t t_pair[32], uint8_t k_pair[32], uint8_t k_conf[32],
                       uint8_t proof_d[16], uint8_t proof_p[16]);
/* bid = HMAC(k_pair, "DPv2 id" || mac || nc)[0..8] */
void ble_auth_bid(const uint8_t k_pair[32], const uint8_t mac[6], const uint8_t nc[16], uint8_t bid[8]);
/* a session's T_s, k_dp, k_pd, k_conf, proof_d, proof_p */
void ble_auth_session_keys(const uint8_t k_pair[32], const uint8_t mac[6], const uint8_t id_p[8], const uint8_t np[16], const uint8_t nd[16],
                           uint8_t t_s[32], uint8_t k_dp[16], uint8_t k_pd[16], uint8_t k_conf[16], uint8_t proof_d[16], uint8_t proof_p[16]);
/* dir 0x01 dashcam -> phone, 0x02 phone -> dashcam: [ctr u32 LE][GCM(frame)][tag]; seal returns n + 20 (0 on an error),
 * open the frame length or -1 */
int ble_auth_seal_raw(const uint8_t key[16], uint8_t dir, uint32_t ctr, const uint8_t *in, size_t n, uint8_t *out);
int ble_auth_open_raw(const uint8_t key[16], uint8_t dir, const uint8_t *buf, size_t n, uint8_t *out, uint32_t *ctr);

#ifdef __cplusplus
}
#endif
#endif
