/* DashPal link v2 authentication (ble_auth.h, docs/BLE_PROTOCOL.md sections 2.2 and 3.3).  Pure C99. */
#include "ble_auth.h"

#include <string.h>

#define DIR_DP 0x01   /* dashcam -> phone */
#define DIR_PD 0x02   /* phone -> dashcam */

typedef struct {
    uint8_t id[8], k[32];
    uint32_t order;
} rec_t;

typedef struct {
    uint8_t used, state, keys;         /* keys: a session's keys are installed (UP / UP_REKEY) */
    uint16_t conn;
    uint8_t nc[16];
    uint32_t gen;
    uint8_t rd[BLE_AUTH_PAIR_RESP_LEN];
    uint8_t rd_len;
    /* pairing: the request's id, the proven prev_id, the derived key and the expected proof */
    uint8_t p_id[8], p_prev[8], p_prev_ok;
    uint8_t p_kpair[32], p_proof_p[16];
    /* the current session */
    uint8_t s_id[8], k_dp[16], k_pd[16];
    uint32_t tx_ctr;
    uint8_t rx_have;
    uint32_t rx_hi;
    uint64_t rx_map;                   /* bit d: counter rx_hi - d seen */
    uint32_t seal_fail_session;
    /* the pending session (SESSION_REQ accepted, FIN awaited) */
    uint8_t q_id[8], q_dp[16], q_pd[16], q_proof_p[16];
} alink_t;

struct ble_auth {
    ble_auth_config_t cfg;
    ble_link_t *L;
    uint8_t keyed;
    uint8_t S[16];
    rec_t rec[BLE_AUTH_MAX_PHONES];
    uint8_t n;
    uint32_t counter;                  /* the last record's order */
    alink_t links[BLE_LINK_MAX_LINKS];
    uint32_t gen_seq;
    uint8_t pre_ready, pre_b[32], pre_B[32];
    ble_auth_stats_t st;
};

/* ---- helpers ------------------------------------------------------------------------------------- */

typedef struct {
    uint8_t b[192];
    size_t n;
} cat_t;

static void cat(cat_t *c, const void *p, size_t n)
{
    if (c->n + n > sizeof c->b) return;   /* never: every input below is bounded (at most 159 bytes) */
    memcpy(c->b + c->n, p, n);
    c->n += n;
}

static void cat_str(cat_t *c, const char *s) { cat(c, s, strlen(s)); }

static int all_zero(const uint8_t *p, size_t n)
{
    uint8_t z = 0;
    for (size_t i = 0; i < n; ++i) z = (uint8_t)(z | p[i]);
    return z == 0;
}

static void put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static uint32_t get_u32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }

static void rnd(const ble_auth_t *A, uint8_t *out, size_t n) { A->cfg.rand(A->cfg.rand_user, out, n); }

static alink_t *find(ble_auth_t *A, uint16_t conn)
{
    for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i)
        if (A->links[i].used && A->links[i].conn == conn) return &A->links[i];
    return NULL;
}

static const alink_t *cfind(const ble_auth_t *A, uint16_t conn)
{
    for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i)
        if (A->links[i].used && A->links[i].conn == conn) return &A->links[i];
    return NULL;
}

static int find_rec(const ble_auth_t *A, const uint8_t id[8])
{
    for (int i = 0; i < A->n; ++i)
        if (!memcmp(A->rec[i].id, id, 8)) return i;
    return -1;
}

static void notify(ble_auth_t *A, int what, uint16_t conn, const uint8_t *id)
{
    if (A->cfg.notify) A->cfg.notify(A->cfg.user, what, conn, id);
}

static void result(alink_t *k, uint8_t code)
{
    k->rd[0] = BLE_AUTH_REC_RESULT;
    k->rd[1] = BLE_AUTH_VERSION;
    k->rd[2] = code;
    k->rd_len = BLE_AUTH_RESULT_LEN;
}

static void wipe_pairing(alink_t *k)
{
    bc_wipe(k->p_id, sizeof k->p_id);
    bc_wipe(k->p_prev, sizeof k->p_prev);
    k->p_prev_ok = 0;
    bc_wipe(k->p_kpair, sizeof k->p_kpair);
    bc_wipe(k->p_proof_p, sizeof k->p_proof_p);
}

static void wipe_pending(alink_t *k)
{
    bc_wipe(k->q_id, sizeof k->q_id);
    bc_wipe(k->q_dp, sizeof k->q_dp);
    bc_wipe(k->q_pd, sizeof k->q_pd);
    bc_wipe(k->q_proof_p, sizeof k->q_proof_p);
}

static void wipe_session(alink_t *k)
{
    bc_wipe(k->s_id, sizeof k->s_id);
    bc_wipe(k->k_dp, sizeof k->k_dp);
    bc_wipe(k->k_pd, sizeof k->k_pd);
    k->keys = 0;
    k->tx_ctr = 0;
    k->rx_have = 0;
    k->rx_hi = 0;
    k->rx_map = 0;
    k->seal_fail_session = 0;
}

static int save(ble_auth_t *A)
{
    if (!A->cfg.save) return 0;
    uint8_t blob[BLE_AUTH_BLOB_MAX];
    const size_t n = ble_auth_serialize(A, blob, sizeof blob);
    const int rc = A->cfg.save(A->cfg.user, blob, n);
    bc_wipe(blob, sizeof blob);
    return rc;
}

static void remove_rec(ble_auth_t *A, int i)
{
    for (int j = i; j + 1 < A->n; ++j) A->rec[j] = A->rec[j + 1];
    A->n--;
    bc_wipe(&A->rec[A->n], sizeof A->rec[A->n]);
}

/* one more bad seal, failed re-handshake FIN or failed PAIR_REQ tag on an up link: the 32nd ends it */
static void count_seal_fail(ble_auth_t *A, uint32_t now, alink_t *k)
{
    if (++k->seal_fail_session >= BLE_AUTH_SEAL_FAIL_MAX) ble_link_terminate(A->L, now, k->conn, BLE_TERM_SEAL);
}

/* ---- the code, its text and its link ---------------------------------------------------------------- */

static const char CROCKFORD[] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";

uint8_t ble_auth_check_byte(const uint8_t S[16], int kind)
{
    cat_t c = {{0}, 0};
    cat_str(&c, kind == BLE_AUTH_KIND_ONCE ? "DashPal once v1" : "DashPal code v1");
    cat(&c, S, 16);
    uint8_t h[32];
    bc_sha256(c.b, c.n, h);
    const uint8_t v = h[0];
    bc_wipe(&c, sizeof c);
    bc_wipe(h, sizeof h);
    return v;
}

void ble_auth_code_text(const uint8_t S[16], int kind, int dashes, char out[BLE_AUTH_CODE_TEXT_LEN])
{
    uint8_t raw[17];
    memcpy(raw, S, 16);
    raw[16] = ble_auth_check_byte(S, kind);
    uint32_t acc = 0;
    int bits = 0, o = 0, chars = 0;
    for (int i = 0; i < 17; ++i) {
        acc = (acc << 8) | raw[i];
        bits += 8;
        while (bits >= 5) {
            if (dashes && chars && chars % 4 == 0) out[o++] = '-';
            out[o++] = CROCKFORD[(acc >> (bits - 5)) & 31u];
            chars++;
            bits -= 5;
            acc &= (1u << bits) - 1u;
        }
    }
    if (dashes && chars % 4 == 0) out[o++] = '-';
    out[o++] = CROCKFORD[(acc << (5 - bits)) & 31u];   /* the last bit and 4 zero padding bits: 28 characters */
    out[o] = 0;
    bc_wipe(raw, sizeof raw);
}

int ble_auth_code_parse(const char *text, uint8_t S[16])
{
    uint8_t sym[28];
    int n = 0;
    for (const char *p = text; p && *p; ++p) {
        char ch = *p;
        if (ch == ' ' || ch == '-') continue;
        if (ch >= 'a' && ch <= 'z') ch = (char)(ch - 'a' + 'A');
        if (ch == 'I' || ch == 'L') ch = '1';
        if (ch == 'O') ch = '0';
        const char *f = ch ? strchr(CROCKFORD, ch) : NULL;
        if (!f || n >= 28) return -1;   /* U and anything else; more than 28 */
        sym[n++] = (uint8_t)(f - CROCKFORD);
    }
    if (n != 28) return -1;
    uint8_t raw[17];
    uint32_t acc = 0;
    int bits = 0, o = 0;
    for (int i = 0; i < 28; ++i) {
        acc = (acc << 5) | sym[i];
        bits += 5;
        if (bits >= 8 && o < 17) {
            raw[o++] = (uint8_t)(acc >> (bits - 8));
            bits -= 8;
            acc &= (1u << bits) - 1u;
        }
    }
    if (o != 17 || acc != 0) return -1;   /* the 4 padding bits must be zero */
    const uint8_t c = raw[16];
    int kind = -1;
    if (c == ble_auth_check_byte(raw, BLE_AUTH_KIND_LABEL)) kind = BLE_AUTH_KIND_LABEL;
    else if (c == ble_auth_check_byte(raw, BLE_AUTH_KIND_ONCE)) kind = BLE_AUTH_KIND_ONCE;
    if (kind >= 0) memcpy(S, raw, 16);
    bc_wipe(raw, sizeof raw);
    return kind;
}

int ble_auth_link_text(const char *domain, const uint8_t mac[6], const uint8_t S[16], int kind, char *out, size_t cap)
{
    char code[BLE_AUTH_CODE_TEXT_LEN];
    ble_auth_code_text(S, kind, 0, code);
    static const char HEX[] = "0123456789abcdef";
    const size_t dl = strlen(domain);
    const size_t need = 8 + dl + 11 + 12 + 3 + 28;   /* "https://" domain "/dashpal#d=" mac "&k=" code */
    if (cap < need + 1) {
        bc_wipe(code, sizeof code);
        return -1;
    }
    size_t o = 0;
    memcpy(out + o, "https://", 8), o += 8;
    memcpy(out + o, domain, dl), o += dl;
    memcpy(out + o, "/dashpal#d=", 11), o += 11;
    for (int i = 0; i < 6; ++i) {
        out[o++] = HEX[mac[i] >> 4];
        out[o++] = HEX[mac[i] & 15];
    }
    memcpy(out + o, "&k=", 3), o += 3;
    memcpy(out + o, code, 28), o += 28;
    out[o] = 0;
    bc_wipe(code, sizeof code);
    return (int)o;
}

int ble_auth_label_parse(const uint8_t blk[BLE_AUTH_LABEL_LEN], uint8_t S[16])
{
    if (memcmp(blk, "DPK1", 4) != 0) return 0;
    if (bc_crc32(blk, 20) != get_u32(blk + 20)) return 0;
    if (all_zero(blk + 4, 16)) return 0;
    memcpy(S, blk + 4, 16);
    return 1;
}

void ble_auth_label_build(const uint8_t S[16], uint8_t blk[BLE_AUTH_LABEL_LEN])
{
    memcpy(blk, "DPK1", 4);
    memcpy(blk + 4, S, 16);
    put_u32(blk + 20, bc_crc32(blk, 20));
}

/* ---- the derivations ------------------------------------------------------------------------------- */

static void hmac16(const uint8_t *key, size_t key_len, const cat_t *c, uint8_t out[16])
{
    uint8_t h[32];
    bc_hmac_sha256(key, key_len, c->b, c->n, h);
    memcpy(out, h, 16);
    bc_wipe(h, sizeof h);
}

void ble_auth_pair_tag(const uint8_t code[16], const uint8_t mac[6], const uint8_t nc[16], const uint8_t *req, uint8_t tag[16])
{
    cat_t c = {{0}, 0};
    cat_str(&c, "DPv2 pair-req");
    cat(&c, mac, 6);
    cat(&c, nc, 16);
    cat(&c, req + 2, 80);   /* id_p, prev_id, prev_proof, A, Np */
    hmac16(code, 16, &c, tag);
}

void ble_auth_prev_proof(const uint8_t k_pair[32], const uint8_t mac[6], const uint8_t nc[16], const uint8_t id_p[8], uint8_t out[16])
{
    cat_t c = {{0}, 0};
    cat_str(&c, "DPv2 replace");
    cat(&c, mac, 6);
    cat(&c, nc, 16);
    cat(&c, id_p, 8);
    hmac16(k_pair, 32, &c, out);
}

static void proofs(const uint8_t *k_conf, size_t kn, const uint8_t t[32], uint8_t proof_d[16], uint8_t proof_p[16])
{
    cat_t c = {{0}, 0};
    cat_str(&c, "DPv2 dashcam");
    cat(&c, t, 32);
    hmac16(k_conf, kn, &c, proof_d);
    c.n = 0;
    cat_str(&c, "DPv2 phone");
    cat(&c, t, 32);
    hmac16(k_conf, kn, &c, proof_p);
}

int ble_auth_pair_keys(const uint8_t code[16], const uint8_t mac[6], const uint8_t nc[16], const uint8_t *req, const uint8_t b[32],
                       const uint8_t B[32], const uint8_t nd[16], uint8_t Z[32], uint8_t t_pair[32], uint8_t k_pair[32], uint8_t k_conf[32],
                       uint8_t proof_d[16], uint8_t proof_p[16])
{
    const int zr = bc_x25519(Z, b, req + 34);
    if (zr) return zr == -1 ? -1 : -2;   /* -1: the phone's key refused (an all-zero Z); -2: our own failure */
    cat_t c = {{0}, 0};
    cat_str(&c, "DPv2 pair");
    cat(&c, mac, 6);
    cat(&c, nc, 16);
    cat(&c, req + 2, 80);
    cat(&c, B, 32);
    cat(&c, nd, 16);
    bc_sha256(c.b, c.n, t_pair);
    uint8_t okm[64];
    const int rc = bc_hkdf_sha256(code, 16, Z, 32, t_pair, 32, okm, sizeof okm);
    memcpy(k_pair, okm, 32);
    memcpy(k_conf, okm + 32, 32);
    bc_wipe(okm, sizeof okm);
    if (rc) return -2;
    proofs(k_conf, 32, t_pair, proof_d, proof_p);
    return 0;
}

void ble_auth_bid(const uint8_t k_pair[32], const uint8_t mac[6], const uint8_t nc[16], uint8_t bid[8])
{
    cat_t c = {{0}, 0};
    cat_str(&c, "DPv2 id");
    cat(&c, mac, 6);
    cat(&c, nc, 16);
    uint8_t h[32];
    bc_hmac_sha256(k_pair, 32, c.b, c.n, h);
    memcpy(bid, h, 8);
    bc_wipe(h, sizeof h);
}

void ble_auth_session_keys(const uint8_t k_pair[32], const uint8_t mac[6], const uint8_t id_p[8], const uint8_t np[16], const uint8_t nd[16],
                           uint8_t t_s[32], uint8_t k_dp[16], uint8_t k_pd[16], uint8_t k_conf[16], uint8_t proof_d[16], uint8_t proof_p[16])
{
    cat_t c = {{0}, 0};
    cat_str(&c, "DPv2 session");
    cat(&c, mac, 6);
    cat(&c, id_p, 8);
    cat(&c, np, 16);
    cat(&c, nd, 16);
    bc_sha256(c.b, c.n, t_s);
    uint8_t salt[32], okm[48];
    memcpy(salt, np, 16);
    memcpy(salt + 16, nd, 16);
    bc_hkdf_sha256(salt, sizeof salt, k_pair, 32, t_s, 32, okm, sizeof okm);
    memcpy(k_dp, okm, 16);
    memcpy(k_pd, okm + 16, 16);
    memcpy(k_conf, okm + 32, 16);
    bc_wipe(okm, sizeof okm);
    proofs(k_conf, 16, t_s, proof_d, proof_p);
}

static void nonce_of(uint8_t dir, uint32_t ctr, uint8_t nonce[12])
{
    memset(nonce, 0, 12);
    nonce[0] = dir;
    put_u32(nonce + 8, ctr);
}

int ble_auth_seal_raw(const uint8_t key[16], uint8_t dir, uint32_t ctr, const uint8_t *in, size_t n, uint8_t *out)
{
    uint8_t nonce[12];
    const uint8_t aad[2] = {BLE_AUTH_VERSION, dir};
    nonce_of(dir, ctr, nonce);
    put_u32(out, ctr);
    if (bc_gcm_seal(key, nonce, aad, sizeof aad, in, n, out + 4, out + 4 + n) != 0) return 0;
    return (int)(n + 20);
}

int ble_auth_open_raw(const uint8_t key[16], uint8_t dir, const uint8_t *buf, size_t n, uint8_t *out, uint32_t *ctr)
{
    if (n < BLE_SEALED_MIN) return -1;
    uint8_t nonce[12];
    const uint8_t aad[2] = {BLE_AUTH_VERSION, dir};
    const uint32_t c = get_u32(buf);
    nonce_of(dir, c, nonce);
    if (bc_gcm_open(key, nonce, aad, sizeof aad, buf + 4, n - 20, buf + n - 16, out) != 0) return -1;
    if (ctr) *ctr = c;
    return (int)(n - 20);
}

/* ---- set-up, records ------------------------------------------------------------------------------- */

size_t ble_auth_sizeof(void) { return sizeof(ble_auth_t); }

void ble_auth_init(ble_auth_t *A, const ble_auth_config_t *cfg, ble_link_t *L)
{
    memset(A, 0, sizeof *A);
    A->cfg = *cfg;
    A->L = L;
}

void ble_auth_set_mac(ble_auth_t *A, const uint8_t mac[6]) { memcpy(A->cfg.mac, mac, 6); }

void ble_auth_set_code(ble_auth_t *A, const uint8_t *S)
{
    bc_wipe(A->S, sizeof A->S);
    A->keyed = S && !all_zero(S, 16);
    if (A->keyed) memcpy(A->S, S, 16);
}

int ble_auth_keyed(const ble_auth_t *A) { return A->keyed; }
int ble_auth_count(const ble_auth_t *A) { return A->n; }

int ble_auth_record_id(const ble_auth_t *A, int i, uint8_t id[8])
{
    if (i < 0 || i >= A->n) return -1;
    memcpy(id, A->rec[i].id, 8);
    return 0;
}

size_t ble_auth_serialize(const ble_auth_t *A, uint8_t *out, size_t cap)
{
    const size_t n = 6u + 44u * A->n + 4u;
    if (cap < n) return 0;
    size_t o = 0;
    out[o++] = BLE_AUTH_RECORD_VERSION;
    out[o++] = A->n;
    put_u32(out + o, A->counter), o += 4;
    for (int i = 0; i < A->n; ++i) {
        memcpy(out + o, A->rec[i].id, 8), o += 8;
        memcpy(out + o, A->rec[i].k, 32), o += 32;
        put_u32(out + o, A->rec[i].order), o += 4;
    }
    put_u32(out + o, bc_crc32(out, o)), o += 4;
    return o;
}

int ble_auth_load(ble_auth_t *A, const uint8_t *blob, size_t n)
{
    bc_wipe(A->rec, sizeof A->rec);
    A->n = 0;
    A->counter = 0;
    if (!blob || n < 10 || blob[0] != BLE_AUTH_RECORD_VERSION || blob[1] > BLE_AUTH_MAX_PHONES) return -1;
    const size_t want = 6u + 44u * blob[1] + 4u;
    if (n != want || bc_crc32(blob, n - 4) != get_u32(blob + n - 4)) return -1;
    size_t o = 2;
    A->counter = get_u32(blob + o), o += 4;
    for (int i = 0; i < blob[1]; ++i) {
        memcpy(A->rec[i].id, blob + o, 8), o += 8;
        memcpy(A->rec[i].k, blob + o, 32), o += 32;
        A->rec[i].order = get_u32(blob + o), o += 4;
        if (all_zero(A->rec[i].id, 8) || find_rec(A, A->rec[i].id) >= 0) {   /* a zero or repeated id: unreadable */
            bc_wipe(A->rec, sizeof A->rec);
            A->n = 0;
            A->counter = 0;
            return -1;
        }
        A->n = (uint8_t)(i + 1);
    }
    return 0;
}

/* ---- links ------------------------------------------------------------------------------------------ */

void ble_auth_on_connect(ble_auth_t *A, uint32_t now, uint16_t conn)
{
    (void)now;
    alink_t *k = find(A, conn);
    for (int i = 0; i < BLE_LINK_MAX_LINKS && !k; ++i)
        if (!A->links[i].used) k = &A->links[i];
    if (!k) return;   /* no slot: the link core disconnects it (both slots taken) */
    bc_wipe(k, sizeof *k);
    k->used = 1;
    k->conn = conn;
    rnd(A, k->nc, sizeof k->nc);
}

void ble_auth_on_disconnect(ble_auth_t *A, uint16_t conn)
{
    alink_t *k = find(A, conn);
    if (k) bc_wipe(k, sizeof *k);
}

void ble_auth_info(const ble_auth_t *A, uint32_t now, uint16_t conn, uint8_t out[BLE_INFO_LEN_V2])
{
    ble_info_t info;
    memset(&info, 0, sizeof info);
    info.ver = BLE_INFO_VERSION;
    info.proto_min = info.proto_max = BLE_LINK_VERSION;
    info.fw_major = A->cfg.fw_major;
    info.fw_minor = A->cfg.fw_minor;
    memcpy(info.mac, A->cfg.mac, 6);
    info.peer_bonded = 0;
    info.bond_count = A->n;
    uint16_t holder = 0;
    const int busy = ble_link_claim_conn(A->L, now, &holder) && holder != conn;   /* another phone is setting up */
    info.flags = (uint8_t)((ble_link_window_open(A->L, now) ? BLE_INFO_FLAG_PAIRING_OPEN : 0) | (busy ? BLE_INFO_FLAG_SETUP_BUSY : 0) |
                           (A->keyed ? BLE_INFO_FLAG_KEYED : 0));
    ble_info_pack(&info, out);
    const alink_t *k = cfind(A, conn);
    if (k) memcpy(out + BLE_INFO_LEN, k->nc, 16);
    else memset(out + BLE_INFO_LEN, 0, 16);
}

size_t ble_auth_read(const ble_auth_t *A, uint16_t conn, uint8_t *out, size_t cap)
{
    const alink_t *k = cfind(A, conn);
    if (!cap) return 0;
    if (!k || !k->rd_len || k->state == BLE_AUTH_ST_PAIR_COMPUTING) {
        out[0] = BLE_AUTH_REC_PENDING;
        return 1;
    }
    const size_t n = k->rd_len < cap ? k->rd_len : cap;
    memcpy(out, k->rd, n);
    return n;
}

/* ---- pairing ---------------------------------------------------------------------------------------- */

static void pair_req(ble_auth_t *A, uint32_t now, alink_t *k, uint16_t mtu, const uint8_t *req)
{
    const uint8_t *id_p = req + 2, *prev = req + 10, *prev_proof = req + 18, *tag = req + 82;
    if (!A->keyed) { result(k, BLE_AUTH_R_UNKEYED); return; }                                       /* check 2 */
    if (mtu < BLE_SEAL_MIN_MTU) { result(k, BLE_AUTH_R_MTU); return; }                              /* check 3 */
    if (ble_link_condemned(A->L, k->conn) || k->state == BLE_AUTH_ST_PAIR_COMPUTING)          /* check 4 */
        { result(k, BLE_AUTH_R_NOT_NOW); return; }
    const int claim = ble_link_claim_check(A->L, now, k->conn);
    if (claim == BLE_ID_CLOSED) { result(k, BLE_AUTH_R_NOT_NOW); return; }                          /* check 5 */
    if (claim == BLE_ID_BUSY) { result(k, BLE_AUTH_R_BUSY); return; }                               /* check 6 */
    if (all_zero(id_p, 8) || find_rec(A, id_p) >= 0) { result(k, BLE_AUTH_R_ID_IN_USE); return; }   /* check 7: Nc kept */
    /* check 8: the tag under the window's one-time code or the label code, over this link's Nc - captured, then redrawn
     * whatever the outcome, so a request can be checked once only */
    ble_auth_job_t job;
    memset(&job, 0, sizeof job);
    memcpy(job.nc, k->nc, 16);
    rnd(A, k->nc, sizeof k->nc);
    uint8_t once[16], t1[16], t0[16];
    const int have_once = ble_link_once_code(A->L, now, once);
    if (!have_once) memset(once, 0, sizeof once);
    ble_auth_pair_tag(once, A->cfg.mac, job.nc, req, t1);
    ble_auth_pair_tag(A->S, A->cfg.mac, job.nc, req, t0);
    const int ok1 = have_once && bc_ct_eq(t1, tag, 16), ok0 = bc_ct_eq(t0, tag, 16);
    if (ok1) memcpy(job.code, once, 16);
    else if (ok0) memcpy(job.code, A->S, 16);
    bc_wipe(once, sizeof once);
    bc_wipe(t1, sizeof t1);
    bc_wipe(t0, sizeof t0);
    if (!ok1 && !ok0) {
        A->st.auth_fail++;
        result(k, BLE_AUTH_R_WRONG_CODE);
        if (k->keys) count_seal_fail(A, now, k);                          /* an up link keeps its session; it counts */
        else ble_link_condemn(A->L, now, k->conn, BLE_TERM_CODE);
        bc_wipe(&job, sizeof job);
        return;
    }
    /* prev_id is honoured only with a proof of that record's key over this Nc; otherwise this is a new phone */
    uint8_t prev_ok = 0;
    const int pr = all_zero(prev, 8) ? -1 : find_rec(A, prev);
    if (pr >= 0) {
        uint8_t want[16];
        ble_auth_prev_proof(A->rec[pr].k, A->cfg.mac, job.nc, id_p, want);
        prev_ok = (uint8_t)bc_ct_eq(want, prev_proof, 16);
        bc_wipe(want, sizeof want);
    }
    if (k->keys) {   /* a PAIR_REQ on an authenticated link: its session goes first */
        wipe_session(k);
        wipe_pending(k);
        k->state = BLE_AUTH_ST_NONE;
        ble_link_drop_session(A->L, now, k->conn);
        notify(A, BLE_AUTH_EV_DROPPED, k->conn, NULL);
    }
    ble_link_take_claim(A->L, now, k->conn);
    wipe_pending(k);
    wipe_pairing(k);
    memcpy(k->p_id, id_p, 8);
    if (prev_ok) memcpy(k->p_prev, prev, 8);
    k->p_prev_ok = prev_ok;
    k->state = BLE_AUTH_ST_PAIR_COMPUTING;
    k->gen = ++A->gen_seq;
    k->rd[0] = BLE_AUTH_REC_PENDING;
    k->rd_len = 1;
    job.conn = k->conn;
    job.gen = k->gen;
    memcpy(job.mac, A->cfg.mac, 6);
    memcpy(job.req, req, BLE_AUTH_PAIR_REQ_LEN);
    if (A->pre_ready) {   /* the window's precomputed key pair, used once */
        memcpy(job.b, A->pre_b, 32);
        memcpy(job.B, A->pre_B, 32);
        job.have_pair = 1;
        bc_wipe(A->pre_b, sizeof A->pre_b);
        bc_wipe(A->pre_B, sizeof A->pre_B);
        A->pre_ready = 0;
    }
    if (A->cfg.post_job) {
        if (A->cfg.post_job(A->cfg.user, &job) != 0) {   /* the worker is busy: refused (the claim ends with its time) */
            k->state = BLE_AUTH_ST_NONE;
            wipe_pairing(k);
            result(k, BLE_AUTH_R_NOT_NOW);
        }
    } else {
        ble_auth_compute(A, &job);
        ble_auth_install(A, now, &job);
    }
    bc_wipe(&job, sizeof job);
}

void ble_auth_compute(const ble_auth_t *A, ble_auth_job_t *job)
{
    uint8_t Z[32], t[32], kc[32];
    job->ok = -2;   /* our own failure until the keys are made */
    if (!job->have_pair && bc_x25519_keypair(A->cfg.rand, A->cfg.rand_user, job->b, job->B) != 0) goto done;
    rnd(A, job->nd, sizeof job->nd);
    {
        const int rc = ble_auth_pair_keys(job->code, job->mac, job->nc, job->req, job->b, job->B, job->nd, Z, t, job->k_pair, kc,
                                          job->proof_d, job->proof_p);
        job->ok = (int8_t)(rc == 0 ? 1 : rc == -1 ? -1 : -2);
    }
done:
    bc_wipe(job->b, sizeof job->b);
    bc_wipe(job->code, sizeof job->code);
    bc_wipe(Z, sizeof Z);
    bc_wipe(t, sizeof t);
    bc_wipe(kc, sizeof kc);
}

void ble_auth_install(ble_auth_t *A, uint32_t now, ble_auth_job_t *job)
{
    alink_t *k = find(A, job->conn);
    if (k && k->state == BLE_AUTH_ST_PAIR_COMPUTING && k->gen == job->gen) {
        if (job->ok == -1) {   /* an all-zero shared secret: a bad public key */
            A->st.auth_fail++;
            k->state = BLE_AUTH_ST_NONE;
            wipe_pairing(k);
            result(k, BLE_AUTH_R_WRONG_CODE);
            ble_link_condemn(A->L, now, k->conn, BLE_TERM_CODE);
        } else if (job->ok != 1) {   /* our own computation failed: says nothing of the phone; it may ask again in its claim */
            k->state = BLE_AUTH_ST_NONE;
            wipe_pairing(k);
            result(k, BLE_AUTH_R_NOT_NOW);
        } else {
            memcpy(k->p_kpair, job->k_pair, 32);
            memcpy(k->p_proof_p, job->proof_p, 16);
            k->state = BLE_AUTH_ST_PAIR_WAIT_FIN;
            k->rd[0] = BLE_AUTH_REC_PAIR_RESP;
            k->rd[1] = BLE_AUTH_VERSION;
            memcpy(k->rd + 2, job->B, 32);
            memcpy(k->rd + 34, job->nd, 16);
            memcpy(k->rd + 50, job->proof_d, 16);
            k->rd_len = BLE_AUTH_PAIR_RESP_LEN;
        }
    }
    bc_wipe(job, sizeof *job);
}

int ble_auth_wants_pair(const ble_auth_t *A, uint32_t now) { return A->keyed && !A->pre_ready && ble_link_window_open(A->L, now); }

int ble_auth_make_pair(const ble_auth_t *A, uint8_t b[32], uint8_t B[32]) { return bc_x25519_keypair(A->cfg.rand, A->cfg.rand_user, b, B); }

void ble_auth_give_pair(ble_auth_t *A, const uint8_t b[32], const uint8_t B[32])
{
    if (A->pre_ready) return;
    memcpy(A->pre_b, b, 32);
    memcpy(A->pre_B, B, 32);
    A->pre_ready = 1;
}

static void pair_fin(ble_auth_t *A, uint32_t now, alink_t *k, const uint8_t *fin)
{
    if (k->state != BLE_AUTH_ST_PAIR_WAIT_FIN || !ble_link_holds_claim(A->L, now, k->conn) || ble_link_condemned(A->L, k->conn))
        { result(k, BLE_AUTH_R_NOT_NOW); return; }
    if (!bc_ct_eq(fin + 2, k->p_proof_p, 16)) {
        A->st.auth_fail++;
        k->state = BLE_AUTH_ST_NONE;
        wipe_pairing(k);
        result(k, BLE_AUTH_R_WRONG_PROOF);
        ble_link_condemn(A->L, now, k->conn, BLE_TERM_PROOF);
        return;
    }
    /* store: the proven prev_id's record goes; with 4 left the oldest whose phone is not authenticated now goes; then the
     * new one.  Persisted before the verdict, and undone if that fails. */
    rec_t saved[BLE_AUTH_MAX_PHONES];
    const uint8_t saved_n = A->n;
    const uint32_t saved_counter = A->counter;
    memcpy(saved, A->rec, sizeof saved);
    if (k->p_prev_ok) {
        const int r = find_rec(A, k->p_prev);
        if (r >= 0) remove_rec(A, r);
    }
    if (A->n >= BLE_AUTH_MAX_PHONES) {
        int victim = -1;
        for (int i = 0; i < A->n; ++i) {
            int live = 0;
            for (int j = 0; j < BLE_LINK_MAX_LINKS; ++j)
                if (A->links[j].used && A->links[j].keys && !memcmp(A->links[j].s_id, A->rec[i].id, 8)) live = 1;
            if (!live && (victim < 0 || (int32_t)(A->rec[i].order - A->rec[victim].order) < 0)) victim = i;
        }
        if (victim >= 0) remove_rec(A, victim);
    }
    int stored = A->n < BLE_AUTH_MAX_PHONES;
    if (stored) {
        rec_t *r = &A->rec[A->n++];
        memcpy(r->id, k->p_id, 8);
        memcpy(r->k, k->p_kpair, 32);
        r->order = ++A->counter;
        stored = save(A) == 0;
    }
    if (!stored) {   /* nothing stored, no chime, the window as it was; the claim runs to its end */
        memcpy(A->rec, saved, sizeof saved);
        A->n = saved_n;
        A->counter = saved_counter;
        bc_wipe(saved, sizeof saved);
        k->state = BLE_AUTH_ST_NONE;
        wipe_pairing(k);
        result(k, BLE_AUTH_R_STORE_FAILED);
        return;
    }
    bc_wipe(saved, sizeof saved);
    ble_link_set_bonds(A->L, now, A->n);
    ble_link_on_bonded(A->L, now, k->conn);   /* claim used up, chime, window closed, one-time code wiped, 10 s for its session */
    A->st.pair_ok++;
    notify(A, BLE_AUTH_EV_PAIRED, k->conn, k->p_id);
    k->state = BLE_AUTH_ST_NONE;
    wipe_pairing(k);
    result(k, BLE_AUTH_R_OK);
}

/* ---- sessions --------------------------------------------------------------------------------------- */

static void session_req(ble_auth_t *A, uint32_t now, alink_t *k, uint16_t mtu, const uint8_t *req)
{
    const uint8_t *bid = req + 2, *np = req + 10;
    if (mtu < BLE_SEAL_MIN_MTU) { result(k, BLE_AUTH_R_MTU); return; }
    if (k->state == BLE_AUTH_ST_PAIR_COMPUTING || k->state == BLE_AUTH_ST_PAIR_WAIT_FIN || ble_link_condemned(A->L, k->conn))
        { result(k, BLE_AUTH_R_NOT_NOW); return; }
    int match = -1;
    for (int i = 0; i < A->n; ++i) {   /* every record, constant time each */
        uint8_t b[8];
        ble_auth_bid(A->rec[i].k, A->cfg.mac, k->nc, b);
        if (bc_ct_eq(b, bid, 8) && match < 0) match = i;
    }
    if (match < 0) { result(k, BLE_AUTH_R_UNKNOWN_PHONE); return; }
    const rec_t *r = &A->rec[match];
    if (k->keys && memcmp(r->id, k->s_id, 8) != 0) { result(k, BLE_AUTH_R_NOT_NOW); return; }   /* another phone's record */
    uint8_t nd[16], t[32], kc[16], pd[16];
    rnd(A, nd, sizeof nd);
    wipe_pending(k);
    ble_auth_session_keys(r->k, A->cfg.mac, r->id, np, nd, t, k->q_dp, k->q_pd, kc, pd, k->q_proof_p);
    memcpy(k->q_id, r->id, 8);
    k->state = k->keys ? BLE_AUTH_ST_UP_REKEY : BLE_AUTH_ST_SESSION_WAIT;
    k->rd[0] = BLE_AUTH_REC_SESSION_RESP;
    k->rd[1] = BLE_AUTH_VERSION;
    memcpy(k->rd + 2, nd, 16);
    memcpy(k->rd + 18, pd, 16);
    k->rd_len = BLE_AUTH_SESSION_RESP_LEN;
    if (!k->keys) ble_link_note_auth(A->L, now, k->conn, BLE_AUTH_NOTE_SESSION);
    bc_wipe(t, sizeof t);
    bc_wipe(kc, sizeof kc);
}

static void session_fin(ble_auth_t *A, uint32_t now, alink_t *k, const uint8_t *fin)
{
    const int rekey = k->state == BLE_AUTH_ST_UP_REKEY;
    if ((k->state != BLE_AUTH_ST_SESSION_WAIT && !rekey) || ble_link_condemned(A->L, k->conn)) { result(k, BLE_AUTH_R_NOT_NOW); return; }
    if (!bc_ct_eq(fin + 2, k->q_proof_p, 16)) {
        A->st.auth_fail++;
        wipe_pending(k);
        result(k, BLE_AUTH_R_WRONG_PROOF);
        if (rekey) {   /* the link and its current keys stay; it counts toward 32 */
            k->state = BLE_AUTH_ST_UP;
            count_seal_fail(A, now, k);
        } else {
            k->state = BLE_AUTH_ST_NONE;
            ble_link_condemn(A->L, now, k->conn, BLE_TERM_PROOF);
        }
        return;
    }
    wipe_session(k);   /* the old keys and counters, on a re-handshake */
    memcpy(k->s_id, k->q_id, 8);
    memcpy(k->k_dp, k->q_dp, 16);
    memcpy(k->k_pd, k->q_pd, 16);
    wipe_pending(k);
    k->keys = 1;
    k->state = BLE_AUTH_ST_UP;
    result(k, BLE_AUTH_R_OK);
    if (rekey) {
        A->st.rekey_ok++;
        ble_link_on_rekey(A->L, now, k->conn);
        notify(A, BLE_AUTH_EV_REKEY, k->conn, k->s_id);
        return;
    }
    A->st.auth_ok++;
    ble_link_on_security(A->L, now, k->conn, 1);
    for (int j = 0; j < BLE_LINK_MAX_LINKS; ++j) {   /* the same phone on the other link (a reconnect race): that one ends */
        alink_t *o = &A->links[j];
        if (o != k && o->used && o->keys && !memcmp(o->s_id, k->s_id, 8)) ble_link_terminate(A->L, now, o->conn, BLE_TERM_REPLACED);
    }
    notify(A, BLE_AUTH_EV_UP, k->conn, k->s_id);
}

int ble_auth_write(ble_auth_t *A, uint32_t now, uint16_t conn, uint16_t mtu, const uint8_t *buf, size_t len)
{
    if (!buf || len < 2 || buf[1] != BLE_AUTH_VERSION) return 0x80;
    size_t want;
    switch (buf[0]) {
    case BLE_AUTH_PAIR_REQ: want = BLE_AUTH_PAIR_REQ_LEN; break;
    case BLE_AUTH_PAIR_FIN: want = BLE_AUTH_PAIR_FIN_LEN; break;
    case BLE_AUTH_SESSION_REQ: want = BLE_AUTH_SESSION_REQ_LEN; break;
    case BLE_AUTH_SESSION_FIN: want = BLE_AUTH_SESSION_FIN_LEN; break;
    default: return 0x80;
    }
    if (len != want) return 0x80;
    alink_t *k = find(A, conn);
    if (!k) return 0;   /* not a link we hold (being disconnected): nothing to answer into */
    switch (buf[0]) {
    case BLE_AUTH_PAIR_REQ: pair_req(A, now, k, mtu, buf); break;
    case BLE_AUTH_PAIR_FIN: pair_fin(A, now, k, buf); break;
    case BLE_AUTH_SESSION_REQ: session_req(A, now, k, mtu, buf); break;
    default: session_fin(A, now, k, buf); break;
    }
    return 0;
}

/* ---- frames ------------------------------------------------------------------------------------------ */

int ble_auth_seal(ble_auth_t *A, uint32_t now, uint16_t conn, const uint8_t *in, size_t n, uint8_t *out, size_t cap)
{
    alink_t *k = find(A, conn);
    if (!k || !k->keys || n < 2 || n > BLE_FRAME_MAX || cap < n + 20) return BLE_AUTH_E_NOT_UP;
    if (k->tx_ctr == 0xFFFFFFFFu) {   /* every counter used: the link ends, a new session starts over */
        ble_link_terminate(A->L, now, conn, BLE_TERM_SEAL);
        return BLE_AUTH_E_SPENT;
    }
    const uint32_t ctr = k->tx_ctr++;   /* one counter per seal, never reused */
    const int len = ble_auth_seal_raw(k->k_dp, DIR_DP, ctr, in, n, out);
    return len > 0 ? len : BLE_AUTH_E_NOT_UP;
}

int ble_auth_open(ble_auth_t *A, uint32_t now, uint16_t conn, const uint8_t *buf, size_t n, uint8_t *out, size_t cap)
{
    alink_t *k = find(A, conn);
    if (!k || !k->keys) return BLE_AUTH_E_NOT_UP;
    uint32_t ctr = 0;
    const int len = n >= BLE_SEALED_MIN && n - 20 <= cap ? ble_auth_open_raw(k->k_pd, DIR_PD, buf, n, out, &ctr) : -1;
    if (len < 0) {
        A->st.seal_fail++;
        count_seal_fail(A, now, k);
        return BLE_AUTH_E_BAD;
    }
    /* the replay window, after the tag: newer than the highest, or up to 63 behind it and not seen */
    if (!k->rx_have) {
        k->rx_have = 1;
        k->rx_hi = ctr;
        k->rx_map = 1;
    } else if (ctr > k->rx_hi) {
        const uint32_t d = ctr - k->rx_hi;
        k->rx_map = d >= 64 ? 1 : (k->rx_map << d) | 1u;
        k->rx_hi = ctr;
    } else {
        const uint32_t d = k->rx_hi - ctr;
        if (d == 0 || d > 63 || (k->rx_map >> d & 1u)) {
            bc_wipe(out, (size_t)len);
            A->st.rx_replay++;
            return BLE_AUTH_E_REPLAY;
        }
        k->rx_map |= (uint64_t)1 << d;
    }
    return len;
}

/* ---- forgetting, queries ------------------------------------------------------------------------------- */

int ble_auth_forget(ble_auth_t *A, uint32_t now, uint16_t conn)
{
    alink_t *k = find(A, conn);
    if (!k || !k->keys) return -1;
    const int r = find_rec(A, k->s_id);
    if (r >= 0) {
        remove_rec(A, r);
        save(A);
        ble_link_set_bonds(A->L, now, A->n);
    }
    ble_link_terminate(A->L, now, conn, BLE_TERM_FORGET);
    return 0;
}

void ble_auth_forget_all(ble_auth_t *A, uint32_t now)
{
    bc_wipe(A->rec, sizeof A->rec);
    A->n = 0;
    A->counter = 0;
    save(A);
    ble_link_set_bonds(A->L, now, 0);
    for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i)
        if (A->links[i].used) ble_link_terminate(A->L, now, A->links[i].conn, BLE_TERM_FORGET);
}

void ble_auth_stats(const ble_auth_t *A, ble_auth_stats_t *s) { *s = A->st; }

int ble_auth_link_state(const ble_auth_t *A, uint16_t conn)
{
    const alink_t *k = cfind(A, conn);
    return k ? k->state : -1;
}

const char *ble_auth_state_name(int state)
{
    static const char *const N[] = {"none", "pair_computing", "pair_wait_fin", "session_wait", "up", "up_rekey"};
    return state >= 0 && state <= BLE_AUTH_ST_UP_REKEY ? N[state] : "-";
}

void ble_auth_debug_set_tx_ctr(ble_auth_t *A, uint16_t conn, uint32_t ctr)
{
    alink_t *k = find(A, conn);
    if (k) k->tx_ctr = ctr;
}
