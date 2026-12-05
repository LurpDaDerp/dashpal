/*
 * dp_link: WE2 <-> XIAO link codec, version 1. See dp_link.h and docs/LINK_PROTOCOL.md.
 * C99, no heap. Every field is serialised byte by byte in little-endian order.
 */
#include "dp_link.h"

#include <string.h>

/* ------------------------------------------------------------------ CRC */

/* Table-driven (256 entries, 512 bytes of constant data): one lookup per byte instead of eight shift steps, so a flood
 * of false syncs that claim 1024 bytes cannot use up the CPU. Table entry i = the CRC register after shifting i << 8
 * through eight steps of poly 0x1021. tests/test_dp_link.py checks the result against binascii.crc_hqx. */
static const uint16_t k_crc_tab[256] = {
    0x0000u, 0x1021u, 0x2042u, 0x3063u, 0x4084u, 0x50A5u, 0x60C6u, 0x70E7u,
    0x8108u, 0x9129u, 0xA14Au, 0xB16Bu, 0xC18Cu, 0xD1ADu, 0xE1CEu, 0xF1EFu,
    0x1231u, 0x0210u, 0x3273u, 0x2252u, 0x52B5u, 0x4294u, 0x72F7u, 0x62D6u,
    0x9339u, 0x8318u, 0xB37Bu, 0xA35Au, 0xD3BDu, 0xC39Cu, 0xF3FFu, 0xE3DEu,
    0x2462u, 0x3443u, 0x0420u, 0x1401u, 0x64E6u, 0x74C7u, 0x44A4u, 0x5485u,
    0xA56Au, 0xB54Bu, 0x8528u, 0x9509u, 0xE5EEu, 0xF5CFu, 0xC5ACu, 0xD58Du,
    0x3653u, 0x2672u, 0x1611u, 0x0630u, 0x76D7u, 0x66F6u, 0x5695u, 0x46B4u,
    0xB75Bu, 0xA77Au, 0x9719u, 0x8738u, 0xF7DFu, 0xE7FEu, 0xD79Du, 0xC7BCu,
    0x48C4u, 0x58E5u, 0x6886u, 0x78A7u, 0x0840u, 0x1861u, 0x2802u, 0x3823u,
    0xC9CCu, 0xD9EDu, 0xE98Eu, 0xF9AFu, 0x8948u, 0x9969u, 0xA90Au, 0xB92Bu,
    0x5AF5u, 0x4AD4u, 0x7AB7u, 0x6A96u, 0x1A71u, 0x0A50u, 0x3A33u, 0x2A12u,
    0xDBFDu, 0xCBDCu, 0xFBBFu, 0xEB9Eu, 0x9B79u, 0x8B58u, 0xBB3Bu, 0xAB1Au,
    0x6CA6u, 0x7C87u, 0x4CE4u, 0x5CC5u, 0x2C22u, 0x3C03u, 0x0C60u, 0x1C41u,
    0xEDAEu, 0xFD8Fu, 0xCDECu, 0xDDCDu, 0xAD2Au, 0xBD0Bu, 0x8D68u, 0x9D49u,
    0x7E97u, 0x6EB6u, 0x5ED5u, 0x4EF4u, 0x3E13u, 0x2E32u, 0x1E51u, 0x0E70u,
    0xFF9Fu, 0xEFBEu, 0xDFDDu, 0xCFFCu, 0xBF1Bu, 0xAF3Au, 0x9F59u, 0x8F78u,
    0x9188u, 0x81A9u, 0xB1CAu, 0xA1EBu, 0xD10Cu, 0xC12Du, 0xF14Eu, 0xE16Fu,
    0x1080u, 0x00A1u, 0x30C2u, 0x20E3u, 0x5004u, 0x4025u, 0x7046u, 0x6067u,
    0x83B9u, 0x9398u, 0xA3FBu, 0xB3DAu, 0xC33Du, 0xD31Cu, 0xE37Fu, 0xF35Eu,
    0x02B1u, 0x1290u, 0x22F3u, 0x32D2u, 0x4235u, 0x5214u, 0x6277u, 0x7256u,
    0xB5EAu, 0xA5CBu, 0x95A8u, 0x8589u, 0xF56Eu, 0xE54Fu, 0xD52Cu, 0xC50Du,
    0x34E2u, 0x24C3u, 0x14A0u, 0x0481u, 0x7466u, 0x6447u, 0x5424u, 0x4405u,
    0xA7DBu, 0xB7FAu, 0x8799u, 0x97B8u, 0xE75Fu, 0xF77Eu, 0xC71Du, 0xD73Cu,
    0x26D3u, 0x36F2u, 0x0691u, 0x16B0u, 0x6657u, 0x7676u, 0x4615u, 0x5634u,
    0xD94Cu, 0xC96Du, 0xF90Eu, 0xE92Fu, 0x99C8u, 0x89E9u, 0xB98Au, 0xA9ABu,
    0x5844u, 0x4865u, 0x7806u, 0x6827u, 0x18C0u, 0x08E1u, 0x3882u, 0x28A3u,
    0xCB7Du, 0xDB5Cu, 0xEB3Fu, 0xFB1Eu, 0x8BF9u, 0x9BD8u, 0xABBBu, 0xBB9Au,
    0x4A75u, 0x5A54u, 0x6A37u, 0x7A16u, 0x0AF1u, 0x1AD0u, 0x2AB3u, 0x3A92u,
    0xFD2Eu, 0xED0Fu, 0xDD6Cu, 0xCD4Du, 0xBDAAu, 0xAD8Bu, 0x9DE8u, 0x8DC9u,
    0x7C26u, 0x6C07u, 0x5C64u, 0x4C45u, 0x3CA2u, 0x2C83u, 0x1CE0u, 0x0CC1u,
    0xEF1Fu, 0xFF3Eu, 0xCF5Du, 0xDF7Cu, 0xAF9Bu, 0xBFBAu, 0x8FD9u, 0x9FF8u,
    0x6E17u, 0x7E36u, 0x4E55u, 0x5E74u, 0x2E93u, 0x3EB2u, 0x0ED1u, 0x1EF0u,
};

uint16_t dp_crc16_update(uint16_t crc, const uint8_t *data, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        crc = (uint16_t)((uint16_t)(crc << 8) ^ k_crc_tab[((unsigned)(crc >> 8) ^ (unsigned)data[i]) & 0xFFu]);
    }
    return crc;
}

uint16_t dp_crc16(const uint8_t *data, size_t n)
{
    return dp_crc16_update((uint16_t)DP_CRC_INIT, data, n);
}

void dp_wipe(void *p, size_t n)
{
    volatile uint8_t *v = (volatile uint8_t *)p; /* volatile so the compiler cannot drop the wipe */
    size_t i;
    if (p == NULL) {
        return;
    }
    for (i = 0; i < n; i++) {
        v[i] = 0;
    }
}

/* ------------------------------------------------------------------ little-endian helpers */

static void put_u8(uint8_t **p, uint8_t v)
{
    (*p)[0] = v;
    *p += 1;
}

static void put_u16(uint8_t **p, uint16_t v)
{
    (*p)[0] = (uint8_t)(v & 0xFFu);
    (*p)[1] = (uint8_t)(v >> 8);
    *p += 2;
}

static void put_u32(uint8_t **p, uint32_t v)
{
    (*p)[0] = (uint8_t)(v & 0xFFu);
    (*p)[1] = (uint8_t)((v >> 8) & 0xFFu);
    (*p)[2] = (uint8_t)((v >> 16) & 0xFFu);
    (*p)[3] = (uint8_t)(v >> 24);
    *p += 4;
}

static void put_u64(uint8_t **p, uint64_t v)
{
    put_u32(p, (uint32_t)(v & 0xFFFFFFFFu));
    put_u32(p, (uint32_t)(v >> 32));
}

static uint32_t f32_bits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u); /* a 4-byte scalar, not a struct: the value's bit pattern */
    return u;
}

static float bits_f32(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static void put_f32(uint8_t **p, float v)
{
    put_u32(p, f32_bits(v));
}

static void put_f32s(uint8_t **p, const float *v, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        put_f32(p, v[i]);
    }
}

static void put_bytes(uint8_t **p, const uint8_t *v, size_t n)
{
    if (n) {
        memcpy(*p, v, n);
    }
    *p += n;
}

static uint8_t get_u8(const uint8_t **p)
{
    uint8_t v = (*p)[0];
    *p += 1;
    return v;
}

static uint16_t get_u16(const uint8_t **p)
{
    uint16_t v = (uint16_t)((uint16_t)(*p)[0] | (uint16_t)((uint16_t)(*p)[1] << 8));
    *p += 2;
    return v;
}

static uint32_t get_u32(const uint8_t **p)
{
    uint32_t v = (uint32_t)(*p)[0] | ((uint32_t)(*p)[1] << 8) | ((uint32_t)(*p)[2] << 16) | ((uint32_t)(*p)[3] << 24);
    *p += 4;
    return v;
}

static uint64_t get_u64(const uint8_t **p)
{
    uint64_t lo = get_u32(p);
    uint64_t hi = get_u32(p);
    return lo | (hi << 32);
}

static float get_f32(const uint8_t **p)
{
    return bits_f32(get_u32(p));
}

static void get_f32s(const uint8_t **p, float *v, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        v[i] = get_f32(p);
    }
}

static void get_bytes(const uint8_t **p, uint8_t *v, size_t n)
{
    memcpy(v, *p, n);
    *p += n;
}

/* ------------------------------------------------------------------ packet encoder */

size_t dp_packet_finish(uint8_t *out, size_t cap, uint8_t type, uint8_t seq, size_t len)
{
    uint8_t *w;
    uint16_t crc;
    if (out == NULL || len > DP_MAX_PAYLOAD || cap < len + DP_OVERHEAD) {
        return 0;
    }
    w = out;
    put_u8(&w, (uint8_t)DP_SYNC0);
    put_u8(&w, (uint8_t)DP_SYNC1);
    put_u8(&w, (uint8_t)DP_LINK_VERSION);
    put_u8(&w, type);
    put_u8(&w, seq);
    put_u16(&w, (uint16_t)len);
    crc = dp_crc16(out + 2, 5u + len);
    w = out + DP_HDR_LEN + len;
    put_u16(&w, crc);
    return len + DP_OVERHEAD;
}

size_t dp_packet_encode(uint8_t *out, size_t cap, uint8_t type, uint8_t seq, const uint8_t *payload, size_t len)
{
    if (out == NULL || len > DP_MAX_PAYLOAD || cap < len + DP_OVERHEAD || (len && payload == NULL)) {
        return 0;
    }
    if (len && payload != out + DP_HDR_LEN) {
        memmove(out + DP_HDR_LEN, payload, len);
    }
    return dp_packet_finish(out, cap, type, seq, len);
}

/* ------------------------------------------------------------------ streaming decoder */

/* Privacy invariant: every byte of rx->buf outside [head, tail) is zero. Bytes are wiped as soon as the decoder is done
 * with them (a returned packet at the next call, a skipped byte at once), so no part of an aiming picture (VIEW chunk)
 * stays in the decoder after it has been handed over. tests/test_dp_link.py and the C selftest check the invariant. */
static void rx_advance(dp_rx_t *rx, size_t n)
{
    memset(rx->buf + rx->head, 0, n);
    rx->head = (uint16_t)(rx->head + n);
}

void dp_rx_init(dp_rx_t *rx)
{
    dp_wipe(rx->buf, sizeof rx->buf);
    memset(&rx->stats, 0, sizeof rx->stats);
    rx->head = 0;
    rx->tail = 0;
    rx->consumed = 0;
}

void dp_rx_reset(dp_rx_t *rx)
{
    dp_wipe(rx->buf, sizeof rx->buf);
    rx->head = 0;
    rx->tail = 0;
    rx->consumed = 0;
}

static void rx_drop_consumed(dp_rx_t *rx)
{
    if (rx->consumed) {
        rx_advance(rx, rx->consumed);
        rx->consumed = 0;
    }
    if (rx->head == rx->tail) {
        rx->head = 0;
        rx->tail = 0;
    }
}

/* Move head to the next byte equal to DP_SYNC0 (or empty the buffer). Returns the number of bytes now at head. */
static size_t rx_hunt(dp_rx_t *rx)
{
    size_t avail = (size_t)(rx->tail - rx->head);
    const uint8_t *p = rx->buf + rx->head;
    const uint8_t *s;
    if (avail == 0) {
        return 0;
    }
    if (p[0] == DP_SYNC0) {
        return avail;
    }
    s = (const uint8_t *)memchr(p, (int)DP_SYNC0, avail);
    if (s == NULL) {
        rx->stats.skipped += (uint32_t)avail;
        rx_advance(rx, avail);
        rx->head = 0;
        rx->tail = 0;
        return 0;
    }
    rx->stats.skipped += (uint32_t)(s - p);
    rx_advance(rx, (size_t)(s - p));
    return (size_t)(rx->tail - rx->head);
}

void dp_rx_push(dp_rx_t *rx, uint8_t byte)
{
    rx_drop_consumed(rx);
    if (rx->tail == DP_MAX_PACKET && rx->head > 0) {
        size_t n = (size_t)(rx->tail - rx->head);
        memmove(rx->buf, rx->buf + rx->head, n);
        memset(rx->buf + n, 0, (size_t)rx->tail - n); /* the stale copies behind the moved bytes */
        rx->head = 0;
        rx->tail = (uint16_t)n;
    }
    if (rx->tail == DP_MAX_PACKET) {
        /* Only reachable if the caller pushes without polling: drop the oldest byte (the last slot is written below). */
        memmove(rx->buf, rx->buf + 1, DP_MAX_PACKET - 1u);
        rx->tail = (uint16_t)(DP_MAX_PACKET - 1u);
        rx->stats.skipped++;
    }
    rx->buf[rx->tail] = byte;
    rx->tail = (uint16_t)(rx->tail + 1u);
}

/* 1 if dp_rx_poll can decide the candidate at head (accept it or fail it) without more bytes. */
static int rx_decidable(const dp_rx_t *rx, size_t avail)
{
    const uint8_t *p = rx->buf + rx->head;
    size_t len;
    if (avail < 2) {
        return 0;
    }
    if (p[1] != DP_SYNC1) {
        return 1;
    }
    if (avail < 3) {
        return 0;
    }
    if (p[2] != DP_LINK_VERSION) {
        return 1;
    }
    if (avail < DP_HDR_LEN) {
        return 0;
    }
    len = (size_t)p[5] | ((size_t)p[6] << 8);
    return len > DP_MAX_PAYLOAD || avail >= len + DP_OVERHEAD;
}

int dp_rx_poll(dp_rx_t *rx, dp_pkt_t *out)
{
    rx_drop_consumed(rx);
    for (;;) {
        size_t avail = rx_hunt(rx);
        const uint8_t *p;
        size_t len, total;
        uint16_t crc_rx, crc_calc;
        if (avail == 0) {
            return 0;
        }
        p = rx->buf + rx->head;
        if (avail < 2) {
            return 0;
        }
        if (p[1] != DP_SYNC1) {
            rx_advance(rx, 1);
            rx->stats.skipped++;
            continue;
        }
        if (avail < 3) {
            return 0;
        }
        if (p[2] != DP_LINK_VERSION) {
            rx->stats.err_ver++;
            rx_advance(rx, 1); /* restart the scan at the byte after the failed sync */
            continue;
        }
        if (avail < DP_HDR_LEN) {
            return 0;
        }
        len = (size_t)p[5] | ((size_t)p[6] << 8);
        if (len > DP_MAX_PAYLOAD) {
            rx->stats.err_len++;
            rx_advance(rx, 1);
            continue;
        }
        total = len + DP_OVERHEAD;
        if (avail < total) {
            return 0;
        }
        crc_rx = (uint16_t)((uint16_t)p[DP_HDR_LEN + len] | (uint16_t)((uint16_t)p[DP_HDR_LEN + len + 1u] << 8));
        crc_calc = dp_crc16(p + 2, 5u + len);
        if (crc_rx != crc_calc) {
            rx->stats.err_crc++;
            rx_advance(rx, 1);
            continue;
        }
        if (out != NULL) {
            out->ver = p[2];
            out->type = p[3];
            out->seq = p[4];
            out->len = (uint16_t)len;
            out->payload = p + DP_HDR_LEN;
        }
        rx->consumed = (uint16_t)total;
        rx->stats.packets++;
        return 1;
    }
}

void dp_rx_idle(dp_rx_t *rx)
{
    size_t avail;
    rx_drop_consumed(rx);
    avail = rx_hunt(rx);
    if (avail == 0 || rx_decidable(rx, avail)) {
        return; /* nothing pending, or a candidate dp_rx_poll can decide: never fail a complete packet */
    }
    rx->stats.err_timeout++;
    rx_advance(rx, 1);
    rx_drop_consumed(rx);
}

size_t dp_rx_pending(const dp_rx_t *rx)
{
    return (size_t)(rx->tail - rx->head) - (size_t)rx->consumed;
}

/* ------------------------------------------------------------------ message helpers */

static size_t encode_with(uint8_t *out, size_t cap, uint8_t type, uint8_t seq, size_t plen)
{
    if (plen == 0 && type != DP_T_LOG) {
        return 0;
    }
    return dp_packet_finish(out, cap, type, seq, plen);
}

static int check_pkt(const dp_pkt_t *pkt, uint8_t type)
{
    if (pkt == NULL || (pkt->len && pkt->payload == NULL)) {
        return DP_E_LEN;
    }
    if (pkt->type != type) {
        return DP_E_TYPE;
    }
    return DP_OK;
}

/* ------------------------------------------------------------------ HELLO */

size_t dp_hello_pack(const dp_hello_t *m, uint8_t *p, size_t cap)
{
    uint8_t *w = p;
    if (m == NULL || p == NULL || cap < DP_HELLO_LEN) {
        return 0;
    }
    put_u8(&w, m->fw_major);
    put_u8(&w, m->fw_minor);
    put_u8(&w, m->fw_patch);
    put_u8(&w, m->link_ver);
    put_bytes(&w, m->hash_det, DP_HASH_LEN);
    put_bytes(&w, m->hash_lm, DP_HASH_LEN);
    put_bytes(&w, m->hash_gaze, DP_HASH_LEN);
    put_u16(&w, m->img_w);
    put_u16(&w, m->img_h);
    put_u32(&w, m->caps);
    return (size_t)(w - p);
}

int dp_hello_unpack(const uint8_t *p, size_t len, dp_hello_t *m)
{
    const uint8_t *r = p;
    if (p == NULL || m == NULL || len != DP_HELLO_LEN) {
        return DP_E_LEN;
    }
    m->fw_major = get_u8(&r);
    m->fw_minor = get_u8(&r);
    m->fw_patch = get_u8(&r);
    m->link_ver = get_u8(&r);
    get_bytes(&r, m->hash_det, DP_HASH_LEN);
    get_bytes(&r, m->hash_lm, DP_HASH_LEN);
    get_bytes(&r, m->hash_gaze, DP_HASH_LEN);
    m->img_w = get_u16(&r);
    m->img_h = get_u16(&r);
    m->caps = get_u32(&r);
    return DP_OK;
}

size_t dp_hello_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_hello_t *m)
{
    if (out == NULL || cap < DP_HELLO_LEN + DP_OVERHEAD) {
        return 0;
    }
    return encode_with(out, cap, DP_T_HELLO, seq, dp_hello_pack(m, out + DP_HDR_LEN, cap - DP_OVERHEAD));
}

int dp_hello_decode(const dp_pkt_t *pkt, dp_hello_t *m)
{
    int rc = check_pkt(pkt, DP_T_HELLO);
    return rc ? rc : dp_hello_unpack(pkt->payload, pkt->len, m);
}

/* ------------------------------------------------------------------ FRAME */

size_t dp_frame_pack(const dp_frame_t *m, uint8_t *p, size_t cap)
{
    uint8_t *w = p;
    if (m == NULL || p == NULL || cap < DP_FRAME_LEN) {
        return 0;
    }
    put_u32(&w, m->frame_id);
    put_u64(&w, m->t_cap_us);
    put_u16(&w, m->flags);
    put_f32s(&w, m->gaze, 3);
    put_f32s(&w, m->ray, 3);
    put_f32s(&w, m->head_R, 9);
    put_f32s(&w, m->lid, 2);
    put_f32(&w, m->resid);
    put_f32(&w, m->r_drowsy);
    put_f32(&w, m->head_pitch_deg);
    put_f32s(&w, m->face_box, 4);
    put_f32s(&w, m->eye_px, 2);
    put_f32(&w, m->iod_px);
    put_f32s(&w, m->head_ypr_deg, 3);
    put_f32s(&w, m->lm_box, 4);
    put_f32(&w, m->mar);
    put_f32(&w, m->presence);
    put_f32(&w, m->det_score);
    put_u8(&w, m->face_luma);
    put_u8(&w, m->scene_luma);
    put_u8(&w, m->orient_k);
    put_u16(&w, m->img_w);
    put_u16(&w, m->img_h);
    put_u16(&w, m->proc_ms);
    return (size_t)(w - p);
}

int dp_frame_unpack(const uint8_t *p, size_t len, dp_frame_t *m)
{
    const uint8_t *r = p;
    if (p == NULL || m == NULL || len != DP_FRAME_LEN) {
        return DP_E_LEN;
    }
    m->frame_id = get_u32(&r);
    m->t_cap_us = get_u64(&r);
    m->flags = get_u16(&r);
    get_f32s(&r, m->gaze, 3);
    get_f32s(&r, m->ray, 3);
    get_f32s(&r, m->head_R, 9);
    get_f32s(&r, m->lid, 2);
    m->resid = get_f32(&r);
    m->r_drowsy = get_f32(&r);
    m->head_pitch_deg = get_f32(&r);
    get_f32s(&r, m->face_box, 4);
    get_f32s(&r, m->eye_px, 2);
    m->iod_px = get_f32(&r);
    get_f32s(&r, m->head_ypr_deg, 3);
    get_f32s(&r, m->lm_box, 4);
    m->mar = get_f32(&r);
    m->presence = get_f32(&r);
    m->det_score = get_f32(&r);
    m->face_luma = get_u8(&r);
    m->scene_luma = get_u8(&r);
    m->orient_k = get_u8(&r);
    m->img_w = get_u16(&r);
    m->img_h = get_u16(&r);
    m->proc_ms = get_u16(&r);
    return DP_OK;
}

size_t dp_frame_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_frame_t *m)
{
    if (out == NULL || cap < DP_FRAME_LEN + DP_OVERHEAD) {
        return 0;
    }
    return encode_with(out, cap, DP_T_FRAME, seq, dp_frame_pack(m, out + DP_HDR_LEN, cap - DP_OVERHEAD));
}

int dp_frame_decode(const dp_pkt_t *pkt, dp_frame_t *m)
{
    int rc = check_pkt(pkt, DP_T_FRAME);
    return rc ? rc : dp_frame_unpack(pkt->payload, pkt->len, m);
}

/* ------------------------------------------------------------------ HEALTH */

size_t dp_health_pack(const dp_health_t *m, uint8_t *p, size_t cap)
{
    uint8_t *w = p;
    if (m == NULL || p == NULL || cap < DP_HEALTH_LEN) {
        return 0;
    }
    put_u8(&w, (uint8_t)m->temp_c); /* two's complement byte */
    put_u16(&w, m->fps_x10);
    put_u16(&w, m->t_det_x10);
    put_u16(&w, m->t_lm_x10);
    put_u16(&w, m->t_gaze_x10);
    put_u32(&w, m->frames_dropped);
    put_u32(&w, m->err_flags);
    put_u8(&w, m->orient_k);
    put_u8(&w, m->orient_locked);
    put_u32(&w, m->uptime_s);
    return (size_t)(w - p);
}

int dp_health_unpack(const uint8_t *p, size_t len, dp_health_t *m)
{
    const uint8_t *r = p;
    uint8_t t;
    if (p == NULL || m == NULL || len != DP_HEALTH_LEN) {
        return DP_E_LEN;
    }
    t = get_u8(&r);
    m->temp_c = (int8_t)(t < 128u ? (int)t : (int)t - 256); /* portable two's complement */
    m->fps_x10 = get_u16(&r);
    m->t_det_x10 = get_u16(&r);
    m->t_lm_x10 = get_u16(&r);
    m->t_gaze_x10 = get_u16(&r);
    m->frames_dropped = get_u32(&r);
    m->err_flags = get_u32(&r);
    m->orient_k = get_u8(&r);
    m->orient_locked = get_u8(&r);
    m->uptime_s = get_u32(&r);
    return DP_OK;
}

size_t dp_health_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_health_t *m)
{
    if (out == NULL || cap < DP_HEALTH_LEN + DP_OVERHEAD) {
        return 0;
    }
    return encode_with(out, cap, DP_T_HEALTH, seq, dp_health_pack(m, out + DP_HDR_LEN, cap - DP_OVERHEAD));
}

int dp_health_decode(const dp_pkt_t *pkt, dp_health_t *m)
{
    int rc = check_pkt(pkt, DP_T_HEALTH);
    return rc ? rc : dp_health_unpack(pkt->payload, pkt->len, m);
}

/* ------------------------------------------------------------------ VIEW */

static int view_fields_ok(uint8_t chunk, uint8_t nchunks, size_t data_len)
{
    return nchunks >= 1u && chunk < nchunks && data_len >= 1u && data_len <= DP_VIEW_CHUNK_MAX;
}

size_t dp_view_pack(const dp_view_t *m, uint8_t *p, size_t cap)
{
    uint8_t *w = p;
    if (m == NULL || p == NULL || m->data == NULL || !view_fields_ok(m->chunk, m->nchunks, m->data_len) ||
        cap < DP_VIEW_HDR_LEN + (size_t)m->data_len) {
        return 0;
    }
    put_u16(&w, m->pic_id);
    put_u8(&w, m->chunk);
    put_u8(&w, m->nchunks);
    put_u32(&w, m->frame_id);
    if (m->data != w) {
        memmove(w, m->data, m->data_len);
    }
    w += m->data_len;
    return (size_t)(w - p);
}

int dp_view_unpack(const uint8_t *p, size_t len, dp_view_t *m)
{
    const uint8_t *r = p;
    if (p == NULL || m == NULL || len < DP_VIEW_HDR_LEN + 1u || len > DP_VIEW_HDR_LEN + DP_VIEW_CHUNK_MAX) {
        return DP_E_LEN;
    }
    m->pic_id = get_u16(&r);
    m->chunk = get_u8(&r);
    m->nchunks = get_u8(&r);
    m->frame_id = get_u32(&r);
    m->data_len = (uint16_t)(len - DP_VIEW_HDR_LEN);
    m->data = r;
    if (!view_fields_ok(m->chunk, m->nchunks, m->data_len)) {
        return DP_E_RANGE;
    }
    return DP_OK;
}

size_t dp_view_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_view_t *m)
{
    if (out == NULL || cap < DP_OVERHEAD) {
        return 0;
    }
    return encode_with(out, cap, DP_T_VIEW, seq, dp_view_pack(m, out + DP_HDR_LEN, cap - DP_OVERHEAD));
}

int dp_view_decode(const dp_pkt_t *pkt, dp_view_t *m)
{
    int rc = check_pkt(pkt, DP_T_VIEW);
    return rc ? rc : dp_view_unpack(pkt->payload, pkt->len, m);
}

uint8_t dp_view_nchunks(size_t jpeg_len)
{
    if (jpeg_len == 0 || jpeg_len > DP_VIEW_MAX_BYTES) {
        return 0;
    }
    return (uint8_t)((jpeg_len + DP_VIEW_CHUNK_MAX - 1u) / DP_VIEW_CHUNK_MAX);
}

size_t dp_view_encode_chunk(uint8_t *out, size_t cap, uint8_t seq, uint16_t pic_id, uint32_t frame_id,
                            const uint8_t *jpeg, size_t jpeg_len, uint8_t chunk)
{
    dp_view_t v;
    size_t off;
    uint8_t n = dp_view_nchunks(jpeg_len);
    if (n == 0 || jpeg == NULL || chunk >= n) {
        return 0;
    }
    off = (size_t)chunk * DP_VIEW_CHUNK_MAX;
    v.pic_id = pic_id;
    v.chunk = chunk;
    v.nchunks = n;
    v.frame_id = frame_id;
    v.data_len = (uint16_t)((jpeg_len - off) < DP_VIEW_CHUNK_MAX ? (jpeg_len - off) : DP_VIEW_CHUNK_MAX);
    v.data = jpeg + off;
    return dp_view_encode(out, cap, seq, &v);
}

/* ------------------------------------------------------------------ LOG */

size_t dp_log_pack(const dp_log_t *m, uint8_t *p, size_t cap)
{
    if (m == NULL || p == NULL || m->len > DP_LOG_MAX || cap < m->len || (m->len && m->text == NULL)) {
        return 0;
    }
    if (m->len && (const uint8_t *)(const void *)m->text != p) {
        memmove(p, m->text, m->len);
    }
    return m->len;
}

int dp_log_unpack(const uint8_t *p, size_t len, dp_log_t *m)
{
    if (m == NULL || len > DP_LOG_MAX || (len && p == NULL)) {
        return DP_E_LEN;
    }
    m->len = (uint16_t)len;
    m->text = (const char *)(const void *)p;
    return DP_OK;
}

size_t dp_log_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_log_t *m)
{
    size_t n;
    if (out == NULL || m == NULL || m->len > DP_LOG_MAX || cap < (size_t)m->len + DP_OVERHEAD) {
        return 0;
    }
    n = dp_log_pack(m, out + DP_HDR_LEN, cap - DP_OVERHEAD);
    if (n != m->len) {
        return 0;
    }
    return encode_with(out, cap, DP_T_LOG, seq, n);
}

int dp_log_decode(const dp_pkt_t *pkt, dp_log_t *m)
{
    int rc = check_pkt(pkt, DP_T_LOG);
    return rc ? rc : dp_log_unpack(pkt->payload, pkt->len, m);
}

/* ------------------------------------------------------------------ ACK */

size_t dp_ack_pack(const dp_ack_t *m, uint8_t *p, size_t cap)
{
    uint8_t *w = p;
    if (m == NULL || p == NULL || cap < DP_ACK_LEN) {
        return 0;
    }
    put_u8(&w, m->ack_seq);
    put_u8(&w, m->status);
    return (size_t)(w - p);
}

int dp_ack_unpack(const uint8_t *p, size_t len, dp_ack_t *m)
{
    const uint8_t *r = p;
    if (p == NULL || m == NULL || len != DP_ACK_LEN) {
        return DP_E_LEN;
    }
    m->ack_seq = get_u8(&r);
    m->status = get_u8(&r);
    return DP_OK;
}

size_t dp_ack_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_ack_t *m)
{
    if (out == NULL || cap < DP_ACK_LEN + DP_OVERHEAD) {
        return 0;
    }
    return encode_with(out, cap, DP_T_ACK, seq, dp_ack_pack(m, out + DP_HDR_LEN, cap - DP_OVERHEAD));
}

int dp_ack_decode(const dp_pkt_t *pkt, dp_ack_t *m)
{
    int rc = check_pkt(pkt, DP_T_ACK);
    return rc ? rc : dp_ack_unpack(pkt->payload, pkt->len, m);
}

/* ------------------------------------------------------------------ CONTROL */

size_t dp_control_len(uint8_t op)
{
    switch (op) {
    case DP_OP_RUN:
    case DP_OP_PAUSE:
    case DP_OP_VIEW_STOP:
    case DP_OP_RESET_TRACKER:
    case DP_OP_HELLO_REQ:
        return 1u;
    case DP_OP_VIEW_START:
    case DP_OP_SET_ORIENT:
        return 2u;
    case DP_OP_SET_LENS:
        return 1u + 6u * 4u;
    default:
        return 0u;
    }
}

static int f32_finite(float f)
{
    return ((f32_bits(f) >> 23) & 0xFFu) != 0xFFu;
}

static int control_args_ok(const dp_control_t *m)
{
    const dp_lens_t *l = &m->lens;
    switch (m->op) {
    case DP_OP_VIEW_START:
        return m->view_rate >= 1u && m->view_rate <= DP_VIEW_RATE_MAX;
    case DP_OP_SET_ORIENT:
        return m->orient_k <= 3u || m->orient_k == DP_ORIENT_AUTO;
    case DP_OP_SET_LENS:
        return f32_finite(l->fx) && f32_finite(l->fy) && f32_finite(l->cx) && f32_finite(l->cy) && f32_finite(l->k1) &&
               f32_finite(l->k2) && l->fx > 0.0f && l->fy > 0.0f;
    default:
        return 1;
    }
}

size_t dp_control_pack(const dp_control_t *m, uint8_t *p, size_t cap)
{
    uint8_t *w = p;
    size_t n;
    if (m == NULL || p == NULL) {
        return 0;
    }
    n = dp_control_len(m->op);
    if (n == 0 || cap < n || !control_args_ok(m)) {
        return 0;
    }
    put_u8(&w, m->op);
    if (m->op == DP_OP_VIEW_START) {
        put_u8(&w, m->view_rate);
    } else if (m->op == DP_OP_SET_ORIENT) {
        put_u8(&w, m->orient_k);
    } else if (m->op == DP_OP_SET_LENS) {
        put_f32(&w, m->lens.fx);
        put_f32(&w, m->lens.fy);
        put_f32(&w, m->lens.cx);
        put_f32(&w, m->lens.cy);
        put_f32(&w, m->lens.k1);
        put_f32(&w, m->lens.k2);
    }
    return (size_t)(w - p);
}

int dp_control_unpack(const uint8_t *p, size_t len, dp_control_t *m)
{
    const uint8_t *r = p;
    size_t n;
    if (m == NULL) {
        return DP_E_LEN;
    }
    memset(m, 0, sizeof *m);
    if (p == NULL || len < 1u) {
        return DP_E_LEN;
    }
    m->op = get_u8(&r);
    n = dp_control_len(m->op);
    if (n == 0) {
        return DP_E_OP;
    }
    if (len != n) {
        return DP_E_LEN;
    }
    if (m->op == DP_OP_VIEW_START) {
        m->view_rate = get_u8(&r);
    } else if (m->op == DP_OP_SET_ORIENT) {
        m->orient_k = get_u8(&r);
    } else if (m->op == DP_OP_SET_LENS) {
        m->lens.fx = get_f32(&r);
        m->lens.fy = get_f32(&r);
        m->lens.cx = get_f32(&r);
        m->lens.cy = get_f32(&r);
        m->lens.k1 = get_f32(&r);
        m->lens.k2 = get_f32(&r);
    }
    return control_args_ok(m) ? DP_OK : DP_E_RANGE;
}

size_t dp_control_encode(uint8_t *out, size_t cap, uint8_t seq, const dp_control_t *m)
{
    if (out == NULL || cap < DP_OVERHEAD) {
        return 0;
    }
    return encode_with(out, cap, DP_T_CONTROL, seq, dp_control_pack(m, out + DP_HDR_LEN, cap - DP_OVERHEAD));
}

int dp_control_decode(const dp_pkt_t *pkt, dp_control_t *m)
{
    int rc = check_pkt(pkt, DP_T_CONTROL);
    if (rc) {
        if (m != NULL) {
            memset(m, 0, sizeof *m);
        }
        return rc;
    }
    return dp_control_unpack(pkt->payload, pkt->len, m);
}

uint8_t dp_control_ack_status(int unpack_rc)
{
    if (unpack_rc == DP_OK) {
        return (uint8_t)DP_ACK_OK;
    }
    if (unpack_rc == DP_E_OP) {
        return (uint8_t)DP_ACK_UNKNOWN_OP;
    }
    return (uint8_t)DP_ACK_BAD_ARG;
}

/* ------------------------------------------------------------------ VIEW reassembler */

static void wipe(uint8_t *p, size_t n)
{
    dp_wipe(p, n);
}

static void view_rx_drop(dp_view_rx_t *v)
{
    wipe(v->buf, v->len);
    v->len = 0;
    v->state = 0;
    v->next_chunk = 0;
    v->dropped++;
}

void dp_view_rx_init(dp_view_rx_t *v)
{
    wipe(v->buf, sizeof v->buf);
    v->len = 0;
    v->pic_id = 0;
    v->frame_id = 0;
    v->nchunks = 0;
    v->next_chunk = 0;
    v->state = 0;
    v->completed = 0;
    v->dropped = 0;
}

void dp_view_rx_reset(dp_view_rx_t *v)
{
    wipe(v->buf, sizeof v->buf);
    v->len = 0;
    v->pic_id = 0;
    v->frame_id = 0;
    v->nchunks = 0;
    v->next_chunk = 0;
    v->state = 0;
}

void dp_view_rx_release(dp_view_rx_t *v)
{
    wipe(v->buf, v->len);
    v->len = 0;
    v->state = 0;
    v->next_chunk = 0;
}

int dp_view_rx_push(dp_view_rx_t *v, const dp_view_t *c)
{
    if (v->state == 2u) {
        dp_view_rx_release(v);
    }
    if (c == NULL || c->data == NULL || !view_fields_ok(c->chunk, c->nchunks, c->data_len)) {
        view_rx_drop(v);
        return DP_E_RANGE;
    }
    if (c->chunk == 0u) {
        if (v->state == 1u) {
            view_rx_drop(v); /* the unfinished picture */
        }
        v->state = 1;
        v->pic_id = c->pic_id;
        v->nchunks = c->nchunks;
        v->frame_id = c->frame_id;
        v->len = 0;
        v->next_chunk = 0;
    } else if (v->state != 1u || c->pic_id != v->pic_id || c->nchunks != v->nchunks || c->frame_id != v->frame_id ||
               c->chunk != v->next_chunk) {
        view_rx_drop(v);
        return DP_E_ORDER;
    }
    if ((size_t)v->len + (size_t)c->data_len > DP_VIEW_MAX_BYTES) {
        view_rx_drop(v);
        return DP_E_RANGE;
    }
    memcpy(v->buf + v->len, c->data, c->data_len);
    v->len = (uint16_t)(v->len + c->data_len);
    v->next_chunk = (uint8_t)(v->next_chunk + 1u);
    if (v->next_chunk == v->nchunks) {
        v->state = 2;
        v->completed++;
        return 1;
    }
    return 0;
}

const uint8_t *dp_view_rx_picture(const dp_view_rx_t *v, size_t *len, uint32_t *frame_id, uint16_t *pic_id)
{
    if (v->state != 2u) {
        if (len != NULL) {
            *len = 0;
        }
        return NULL;
    }
    if (len != NULL) {
        *len = v->len;
    }
    if (frame_id != NULL) {
        *frame_id = v->frame_id;
    }
    if (pic_id != NULL) {
        *pic_id = v->pic_id;
    }
    return v->buf;
}
