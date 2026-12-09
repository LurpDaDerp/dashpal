/*
 * Host test program for the dp_link codec (firmware/common/dp_link). Used by tests/test_dp_link.py.
 *
 *   dp_link_host selftest                      C unit tests; exit 0 when all pass
 *   dp_link_host crc  < bytes                  print the CRC-16/CCITT-FALSE of stdin as 0xXXXX
 *   dp_link_host gen SEED N OUT.bin OUT.jsonl  N random messages of every type (every CONTROL op), as packets in
 *                                              OUT.bin and one canonical JSON line per message in OUT.jsonl
 *   dp_link_host dump [IDLE_EVERY [FLUSH]] < bytes
 *                                              decode a byte stream with the streaming decoder (one byte at a time),
 *                                              print one JSON line per packet, VIEW reassembly events, and the
 *                                              decoder statistics as the last line. IDLE_EVERY > 0 calls dp_rx_idle
 *                                              after every IDLE_EVERY bytes; FLUSH = 1 calls it at the end until
 *                                              nothing is pending.
 *   dp_link_host fuzz SEED SCALE               decoder, message and reassembler fuzzing; prints one JSON line with
 *                                              the counts; exit 0 unless a hard rule broke
 *
 * Canonical JSON: floats are printed as their IEEE-754 bit patterns (unsigned integers) so comparisons are exact,
 * byte strings as lowercase hex.
 */
#include "dp_link.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ PRNG (splitmix64) */

static uint64_t g_rng = 1;

static uint64_t rnd64(void)
{
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static uint32_t rnd32(void) { return (uint32_t)(rnd64() >> 32); }
static uint32_t rndn(uint32_t n) { return n ? (uint32_t)(rnd64() % n) : 0u; }
static uint8_t rnd8(void) { return (uint8_t)(rnd64() >> 56); }
static uint16_t rnd16(void) { return (uint16_t)(rnd64() >> 48); }

static float u2f(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static uint32_t f2u(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

static float rnd_f32(void)
{
    static const uint32_t special[] = {0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u,
                                       0x7F7FFFFFu, 0x00800000u, 0x00000001u, 0x3F800000u, 0xBF800000u};
    uint32_t c = rndn(10);
    if (c < 4) {
        return (float)((int32_t)rndn(2000001u) - 1000000) / 1000.0f;
    }
    if (c < 5) {
        return u2f(special[rndn((uint32_t)(sizeof special / sizeof special[0]))]);
    }
    {
        uint32_t u = rnd32();
        if (((u >> 23) & 0xFFu) == 0xFFu && (u & 0x007FFFFFu) != 0u) {
            u |= 0x00400000u; /* keep NaNs quiet: a signalling NaN is quieted by some hosts (and by Python) */
        }
        return u2f(u);
    }
}

static void rnd_bytes(uint8_t *p, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        p[i] = rnd8();
    }
}

/* ------------------------------------------------------------------ canonical JSON */

static void pr_hex(FILE *f, const char *name, const uint8_t *p, size_t n)
{
    size_t i;
    fprintf(f, "\"%s\":\"", name);
    for (i = 0; i < n; i++) {
        fprintf(f, "%02x", p[i]);
    }
    fputc('"', f);
}

static void pr_f(FILE *f, const char *name, float v) { fprintf(f, "\"%s\":%" PRIu32, name, f2u(v)); }

static void pr_fs(FILE *f, const char *name, const float *v, size_t n)
{
    size_t i;
    fprintf(f, "\"%s\":[", name);
    for (i = 0; i < n; i++) {
        fprintf(f, "%s%" PRIu32, i ? "," : "", f2u(v[i]));
    }
    fputc(']', f);
}

static void pr_u(FILE *f, const char *name, uint64_t v) { fprintf(f, "\"%s\":%" PRIu64, name, v); }

static void print_hello(FILE *f, const dp_hello_t *m)
{
    pr_u(f, "fw_major", m->fw_major); fputc(',', f);
    pr_u(f, "fw_minor", m->fw_minor); fputc(',', f);
    pr_u(f, "fw_patch", m->fw_patch); fputc(',', f);
    pr_u(f, "link_ver", m->link_ver); fputc(',', f);
    pr_hex(f, "hash_det", m->hash_det, DP_HASH_LEN); fputc(',', f);
    pr_hex(f, "hash_lm", m->hash_lm, DP_HASH_LEN); fputc(',', f);
    pr_hex(f, "hash_gaze", m->hash_gaze, DP_HASH_LEN); fputc(',', f);
    pr_u(f, "img_w", m->img_w); fputc(',', f);
    pr_u(f, "img_h", m->img_h); fputc(',', f);
    pr_u(f, "caps", m->caps);
}

static void print_frame(FILE *f, const dp_frame_t *m)
{
    pr_u(f, "frame_id", m->frame_id); fputc(',', f);
    pr_u(f, "t_cap_us", m->t_cap_us); fputc(',', f);
    pr_u(f, "flags", m->flags); fputc(',', f);
    pr_fs(f, "gaze", m->gaze, 3); fputc(',', f);
    pr_fs(f, "ray", m->ray, 3); fputc(',', f);
    pr_fs(f, "head_R", m->head_R, 9); fputc(',', f);
    pr_fs(f, "lid", m->lid, 2); fputc(',', f);
    pr_f(f, "resid", m->resid); fputc(',', f);
    pr_f(f, "r_drowsy", m->r_drowsy); fputc(',', f);
    pr_f(f, "head_pitch_deg", m->head_pitch_deg); fputc(',', f);
    pr_fs(f, "face_box", m->face_box, 4); fputc(',', f);
    pr_fs(f, "eye_px", m->eye_px, 2); fputc(',', f);
    pr_f(f, "iod_px", m->iod_px); fputc(',', f);
    pr_fs(f, "head_ypr_deg", m->head_ypr_deg, 3); fputc(',', f);
    pr_fs(f, "lm_box", m->lm_box, 4); fputc(',', f);
    pr_f(f, "mar", m->mar); fputc(',', f);
    pr_f(f, "presence", m->presence); fputc(',', f);
    pr_f(f, "det_score", m->det_score); fputc(',', f);
    pr_u(f, "face_luma", m->face_luma); fputc(',', f);
    pr_u(f, "scene_luma", m->scene_luma); fputc(',', f);
    pr_u(f, "orient_k", m->orient_k); fputc(',', f);
    pr_u(f, "img_w", m->img_w); fputc(',', f);
    pr_u(f, "img_h", m->img_h); fputc(',', f);
    pr_u(f, "proc_ms", m->proc_ms);
}

static void print_health(FILE *f, const dp_health_t *m)
{
    fprintf(f, "\"temp_c\":%d,", (int)m->temp_c);
    pr_u(f, "fps_x10", m->fps_x10); fputc(',', f);
    pr_u(f, "t_det_x10", m->t_det_x10); fputc(',', f);
    pr_u(f, "t_lm_x10", m->t_lm_x10); fputc(',', f);
    pr_u(f, "t_gaze_x10", m->t_gaze_x10); fputc(',', f);
    pr_u(f, "frames_dropped", m->frames_dropped); fputc(',', f);
    pr_u(f, "err_flags", m->err_flags); fputc(',', f);
    pr_u(f, "orient_k", m->orient_k); fputc(',', f);
    pr_u(f, "orient_locked", m->orient_locked); fputc(',', f);
    pr_u(f, "uptime_s", m->uptime_s);
}

static void print_view(FILE *f, const dp_view_t *m)
{
    pr_u(f, "pic_id", m->pic_id); fputc(',', f);
    pr_u(f, "chunk", m->chunk); fputc(',', f);
    pr_u(f, "nchunks", m->nchunks); fputc(',', f);
    pr_u(f, "frame_id", m->frame_id); fputc(',', f);
    pr_hex(f, "data", m->data, m->data_len);
}

static void print_log(FILE *f, const dp_log_t *m) { pr_hex(f, "text", (const uint8_t *)(const void *)m->text, m->len); }

static void print_ack(FILE *f, const dp_ack_t *m)
{
    pr_u(f, "ack_seq", m->ack_seq); fputc(',', f);
    pr_u(f, "status", m->status);
}

static void print_control(FILE *f, const dp_control_t *m)
{
    pr_u(f, "op", m->op);
    if (m->op == DP_OP_VIEW_START) {
        fputc(',', f);
        pr_u(f, "view_rate", m->view_rate);
    } else if (m->op == DP_OP_SET_ORIENT) {
        fputc(',', f);
        pr_u(f, "orient_k", m->orient_k);
    } else if (m->op == DP_OP_SET_LENS) {
        float l[6];
        l[0] = m->lens.fx; l[1] = m->lens.fy; l[2] = m->lens.cx; l[3] = m->lens.cy; l[4] = m->lens.k1; l[5] = m->lens.k2;
        fputc(',', f);
        pr_fs(f, "lens", l, 6);
    }
}

typedef union {
    dp_hello_t hello;
    dp_frame_t frame;
    dp_health_t health;
    dp_view_t view;
    dp_log_t log;
    dp_ack_t ack;
    dp_control_t control;
} any_msg_t;

static void print_msg(FILE *f, uint8_t type, const any_msg_t *m)
{
    switch (type) {
    case DP_T_HELLO: print_hello(f, &m->hello); break;
    case DP_T_FRAME: print_frame(f, &m->frame); break;
    case DP_T_HEALTH: print_health(f, &m->health); break;
    case DP_T_VIEW: print_view(f, &m->view); break;
    case DP_T_LOG: print_log(f, &m->log); break;
    case DP_T_ACK: print_ack(f, &m->ack); break;
    case DP_T_CONTROL: print_control(f, &m->control); break;
    default: break;
    }
}

static int decode_any(const dp_pkt_t *p, any_msg_t *m)
{
    switch (p->type) {
    case DP_T_HELLO: return dp_hello_decode(p, &m->hello);
    case DP_T_FRAME: return dp_frame_decode(p, &m->frame);
    case DP_T_HEALTH: return dp_health_decode(p, &m->health);
    case DP_T_VIEW: return dp_view_decode(p, &m->view);
    case DP_T_LOG: return dp_log_decode(p, &m->log);
    case DP_T_ACK: return dp_ack_decode(p, &m->ack);
    case DP_T_CONTROL: return dp_control_decode(p, &m->control);
    default: return DP_E_TYPE;
    }
}

static int decode_as(uint8_t type, const dp_pkt_t *p, any_msg_t *m)
{
    switch (type) {
    case DP_T_HELLO: return dp_hello_decode(p, &m->hello);
    case DP_T_FRAME: return dp_frame_decode(p, &m->frame);
    case DP_T_HEALTH: return dp_health_decode(p, &m->health);
    case DP_T_VIEW: return dp_view_decode(p, &m->view);
    case DP_T_LOG: return dp_log_decode(p, &m->log);
    case DP_T_ACK: return dp_ack_decode(p, &m->ack);
    case DP_T_CONTROL: return dp_control_decode(p, &m->control);
    default: return DP_E_TYPE;
    }
}

static size_t encode_any(uint8_t *out, size_t cap, uint8_t seq, uint8_t type, const any_msg_t *m)
{
    switch (type) {
    case DP_T_HELLO: return dp_hello_encode(out, cap, seq, &m->hello);
    case DP_T_FRAME: return dp_frame_encode(out, cap, seq, &m->frame);
    case DP_T_HEALTH: return dp_health_encode(out, cap, seq, &m->health);
    case DP_T_VIEW: return dp_view_encode(out, cap, seq, &m->view);
    case DP_T_LOG: return dp_log_encode(out, cap, seq, &m->log);
    case DP_T_ACK: return dp_ack_encode(out, cap, seq, &m->ack);
    case DP_T_CONTROL: return dp_control_encode(out, cap, seq, &m->control);
    default: return 0;
    }
}

static void print_pkt_line(FILE *f, const dp_pkt_t *p)
{
    any_msg_t m;
    int rc;
    memset(&m, 0, sizeof m);
    rc = decode_any(p, &m);
    fprintf(f, "{\"type\":%u,\"seq\":%u,\"len\":%u,\"rc\":%d", (unsigned)p->type, (unsigned)p->seq, (unsigned)p->len, rc);
    if (rc == DP_OK) {
        fputs(",\"msg\":{", f);
        print_msg(f, p->type, &m);
        fputc('}', f);
    } else {
        fputc(',', f);
        pr_hex(f, "payload", p->payload, p->len);
    }
    fputs("}\n", f);
}

/* ------------------------------------------------------------------ random messages */

static uint8_t g_scratch[DP_MAX_PAYLOAD];

static const uint8_t k_types[] = {DP_T_HELLO, DP_T_FRAME, DP_T_HEALTH, DP_T_VIEW, DP_T_LOG, DP_T_ACK, DP_T_CONTROL};

static void rnd_msg(uint8_t type, any_msg_t *m)
{
    int i;
    memset(m, 0, sizeof *m);
    switch (type) {
    case DP_T_HELLO:
        m->hello.fw_major = rnd8(); m->hello.fw_minor = rnd8(); m->hello.fw_patch = rnd8(); m->hello.link_ver = rnd8();
        rnd_bytes(m->hello.hash_det, DP_HASH_LEN); rnd_bytes(m->hello.hash_lm, DP_HASH_LEN);
        rnd_bytes(m->hello.hash_gaze, DP_HASH_LEN);
        m->hello.img_w = rnd16(); m->hello.img_h = rnd16(); m->hello.caps = rnd32();
        break;
    case DP_T_FRAME: {
        dp_frame_t *fr = &m->frame;
        fr->frame_id = rnd32(); fr->t_cap_us = rnd64(); fr->flags = rnd16();
        for (i = 0; i < 3; i++) { fr->gaze[i] = rnd_f32(); fr->ray[i] = rnd_f32(); fr->head_ypr_deg[i] = rnd_f32(); }
        for (i = 0; i < 9; i++) { fr->head_R[i] = rnd_f32(); }
        for (i = 0; i < 2; i++) { fr->lid[i] = rnd_f32(); fr->eye_px[i] = rnd_f32(); }
        for (i = 0; i < 4; i++) { fr->face_box[i] = rnd_f32(); fr->lm_box[i] = rnd_f32(); }
        fr->resid = rnd_f32(); fr->r_drowsy = rnd_f32(); fr->head_pitch_deg = rnd_f32(); fr->iod_px = rnd_f32();
        fr->mar = rnd_f32(); fr->presence = rnd_f32(); fr->det_score = rnd_f32();
        fr->face_luma = rnd8(); fr->scene_luma = rnd8(); fr->orient_k = rnd8();
        fr->img_w = rnd16(); fr->img_h = rnd16(); fr->proc_ms = rnd16();
        break;
    }
    case DP_T_HEALTH:
        m->health.temp_c = (int8_t)((int)rndn(256) - 128); m->health.fps_x10 = rnd16();
        m->health.t_det_x10 = rnd16(); m->health.t_lm_x10 = rnd16(); m->health.t_gaze_x10 = rnd16();
        m->health.frames_dropped = rnd32(); m->health.err_flags = rnd32();
        m->health.orient_k = rnd8(); m->health.orient_locked = rnd8(); m->health.uptime_s = rnd32();
        break;
    case DP_T_VIEW:
        m->view.pic_id = rnd16();
        m->view.nchunks = (uint8_t)(1u + rndn(255));
        m->view.chunk = (uint8_t)rndn(m->view.nchunks);
        m->view.frame_id = rnd32();
        m->view.data_len = (uint16_t)(rndn(4) == 0 ? DP_VIEW_CHUNK_MAX : 1u + rndn(DP_VIEW_CHUNK_MAX));
        rnd_bytes(g_scratch, m->view.data_len);
        m->view.data = g_scratch;
        break;
    case DP_T_LOG:
        m->log.len = (uint16_t)(rndn(4) == 0 ? DP_LOG_MAX : rndn(DP_LOG_MAX + 1u));
        rnd_bytes(g_scratch, m->log.len);
        m->log.text = (const char *)(const void *)g_scratch;
        break;
    case DP_T_ACK:
        m->ack.ack_seq = rnd8(); m->ack.status = (uint8_t)rndn(4);
        break;
    case DP_T_CONTROL: {
        dp_control_t *c = &m->control;
        c->op = (uint8_t)(1u + rndn(8));
        if (c->op == DP_OP_VIEW_START) {
            c->view_rate = (uint8_t)(1u + rndn(DP_VIEW_RATE_MAX));
        } else if (c->op == DP_OP_SET_ORIENT) {
            c->orient_k = rndn(5) == 4 ? (uint8_t)DP_ORIENT_AUTO : (uint8_t)rndn(4);
        } else if (c->op == DP_OP_SET_LENS) {
            c->lens.fx = 100.0f + (float)rndn(100000) / 100.0f;
            c->lens.fy = 100.0f + (float)rndn(100000) / 100.0f;
            c->lens.cx = (float)rndn(64000) / 100.0f;
            c->lens.cy = (float)rndn(48000) / 100.0f;
            c->lens.k1 = ((float)rndn(20001) - 10000.0f) / 10000.0f;
            c->lens.k2 = ((float)rndn(20001) - 10000.0f) / 10000.0f;
        }
        break;
    }
    default:
        break;
    }
}

/* ------------------------------------------------------------------ selftest */

static int g_fail = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);          \
            g_fail++;                                                             \
        }                                                                         \
    } while (0)

static int feed(dp_rx_t *rx, const uint8_t *p, size_t n, dp_pkt_t *got, uint8_t *got_payload, int max)
{
    size_t i;
    int k = 0;
    dp_pkt_t pk;
    for (i = 0; i < n; i++) {
        dp_rx_push(rx, p[i]);
        while (dp_rx_poll(rx, &pk)) {
            if (k < max) {
                got[k] = pk;
                memcpy(got_payload + (size_t)k * DP_MAX_PAYLOAD, pk.payload, pk.len);
                got[k].payload = got_payload + (size_t)k * DP_MAX_PAYLOAD;
            }
            k++;
        }
    }
    return k;
}

static int all_zero(const uint8_t *p, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        if (p[i]) {
            return 0;
        }
    }
    return 1;
}

static uint8_t g_pay[8 * DP_MAX_PAYLOAD];

static void selftest_crc(void)
{
    static const uint8_t a[] = "123456789";
    uint8_t all[256];
    int i;
    for (i = 0; i < 256; i++) {
        all[i] = (uint8_t)i;
    }
    CHECK(dp_crc16(a, 9) == 0x29B1u);
    CHECK(dp_crc16(a, 0) == 0xFFFFu);
    CHECK(dp_crc16((const uint8_t *)"A", 1) == 0xB915u);
    CHECK(dp_crc16((const uint8_t *)"\0", 1) == 0xE1F0u);
    CHECK(dp_crc16(all, 256) == 0x3FBDu);
    CHECK(dp_crc16_update(dp_crc16(a, 4), a + 4, 5) == 0x29B1u);
}

static void selftest_packets(void)
{
    uint8_t out[DP_MAX_PACKET + 8];
    uint8_t pay[DP_MAX_PAYLOAD + 1];
    dp_rx_t rx;
    dp_pkt_t got[8];
    size_t n;
    memset(pay, 0x5A, sizeof pay);
    CHECK(dp_packet_encode(out, sizeof out, 1, 2, pay, DP_MAX_PAYLOAD + 1u) == 0);
    CHECK(dp_packet_encode(out, DP_MAX_PAYLOAD + 8u, 1, 2, pay, DP_MAX_PAYLOAD) == 0);
    n = dp_packet_encode(out, sizeof out, 0x05, 7, pay, DP_MAX_PAYLOAD);
    CHECK(n == DP_MAX_PACKET);
    CHECK(out[0] == 0xA5 && out[1] == 0x5A && out[2] == 1 && out[3] == 5 && out[4] == 7 && out[5] == 0x00 && out[6] == 0x04);
    dp_rx_init(&rx);
    CHECK(feed(&rx, out, n, got, g_pay, 8) == 1);
    CHECK(got[0].len == DP_MAX_PAYLOAD && got[0].type == 5 && got[0].seq == 7 && memcmp(got[0].payload, pay, DP_MAX_PAYLOAD) == 0);
    /* in-place payload */
    memset(out + DP_HDR_LEN, 0x11, 3);
    n = dp_packet_encode(out, sizeof out, 9, 1, out + DP_HDR_LEN, 3);
    CHECK(n == 12 && out[7] == 0x11 && out[9] == 0x11);
    /* zero-length payload */
    n = dp_packet_encode(out, sizeof out, 0x05, 0, NULL, 0);
    CHECK(n == DP_OVERHEAD);
    dp_rx_init(&rx);
    CHECK(feed(&rx, out, n, got, g_pay, 8) == 1 && got[0].len == 0);
}

static void selftest_decoder(void)
{
    uint8_t s[4096];
    uint8_t pa[16], pb[16];
    size_t n = 0, na, nb;
    dp_rx_t rx;
    dp_pkt_t got[8];
    int k;
    memset(pa, 0xA5, sizeof pa); /* payload full of sync bytes */
    memset(pb, 0x5A, sizeof pb);
    na = dp_packet_encode(pa + 0, 0, 0, 0, NULL, 0); /* cap 0 -> 0 */
    CHECK(na == 0);
    /* garbage, A, B back to back, garbage containing a false sync with a large len, then C */
    memcpy(s + n, "\x00\xA5\xA5\x5A\x02\xA5", 6);
    n += 6;
    na = dp_packet_encode(s + n, sizeof s - n, DP_T_LOG, 1, pa, sizeof pa);
    n += na;
    nb = dp_packet_encode(s + n, sizeof s - n, DP_T_LOG, 2, pb, sizeof pb);
    n += nb;
    memcpy(s + n, "\xA5\x5A\x01\x05\x00\xE8\x03", 7); /* claims 1000 bytes */
    n += 7;
    n += dp_packet_encode(s + n, sizeof s - n, DP_T_LOG, 3, pa, 4);
    dp_rx_init(&rx);
    k = feed(&rx, s, n, got, g_pay, 8);
    CHECK(k == 2); /* the third is hidden behind the false sync until more bytes or an idle */
    CHECK(got[0].seq == 1 && got[1].seq == 2);
    CHECK(dp_rx_pending(&rx) > 0);
    dp_rx_idle(&rx);
    k = 0;
    {
        dp_pkt_t pk;
        while (dp_rx_poll(&rx, &pk)) {
            CHECK(pk.seq == 3 && pk.len == 4);
            k++;
        }
    }
    CHECK(k == 1);
    CHECK(rx.stats.err_timeout == 1);
    CHECK(rx.stats.err_ver == 1); /* A5 5A 02 */
    CHECK(rx.stats.packets == 3);
    CHECK(dp_rx_pending(&rx) == 0);

    /* the same stream, but 1000 more bytes of zeros instead of the idle call also uncovers it */
    dp_rx_init(&rx);
    memset(s + n, 0, 1100);
    k = feed(&rx, s, n + 1100, got, g_pay, 8);
    CHECK(k == 3 && got[2].seq == 3);
    CHECK(rx.stats.err_crc == 1);

    /* len over 1024 */
    dp_rx_init(&rx);
    memcpy(s, "\xA5\x5A\x01\x05\x00\x01\x04", 7);
    k = feed(&rx, s, 7, got, g_pay, 8);
    CHECK(k == 0 && rx.stats.err_len == 1 && dp_rx_pending(&rx) == 0);

    /* push without poll: never overflows, keeps the newest bytes */
    dp_rx_init(&rx);
    {
        int i;
        dp_pkt_t pk;
        for (i = 0; i < 5000; i++) {
            dp_rx_push(&rx, (uint8_t)i);
        }
        CHECK(dp_rx_pending(&rx) == DP_MAX_PACKET);
        n = dp_packet_encode(s, sizeof s, DP_T_ACK, 9, (const uint8_t *)"\x01\x00", 2);
        for (i = 0; i < (int)n; i++) {
            dp_rx_push(&rx, s[i]);
        }
        k = 0;
        while (dp_rx_poll(&rx, &pk)) {
            k += (pk.seq == 9);
        }
        CHECK(k == 1);
    }
}

/* Privacy invariant of the decoder: every byte outside [head, tail) is zero. */
static int rx_outside_zero(const dp_rx_t *rx)
{
    return all_zero(rx->buf, rx->head) && all_zero(rx->buf + rx->tail, sizeof rx->buf - rx->tail);
}

static size_t count_byte(const uint8_t *p, size_t n, uint8_t b)
{
    size_t i, c = 0;
    for (i = 0; i < n; i++) {
        c += (p[i] == b);
    }
    return c;
}

static void selftest_decoder_wipe(void)
{
    static uint8_t jpg[DP_VIEW_MAX_BYTES];
    static dp_rx_t rx;
    uint8_t out[DP_MAX_PACKET];
    dp_pkt_t pk;
    dp_frame_t f;
    size_t n, i;
    uint8_t c;
    int k, ok = 1;
    memset(jpg, 0x5C, sizeof jpg); /* 0x5C does not occur in the VIEW headers or CRCs below (checked by the counts) */
    dp_rx_init(&rx);
    CHECK(all_zero(rx.buf, sizeof rx.buf));
    /* a full 7-chunk picture, then FRAME packets: no picture byte may stay in the decoder */
    for (c = 0; c < 7; c++) {
        n = dp_view_encode_chunk(out, sizeof out, c, 1, 1, jpg, sizeof jpg, c);
        CHECK(n > 0);
        for (i = 0; i < n; i++) {
            dp_rx_push(&rx, out[i]);
            while (dp_rx_poll(&rx, &pk)) {
                CHECK(pk.type == DP_T_VIEW && pk.payload[DP_VIEW_HDR_LEN] == 0x5C); /* still valid until the next call */
            }
            ok &= rx_outside_zero(&rx);
        }
    }
    CHECK(ok);
    (void)dp_rx_poll(&rx, &pk); /* the next call drops and wipes the last chunk */
    CHECK(count_byte(rx.buf, sizeof rx.buf, 0x5C) == 0 && all_zero(rx.buf, sizeof rx.buf));
    memset(&f, 0, sizeof f);
    for (k = 0; k < 10; k++) {
        f.frame_id = (uint32_t)k;
        n = dp_frame_encode(out, sizeof out, (uint8_t)k, &f);
        for (i = 0; i < n; i++) {
            dp_rx_push(&rx, out[i]);
            while (dp_rx_poll(&rx, &pk)) {
            }
        }
    }
    CHECK(count_byte(rx.buf, sizeof rx.buf, 0x5C) == 0);
    /* half a chunk in flight, then a reset (the XIAO's view stop): the whole buffer is wiped */
    n = dp_view_encode_chunk(out, sizeof out, 9, 2, 2, jpg, sizeof jpg, 0);
    for (i = 0; i < n / 2u; i++) {
        dp_rx_push(&rx, out[i]);
        while (dp_rx_poll(&rx, &pk)) {
        }
    }
    CHECK(count_byte(rx.buf, sizeof rx.buf, 0x5C) > 0);
    dp_rx_reset(&rx);
    CHECK(all_zero(rx.buf, sizeof rx.buf) && dp_rx_pending(&rx) == 0);
    /* random garbage with syncs and false headers, pushed with and without polling: the invariant always holds */
    dp_rx_init(&rx);
    ok = 1;
    for (k = 0; k < 200000; k++) {
        uint8_t b = (rndn(8) == 0) ? (uint8_t)DP_SYNC0 : (rndn(8) == 0) ? (uint8_t)DP_SYNC1 : (rndn(4) == 0) ? 1u : rnd8();
        dp_rx_push(&rx, b);
        if (rndn(50) != 0) {
            while (dp_rx_poll(&rx, &pk)) {
            }
        }
        if (rndn(500) == 0) {
            dp_rx_idle(&rx);
        }
        ok &= rx_outside_zero(&rx);
    }
    CHECK(ok);
    /* dp_wipe */
    memset(out, 0x77, sizeof out);
    dp_wipe(out, sizeof out);
    CHECK(all_zero(out, sizeof out));
    dp_wipe(NULL, 5);
}

static void selftest_idle_rules(void)
{
    uint8_t out[64];
    dp_rx_t rx;
    dp_pkt_t pk;
    size_t n, i;
    int k;
    /* idle before poll on a complete packet: the packet is kept and poll returns it */
    n = dp_packet_encode(out, sizeof out, DP_T_ACK, 4, (const uint8_t *)"\x04\x00", 2);
    dp_rx_init(&rx);
    for (i = 0; i < n; i++) {
        dp_rx_push(&rx, out[i]);
    }
    dp_rx_idle(&rx);
    k = 0;
    while (dp_rx_poll(&rx, &pk)) {
        k += (pk.seq == 4 && pk.type == DP_T_ACK);
    }
    CHECK(k == 1 && rx.stats.err_timeout == 0);
    /* idle on a decidable bad candidate (CRC wrong) changes nothing either: poll fails it */
    out[n - 1] ^= 0xFFu;
    dp_rx_init(&rx);
    for (i = 0; i < n; i++) {
        dp_rx_push(&rx, out[i]);
    }
    dp_rx_idle(&rx);
    CHECK(rx.stats.err_timeout == 0 && dp_rx_pending(&rx) == n);
    CHECK(dp_rx_poll(&rx, &pk) == 0 && rx.stats.err_crc == 1 && dp_rx_pending(&rx) == 0);
    /* a packet split by a quiet gap (idle called in the middle) is failed: senders write packets in one piece */
    out[n - 1] ^= 0xFFu;
    dp_rx_init(&rx);
    k = 0;
    for (i = 0; i < n; i++) {
        dp_rx_push(&rx, out[i]);
        while (dp_rx_poll(&rx, &pk)) {
            k++;
        }
        if (i == 4) {
            dp_rx_idle(&rx);
        }
    }
    CHECK(k == 0 && rx.stats.err_timeout == 1);
}

static void selftest_layout(void)
{
    dp_frame_t f;
    dp_health_t h;
    uint8_t p[DP_FRAME_LEN + 4];
    dp_frame_t g;
    dp_health_t hh;
    memset(&f, 0, sizeof f);
    f.frame_id = 0x04030201u;
    f.t_cap_us = 0x0C0B0A0908070605ull;
    f.flags = 0x0E0Du;
    f.gaze[0] = 1.0f;
    f.det_score = -2.0f;
    f.face_luma = 0xAA;
    f.scene_luma = 0xBB;
    f.orient_k = 3;
    f.img_w = 640;
    f.img_h = 480;
    f.proc_ms = 0x1234;
    CHECK(dp_frame_pack(&f, p, sizeof p) == DP_FRAME_LEN);
    CHECK(p[0] == 1 && p[3] == 4 && p[4] == 5 && p[11] == 0x0C && p[12] == 0x0D && p[13] == 0x0E);
    CHECK(p[14] == 0x00 && p[15] == 0x00 && p[16] == 0x80 && p[17] == 0x3F); /* gaze[0] = 1.0f at offset 14 */
    CHECK(p[158] == 0x00 && p[161] == 0xC0);                                 /* det_score = -2.0f at 158 */
    CHECK(p[162] == 0xAA && p[163] == 0xBB && p[164] == 3);
    CHECK(p[165] == 0x80 && p[166] == 0x02 && p[167] == 0xE0 && p[168] == 0x01 && p[169] == 0x34 && p[170] == 0x12);
    CHECK(dp_frame_pack(&f, p, DP_FRAME_LEN - 1u) == 0);
    CHECK(dp_frame_unpack(p, DP_FRAME_LEN, &g) == DP_OK && g.proc_ms == 0x1234 && g.t_cap_us == f.t_cap_us);
    CHECK(dp_frame_unpack(p, DP_FRAME_LEN - 1u, &g) == DP_E_LEN);
    memset(&h, 0, sizeof h);
    h.temp_c = -5;
    h.uptime_s = 0xDEADBEEFu;
    CHECK(dp_health_pack(&h, p, sizeof p) == DP_HEALTH_LEN);
    CHECK(p[0] == 0xFB && p[19] == 0xEF && p[22] == 0xDE);
    CHECK(dp_health_unpack(p, DP_HEALTH_LEN, &hh) == DP_OK && hh.temp_c == -5 && hh.uptime_s == 0xDEADBEEFu);
}

static void selftest_messages(void)
{
    uint8_t out[DP_MAX_PACKET];
    dp_rx_t rx;
    dp_pkt_t got[2];
    int t, rep;
    for (t = 0; t < 7; t++) {
        for (rep = 0; rep < 50; rep++) {
            any_msg_t m, d;
            size_t n;
            uint8_t type = k_types[t];
            rnd_msg(type, &m);
            n = encode_any(out, sizeof out, (uint8_t)rep, type, &m);
            CHECK(n > 0);
            dp_rx_init(&rx);
            CHECK(feed(&rx, out, n, got, g_pay, 2) == 1);
            memset(&d, 0, sizeof d);
            CHECK(decode_any(&got[0], &d) == DP_OK);
            /* re-encode the decoded message: must give the same bytes */
            {
                uint8_t again[DP_MAX_PACKET];
                size_t n2 = encode_any(again, sizeof again, (uint8_t)rep, type, &d);
                CHECK(n2 == n && memcmp(again, out, n) == 0);
            }
            /* the decoder for this type refuses the same payload under another type */
            got[0].type = (uint8_t)(type == DP_T_HELLO ? DP_T_FRAME : DP_T_HELLO);
            CHECK(decode_as(type, &got[0], &d) == DP_E_TYPE);
        }
    }
    /* every decoder refuses a packet of another type */
    {
        dp_pkt_t p;
        dp_hello_t h;
        dp_frame_t f;
        dp_ack_t a;
        uint8_t z[DP_FRAME_LEN];
        memset(z, 0, sizeof z);
        p.ver = 1; p.seq = 0; p.payload = z;
        p.type = DP_T_FRAME; p.len = DP_HELLO_LEN;
        CHECK(dp_hello_decode(&p, &h) == DP_E_TYPE);
        p.type = DP_T_HELLO; p.len = DP_FRAME_LEN;
        CHECK(dp_frame_decode(&p, &f) == DP_E_TYPE);
        p.type = DP_T_ACK; p.len = 3;
        CHECK(dp_ack_decode(&p, &a) == DP_E_LEN);
    }
}

static void selftest_control(void)
{
    dp_control_t c, d;
    uint8_t p[32];
    uint8_t op;
    for (op = 1; op <= 8; op++) {
        memset(&c, 0, sizeof c);
        c.op = op;
        c.view_rate = 4;
        c.orient_k = 255;
        c.lens.fx = 500.0f; c.lens.fy = 501.0f; c.lens.cx = 320.0f; c.lens.cy = 240.0f; c.lens.k1 = -0.1f; c.lens.k2 = 0.01f;
        CHECK(dp_control_pack(&c, p, sizeof p) == dp_control_len(op));
        CHECK(dp_control_unpack(p, dp_control_len(op), &d) == DP_OK && d.op == op);
        CHECK(dp_control_unpack(p, dp_control_len(op) + 1u, &d) == DP_E_LEN);
        if (dp_control_len(op) > 1u) {
            CHECK(dp_control_unpack(p, 1, &d) == DP_E_LEN);
        }
    }
    p[0] = 0; CHECK(dp_control_unpack(p, 1, &d) == DP_E_OP);
    p[0] = 9; CHECK(dp_control_unpack(p, 1, &d) == DP_E_OP);
    CHECK(dp_control_unpack(p, 0, &d) == DP_E_LEN);
    p[0] = DP_OP_VIEW_START; p[1] = 0; CHECK(dp_control_unpack(p, 2, &d) == DP_E_RANGE);
    p[1] = DP_VIEW_RATE_MAX + 1u; CHECK(dp_control_unpack(p, 2, &d) == DP_E_RANGE);
    CHECK(dp_control_ack_status(dp_control_unpack(p, 2, &d)) == DP_ACK_BAD_ARG);
    p[1] = DP_VIEW_RATE_MAX; CHECK(dp_control_unpack(p, 2, &d) == DP_OK && d.view_rate == DP_VIEW_RATE_MAX);
    p[1] = 1; CHECK(dp_control_unpack(p, 2, &d) == DP_OK && d.view_rate == 1);
    p[0] = DP_OP_SET_ORIENT; p[1] = 4; CHECK(dp_control_unpack(p, 2, &d) == DP_E_RANGE);
    p[1] = 254; CHECK(dp_control_unpack(p, 2, &d) == DP_E_RANGE);
    p[1] = 3; CHECK(dp_control_unpack(p, 2, &d) == DP_OK && d.orient_k == 3);
    memset(&c, 0, sizeof c);
    c.op = DP_OP_SET_LENS; c.lens.fx = 500.0f; c.lens.fy = 500.0f;
    CHECK(dp_control_pack(&c, p, sizeof p) == 25u);
    c.lens.k2 = u2f(0x7FC00000u); CHECK(dp_control_pack(&c, p, sizeof p) == 0);
    c.lens.k2 = u2f(0x7F800000u); CHECK(dp_control_pack(&c, p, sizeof p) == 0);
    c.lens.k2 = 0.0f; c.lens.fx = 0.0f; CHECK(dp_control_pack(&c, p, sizeof p) == 0);
    c.lens.fx = -1.0f; CHECK(dp_control_pack(&c, p, sizeof p) == 0);
    /* a NaN lens on the wire is refused by the decoder */
    c.lens.fx = 500.0f; CHECK(dp_control_pack(&c, p, sizeof p) == 25u);
    p[1 + 4 * 4 + 3] = 0x7F; p[1 + 4 * 4 + 2] = 0xC0; p[1 + 4 * 4 + 1] = 0; p[1 + 4 * 4] = 0; /* k1 = NaN */
    CHECK(dp_control_unpack(p, 25, &d) == DP_E_RANGE);
    c.op = 0; CHECK(dp_control_pack(&c, p, sizeof p) == 0);
    c.op = DP_OP_VIEW_START; c.view_rate = 0; CHECK(dp_control_pack(&c, p, sizeof p) == 0);
    c.view_rate = DP_VIEW_RATE_MAX + 1u; CHECK(dp_control_pack(&c, p, sizeof p) == 0);
    c.view_rate = DP_VIEW_RATE_MAX; CHECK(dp_control_pack(&c, p, sizeof p) == 2u && p[1] == DP_VIEW_RATE_MAX);
    CHECK(dp_control_ack_status(DP_OK) == DP_ACK_OK);
    CHECK(dp_control_ack_status(DP_E_OP) == DP_ACK_UNKNOWN_OP);
    CHECK(dp_control_ack_status(DP_E_LEN) == DP_ACK_BAD_ARG);
    CHECK(dp_control_ack_status(DP_E_RANGE) == DP_ACK_BAD_ARG);
}

static dp_view_rx_t g_vrx;

static void selftest_view(void)
{
    uint8_t jpeg[DP_VIEW_MAX_BYTES + 1000];
    uint8_t out[DP_MAX_PACKET];
    dp_rx_t rx;
    dp_pkt_t got[2];
    dp_view_t v;
    size_t len;
    uint32_t fid;
    uint16_t pid;
    const uint8_t *pic;
    uint8_t i, n;
    rnd_bytes(jpeg, sizeof jpeg);
    CHECK(dp_view_nchunks(0) == 0 && dp_view_nchunks(1) == 1 && dp_view_nchunks(1000) == 1 && dp_view_nchunks(1001) == 2);
    CHECK(dp_view_nchunks(6144) == 7 && dp_view_nchunks(6145) == 0);
    dp_view_rx_init(&g_vrx);
    /* a full 6144-byte picture goes through the packet layer */
    n = dp_view_nchunks(6144);
    for (i = 0; i < n; i++) {
        size_t pn = dp_view_encode_chunk(out, sizeof out, i, 77, 1234, jpeg, 6144, i);
        int rc;
        CHECK(pn > 0);
        dp_rx_init(&rx);
        CHECK(feed(&rx, out, pn, got, g_pay, 2) == 1);
        CHECK(dp_view_decode(&got[0], &v) == DP_OK);
        rc = dp_view_rx_push(&g_vrx, &v);
        CHECK(rc == (i + 1u == n ? 1 : 0));
    }
    pic = dp_view_rx_picture(&g_vrx, &len, &fid, &pid);
    CHECK(pic != NULL && len == 6144 && fid == 1234 && pid == 77 && memcmp(pic, jpeg, 6144) == 0);
    dp_view_rx_release(&g_vrx);
    CHECK(all_zero(g_vrx.buf, sizeof g_vrx.buf) && dp_view_rx_picture(&g_vrx, &len, NULL, NULL) == NULL);
    CHECK(dp_view_encode_chunk(out, sizeof out, 0, 1, 1, jpeg, 6145, 0) == 0);
    CHECK(dp_view_encode_chunk(out, sizeof out, 0, 1, 1, jpeg, 6144, 7) == 0);

    /* missing middle chunk: dropped and wiped */
    v.pic_id = 5; v.nchunks = 3; v.frame_id = 9; v.data_len = 1000;
    v.chunk = 0; v.data = jpeg; CHECK(dp_view_rx_push(&g_vrx, &v) == 0);
    v.chunk = 2; v.data = jpeg + 2000; CHECK(dp_view_rx_push(&g_vrx, &v) == DP_E_ORDER);
    CHECK(all_zero(g_vrx.buf, sizeof g_vrx.buf) && g_vrx.state == 0);
    /* restart in the middle: the unfinished picture is dropped, the new one completes */
    v.chunk = 0; CHECK(dp_view_rx_push(&g_vrx, &v) == 0);
    v.pic_id = 6; v.nchunks = 1; v.data_len = 10; CHECK(dp_view_rx_push(&g_vrx, &v) == 1);
    CHECK(dp_view_rx_picture(&g_vrx, &len, &fid, &pid) != NULL && len == 10 && pid == 6);
    /* a new chunk after a completed picture replaces it */
    v.pic_id = 7; v.nchunks = 2; v.data_len = 1000; v.chunk = 0;
    CHECK(dp_view_rx_push(&g_vrx, &v) == 0 && dp_view_rx_picture(&g_vrx, &len, NULL, NULL) == NULL);
    /* frame_id mismatch */
    v.chunk = 1; v.frame_id = 10; CHECK(dp_view_rx_push(&g_vrx, &v) == DP_E_ORDER);
    /* over 6144 bytes: 7 chunks of 1000 */
    v.pic_id = 8; v.nchunks = 7; v.frame_id = 1;
    for (i = 0; i < 6; i++) {
        v.chunk = i; v.data = jpeg + (size_t)i * 1000u;
        CHECK(dp_view_rx_push(&g_vrx, &v) == 0);
    }
    v.chunk = 6; CHECK(dp_view_rx_push(&g_vrx, &v) == DP_E_RANGE);
    CHECK(all_zero(g_vrx.buf, sizeof g_vrx.buf) && g_vrx.state == 0);
    /* stray chunk with no picture */
    v.chunk = 3; CHECK(dp_view_rx_push(&g_vrx, &v) == DP_E_ORDER);
    /* invalid fields */
    v.chunk = 0; v.data_len = 0; CHECK(dp_view_rx_push(&g_vrx, &v) == DP_E_RANGE);
    v.data_len = 1001; CHECK(dp_view_rx_push(&g_vrx, &v) == DP_E_RANGE);
    v.data_len = 5; v.nchunks = 0; CHECK(dp_view_rx_push(&g_vrx, &v) == DP_E_RANGE);
    /* reset wipes a partial picture */
    v.nchunks = 2; v.chunk = 0; CHECK(dp_view_rx_push(&g_vrx, &v) == 0);
    CHECK(!all_zero(g_vrx.buf, sizeof g_vrx.buf));
    dp_view_rx_reset(&g_vrx);
    CHECK(all_zero(g_vrx.buf, sizeof g_vrx.buf) && g_vrx.state == 0 && g_vrx.len == 0);
    /* VIEW unpack limits */
    {
        uint8_t p[DP_VIEW_HDR_LEN + DP_VIEW_CHUNK_MAX + 1];
        memset(p, 0, sizeof p);
        p[3] = 1;
        CHECK(dp_view_unpack(p, DP_VIEW_HDR_LEN, &v) == DP_E_LEN);
        CHECK(dp_view_unpack(p, DP_VIEW_HDR_LEN + 1u, &v) == DP_OK);
        CHECK(dp_view_unpack(p, DP_VIEW_HDR_LEN + DP_VIEW_CHUNK_MAX, &v) == DP_OK);
        CHECK(dp_view_unpack(p, DP_VIEW_HDR_LEN + DP_VIEW_CHUNK_MAX + 1u, &v) == DP_E_LEN);
        p[2] = 1; /* chunk 1 of 1 */
        CHECK(dp_view_unpack(p, DP_VIEW_HDR_LEN + 1u, &v) == DP_E_RANGE);
        p[2] = 0; p[3] = 0;
        CHECK(dp_view_unpack(p, DP_VIEW_HDR_LEN + 1u, &v) == DP_E_RANGE);
    }
}

static int cmd_selftest(void)
{
    g_rng = 12345;
    selftest_crc();
    selftest_packets();
    selftest_decoder();
    selftest_decoder_wipe();
    selftest_idle_rules();
    selftest_layout();
    selftest_messages();
    selftest_control();
    selftest_view();
    if (g_fail) {
        fprintf(stderr, "selftest: %d failures\n", g_fail);
        return 1;
    }
    printf("selftest: ok\n");
    return 0;
}

/* ------------------------------------------------------------------ crc / gen / dump */

static uint8_t *read_all(FILE *f, size_t *n)
{
    size_t cap = 1u << 16, len = 0;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) {
        return NULL;
    }
    for (;;) {
        size_t r;
        if (len == cap) {
            uint8_t *nb;
            cap *= 2;
            nb = (uint8_t *)realloc(buf, cap);
            if (!nb) {
                free(buf);
                return NULL;
            }
            buf = nb;
        }
        r = fread(buf + len, 1, cap - len, f);
        if (r == 0) {
            break;
        }
        len += r;
    }
    *n = len;
    return buf;
}

static int cmd_crc(void)
{
    size_t n;
    uint8_t *b = read_all(stdin, &n);
    if (!b) {
        return 2;
    }
    printf("0x%04X\n", (unsigned)dp_crc16(b, n));
    free(b);
    return 0;
}

static int cmd_gen(uint64_t seed, long count, const char *bin, const char *jsonl)
{
    FILE *fb = fopen(bin, "wb");
    FILE *fj = fopen(jsonl, "w");
    long i;
    uint8_t out[DP_MAX_PACKET];
    if (!fb || !fj) {
        return 2;
    }
    g_rng = seed;
    for (i = 0; i < count; i++) {
        any_msg_t m;
        uint8_t type = k_types[rndn(7)];
        size_t n;
        rnd_msg(type, &m);
        n = encode_any(out, sizeof out, (uint8_t)i, type, &m);
        if (n == 0) {
            fprintf(stderr, "gen: encode failed for type %u\n", (unsigned)type);
            return 1;
        }
        fwrite(out, 1, n, fb);
        fprintf(fj, "{\"type\":%u,\"seq\":%u,\"len\":%u,\"rc\":0,\"msg\":{", (unsigned)type, (unsigned)(uint8_t)i,
                (unsigned)(n - DP_OVERHEAD));
        print_msg(fj, type, &m);
        fputs("}}\n", fj);
    }
    fclose(fb);
    fclose(fj);
    return 0;
}

static void dump_pkt(const dp_pkt_t *p, dp_view_rx_t *vrx)
{
    print_pkt_line(stdout, p);
    if (p->type == DP_T_VIEW) {
        dp_view_t v;
        if (dp_view_decode(p, &v) == DP_OK) {
            int rc = dp_view_rx_push(vrx, &v);
            if (rc == 1) {
                size_t len;
                uint32_t fid;
                uint16_t pid;
                const uint8_t *pic = dp_view_rx_picture(vrx, &len, &fid, &pid);
                printf("{\"view_complete\":{\"pic_id\":%u,\"frame_id\":%" PRIu32 ",", (unsigned)pid, fid);
                pr_hex(stdout, "data", pic, len);
                printf("}}\n");
                dp_view_rx_release(vrx);
            } else if (rc < 0) {
                printf("{\"view_drop\":%d}\n", rc);
            }
        }
    }
}

static int cmd_dump(long idle_every, int flush)
{
    size_t n, i;
    uint8_t *b = read_all(stdin, &n);
    static dp_rx_t rx;
    static dp_view_rx_t vrx;
    dp_pkt_t p;
    if (!b) {
        return 2;
    }
    dp_rx_init(&rx);
    dp_view_rx_init(&vrx);
    for (i = 0; i < n; i++) {
        dp_rx_push(&rx, b[i]);
        while (dp_rx_poll(&rx, &p)) {
            dump_pkt(&p, &vrx);
        }
        if (idle_every > 0 && (i + 1u) % (size_t)idle_every == 0 && dp_rx_pending(&rx)) {
            dp_rx_idle(&rx);
            while (dp_rx_poll(&rx, &p)) {
                dump_pkt(&p, &vrx);
            }
        }
    }
    if (flush) {
        while (dp_rx_pending(&rx)) {
            dp_rx_idle(&rx);
            while (dp_rx_poll(&rx, &p)) {
                dump_pkt(&p, &vrx);
            }
        }
    }
    printf("{\"stats\":{\"packets\":%" PRIu32 ",\"err_ver\":%" PRIu32 ",\"err_len\":%" PRIu32 ",\"err_crc\":%" PRIu32
           ",\"err_timeout\":%" PRIu32 ",\"skipped\":%" PRIu32 "},\"pending\":%u,\"view_completed\":%" PRIu32
           ",\"view_dropped\":%" PRIu32 "}\n",
           rx.stats.packets, rx.stats.err_ver, rx.stats.err_len, rx.stats.err_crc, rx.stats.err_timeout, rx.stats.skipped,
           (unsigned)dp_rx_pending(&rx), vrx.completed, vrx.dropped);
    free(b);
    return 0;
}

/* ------------------------------------------------------------------ fuzz */

typedef struct {
    size_t off; /* offset in the stream */
    size_t len;
} span_t;

typedef struct {
    size_t off;  /* offset in the stream */
    size_t len;  /* original packet length */
    size_t opos; /* offset of the original bytes in the copy buffer */
} corrupt_t;

static int same_pkt(const dp_pkt_t *p, const uint8_t *raw, size_t rawlen)
{
    return rawlen == (size_t)p->len + DP_OVERHEAD && raw[3] == p->type && raw[4] == p->seq &&
           memcmp(raw + DP_HDR_LEN, p->payload, p->len) == 0;
}

static int cmd_fuzz(uint64_t seed, long scale)
{
    static dp_rx_t rx;
    static uint8_t stream[1u << 20];
    static span_t intact[1u << 14];
    static dp_view_rx_t vrx;
    uint8_t pk[DP_MAX_PACKET];
    dp_pkt_t p;
    long i;
    int hard_fail = 0;
    /* results */
    uint64_t garbage_bytes = 0, garbage_accepts = 0;
    uint64_t cand = 0, cand_accepts = 0;
    uint64_t flip_trials = 0, flip_accepts = 0;
    uint64_t trunc_trials = 0, trunc_accepts_alone = 0, flip4_trials = 0, flip4_accepts = 0;
    uint64_t s_intact = 0, s_recovered = 0, s_missing = 0, s_false = 0, s_stale_ok = 0, s_corrupt = 0, s_bytes = 0;
    uint64_t s_unexplained = 0, s_trunc = 0, s_trunc_last = 0;
    uint64_t v_pics = 0, v_complete = 0, v_bad = 0;
    uint64_t api_calls = 0;

    g_rng = seed;

    /* 1. pure random garbage: any accepted packet is a false accept (expected rate ~1.4e-14 per byte) */
    dp_rx_init(&rx);
    for (i = 0; i < scale * (1L << 20); i++) {
        dp_rx_push(&rx, rnd8());
        while (dp_rx_poll(&rx, &p)) {
            garbage_accepts++;
        }
        garbage_bytes++;
    }

    /* 2. candidates with a valid header and random payload and CRC: the accept rate must be 2^-16 */
    for (i = 0; i < scale * 1000000L; i++) {
        size_t len = rndn(33), k;
        dp_rx_reset(&rx);
        pk[0] = DP_SYNC0; pk[1] = DP_SYNC1; pk[2] = DP_LINK_VERSION; pk[3] = rnd8(); pk[4] = rnd8();
        pk[5] = (uint8_t)len; pk[6] = 0;
        rnd_bytes(pk + DP_HDR_LEN, len + 2u);
        for (k = 0; k < len + DP_OVERHEAD; k++) {
            dp_rx_push(&rx, pk[k]);
            while (dp_rx_poll(&rx, &p)) {
                if (p.len == len) {
                    cand_accepts++;
                }
            }
        }
        cand++;
    }

    /* 3. 1 to 3 flipped bits anywhere in ver..crc except the len field: CRC-16 (Hamming distance 4 at these lengths)
     *    must catch every one; any accept is a hard failure. Truncated packets alone must never be accepted. */
    for (i = 0; i < scale * 20000L; i++) {
        any_msg_t m;
        uint8_t type = k_types[rndn(7)];
        size_t n, k;
        uint32_t nflip = 1u + rndn(3), f;
        size_t bits[3], bits4[4];
        rnd_msg(type, &m);
        n = encode_any(pk, sizeof pk, rnd8(), type, &m);
        for (f = 0; f < nflip; f++) {
            size_t bit, g;
            int again;
            do { /* distinct bits outside sync and len */
                bit = 16u + rndn((uint32_t)((n - 2u) * 8u));
                again = (bit / 8u == 5u || bit / 8u == 6u);
                for (g = 0; g < f; g++) {
                    again |= (bits[g] == bit);
                }
            } while (again);
            bits[f] = bit;
            pk[bit / 8u] ^= (uint8_t)(1u << (bit % 8u));
        }
        dp_rx_reset(&rx);
        for (k = 0; k < n; k++) {
            dp_rx_push(&rx, pk[k]);
            while (dp_rx_poll(&rx, &p)) {
                flip_accepts++;
            }
        }
        while (dp_rx_pending(&rx)) {
            dp_rx_idle(&rx);
            while (dp_rx_poll(&rx, &p)) {
                flip_accepts++;
            }
        }
        flip_trials++;
        /* truncation */
        n = encode_any(pk, sizeof pk, rnd8(), type, &m);
        n = rndn((uint32_t)n);
        dp_rx_reset(&rx);
        for (k = 0; k < n; k++) {
            dp_rx_push(&rx, pk[k]);
            while (dp_rx_poll(&rx, &p)) {
                trunc_accepts_alone++;
            }
        }
        trunc_trials++;
        /* 4 distinct flipped bits outside sync and len: beyond the CRC's guarantee; measured, not a hard rule */
        n = encode_any(pk, sizeof pk, rnd8(), type, &m);
        for (f = 0; f < 4u; f++) {
            size_t bit, g;
            int again;
            do {
                bit = 16u + rndn((uint32_t)((n - 2u) * 8u));
                again = (bit / 8u == 5u || bit / 8u == 6u);
                for (g = 0; g < f; g++) {
                    again |= (bits4[g] == bit);
                }
            } while (again);
            bits4[f] = bit;
            pk[bit / 8u] ^= (uint8_t)(1u << (bit % 8u));
        }
        dp_rx_reset(&rx);
        for (k = 0; k < n; k++) {
            dp_rx_push(&rx, pk[k]);
            while (dp_rx_poll(&rx, &p)) {
                flip4_accepts++;
            }
        }
        flip4_trials++;
    }
    if (flip_accepts || trunc_accepts_alone) {
        hard_fail = 1;
    }

    /* 4. streams: intact packets, back to back or with garbage between (some garbage holds false syncs with large
     *    lengths), mixed with truncated and bit-flipped packets (flips may hit len). Every intact packet must come out
     *    in order unless an accepted damaged packet swallowed it. An accepted packet that is not intact is either
     *    "stale_ok" (its type, seq and payload equal the damaged packet's original: for example a packet that lost
     *    only its last CRC byte, whose missing byte is replaced by the next packet's A5 and matches 1 time in 256)
     *    or "false" (wrong data reached the caller). */
    {
        static corrupt_t cor[1u << 14];
        static uint8_t corig[1u << 21];
        long rounds = scale * 10L, r;
        for (r = 0; r < rounds; r++) {
            size_t sn = 0, ni = 0, j = 0, nc = 0, cpos = 0;
            while (sn < sizeof stream - 3u * DP_MAX_PACKET && ni < (sizeof intact / sizeof intact[0]) &&
                   nc < (sizeof cor / sizeof cor[0])) {
                uint32_t what = rndn(10);
                if (what < 2) { /* garbage */
                    size_t g = rndn(60), k;
                    for (k = 0; k < g; k++) {
                        stream[sn++] = rnd8();
                    }
                    if (rndn(4) == 0) { /* false sync with a big len */
                        uint16_t fl = (uint16_t)rndn(1100);
                        stream[sn++] = DP_SYNC0; stream[sn++] = DP_SYNC1; stream[sn++] = DP_LINK_VERSION;
                        stream[sn++] = rnd8(); stream[sn++] = rnd8();
                        stream[sn++] = (uint8_t)fl; stream[sn++] = (uint8_t)(fl >> 8);
                    }
                } else {
                    any_msg_t m;
                    uint8_t type = k_types[rndn(7)];
                    size_t n;
                    rnd_msg(type, &m);
                    n = encode_any(stream + sn, sizeof stream - sn, rnd8(), type, &m);
                    if (what < 8) {
                        intact[ni].off = sn;
                        intact[ni].len = n;
                        ni++;
                        sn += n;
                    } else if (what == 8) { /* truncated */
                        cor[nc].off = sn; cor[nc].len = n; cor[nc].opos = cpos; nc++;
                        memcpy(corig + cpos, stream + sn, n);
                        cpos += n;
                        {
                            uint32_t cut = rndn((uint32_t)n);
                            s_trunc++;
                            s_trunc_last += (cut == (uint32_t)n - 1u); /* lost only its last byte */
                            sn += cut;
                        }
                        s_corrupt++;
                    } else { /* 1..4 distinct flipped bits anywhere, len included, sync excluded */
                        uint32_t nf = 1u + rndn(4), f;
                        size_t bits[4];
                        cor[nc].off = sn; cor[nc].len = n; cor[nc].opos = cpos; nc++;
                        memcpy(corig + cpos, stream + sn, n);
                        cpos += n;
                        for (f = 0; f < nf; f++) {
                            size_t bit, g;
                            int again;
                            do {
                                bit = 16u + rndn((uint32_t)((n - 2u) * 8u));
                                again = 0;
                                for (g = 0; g < f; g++) {
                                    again |= (bits[g] == bit);
                                }
                            } while (again);
                            bits[f] = bit;
                            stream[sn + bit / 8u] ^= (uint8_t)(1u << (bit % 8u));
                        }
                        sn += n;
                        s_corrupt++;
                    }
                }
            }
            dp_rx_init(&rx);
            {
                size_t k;
                int done = 0;
                /* Loss attribution, per gap: intact packets may only go missing right after a damaged packet (or a
                 * false sync) was accepted, because the accepted bytes can swallow the start of what follows. A gap
                 * with no such accept since the last recovered packet is an unexplained loss and a hard failure. */
                int bad_since = 0;
                for (k = 0; k <= sn && !done; k++) {
                    int got;
                    if (k < sn) {
                        dp_rx_push(&rx, stream[k]);
                        got = dp_rx_poll(&rx, &p);
                    } else {
                        got = 0;
                        if (dp_rx_pending(&rx)) {
                            dp_rx_idle(&rx);
                            got = dp_rx_poll(&rx, &p);
                            k--; /* keep flushing */
                        } else {
                            done = 1;
                        }
                    }
                    while (got) {
                        /* match against the next intact packets that have fully arrived (small packets repeat, so a
                         * false accept must not be matched to a later copy that has not been received yet) */
                        size_t q = j, seen = k < sn ? k + 1u : sn;
                        while (q < ni && intact[q].off + intact[q].len <= seen &&
                               !same_pkt(&p, stream + intact[q].off, intact[q].len)) {
                            q++;
                        }
                        if (q < ni && intact[q].off + intact[q].len > seen) {
                            q = ni;
                        }
                        if (q < ni) {
                            s_missing += q - j;
                            if (q > j && !bad_since) {
                                s_unexplained += q - j;
                            }
                            bad_since = 0;
                            s_recovered++;
                            j = q + 1u;
                        } else {
                            size_t c;
                            int ok = 0;
                            for (c = 0; c < nc && !ok; c++) {
                                if (cor[c].off < seen && cor[c].off + 4u * DP_MAX_PACKET > seen &&
                                    same_pkt(&p, corig + cor[c].opos, cor[c].len)) {
                                    ok = 1;
                                }
                            }
                            if (ok) {
                                s_stale_ok++;
                            } else {
                                s_false++;
                            }
                            bad_since = 1;
                        }
                        got = dp_rx_poll(&rx, &p);
                    }
                }
                if (ni > j && !bad_since) {
                    s_unexplained += ni - j;
                }
            }
            s_missing += ni - j;
            s_intact += ni;
            s_bytes += sn;
        }
        if (s_unexplained != 0) {
            hard_fail = 1;
        }
    }

    /* 5. reassembler: random chunk sequences; a completed picture must equal a picture that was sent in full and in
     *    order; nothing may overflow (the sanitizer build checks that). */
    {
        static uint8_t pics[4][10000];
        static uint8_t shadow[DP_VIEW_MAX_BYTES + 1000];
        size_t plen[4], shadow_len = 0;
        int q;
        dp_view_rx_init(&vrx);
        for (q = 0; q < 4; q++) {
            rnd_bytes(pics[q], sizeof pics[q]);
        }
        for (i = 0; i < scale * 20000L; i++) {
            dp_view_t v;
            int rc;
            q = (int)rndn(4);
            plen[q] = 1u + rndn(DP_VIEW_MAX_BYTES + 1500u);
            v.pic_id = (uint16_t)q;
            v.frame_id = (uint32_t)q;
            v.nchunks = (uint8_t)((plen[q] + 999u) / 1000u);
            v.chunk = (uint8_t)(rndn(5) == 0 ? rndn(v.nchunks + 1u) : (uint32_t)(i % (long)v.nchunks));
            if (rndn(3) == 0) {
                v.chunk = 0;
            }
            {
                size_t off = (size_t)v.chunk * 1000u;
                size_t dl = off < plen[q] ? plen[q] - off : 1u;
                v.data_len = (uint16_t)(dl > 1000u ? 1000u : dl);
                if (rndn(20) == 0) {
                    v.data_len = (uint16_t)rndn(1002);
                }
                v.data = pics[q] + (off < plen[q] ? off : 0u);
            }
            rc = dp_view_rx_push(&vrx, &v);
            /* shadow: the bytes of the chunks taken since the last chunk 0 */
            if (rc >= 0) {
                if (v.chunk == 0) {
                    shadow_len = 0;
                }
                if (shadow_len + v.data_len <= sizeof shadow) {
                    memcpy(shadow + shadow_len, v.data, v.data_len);
                }
                shadow_len += v.data_len;
            }
            if (rc == 1) {
                size_t len;
                uint32_t fid;
                uint16_t pid;
                const uint8_t *pic = dp_view_rx_picture(&vrx, &len, &fid, &pid);
                v_complete++;
                if (pic == NULL || len > DP_VIEW_MAX_BYTES || len != shadow_len || memcmp(pic, shadow, len) != 0 ||
                    fid != pid || pid != v.pic_id || v.chunk + 1u != v.nchunks) {
                    v_bad++;
                }
            }
            if (rndn(50) == 0) {
                dp_view_rx_reset(&vrx);
                shadow_len = 0;
                if (!all_zero(vrx.buf, sizeof vrx.buf)) {
                    v_bad++;
                }
            }
            v_pics++;
        }
        if (v_bad) {
            hard_fail = 1;
        }
    }

    /* 6. every message decoder on random payloads of random length: must not crash or read out of bounds */
    for (i = 0; i < scale * 200000L; i++) {
        any_msg_t m;
        uint8_t *buf;
        size_t len = rndn(DP_MAX_PAYLOAD + 1u);
        buf = (uint8_t *)malloc(len ? len : 1u); /* exact size so the sanitizer sees any over-read */
        if (!buf) {
            return 2;
        }
        rnd_bytes(buf, len);
        if (rndn(2) && len) {
            buf[0] = (uint8_t)(1u + rndn(9)); /* plausible CONTROL op */
        }
        p.ver = 1; p.type = k_types[rndn(7)]; p.seq = 0; p.len = (uint16_t)len; p.payload = buf;
        (void)decode_any(&p, &m);
        free(buf);
        api_calls++;
    }

    printf("{\"garbage_bytes\":%" PRIu64 ",\"garbage_accepts\":%" PRIu64 ",\"candidates\":%" PRIu64
           ",\"candidate_accepts\":%" PRIu64 ",\"flip_trials\":%" PRIu64 ",\"flip_accepts\":%" PRIu64
           ",\"trunc_trials\":%" PRIu64 ",\"trunc_accepts\":%" PRIu64 ",\"flip4_trials\":%" PRIu64
           ",\"flip4_accepts\":%" PRIu64 ",\"stream_bytes\":%" PRIu64
           ",\"stream_intact\":%" PRIu64 ",\"stream_recovered\":%" PRIu64 ",\"stream_missing\":%" PRIu64
           ",\"stream_corrupt\":%" PRIu64 ",\"stream_false_accepts\":%" PRIu64 ",\"stream_stale_ok\":%" PRIu64
           ",\"stream_unexplained\":%" PRIu64 ",\"stream_trunc\":%" PRIu64 ",\"stream_trunc_last\":%" PRIu64 ",\"view_pushes\":%" PRIu64
           ",\"view_complete\":%" PRIu64 ",\"view_bad\":%" PRIu64 ",\"decode_calls\":%" PRIu64 ",\"hard_fail\":%d}\n",
           garbage_bytes, garbage_accepts, cand, cand_accepts, flip_trials, flip_accepts, trunc_trials,
           trunc_accepts_alone, flip4_trials, flip4_accepts, s_bytes, s_intact, s_recovered, s_missing, s_corrupt, s_false, s_stale_ok,
           s_unexplained, s_trunc, s_trunc_last, v_pics, v_complete, v_bad,
           api_calls, hard_fail);
    return hard_fail;
}

/* Fixed messages for the golden-packet test (tests/test_dp_link.py holds the expected bytes, derived without either
 * codec). One packet per line, lowercase hex. */
static int cmd_golden(void)
{
    uint8_t out[DP_MAX_PACKET];
    size_t n, i;
    dp_control_t c;
    dp_ack_t a;
    dp_health_t h;
    memset(&c, 0, sizeof c);
    c.op = DP_OP_SET_ORIENT;
    c.orient_k = 2;
    n = dp_control_encode(out, sizeof out, 7, &c);
    for (i = 0; i < n; i++) printf("%02x", out[i]);
    printf("\n");
    a.ack_seq = 7;
    a.status = DP_ACK_OK;
    n = dp_ack_encode(out, sizeof out, 0x2A, &a);
    for (i = 0; i < n; i++) printf("%02x", out[i]);
    printf("\n");
    h.temp_c = -5;
    h.fps_x10 = 150;
    h.t_det_x10 = 114;
    h.t_lm_x10 = 1415;
    h.t_gaze_x10 = 295;
    h.frames_dropped = 0x01020304u;
    h.err_flags = 0x80000001u;
    h.orient_k = 1;
    h.orient_locked = 1;
    h.uptime_s = 3600;
    n = dp_health_encode(out, sizeof out, 0xFF, &h);
    for (i = 0; i < n; i++) printf("%02x", out[i]);
    printf("\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "selftest") == 0) {
        return cmd_selftest();
    }
    if (argc >= 2 && strcmp(argv[1], "golden") == 0) {
        return cmd_golden();
    }
    if (argc >= 2 && strcmp(argv[1], "crc") == 0) {
        return cmd_crc();
    }
    if (argc >= 6 && strcmp(argv[1], "gen") == 0) {
        return cmd_gen(strtoull(argv[2], NULL, 10), strtol(argv[3], NULL, 10), argv[4], argv[5]);
    }
    if (argc >= 2 && strcmp(argv[1], "dump") == 0) {
        return cmd_dump(argc >= 3 ? strtol(argv[2], NULL, 10) : 0, argc >= 4 ? atoi(argv[3]) : 0);
    }
    if (argc >= 4 && strcmp(argv[1], "fuzz") == 0) {
        return cmd_fuzz(strtoull(argv[2], NULL, 10), strtol(argv[3], NULL, 10));
    }
    fprintf(stderr, "usage: dp_link_host selftest | golden | crc | gen SEED N OUT.bin OUT.jsonl | dump [IDLE_EVERY [FLUSH]] | fuzz SEED SCALE\n");
    return 2;
}
