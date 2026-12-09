/* Host tests of the XIAO's WE2 link layer (firmware/xiao_esp32s3_sense/main/we2_link.c, link_clock.c, view_relay.c) built
 * with the dp_link codec (firmware/common/dp_link). Each test plays the vision board: it encodes HELLO / FRAME / HEALTH /
 * VIEW / ACK packets with the codec, feeds the bytes to the XIAO side with explicit times, and decodes the CONTROL packets
 * the XIAO writes with its own stream decoder.
 *
 *   xiao_link_test <name>   run one test; "all" runs every test. Prints "ok <name>" or "FAIL <name>: ..." per test and exits
 *                           non-zero on any failure. "list" prints the names.
 *
 * Built by tests/test_xiao_link.py (with -fsanitize=address,undefined when the compiler supports it). */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dms_aim.h"
#include "dms_config_gen.h"
#include "dp_link.h"
#include "link_clock.h"
#include "view_relay.h"
#include "we2_link.h"

/* ---------------------------------------------------------------- harness */
static int g_fail;
static const char *g_name;
static void fail(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    if (!g_fail) {
        printf("FAIL %s: ", g_name);
        vprintf(fmt, ap);
        printf("\n");
    }
    va_end(ap);
    g_fail = 1;
}
#define CHECK(c, ...) do { if (!(c)) { fail(__VA_ARGS__); return; } } while (0)

/* what the XIAO side did */
typedef struct {
    dp_rx_t we2_rx;             /* the vision board's decoder for the XIAO's writes */
    dp_control_t ctl[256];
    uint8_t ctl_seq[256];
    int n_ctl;
    int writes;
    int hellos, hello_ok;
    dp_frame_t frame[64];
    int64_t frame_t[64];
    int n_frames;
    int healths;
    int done_op[64], done_status[64], n_done;
    uint8_t pic[8192];
    size_t pic_len;
    uint32_t pic_frame;
    ble_view_aim_t pic_aim;
    uint8_t pic_orient;
    int pictures;
    int note_aim;   /* cb_frame notes each FRAME's AIM, as app_link.c cb_frame does while the view is on */
    int orients, orient_k;
    int resets;
    int logs;
} sink_t;

static sink_t S;

static void cb_write(void *u, const uint8_t *b, size_t n)
{
    (void)u;
    S.writes++;
    for (size_t i = 0; i < n; ++i) {
        dp_rx_push(&S.we2_rx, b[i]);
        dp_pkt_t p;
        while (dp_rx_poll(&S.we2_rx, &p)) {
            dp_control_t c;
            if (dp_control_decode(&p, &c) == DP_OK && S.n_ctl < 256) {
                S.ctl[S.n_ctl] = c;
                S.ctl_seq[S.n_ctl] = p.seq;
                S.n_ctl++;
            }
        }
    }
}
static void cb_hello(void *u, const dp_hello_t *h, int ok) { (void)u; (void)h; S.hellos++; S.hello_ok = ok; }
static we2_link_t L;
static void cb_frame(void *u, const dp_frame_t *f, int64_t t)
{
    (void)u;
    if (S.n_frames < 64) { S.frame[S.n_frames] = *f; S.frame_t[S.n_frames] = t; }
    S.n_frames++;
    if (S.note_aim) {
        const ble_view_aim_t a = {(uint8_t)f->frame_id, 50, 0, BLE_AIM_F_FACE, 40, 0, 0};
        we2_link_note_aim(&L, f->frame_id, &a);
    }
}
static void cb_health(void *u, const dp_health_t *h) { (void)u; (void)h; S.healths++; }
static void cb_log(void *u, const char *t, size_t n) { (void)u; (void)t; (void)n; S.logs++; }
static void cb_done(void *u, uint8_t op, uint8_t st, uint8_t sends)
{
    (void)u; (void)sends;
    if (S.n_done < 64) { S.done_op[S.n_done] = op; S.done_status[S.n_done] = st; }
    S.n_done++;
}
static void cb_pic(void *u, const uint8_t *j, size_t n, uint32_t fid, const ble_view_aim_t *a, uint8_t orient_k)
{
    (void)u;
    S.pic_orient = orient_k;
    memcpy(S.pic, j, n);
    S.pic_len = n;
    S.pic_frame = fid;
    S.pic_aim = *a;
    S.pictures++;
}
static void cb_orient(void *u, uint8_t k) { (void)u; S.orients++; S.orient_k = k; }
static void cb_reset(void *u, const char *why) { (void)u; (void)why; S.resets++; }

static const we2_link_ops_t OPS = {NULL, cb_write, cb_hello, cb_frame, cb_health, cb_log, cb_done, cb_pic, cb_orient, cb_reset};

static uint8_t g_seq;

static void setup_lens(int64_t t0, uint8_t orient, const dp_lens_t *lens)
{
    memset(&S, 0, sizeof S);
    dp_rx_init(&S.we2_rx);
    g_seq = 0;
    we2_link_init(&L, &OPS, t0, orient, lens, 80.0, 70.0);
}
static void setup(int64_t t0) { setup_lens(t0, DP_ORIENT_AUTO, NULL); }

static void feed(int64_t t, const uint8_t *b, size_t n) { we2_link_rx(&L, t, b, n); }

static void send_hello(int64_t t, uint8_t link_ver)
{
    dp_hello_t h;
    memset(&h, 0, sizeof h);
    h.fw_major = 1;
    h.link_ver = link_ver;
    h.img_w = 640;
    h.img_h = 480;
    h.caps = DP_CAP_GAZE | DP_CAP_VIEW;
    uint8_t buf[DP_MAX_PACKET];
    const size_t n = dp_hello_encode(buf, sizeof buf, g_seq++, &h);
    feed(t, buf, n);
}

static void make_frame(dp_frame_t *f, uint32_t id, uint64_t tcap)
{
    memset(f, 0, sizeof *f);
    f->frame_id = id;
    f->t_cap_us = tcap;
    f->flags = DP_FF_FACE | DP_FF_GAZE | DP_FF_HEAD_R;
    f->gaze[2] = -1.0f;
    f->lm_box[0] = 0.35f; f->lm_box[1] = 0.25f; f->lm_box[2] = 0.65f; f->lm_box[3] = 0.75f;
    f->iod_px = 64.0f;
    f->head_ypr_deg[0] = 5.0f; f->head_ypr_deg[1] = -3.0f; f->head_ypr_deg[2] = 1.0f;
    f->face_luma = 120;
    f->img_w = 640;
    f->img_h = 480;
}

static void send_frame(int64_t t, uint32_t id, uint64_t tcap)
{
    dp_frame_t f;
    make_frame(&f, id, tcap);
    uint8_t buf[DP_MAX_PACKET];
    const size_t n = dp_frame_encode(buf, sizeof buf, g_seq++, &f);
    feed(t, buf, n);
}

static void send_health(int64_t t, int8_t temp, uint32_t err, uint8_t k, uint8_t locked)
{
    dp_health_t h;
    memset(&h, 0, sizeof h);
    h.temp_c = temp;
    h.fps_x10 = 55;
    h.err_flags = err;
    h.orient_k = k;
    h.orient_locked = locked;
    uint8_t buf[DP_MAX_PACKET];
    const size_t n = dp_health_encode(buf, sizeof buf, g_seq++, &h);
    feed(t, buf, n);
}

static void send_health_up(int64_t t, int8_t temp, uint32_t err, uint32_t uptime_s)
{
    dp_health_t h;
    memset(&h, 0, sizeof h);
    h.temp_c = temp;
    h.fps_x10 = 55;
    h.err_flags = err;
    h.uptime_s = uptime_s;
    uint8_t buf[DP_MAX_PACKET];
    const size_t n = dp_health_encode(buf, sizeof buf, g_seq++, &h);
    feed(t, buf, n);
}

static int count_op(uint8_t op)
{
    int c = 0;
    for (int i = 0; i < S.n_ctl; ++i) c += S.ctl[i].op == op;
    return c;
}

/* one stray header with a wrong ver byte (a ver error in the decoder, nothing else) */
static void stray_ver(int64_t t)
{
    const uint8_t junk[] = {0xA5, 0x5A, 0x02, 0x00};
    feed(t, junk, sizeof junk);
}

static void send_ack(int64_t t, uint8_t seq, uint8_t status)
{
    const dp_ack_t a = {seq, status};
    uint8_t buf[DP_MAX_PACKET];
    const size_t n = dp_ack_encode(buf, sizeof buf, g_seq++, &a);
    feed(t, buf, n);
}

/* ACK every CONTROL written so far that has not been acknowledged (in order) */
static int g_acked;
static void ack_all(int64_t t)
{
    while (g_acked < S.n_ctl) {
        send_ack(t, S.ctl_seq[g_acked], DP_ACK_OK);
        g_acked++;
    }
}

static void send_picture(int64_t t, uint16_t pic_id, uint32_t frame_id, const uint8_t *jpeg, size_t len)
{
    const uint8_t nch = dp_view_nchunks(len);
    for (uint8_t c = 0; c < nch; ++c) {
        uint8_t buf[DP_MAX_PACKET];
        const size_t n = dp_view_encode_chunk(buf, sizeof buf, g_seq++, pic_id, frame_id, jpeg, len, c);
        feed(t, buf, n);
    }
}

static int all_zero(const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; ++i)
        if (b[i]) return 0;
    return 1;
}

#define MS 1000LL
#define SEC 1000000LL

/* ---------------------------------------------------------------- tests */

static void t_boot_sequence(void)
{
    const dp_lens_t lens = {500.0f, 500.0f, 320.0f, 240.0f, -0.1f, 0.01f};
    setup_lens(0, 2, &lens);
    g_acked = 0;
    CHECK(S.n_ctl == 1 && S.ctl[0].op == DP_OP_HELLO_REQ, "the first write is HELLO_REQ (n %d)", S.n_ctl);
    ack_all(1 * MS);
    send_hello(2 * MS, DP_LINK_VERSION);
    CHECK(S.hellos == 1 && S.hello_ok, "hello seen and accepted");
    CHECK(L.hello_seen, "hello_seen set");
    /* one CONTROL outstanding at a time: ACK each and the next one goes out */
    for (int i = 0; i < 6 && S.n_ctl > g_acked; ++i) ack_all((3 + i) * MS);
    CHECK(S.n_ctl == 4, "HELLO_REQ, SET_ORIENT, SET_LENS, RUN: got %d", S.n_ctl);
    CHECK(S.ctl[1].op == DP_OP_SET_ORIENT && S.ctl[1].orient_k == 2, "SET_ORIENT k 2 (stored)");
    CHECK(S.ctl[2].op == DP_OP_SET_LENS && S.ctl[2].lens.fx == 500.0f && S.ctl[2].lens.k1 == -0.1f, "SET_LENS from the settings");
    CHECK(S.ctl[3].op == DP_OP_RUN, "RUN");
    CHECK(S.n_done == 4 && S.done_status[3] == DP_ACK_OK, "four CONTROLs done");
    CHECK(L.ctl_n == 0, "queue empty");
    /* sequence numbers: one per packet */
    for (int i = 1; i < S.n_ctl; ++i) CHECK(S.ctl_seq[i] == (uint8_t)(S.ctl_seq[i - 1] + 1), "seq increments");
}

static void t_boot_auto_no_lens(void)
{
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    send_hello(2 * MS, DP_LINK_VERSION);
    for (int i = 0; i < 4; ++i) ack_all((3 + i) * MS);
    CHECK(S.n_ctl == 3, "HELLO_REQ, SET_ORIENT, RUN (no SET_LENS without a lens record): %d", S.n_ctl);
    CHECK(S.ctl[1].op == DP_OP_SET_ORIENT && S.ctl[1].orient_k == DP_ORIENT_AUTO, "SET_ORIENT auto");
    CHECK(S.ctl[2].op == DP_OP_RUN, "RUN");
}

static void t_ctl_retry(void)
{
    setup(0);
    CHECK(S.n_ctl == 1, "HELLO_REQ sent");
    we2_link_tick(&L, 100 * MS);
    CHECK(S.n_ctl == 1, "no resend before 250 ms");
    we2_link_tick(&L, 260 * MS);
    CHECK(S.n_ctl == 2 && S.ctl[1].op == DP_OP_HELLO_REQ && S.ctl_seq[1] != S.ctl_seq[0], "resent with a new seq");
    we2_link_tick(&L, 520 * MS);
    CHECK(S.n_ctl == 3, "third send");
    we2_link_tick(&L, 780 * MS);
    CHECK(S.n_ctl == 3 && S.n_done == 1 && S.done_status[0] == WE2_CTL_TIMEOUT, "gives up after 3 sends");
    CHECK(L.n.ctl_failed == 1 && L.n.ctl_retries == 2, "counted");
    /* an ACK of an earlier send of the outstanding CONTROL is accepted */
    dp_control_t c = {DP_OP_RESET_TRACKER, 0, 0, {0, 0, 0, 0, 0, 0}};
    CHECK(we2_link_control(&L, 800 * MS, &c) == 0, "queued");
    const uint8_t first = S.ctl_seq[S.n_ctl - 1];
    we2_link_tick(&L, 1100 * MS);   /* resent */
    send_ack(1110 * MS, (uint8_t)(first + 77), DP_ACK_OK);   /* a stray ACK changes nothing */
    CHECK(S.n_done == 1, "stray ACK ignored");
    send_ack(1120 * MS, first, DP_ACK_OK);
    CHECK(S.n_done == 2 && S.done_op[1] == DP_OP_RESET_TRACKER && S.done_status[1] == DP_ACK_OK, "ACK of the first send counts");
    /* invalid controls are refused */
    dp_control_t bad = {DP_OP_VIEW_START, DP_VIEW_RATE_MAX + 1u, 0, {0, 0, 0, 0, 0, 0}};
    CHECK(we2_link_control(&L, 1200 * MS, &bad) == -1, "VIEW_START above DP_VIEW_RATE_MAX refused");
    dp_control_t bad2 = {42, 0, 0, {0, 0, 0, 0, 0, 0}};
    CHECK(we2_link_control(&L, 1200 * MS, &bad2) == -1, "unknown op refused");
}

static void t_ctl_queue_and_coalesce(void)
{
    setup(0);   /* HELLO_REQ outstanding */
    we2_link_pause(&L, 1 * MS, WE2_PAUSE_CONSOLE, 1);
    we2_link_pause(&L, 2 * MS, WE2_PAUSE_CONSOLE, 0);
    we2_link_pause(&L, 3 * MS, WE2_PAUSE_CONSOLE, 1);
    CHECK(L.ctl_n == 2, "a queued RUN / PAUSE is replaced, not stacked: %d", L.ctl_n);
    CHECK(L.ctl[1].c.op == DP_OP_PAUSE, "the latest wish (PAUSE) is queued");
    for (int i = 0; i < 20; ++i) {
        dp_control_t c = {DP_OP_RESET_TRACKER, 0, 0, {0, 0, 0, 0, 0, 0}};
        we2_link_control(&L, 4 * MS, &c);
    }
    CHECK(L.ctl_n == WE2_CTL_QUEUE && L.n.ctl_dropped == 20 - (WE2_CTL_QUEUE - 2), "queue bounded, overflow counted (%u)", L.n.ctl_dropped);
}

static void t_boot_noise(void)
{
    setup(0);
    /* the XIAO ROM's 115200-baud boot text seen at 921600: arbitrary bytes, with some A5 bytes and false headers */
    srand(1234);
    uint8_t junk[3000];
    for (size_t i = 0; i < sizeof junk; ++i) junk[i] = (uint8_t)rand();
    junk[100] = 0xA5; junk[101] = 0x5A; junk[102] = 1; junk[103] = 2; junk[104] = 0; junk[105] = 0xFF; junk[106] = 0x03;   /* len 1023 */
    feed(1 * MS, junk, sizeof junk);
    for (uint32_t i = 0; i < 20; ++i) {
        send_frame((int64_t)(10 + i) * MS, i, (uint64_t)i * 66000);
        feed((int64_t)(10 + i) * MS, junk + i * 37, 37);   /* noise between packets */
        we2_link_rx_idle(&L, (int64_t)(10 + i) * MS);
    }
    CHECK(S.n_frames >= 19, "frames recovered through the noise: %d of 20", S.n_frames);
    for (int i = 1; i < S.n_frames && i < 64; ++i) CHECK(S.frame[i].frame_id > S.frame[i - 1].frame_id, "in order");
}

static void t_clock_filter(void)
{
    link_clock_t c;
    link_clock_init(&c);
    /* delays: 5 ms base plus jitter; the minimum wins */
    const int64_t base = 1000 * SEC;   /* XIAO uptime minus WE2 capture clock */
    const int jitter_ms[] = {7, 3, 9, 2, 6, 8, 4};
    int64_t m = 0;
    for (int i = 0; i < 7; ++i) {
        const uint64_t tcap = (uint64_t)(i * 66 * MS);
        const int64_t rx = (int64_t)tcap + base + 5 * MS + jitter_ms[i] * MS;
        m = link_clock_add(&c, rx, tcap);
        CHECK(m <= rx, "mapped never later than received");
    }
    CHECK(link_clock_offset(&c) == base + 7 * MS, "offset = smallest delay (5 + 2 ms): %lld", (long long)(link_clock_offset(&c) - base));
    CHECK(m == 6 * 66 * MS + base + 7 * MS, "mapped = t_cap + offset");
    /* the minimum leaves the window after 10 s: then the next smallest inside the window counts */
    int64_t last_rx = 0;
    for (int i = 7; i < 200; ++i) {   /* 13 s more, delays 5 + 4 ms */
        const uint64_t tcap = (uint64_t)(i * 66 * MS);
        last_rx = (int64_t)tcap + base + 9 * MS;
        link_clock_add(&c, last_rx, tcap);
    }
    CHECK(link_clock_offset(&c) == base + 9 * MS, "old minimum expired after 10 s: %lld", (long long)(link_clock_offset(&c) - base));
    /* a WE2 reboot: t_cap back to ~0 resets the filter */
    const uint32_t r0 = c.resets;
    const int64_t mm = link_clock_add(&c, last_rx + 66 * MS, 1000);
    CHECK(c.resets == r0 + 1 && mm == last_rx + 66 * MS, "backstep > 1 s resets: the mapped time is the receive time");
    /* small backsteps (jitter) do not */
    link_clock_add(&c, last_rx + 132 * MS, 500);
    CHECK(c.resets == r0 + 1, "small backstep keeps the filter");
    /* queue bound: 30 fps with rising delays for 10 s stays under the cap */
    link_clock_init(&c);
    for (int i = 0; i < 300; ++i) link_clock_add(&c, (int64_t)i * 33 * MS + i, (uint64_t)i * 33 * MS);
    CHECK(c.overflows == 0 && c.count <= LINK_CLOCK_CAP, "no overflow");
}

static void t_clock_through_link(void)
{
    setup(500 * MS);
    send_frame(600 * MS, 1, 10 * SEC);
    send_frame(670 * MS, 2, 10 * SEC + 66 * MS);   /* 4 ms less delay */
    CHECK(S.n_frames == 2, "two frames");
    CHECK(S.frame_t[0] == 600 * MS && S.frame_t[1] == 666 * MS, "mapped to XIAO uptime with the min delay: %lld %lld",
          (long long)S.frame_t[0], (long long)S.frame_t[1]);
    /* a HELLO (WE2 rebooted) resets the filter: the new capture clock starts near 0 */
    send_hello(700 * MS, DP_LINK_VERSION);
    send_frame(800 * MS, 1, 50 * MS);
    CHECK(S.frame_t[2] == 800 * MS, "after a HELLO the old offset is gone: %lld", (long long)S.frame_t[2]);
}

static void t_liveness_stall_reset(void)
{
    setup(0);
    for (int i = 0; i < 10; ++i) send_frame((int64_t)i * 100 * MS, (uint32_t)i, (uint64_t)i * 100 * MS);
    we2_link_tick(&L, 950 * MS);
    CHECK(!L.stall, "no stall while frames flow");
    we2_link_tick(&L, 1850 * MS);
    CHECK(!L.stall, "no stall at 0.95 s");
    we2_link_tick(&L, 1910 * MS);
    CHECK(L.stall && L.n.stalls == 1, "stall at 1 s without a FRAME");
    we2_link_tick(&L, 5800 * MS);
    CHECK(S.resets == 0, "no reset before 5 s");
    we2_link_tick(&L, 5910 * MS);
    CHECK(S.resets == 1, "reset pulse at 5 s");
    we2_link_tick(&L, 6000 * MS);
    CHECK(S.resets == 1, "one pulse");
    /* the back-off: no FRAME came back, so the next pulse waits 10 s, then 20 s */
    we2_link_tick(&L, 10920 * MS);
    CHECK(S.resets == 1, "no second pulse 5 s after the first while still silent (back-off)");
    we2_link_tick(&L, 15900 * MS);
    CHECK(S.resets == 1, "not before 10 s");
    we2_link_tick(&L, 15920 * MS);
    CHECK(S.resets == 2, "second pulse 10 s after the first");
    we2_link_tick(&L, 35900 * MS);
    CHECK(S.resets == 2, "third not before 20 s");
    we2_link_tick(&L, 35930 * MS);
    CHECK(S.resets == 3, "third pulse 20 s after the second");
    CHECK(L.stall, "still a stall: a pulse never clears it");
    send_frame(36000 * MS, 100, 0);
    we2_link_tick(&L, 36010 * MS);
    CHECK(!L.stall, "frames again: stall cleared");
    /* a FRAME ends the back-off: the next silence gets its pulse at 5 s again */
    we2_link_tick(&L, 40990 * MS);
    CHECK(S.resets == 3, "no pulse before 5 s");
    we2_link_tick(&L, 41010 * MS);
    CHECK(S.resets == 4, "pulse 5 s after the last FRAME (back-off reset by the FRAME)");
    /* a valid HEALTH alone is not a FRAME while running */
    send_frame(42000 * MS, 101, 0);
    send_health(42500 * MS, 40, 0, 0, 0);
    we2_link_tick(&L, 43100 * MS);
    CHECK(L.stall, "HEALTH without FRAMEs while running is a stall");
}

/* a dead WE2 for 4 minutes: the stall never flickers off around the pulses, and the pulses back off to every 60 s */
static void t_liveness_dead_no_flicker(void)
{
    setup(0);
    for (int i = 0; i < 10; ++i) send_frame((int64_t)i * 100 * MS, (uint32_t)i, (uint64_t)i * 100 * MS);
    int flips = 0, prev = 0, pulses_at[16], np = 0;
    for (int64_t t = 1 * SEC; t <= 241 * SEC; t += 20 * MS) {
        const int r0 = S.resets;
        we2_link_tick(&L, t);
        if (S.resets != r0 && np < 16) pulses_at[np++] = (int)(t / MS);
        if (prev && !L.stall) flips++;
        prev = L.stall;
        we2_link_status_t st;
        we2_link_status(&L, t, &st);
        if (t >= 2 * SEC) CHECK(st.stall, "stall at %lld ms", (long long)(t / MS));
    }
    CHECK(flips == 0, "the stall never clears without a FRAME (%d flips)", flips);
    /* last FRAME at 0.9 s: pulses at 5.9, 15.9, 35.9, 75.9, 135.9, 195.9 s (5, 10, 20, 40, then 60 s) */
    const int want[] = {5900, 15900, 35900, 75900, 135900, 195900};
    CHECK(np == 6, "6 pulses in 4 minutes (%d)", np);
    for (int i = 0; i < 6; ++i) CHECK(pulses_at[i] >= want[i] && pulses_at[i] <= want[i] + 40, "pulse %d at %d ms (want %d)", i, pulses_at[i], want[i]);
}

/* T6: a WE2 that is up but reports a camera-path error retries its camera itself; the XIAO does not pulse it */
static void t_liveness_camera_error_holds_reset(void)
{
    setup(0);
    send_frame(10 * MS, 1, 0);
    for (int s = 1; s <= 60; ++s) {
        send_health((int64_t)s * SEC, 45, 0x1u, 0, 0);   /* bit 0: camera init failed (the post-watchdog boot) */
        for (int k = 1; k <= 10; ++k) we2_link_tick(&L, (int64_t)s * SEC + k * 100 * MS);
    }
    we2_link_status_t st;
    we2_link_status(&L, 60500 * MS, &st);
    CHECK(S.resets == 0, "no pulse while a fresh HEALTH reports a camera error (%d)", S.resets);
    CHECK(st.camera_err && st.stall && st.reset_held && st.n.resets_held == 1, "camera error, stall, held (held %u)", st.n.resets_held);
    /* bit 1 (stall event) and bit 3 (NPU init) hold the pulse too; bit 8 (JPEG) does not */
    send_health(61 * SEC, 45, 1u << 8, 0, 0);
    we2_link_tick(&L, 61010 * MS);
    CHECK(S.resets == 1 && !L.reset_held, "a non-camera bit does not hold the pulse (%d)", S.resets);
    /* the HEALTH stops (the WE2 died): once it is stale the pulses resume */
    setup(0);
    send_frame(10 * MS, 1, 0);
    for (int s = 1; s <= 10; ++s) {
        send_health((int64_t)s * SEC, 45, 1u << 3, 0, 0);
        we2_link_tick(&L, (int64_t)s * SEC + 500 * MS);
    }
    CHECK(S.resets == 0, "held while HEALTH comes");
    we2_link_tick(&L, 12900 * MS);
    CHECK(S.resets == 0, "still held: the last HEALTH is under 3 s old");
    we2_link_tick(&L, 13010 * MS);
    CHECK(S.resets == 1, "the HEALTH is stale: pulse");
}

/* a WE2 that needs more than 5 s from its reset to the first FRAME: its HELLO restarts the reset timer */
static void t_liveness_hello_restarts_reset(void)
{
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    send_frame(10 * MS, 1, 0);
    we2_link_tick(&L, 5100 * MS);
    CHECK(S.resets == 1, "pulse at 5 s");
    send_hello(9 * SEC, DP_LINK_VERSION);   /* 3.9 s after the pulse: models loaded and hashed */
    for (int i = 0; i < 6; ++i) ack_all(9 * SEC + (i + 1) * MS);
    for (int64_t t = 9100 * MS; t < 13900 * MS; t += 100 * MS) we2_link_tick(&L, t);
    CHECK(S.resets == 1, "no pulse 5 s after the first one: the HELLO restarted the timer");
    send_frame(13900 * MS, 1, 0);   /* first FRAME 4.9 s after the HELLO */
    we2_link_tick(&L, 14000 * MS);
    CHECK(S.resets == 1 && !L.stall, "the WE2 runs");
}

static void t_liveness_boot_silent(void)
{
    setup(0);
    we2_link_tick(&L, 1100 * MS);
    CHECK(L.stall && !L.hello_seen, "silent since boot: stall, no hello");
    we2_link_tick(&L, 5100 * MS);
    CHECK(S.resets == 1, "reset at 5 s since boot");
}

static void t_liveness_pause(void)
{
    setup(0);
    send_frame(10 * MS, 1, 0);
    we2_link_pause(&L, 20 * MS, WE2_PAUSE_OVERHEAT, 1);
    for (int i = 1; i <= 8; ++i) {   /* HEALTH at 1 Hz, no FRAME */
        send_health((int64_t)i * SEC, 82, 0, 0, 0);
        we2_link_tick(&L, (int64_t)i * SEC + 500 * MS);
        CHECK(!L.stall && S.resets == 0, "a pause is not a stall (t %d s)", i);
    }
    /* silent while paused: stall at 3 s, reset at 5 s */
    we2_link_tick(&L, 11100 * MS);
    CHECK(L.stall, "silent 3 s while paused = stall");
    we2_link_tick(&L, 13100 * MS);
    CHECK(S.resets == 1, "silent 5 s while paused = reset");
    /* the pause ends: the stall clock restarts then */
    we2_link_pause(&L, 14000 * MS, WE2_PAUSE_OVERHEAT, 0);
    we2_link_tick(&L, 14500 * MS);
    CHECK(!L.stall, "no stall right after the pause ends");
    we2_link_tick(&L, 15100 * MS);
    CHECK(L.stall, "stall 1 s after the pause ended without a FRAME");
}

static void t_mismatch(void)
{
    setup(0);
    /* a link version 2 sender: packets the v1 decoder refuses (ver errors), nothing valid */
    for (int i = 0; i < 30; ++i) {
        dp_frame_t f;
        make_frame(&f, (uint32_t)i, 0);
        uint8_t buf[DP_MAX_PACKET];
        size_t n = dp_frame_encode(buf, sizeof buf, (uint8_t)i, &f);
        buf[2] = 2;   /* ver 2 */
        feed((int64_t)i * 100 * MS, buf, n);
        we2_link_tick(&L, (int64_t)i * 100 * MS);
    }
    CHECK(L.rx.stats.err_ver >= 3, "ver errors counted");
    CHECK(L.mismatch, "mismatch after 2 s of ver errors and no packet");
    for (int i = 30; i < 90; ++i) {   /* the version 2 board keeps sending */
        dp_frame_t f;
        make_frame(&f, (uint32_t)i, 0);
        uint8_t buf[DP_MAX_PACKET];
        size_t n = dp_frame_encode(buf, sizeof buf, (uint8_t)i, &f);
        buf[2] = 2;
        feed((int64_t)i * 100 * MS, buf, n);
        we2_link_tick(&L, (int64_t)i * 100 * MS);
    }
    we2_link_tick(&L, 9000 * MS);
    CHECK(L.mismatch && S.resets == 0, "no reset pulses on a version mismatch");
    send_frame(9100 * MS, 1, 0);
    CHECK(!L.mismatch, "a valid packet clears it");
    /* the version 2 board falls silent: the errors stop growing, the mismatch ends and the silence gets its pulse */
    setup(0);
    for (int i = 0; i < 30; ++i) {
        dp_frame_t f;
        make_frame(&f, (uint32_t)i, 0);
        uint8_t buf[DP_MAX_PACKET];
        size_t n = dp_frame_encode(buf, sizeof buf, (uint8_t)i, &f);
        buf[2] = 2;
        feed((int64_t)i * 100 * MS, buf, n);
        we2_link_tick(&L, (int64_t)i * 100 * MS);
    }
    CHECK(L.mismatch, "mismatch while the errors grow");
    we2_link_tick(&L, 4950 * MS);
    CHECK(!L.mismatch, "2 s with no new ver error: no longer a mismatch");
    we2_link_tick(&L, 5100 * MS);
    CHECK(S.resets == 1, "the silent line gets its pulse");
    /* a HELLO with another link version: mismatch, no boot CONTROLs */
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    send_hello(2 * MS, 2);
    CHECK(S.hellos == 1 && !S.hello_ok && L.mismatch, "HELLO link v2 = mismatch");
    CHECK(S.n_ctl == 1, "no boot CONTROLs to a mismatched board");
}

static void t_overheat(void)
{
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    send_health(1 * SEC, 79, 0, 0, 0);
    CHECK(!L.overheated && L.ctl_n == 0, "79 C: nothing");
    send_health(2 * SEC, 80, 0, 0, 0);
    CHECK(L.overheated && S.n_ctl == 2 && S.ctl[1].op == DP_OP_PAUSE, "80 C: PAUSE");
    ack_all(2 * SEC + 1);
    send_health(3 * SEC, 75, 0, 0, 0);
    CHECK(L.overheated && S.n_ctl == 2, "75 C: still paused (hysteresis)");
    send_health(4 * SEC, -128, 0, 0, 0);
    CHECK(L.overheated, "unreadable sensor keeps the state");
    send_health(5 * SEC, 69, 0, 0, 0);
    CHECK(!L.overheated && S.n_ctl == 3 && S.ctl[2].op == DP_OP_RUN, "69 C: RUN");
    /* a sleep pause survives the overheat clearing */
    ack_all(5 * SEC + 1);
    we2_link_pause(&L, 6 * SEC, WE2_PAUSE_SLEEP, 1);
    send_health(7 * SEC, 85, 0, 0, 0);
    send_health(8 * SEC, 60, 0, 0, 0);
    CHECK(L.pause_reasons == WE2_PAUSE_SLEEP, "sleep reason kept");
    CHECK(S.ctl[S.n_ctl - 1].op == DP_OP_PAUSE, "no RUN while sleeping");
}

static void t_health_orient_camera_err(void)
{
    setup_lens(0, DP_ORIENT_AUTO, NULL);
    send_health(1 * SEC, 40, 0, 1, 0);
    CHECK(S.orients == 0, "unlocked orientation not stored");
    send_health(2 * SEC, 40, 0, 2, 1);
    CHECK(S.orients == 1 && S.orient_k == 2 && L.orient_k == 2, "locked k 2 stored");
    send_health(3 * SEC, 40, 0, 2, 1);
    CHECK(S.orients == 1, "same k not stored again");
    /* the stored k goes out at the next HELLO */
    g_acked = 0;
    ack_all(3 * SEC);
    send_hello(4 * SEC, DP_LINK_VERSION);
    CHECK(S.ctl[S.n_ctl - 1].op == DP_OP_SET_ORIENT && S.ctl[S.n_ctl - 1].orient_k == 2, "SET_ORIENT 2 at the next HELLO");
    we2_link_status_t st;
    send_health(5 * SEC, 40, 0x1u, 2, 1);   /* camera init failed */
    we2_link_status(&L, 5 * SEC, &st);
    CHECK(st.camera_err, "camera-path error flag -> camera_err");
    we2_link_status(&L, 8100 * MS, &st);
    CHECK(!st.camera_err, "a HEALTH older than 3 s no longer counts");
    send_health(9 * SEC, 40, 1u << 8, 2, 1);   /* JPEG event only */
    we2_link_status(&L, 9 * SEC, &st);
    CHECK(!st.camera_err, "a non-camera error bit is not a camera error");
    CHECK(st.health_valid && st.health.temp_c == 40 && st.health.fps_x10 == 55, "HEALTH kept");
}

static void fill_jpeg(uint8_t *j, size_t n, uint8_t seed)
{
    for (size_t i = 0; i < n; ++i) j[i] = (uint8_t)(seed + i * 7u);
    j[0] = 0xFF; j[1] = 0xD8;
}

/* VIEW_START refused at its rate, by this side's encoder (an older dp_link) or by the WE2 (ACK BAD_ARG): asked again one step
 * down, 30 -> 12 -> 4, so a new XIAO with an old vision image still streams; the next HELLO asks for 30 again */
static void t_view_rate_fallback(void)
{
    setup(0);
    ack_all(1 * MS);
    if (DP_VIEW_RATE_MAX < WE2_VIEW_RATE) {   /* this build's dp_link refuses 30: the encoder path */
        we2_link_view(&L, 10 * MS, 1);
        const uint8_t want = DP_VIEW_RATE_MAX >= WE2_VIEW_RATE_MID ? WE2_VIEW_RATE_MID : WE2_VIEW_RATE_OLD;
        CHECK(count_op(DP_OP_VIEW_START) == 1 && S.ctl[S.n_ctl - 1].view_rate == want, "encoder refused 30: sent at %u", want);
        CHECK(L.n.view_rate_fallbacks >= 1 && S.n_done >= 1 && S.done_op[S.n_done - 1] == DP_OP_VIEW_START &&
                  S.done_status[S.n_done - 1] == DP_ACK_BAD_ARG, "the refusal reported to the glue (logged) and counted");
        ack_all(20 * MS);
        CHECK(count_op(DP_OP_VIEW_START) == 1, "nothing more");
        return;
    }
    we2_link_view(&L, 10 * MS, 1);
    CHECK(count_op(DP_OP_VIEW_START) == 1 && S.ctl[S.n_ctl - 1].view_rate == WE2_VIEW_RATE && WE2_VIEW_RATE == 30, "VIEW_START at 30");
    send_ack(20 * MS, S.ctl_seq[S.n_ctl - 1], DP_ACK_BAD_ARG);   /* a vision image that takes at most 12 */
    g_acked = S.n_ctl;
    CHECK(count_op(DP_OP_VIEW_START) == 2 && S.ctl[S.n_ctl - 1].view_rate == WE2_VIEW_RATE_MID, "BAD_ARG: once more at 12");
    CHECK(L.n.view_rate_fallbacks == 1 && S.done_op[S.n_done - 1] == DP_OP_VIEW_START && S.done_status[S.n_done - 1] == DP_ACK_BAD_ARG,
          "the refusal reported to the glue (logged) and counted");
    send_ack(25 * MS, S.ctl_seq[S.n_ctl - 1], DP_ACK_BAD_ARG);   /* an old vision image: 4 only */
    g_acked = S.n_ctl;
    CHECK(count_op(DP_OP_VIEW_START) == 3 && S.ctl[S.n_ctl - 1].view_rate == WE2_VIEW_RATE_OLD, "BAD_ARG at 12: once more at 4");
    send_ack(30 * MS, S.ctl_seq[S.n_ctl - 1], DP_ACK_BAD_ARG);   /* refused at 4 too: no loop */
    g_acked = S.n_ctl;
    CHECK(count_op(DP_OP_VIEW_START) == 3 && L.n.view_rate_fallbacks == 2, "a refusal at 4 is not retried");
    send_hello(40 * MS, DP_LINK_VERSION);
    CHECK(L.view_rate == WE2_VIEW_RATE, "the next HELLO asks for 30 again");
}

/* the picture's quarter turns are its FRAME's orient_k, kept with the AIM of that frame */
static void t_view_orient(void)
{
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    we2_link_view(&L, 10 * MS, 1);
    ack_all(11 * MS);
    S.note_aim = 1;
    for (uint32_t id = 1; id <= 3; ++id) {
        dp_frame_t f;
        make_frame(&f, id, id * 33000u);
        f.orient_k = (uint8_t)id;   /* 1, 2, 3 */
        uint8_t buf[DP_MAX_PACKET];
        feed((20 + (int64_t)id) * MS, buf, dp_frame_encode(buf, sizeof buf, g_seq++, &f));
    }
    S.note_aim = 0;
    uint8_t jpeg[DP_VIEW_MAX_BYTES];
    fill_jpeg(jpeg, 1500, 5);
    send_picture(60 * MS, 1, 3, jpeg, 1500);
    CHECK(S.pictures == 1 && S.pic_frame == 3 && S.pic_orient == 3, "frame 3's picture: k 3 (got %u)", S.pic_orient);
    send_picture(70 * MS, 2, 2, jpeg, 1500);
    CHECK(S.pictures == 2 && S.pic_orient == 2, "frame 2's picture: k 2 (got %u)", S.pic_orient);
    /* an AIM noted outside the frame handler: unknown */
    const ble_view_aim_t a = {9, 50, 0, BLE_AIM_F_FACE, 40, 0, 0};
    we2_link_note_aim(&L, 9, &a);
    send_picture(80 * MS, 3, 9, jpeg, 1500);
    CHECK(S.pictures == 3 && S.pic_orient == 0xFF, "no FRAME seen: unknown (got %u)", S.pic_orient);
}

static void t_view_relay(void)
{
    dms_config_t cfg;
    dms_config_defaults(&cfg);
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    we2_link_view(&L, 10 * MS, 1);
    CHECK(S.ctl[S.n_ctl - 1].op == DP_OP_VIEW_START &&
              S.ctl[S.n_ctl - 1].view_rate == (DP_VIEW_RATE_MAX >= WE2_VIEW_RATE ? WE2_VIEW_RATE : WE2_VIEW_RATE_OLD),
          "VIEW_START rate 30 (4 while dp_link caps the rate below 30)");
    ack_all(11 * MS);
    /* frames 1..3 with their AIM records noted (as the frame handler does), then the picture of frame 2 */
    for (uint32_t id = 1; id <= 3; ++id) {
        dp_frame_t f;
        make_frame(&f, id, id * 66000u);
        f.head_ypr_deg[0] = (float)(10 * id);   /* different AIM per frame */
        ble_view_aim_t a;
        view_relay_aim(&f, &cfg, &a);
        we2_link_note_aim(&L, id, &a);
    }
    uint8_t jpeg[DP_VIEW_MAX_BYTES];
    fill_jpeg(jpeg, 3500, 3);
    send_picture(100 * MS, 7, 2, jpeg, 3500);
    CHECK(S.pictures == 1 && S.pic_len == 3500 && memcmp(S.pic, jpeg, 3500) == 0, "the picture arrives whole");
    CHECK(S.pic_frame == 2 && S.pic_aim.seq == 2 && S.pic_aim.yaw == 20, "with the AIM of the same frame (seq %u yaw %d)", S.pic_aim.seq,
          S.pic_aim.yaw);
    CHECK(all_zero(L.view.buf, sizeof L.view.buf), "the reassembler is wiped after the hand-over");
    /* a picture whose FRAME was lost: not sent */
    send_picture(200 * MS, 8, 99, jpeg, 1200);
    CHECK(S.pictures == 1 && L.n.pictures_no_aim == 1, "no AIM for its frame: dropped");
    /* a full 6144-byte picture: 7 chunks */
    fill_jpeg(jpeg, DP_VIEW_MAX_BYTES, 9);
    send_picture(300 * MS, 9, 3, jpeg, DP_VIEW_MAX_BYTES);
    CHECK(S.pictures == 2 && S.pic_len == DP_VIEW_MAX_BYTES && S.pic_aim.seq == 3, "6144 bytes in 7 chunks");
}

static void t_view_stop_wipes(void)
{
    dms_config_t cfg;
    dms_config_defaults(&cfg);
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    we2_link_view(&L, 10 * MS, 1);
    ack_all(11 * MS);
    dp_frame_t f;
    make_frame(&f, 5, 0);
    ble_view_aim_t a;
    view_relay_aim(&f, &cfg, &a);
    we2_link_note_aim(&L, 5, &a);
    /* half a picture, and the stop comes */
    uint8_t jpeg[DP_VIEW_MAX_BYTES];
    fill_jpeg(jpeg, 4500, 1);
    uint8_t buf[DP_MAX_PACKET];
    for (uint8_t c = 0; c < 3; ++c) feed(20 * MS, buf, dp_view_encode_chunk(buf, sizeof buf, g_seq++, 1, 5, jpeg, 4500, c));
    /* a fourth chunk only partly received (in the decoder's buffer) */
    const size_t n4 = dp_view_encode_chunk(buf, sizeof buf, g_seq++, 1, 5, jpeg, 4500, 3);
    feed(21 * MS, buf, n4 / 2);
    CHECK(!all_zero(L.view.buf, sizeof L.view.buf) && !all_zero(L.rx.buf, sizeof L.rx.buf), "picture bytes are held mid-picture");
    we2_link_view(&L, 30 * MS, 0);
    CHECK(S.ctl[S.n_ctl - 1].op == DP_OP_VIEW_STOP, "VIEW_STOP sent");
    CHECK(all_zero(L.view.buf, sizeof L.view.buf), "reassembler wiped at once");
    CHECK(all_zero(L.rx.buf, sizeof L.rx.buf), "stream decoder wiped at once");
    CHECK(all_zero(L.aim, sizeof L.aim), "AIM records wiped");
    /* VIEW packets still in flight before the WE2 handles the stop: refused, never assembled */
    feed(31 * MS, buf + n4 / 2, n4 - n4 / 2);   /* the rest of the cut chunk (its start is gone: garbage now) */
    for (uint8_t c = 0; c < 5; ++c) feed(32 * MS, buf, dp_view_encode_chunk(buf, sizeof buf, g_seq++, 2, 5, jpeg, 4500, c));
    CHECK(S.pictures == 0, "nothing handed on after the stop");
    CHECK(L.n.view_refused >= 5, "late chunks refused (%u)", L.n.view_refused);
    /* the VIEW_STOP's ACK (after its last VIEW packet): wiped again */
    ack_all(40 * MS);
    CHECK(!L.view_stopping && all_zero(L.view.buf, sizeof L.view.buf) && all_zero(L.rx.buf, sizeof L.rx.buf), "wiped after the ACK too");
    /* chunks with no view on at all are refused, and the WE2 is told to stop again */
    const int n_before = S.n_ctl;
    feed(50 * MS, buf, dp_view_encode_chunk(buf, sizeof buf, g_seq++, 3, 5, jpeg, 900, 0));
    CHECK(S.pictures == 0 && all_zero(L.view.buf, sizeof L.view.buf), "no view: refused");
    CHECK(S.n_ctl == n_before + 1 && S.ctl[S.n_ctl - 1].op == DP_OP_VIEW_STOP, "VIEW_STOP sent again");
    ack_all(51 * MS);
    /* the BLE stop wipe (any edge) */
    we2_link_view(&L, 60 * MS, 1);
    ack_all(60 * MS + 1);
    feed(61 * MS, buf, dp_view_encode_chunk(buf, sizeof buf, g_seq++, 4, 5, jpeg, 2500, 0));
    CHECK(!all_zero(L.view.buf, sizeof L.view.buf), "collecting");
    we2_link_view_wipe(&L);
    CHECK(all_zero(L.view.buf, sizeof L.view.buf) && all_zero(L.rx.buf, sizeof L.rx.buf), "view_wipe clears everything");
}

static void t_view_restart_on_hello(void)
{
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    we2_link_view(&L, 10 * MS, 1);
    ack_all(11 * MS);
    send_hello(20 * MS, DP_LINK_VERSION);   /* the WE2 rebooted during the stream */
    for (int i = 0; i < 6; ++i) ack_all((21 + i) * MS);
    CHECK(S.ctl[S.n_ctl - 1].op == DP_OP_VIEW_START, "VIEW_START sent again after the HELLO");
}

static void t_hello_lost(void)
{
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);   /* the HELLO_REQ is acknowledged but its HELLO never arrives */
    for (int i = 0; i < 40; ++i) {
        send_frame((int64_t)i * 100 * MS, (uint32_t)i, (uint64_t)i * 100 * MS);
        we2_link_tick(&L, (int64_t)i * 100 * MS);
        ack_all((int64_t)i * 100 * MS + 1);
    }
    int reqs = 0;
    for (int i = 0; i < S.n_ctl; ++i) reqs += S.ctl[i].op == DP_OP_HELLO_REQ;
    CHECK(reqs == 2, "HELLO_REQ again after 2 s of frames without a HELLO (%d)", reqs);
    CHECK(L.hello_seen, "frames count as hello for STATUS");
    send_hello(4100 * MS, DP_LINK_VERSION);
    for (int i = 0; i < 40; ++i) we2_link_tick(&L, 4200 * MS + i * 100 * MS);
    reqs = 0;
    for (int i = 0; i < S.n_ctl; ++i) reqs += S.ctl[i].op == DP_OP_HELLO_REQ;
    CHECK(reqs == 2, "no more once the HELLO came");
}

static void t_aim_record(void)
{
    dms_config_t cfg;
    dms_config_defaults(&cfg);
    dp_frame_t f;
    make_frame(&f, 0x1234, 0);
    ble_view_aim_t a;
    view_relay_aim(&f, &cfg, &a);
    /* the same input through dms_aim directly */
    dms_aim_input_t ai;
    memset(&ai, 0, sizeof ai);
    ai.face = 1;
    ai.x0 = f.lm_box[0];
    ai.x1 = f.lm_box[2];
    ai.y0 = f.lm_box[1] * 0.75;
    ai.y1 = f.lm_box[3] * 0.75;
    ai.aspect = 0.75;
    ai.iod = 64.0 / 640.0;
    ai.yaw = 5.0;
    ai.pitch = -3.0;
    ai.roll = 1.0;
    ai.luma = 120.0;
    dms_aim_result_t r;
    dms_aim_score(&ai, &cfg, &r);
    CHECK(a.seq == 0x34, "seq = frame_id & 0xff");
    CHECK(a.hint == r.hint, "hint %u vs %d", a.hint, r.hint);
    CHECK(a.score == ble_view_score_byte(r.score, cfg.aim.good_score), "score byte");
    CHECK((a.flags & BLE_AIM_F_FACE) && a.iod == 50 && a.yaw == 5 && a.pitch == -3, "flags, iod 500 x 0.1, yaw, pitch");
    /* no face */
    f.flags = 0;
    view_relay_aim(&f, &cfg, &a);
    CHECK(a.hint == DMS_AIM_NO_FACE && a.flags == 0 && a.iod == 0 && a.yaw == 0, "no face");
    /* NaN landmark box = no face */
    make_frame(&f, 1, 0);
    f.lm_box[2] = NAN;
    view_relay_aim(&f, &cfg, &a);
    CHECK(a.hint == DMS_AIM_NO_FACE, "NaN box = no face");
    /* mirrored: the FRAME's bit or the setting swaps the camera-left / right hints */
    make_frame(&f, 1, 0);
    f.head_ypr_deg[0] = 45.0f;
    view_relay_aim(&f, &cfg, &a);
    const uint8_t plain = a.hint;
    f.flags |= DP_FF_MIRRORED;
    view_relay_aim(&f, &cfg, &a);
    CHECK((plain == DMS_AIM_CAM_LEFT && a.hint == DMS_AIM_CAM_RIGHT) || (plain == DMS_AIM_CAM_RIGHT && a.hint == DMS_AIM_CAM_LEFT),
          "mirrored swaps the hint (%u -> %u)", plain, a.hint);
}

/* An aiming frame (DP_FF_AIM) is scored against the centred square picture (view_relay.c aim_square) */
static void aim_ref(const dp_frame_t *f, const dms_config_t *cfg, dms_aim_result_t *r)
{
    const double w = f->img_w, h = f->img_h, s = w < h ? w : h, ox = (w - s) / 2.0, oy = (h - s) / 2.0;
    dms_aim_input_t ai;
    memset(&ai, 0, sizeof ai);
    ai.face = 1;
    ai.x0 = (f->lm_box[0] * w - ox) / s;
    ai.x1 = (f->lm_box[2] * w - ox) / s;
    ai.y0 = (f->lm_box[1] * h - oy) / s;
    ai.y1 = (f->lm_box[3] * h - oy) / s;
    ai.aspect = 1.0;
    ai.iod = f->iod_px / s;
    ai.roll = f->head_ypr_deg[2];
    ai.luma = f->face_luma;
    dms_config_t c2 = *cfg;
    c2.aim.iod_bad = cfg->aim.iod_bad * w / s;
    c2.aim.iod_good = cfg->aim.iod_good * w / s;
    dms_aim_score(&ai, &c2, r);
}

static void t_aim_square(void)
{
    dms_config_t cfg;
    dms_config_defaults(&cfg);
    dp_frame_t f;
    ble_view_aim_t a;
    dms_aim_result_t r;
    /* landscape 640 x 480: the square is x 80..560; the box 0.35..0.65 of 640 is 0.3..0.7 of the square */
    make_frame(&f, 0x77, 0);
    f.flags = DP_FF_FACE | DP_FF_AIM;
    f.head_ypr_deg[0] = NAN;   /* the detector gives no yaw or pitch */
    f.head_ypr_deg[1] = NAN;
    f.head_ypr_deg[2] = 2.0f;
    view_relay_aim(&f, &cfg, &a);
    aim_ref(&f, &cfg, &r);
    CHECK(a.hint == r.hint && a.score == ble_view_score_byte(r.score, cfg.aim.good_score), "square: hint %u / %d, score", a.hint, r.hint);
    CHECK((a.flags & BLE_AIM_F_FACE) && a.yaw == 0 && a.pitch == 0, "NaN yaw / pitch: a face, the angle bytes 0");
    CHECK(a.iod == 50, "the iod byte stays in frame widths (500 x 64 / 640), got %u", a.iod);
    CHECK(r.s_angle == 1.0 && a.hint != DMS_AIM_CAM_LEFT && a.hint != DMS_AIM_CAM_RIGHT && a.hint != DMS_AIM_CAM_HIGH &&
              a.hint != DMS_AIM_CAM_LOW, "no angle part, no angle hint");
    /* the size verdict is the full frame's at every distance: s_size(iod_px / s, ends x w / s) == s_size(iod_px / w, ends) */
    for (int px = 20; px <= 90; px += 2) {
        f.iod_px = (float)px;
        aim_ref(&f, &cfg, &r);
        dms_aim_input_t full;
        memset(&full, 0, sizeof full);
        full.face = 1;
        full.x0 = 0.35; full.x1 = 0.65; full.y0 = 0.25 * 0.75; full.y1 = 0.75 * 0.75; full.aspect = 0.75;
        full.iod = px / 640.0;
        full.luma = 120.0;
        dms_aim_result_t rf;
        dms_aim_score(&full, &cfg, &rf);
        CHECK(fabs(r.s_size - rf.s_size) < 1e-12, "size at iod %d px: square %.6f, full frame %.6f", px, r.s_size, rf.s_size);
        view_relay_aim(&f, &cfg, &a);
        CHECK(a.score == ble_view_score_byte(r.score, cfg.aim.good_score) && a.hint == r.hint, "record at iod %d px", px);
    }
    /* a face outside the square (in the side bands of the landscape frame) is out of the picture's frame */
    make_frame(&f, 1, 0);
    f.flags = DP_FF_FACE | DP_FF_AIM;
    f.lm_box[0] = 0.02f; f.lm_box[2] = 0.20f;   /* x 13..128 px: mostly left of the square's 80 */
    view_relay_aim(&f, &cfg, &a);
    aim_ref(&f, &cfg, &r);
    CHECK(!(a.flags & BLE_AIM_F_IN_FRAME) && a.hint == r.hint, "outside the square: not in frame (hint %u)", a.hint);
    /* portrait 480 x 640 (orient_k 1 or 3): the square is y 80..560 */
    make_frame(&f, 2, 0);
    f.flags = DP_FF_FACE | DP_FF_AIM;
    f.img_w = 480;
    f.img_h = 640;
    f.lm_box[1] = 0.05f; f.lm_box[3] = 0.40f;   /* y 32..256 px: its top above the square */
    view_relay_aim(&f, &cfg, &a);
    aim_ref(&f, &cfg, &r);
    CHECK(a.hint == r.hint && a.score == ble_view_score_byte(r.score, cfg.aim.good_score), "portrait square: hint %u / %d", a.hint, r.hint);
    /* the same frame without the flag: scored as before (the whole frame, its own angles) */
    make_frame(&f, 3, 0);
    dp_frame_t g = f;
    g.flags |= DP_FF_AIM;
    ble_view_aim_t b;
    view_relay_aim(&f, &cfg, &a);
    view_relay_aim(&g, &cfg, &b);
    CHECK(a.yaw == 5 && a.pitch == -3 && b.yaw == 0 && b.pitch == 0, "the flag alone changes the angle bytes");
}

static void t_wipe_flags(void)
{
    view_relay_set_ready(false);
    CHECK(!view_relay_ready(), "not ready");
    view_relay_set_ready(true);
    CHECK(view_relay_ready(), "ready");
    CHECK(view_relay_init() == 0, "init");
    (void)view_relay_take_wipe();
    view_relay_wipe();
    view_relay_wipe();
    CHECK(view_relay_take_wipe() == 1 && view_relay_take_wipe() == 0, "one wipe per request burst");
}

/* ver errors that pile up over a long drive are not a mismatch: only a run that keeps growing with no packet is */
static void t_mismatch_needs_growing_errors(void)
{
    /* 3 stray errors early, a long good run, then one more and a silent WE2 */
    setup(0);
    for (int i = 0; i < 3; ++i) stray_ver((int64_t)(1 + i) * SEC);
    int64_t t = 4 * SEC;
    for (uint32_t i = 0; t < 64 * SEC; ++i, t += 66 * MS) {
        send_frame(t, i, (uint64_t)t);
        we2_link_tick(&L, t);
    }
    CHECK(L.rx.stats.err_ver == 3, "3 ver errors so far (%u)", L.rx.stats.err_ver);
    stray_ver(t);
    for (int64_t u = t; u < t + 30 * SEC; u += 20 * MS) {
        we2_link_tick(&L, u);
        CHECK(!L.mismatch, "one ver error then silence is not a mismatch (%lld ms)", (long long)((u - t) / MS));
    }
    CHECK(S.resets >= 2, "the silent WE2 gets its pulses (%d)", S.resets);
    /* errors spread over a long run (one every 10 s between good frames), then a burst of 3 and silence */
    setup(0);
    t = 0;
    for (uint32_t i = 0; t < 100 * SEC; ++i, t += 66 * MS) {
        send_frame(t, i, (uint64_t)t);
        if (i % 150 == 75) stray_ver(t + 1);
        we2_link_tick(&L, t);
    }
    for (int i = 0; i < 3; ++i) stray_ver(t + i * MS);
    for (int64_t u = t; u < t + 20 * SEC; u += 20 * MS) {
        we2_link_tick(&L, u);
        CHECK(!L.mismatch, "a short burst before silence is not a mismatch");
    }
    CHECK(S.resets >= 1, "pulsed");
}

/* a PAUSE that got no ACK is sent again while FRAMEs keep coming */
static void t_state_fix_pause(void)
{
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    send_hello(2 * MS, DP_LINK_VERSION);
    for (int i = 0; i < 6; ++i) ack_all((3 + i) * MS);
    const int sent0 = count_op(DP_OP_PAUSE);
    int64_t t = 100 * MS;
    send_health(t, 85, 0, 0, 0);   /* overheat: PAUSE, never acknowledged */
    for (uint32_t i = 0; t < 6 * SEC; ++i, t += 66 * MS) {
        send_frame(t, i, (uint64_t)t);
        we2_link_tick(&L, t);
    }
    CHECK(L.overheated && L.n.ctl_failed >= 1, "the first PAUSE gave up");
    CHECK(count_op(DP_OP_PAUSE) - sent0 > WE2_CTL_TRIES, "PAUSE sent again while FRAMEs come (%d sends)", count_op(DP_OP_PAUSE) - sent0);
    CHECK(L.n.state_fixes >= 1, "counted");
    /* acknowledged at last and the WE2 stops: no more PAUSE */
    g_acked = S.n_ctl - 1;
    ack_all(t);
    CHECK(L.ctl_n == 0, "queue empty after the ACK");
    const int sends = count_op(DP_OP_PAUSE);
    for (int s = 1; s <= 10; ++s) {
        send_health(t + s * SEC, 85, 0, 0, 0);
        we2_link_tick(&L, t + s * SEC + 1);
    }
    CHECK(count_op(DP_OP_PAUSE) == sends, "no PAUSE while the WE2 is quiet");
}

/* a VIEW_STOP that got no ACK: the WE2 keeps streaming; VIEW_STOP goes again, every chunk is refused, and the ACK wipes */
static void t_state_fix_view_stop(void)
{
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    we2_link_view(&L, 10 * MS, 1);
    ack_all(11 * MS);
    we2_link_view(&L, 20 * MS, 0);   /* VIEW_STOP, never acknowledged */
    g_acked = S.n_ctl;
    uint8_t jpeg[2500];
    fill_jpeg(jpeg, sizeof jpeg, 9);
    for (int64_t t = 100 * MS; t < 10 * SEC; t += 250 * MS) {
        send_picture(t, (uint16_t)(t / MS), 7, jpeg, sizeof jpeg);
        we2_link_tick(&L, t + 1);
        CHECK(all_zero(L.view.buf, sizeof L.view.buf), "nothing assembled at %lld ms", (long long)(t / MS));
    }
    CHECK(S.pictures == 0, "no picture handed on");
    CHECK(count_op(DP_OP_VIEW_STOP) > 2 * WE2_CTL_TRIES, "VIEW_STOP sent again while chunks come (%d)", count_op(DP_OP_VIEW_STOP));
    CHECK(count_op(DP_OP_VIEW_STOP) <= 3 * 11, "rate-limited (%d)", count_op(DP_OP_VIEW_STOP));
    /* the WE2 hears it at last */
    while (L.ctl_n && L.ctl[0].sends == 0) we2_link_tick(&L, 10 * SEC);
    if (L.ctl_n) send_ack(10 * SEC + 1, L.ctl[0].seqs[L.ctl[0].sends - 1], DP_ACK_OK);
    CHECK(!L.view_stopping && all_zero(L.rx.buf, sizeof L.rx.buf) && all_zero(L.view.buf, sizeof L.view.buf), "wiped after the ACK");
}

/* a RUN that got no ACK: the WE2 sends HEALTH but no FRAME; RUN goes again before any reset pulse */
static void t_state_fix_run(void)
{
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    send_hello(2 * MS, DP_LINK_VERSION);
    for (int i = 0; i < 6; ++i) ack_all((3 + i) * MS);
    send_frame(10 * MS, 1, 0);
    we2_link_pause(&L, 20 * MS, WE2_PAUSE_CONSOLE, 1);
    ack_all(21 * MS);
    we2_link_pause(&L, 1 * SEC, WE2_PAUSE_CONSOLE, 0);   /* RUN, never acknowledged */
    const int runs0 = count_op(DP_OP_RUN);
    for (int s = 2; s <= 4; ++s) {
        send_health((int64_t)s * SEC, 40, 0, 0, 0);
        for (int k = 1; k <= 10; ++k) we2_link_tick(&L, (int64_t)s * SEC + k * 100 * MS);
    }
    CHECK(count_op(DP_OP_RUN) - runs0 > WE2_CTL_TRIES, "RUN sent again (%d)", count_op(DP_OP_RUN) - runs0);
    CHECK(S.resets == 0, "before any pulse");
}

/* a view on during an overheat pause comes back with the RUN */
static void t_pause_end_restarts_view(void)
{
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    we2_link_view(&L, 10 * MS, 1);
    ack_all(11 * MS);
    const int n0 = S.n_ctl;
    send_health(1 * SEC, 85, 0, 0, 0);
    ack_all(1 * SEC + 1);
    send_health(2 * SEC, 60, 0, 0, 0);
    for (int i = 0; i < 4; ++i) ack_all(2 * SEC + (i + 1) * MS);
    CHECK(S.n_ctl == n0 + 3, "PAUSE, RUN, VIEW_START (%d)", S.n_ctl - n0);
    CHECK(S.ctl[n0].op == DP_OP_PAUSE && S.ctl[n0 + 1].op == DP_OP_RUN && S.ctl[n0 + 2].op == DP_OP_VIEW_START, "in that order");
    /* without a view: RUN only */
    we2_link_view(&L, 3 * SEC, 0);
    ack_all(3 * SEC + 1);
    const int n1 = S.n_ctl;
    send_health(4 * SEC, 85, 0, 0, 0);
    ack_all(4 * SEC + 1);
    send_health(5 * SEC, 60, 0, 0, 0);
    ack_all(5 * SEC + 1);
    CHECK(S.n_ctl == n1 + 2 && S.ctl[n1 + 1].op == DP_OP_RUN, "PAUSE, RUN");
}

/* a HEALTH sent before the WE2 handled a SET_ORIENT does not bring the old k back */
static void t_orient_in_flight(void)
{
    setup_lens(0, 2, NULL);
    g_acked = 0;
    ack_all(1 * MS);
    we2_link_set_orient(&L, 2 * MS, DP_ORIENT_AUTO);   /* console "we2 orient auto" */
    send_health(100 * MS, 40, 0, 2, 1);                /* in flight: still locked at the old k */
    CHECK(S.orients == 0 && L.orient_k == DP_ORIENT_AUTO, "the old k is not stored (k %u, calls %d)", L.orient_k, S.orients);
    ack_all(200 * MS);
    send_health(1200 * MS, 40, 0, 0, 0);               /* searching */
    send_health(5 * SEC, 40, 0, 1, 1);                 /* locked again, at k 1 */
    CHECK(S.orients == 1 && S.orient_k == 1 && L.orient_k == 1, "the new lock is stored");
}

/* an aiming stream sets the orientation back to auto (the camera may have moved) */
static void t_orient_auto_at_aim_start(void)
{
    setup_lens(0, 3, NULL);
    g_acked = 0;
    ack_all(1 * MS);
    we2_link_view(&L, 10 * MS, 1);
    for (int i = 0; i < 4; ++i) ack_all((11 + i) * MS);
    CHECK(S.orients == 1 && S.orient_k == DP_ORIENT_AUTO && L.orient_k == DP_ORIENT_AUTO, "stored k forgotten (NVS gets auto)");
    CHECK(S.ctl[1].op == DP_OP_SET_ORIENT && S.ctl[1].orient_k == DP_ORIENT_AUTO && S.ctl[2].op == DP_OP_VIEW_START, "SET_ORIENT 255, VIEW_START");
    send_health(3 * SEC, 40, 0, 3, 1);   /* the WE2 locks again where the face is */
    CHECK(S.orients == 2 && S.orient_k == 3, "re-locked k stored");
    /* with auto stored there is nothing to forget */
    setup_lens(0, DP_ORIENT_AUTO, NULL);
    g_acked = 0;
    ack_all(1 * MS);
    we2_link_view(&L, 10 * MS, 1);
    CHECK(S.orients == 0 && count_op(DP_OP_SET_ORIENT) == 0, "already auto: nothing to forget");
}

/* overheated and the temperature becomes unreadable: still paused, but reported as a camera error */
static void t_overheat_temp_lost(void)
{
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    send_health(1 * SEC, 85, 0, 0, 0);
    ack_all(1 * SEC + 1);
    we2_link_status_t st;
    for (int s = 2; s < 2 + (int)WE2_TEMP_LOST_N - 1; ++s) send_health((int64_t)s * SEC, -128, 0, 0, 0);
    we2_link_status(&L, 31 * SEC, &st);
    CHECK(st.overheated && !st.temp_lost && !st.camera_err, "29 unreadable: still just overheated");
    send_health(31 * SEC, -128, 0, 0, 0);
    we2_link_status(&L, 31 * SEC, &st);
    CHECK(st.overheated && st.temp_lost && st.camera_err && st.pause_reasons == WE2_PAUSE_OVERHEAT, "30 unreadable: camera error, still paused");
    send_health(32 * SEC, 65, 0, 0, 0);
    we2_link_status(&L, 32 * SEC, &st);
    CHECK(!st.overheated && !st.temp_lost && !st.camera_err && st.pause_reasons == 0, "a readable 65 C clears it");
    /* unreadable while not overheated: nothing */
    for (int s = 33; s < 70; ++s) send_health((int64_t)s * SEC, -128, 0, 0, 0);
    we2_link_status(&L, 70 * SEC, &st);
    CHECK(!st.temp_lost && !st.camera_err, "not overheated: no camera error from the temperature");
}

/* a WE2 reboot whose HELLO was lost: a t_cap backstep or a fall in uptime asks for a HELLO */
static void t_hello_req_on_reboot(void)
{
    setup(0);
    g_acked = 0;
    ack_all(1 * MS);
    send_hello(2 * MS, DP_LINK_VERSION);
    for (int i = 0; i < 6; ++i) ack_all((3 + i) * MS);
    int64_t t = 100 * MS;
    for (uint32_t i = 0; i < 60; ++i, t += 66 * MS) send_frame(t, i, 20 * SEC + (uint64_t)t);
    const int req0 = count_op(DP_OP_HELLO_REQ);
    send_frame(t, 0, 2 * SEC);   /* t_cap back by 18 s */
    CHECK(count_op(DP_OP_HELLO_REQ) == req0 + 1 && L.n.hello_reqs == 1, "HELLO_REQ after a t_cap backstep");
    ack_all(t + 1);
    /* HEALTH uptime falls with no HELLO in between */
    send_health_up(t + 2 * SEC, 40, 0, 500);
    send_health_up(t + 3 * SEC, 40, 0, 501);
    CHECK(count_op(DP_OP_HELLO_REQ) == req0 + 1, "a rising uptime asks nothing");
    send_health_up(t + 4 * SEC, 40, 0, 2);
    CHECK(count_op(DP_OP_HELLO_REQ) == req0 + 2, "HELLO_REQ after the uptime fell");
    ack_all(t + 4 * SEC + 1);
    /* a reboot with its HELLO: no extra request */
    send_health_up(t + 5 * SEC, 40, 0, 600);
    send_hello(t + 6 * SEC, DP_LINK_VERSION);
    for (int i = 0; i < 6; ++i) ack_all(t + 6 * SEC + (i + 1) * MS);
    send_health_up(t + 7 * SEC, 40, 0, 1);
    CHECK(count_op(DP_OP_HELLO_REQ) == req0 + 2, "the HELLO came: no request");
}

/* the status carries the HEALTH's age (STATUS fps 0 and temperature limits in main.cpp) */
static void t_health_age(void)
{
    setup(0);
    we2_link_status_t st;
    we2_link_status(&L, 1 * SEC, &st);
    CHECK(st.health_age_us == -1, "no HEALTH yet");
    send_health(2 * SEC, 40, 0, 0, 0);
    we2_link_status(&L, 6 * SEC, &st);
    CHECK(st.health_age_us == 4 * SEC && st.health_valid, "age 4 s");
}

static void t_fuzz(void)
{
    setup(0);
    srand(99);
    uint32_t sent = 0;
    int64_t t = 0;
    for (int round = 0; round < 3000; ++round) {
        t += 10 * MS;
        const int what = rand() % 10;
        uint8_t buf[DP_MAX_PACKET];
        if (what < 4) {
            send_frame(t, sent++, (uint64_t)t);
        } else if (what < 6) {
            size_t n = (size_t)(rand() % 300);
            for (size_t i = 0; i < n; ++i) buf[i] = (uint8_t)rand();
            if (n > 3 && rand() % 3 == 0) { buf[0] = 0xA5; buf[1] = 0x5A; buf[2] = 1; }
            feed(t, buf, n);
        } else if (what == 6) {
            dp_frame_t f;
            make_frame(&f, 0, 0);
            size_t n = dp_frame_encode(buf, sizeof buf, g_seq++, &f);
            buf[(size_t)rand() % n] ^= (uint8_t)(1u << (rand() % 8));   /* damaged: must not pass (or count as a frame twice) */
            feed(t, buf, n);
        } else if (what == 7) {
            we2_link_rx_idle(&L, t);
        } else if (what == 8) {
            we2_link_view(&L, t, rand() % 2);
            uint8_t j[3000];
            fill_jpeg(j, sizeof j, (uint8_t)round);
            send_picture(t, (uint16_t)round, sent, j, (size_t)(1 + rand() % 2999));
        } else {
            we2_link_tick(&L, t);
            send_health(t, (int8_t)(rand() % 100), (uint32_t)rand(), (uint8_t)(rand() % 4), (uint8_t)(rand() % 2));
        }
    }
    we2_link_rx_idle(&L, t + 10 * MS);
    CHECK(S.n_frames >= (int)(sent * 9 / 10), "most intact frames decoded through garbage (%d of %u)", S.n_frames, sent);
    CHECK(S.n_frames <= (int)sent + 3, "damaged frames do not multiply (%d of %u)", S.n_frames, sent);
}

typedef struct {
    const char *name;
    void (*fn)(void);
} test_t;

static const test_t TESTS[] = {
    {"boot_sequence", t_boot_sequence},
    {"boot_auto_no_lens", t_boot_auto_no_lens},
    {"ctl_retry", t_ctl_retry},
    {"ctl_queue_and_coalesce", t_ctl_queue_and_coalesce},
    {"boot_noise", t_boot_noise},
    {"clock_filter", t_clock_filter},
    {"clock_through_link", t_clock_through_link},
    {"liveness_stall_reset", t_liveness_stall_reset},
    {"liveness_dead_no_flicker", t_liveness_dead_no_flicker},
    {"liveness_camera_error_holds_reset", t_liveness_camera_error_holds_reset},
    {"liveness_hello_restarts_reset", t_liveness_hello_restarts_reset},
    {"liveness_boot_silent", t_liveness_boot_silent},
    {"liveness_pause", t_liveness_pause},
    {"mismatch", t_mismatch},
    {"mismatch_needs_growing_errors", t_mismatch_needs_growing_errors},
    {"state_fix_pause", t_state_fix_pause},
    {"state_fix_view_stop", t_state_fix_view_stop},
    {"state_fix_run", t_state_fix_run},
    {"pause_end_restarts_view", t_pause_end_restarts_view},
    {"orient_in_flight", t_orient_in_flight},
    {"orient_auto_at_aim_start", t_orient_auto_at_aim_start},
    {"overheat_temp_lost", t_overheat_temp_lost},
    {"hello_req_on_reboot", t_hello_req_on_reboot},
    {"health_age", t_health_age},
    {"overheat", t_overheat},
    {"health_orient_camera_err", t_health_orient_camera_err},
    {"view_relay", t_view_relay},
    {"view_rate_fallback", t_view_rate_fallback},
    {"view_orient", t_view_orient},
    {"view_stop_wipes", t_view_stop_wipes},
    {"view_restart_on_hello", t_view_restart_on_hello},
    {"hello_lost", t_hello_lost},
    {"aim_record", t_aim_record},
    {"aim_square", t_aim_square},
    {"wipe_flags", t_wipe_flags},
    {"fuzz", t_fuzz},
};

int main(int argc, char **argv)
{
    const char *want = argc > 1 ? argv[1] : "all";
    const size_t n = sizeof TESTS / sizeof TESTS[0];
    if (!strcmp(want, "list")) {
        for (size_t i = 0; i < n; ++i) printf("%s\n", TESTS[i].name);
        return 0;
    }
    int failures = 0, ran = 0;
    for (size_t i = 0; i < n; ++i) {
        if (strcmp(want, "all") && strcmp(want, TESTS[i].name)) continue;
        g_name = TESTS[i].name;
        g_fail = 0;
        g_acked = 0;
        TESTS[i].fn();
        ran++;
        if (g_fail) failures++;
        else printf("ok %s\n", g_name);
    }
    if (!ran) {
        printf("FAIL unknown test %s\n", want);
        return 2;
    }
    return failures ? 1 : 0;
}
