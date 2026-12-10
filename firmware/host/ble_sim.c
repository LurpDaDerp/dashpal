/* DashPal BLE link simulator: the firmware's real ble_link.c, ble_auth.c and ble_proto.c (with ble_crypto_mbedtls.c over
 * mbedTLS) behind a line protocol on stdin / stdout, for the cross-repository test (RoadWise npm run e2e:dashpal) and by
 * hand.  The protocol is documented in docs/BLE_PROTOCOL.md section 9.  Build: firmware/host/build_ble.sh.
 *
 *   build/ble_sim [--boot-id HEX] [--ack-ms N] [--mac 12HEX] [--phone 16HEX:64HEX ...] [--seed HEX]
 *
 * NimBLE is replaced by "every notify succeeds" (BLOCK <conn> 1 makes a phone's notifies fail, as with ENOMEM).  The
 * buzzer is replaced by PLAY / STOP lines: what it audibly plays.  The AUTH characteristic is AW (write) / AR (read), INFO
 * is INFO; every TX frame is printed sealed and in clear, every RX frame must be sealed.  A pairing computes at once (the
 * device's worker, run inside the write; PAIRFAIL makes the next ones fail as the dashcam's own internal error), and the
 * window's key pair is precomputed after every command that leaves one wanted.  The button's gestures are PRESS5 / PRESS10,
 * the engine's tracked face FACE; the setup hold and the advertised service are printed as they change (HOLD, ADV).  The
 * aiming stream gets the engine's aim results from AIMF and the vision board's pictures from VIEWF (the stand-in JPEG) or
 * VIEWJ (a stand-in with a parseable header, for compact pictures); its VIEW notifications print as VX after every TX frame
 * waiting for that phone, its start and stop as VIEW and LED aim; VIEWRUN prints the stream's diagnostics. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "ble_auth.h"
#include "ble_gatt.h"   /* BLE_FW_MAJOR / BLE_FW_MINOR (the header is plain C) */
#include "ble_link.h"

#define SOUND_PAIRED_CODE 6     /* PLAY once codes beyond the ALERT sounds */
#define SOUND_IDENTIFY_CODE 7
#define SOUND_VIEW_CODE 8       /* a paired phone opened the camera view (a re-aim) */
#define MAX_CONN 32

static ble_link_t *L;
static ble_auth_t *A;
static uint32_t now_ms;
static int muted, gate;
static int cont_code, cont_tier, cont_level;   /* what the engine requests */
static int audible_code = -1, audible_level = -1;
static unsigned blocked;                        /* bit per conn handle (< 32): notifies fail */
static int claim_shown = -1;                    /* the conn holding the setup claim as last reported, -1 none */
static int hold_shown = -1;                     /* the setup hold's conn as last reported, -1 none (or away) */
static int hold_live_shown;
static unsigned adv_shown;                      /* the advertised service as last reported */
static uint16_t mtu_of[MAX_CONN];
static int forget_conn = -1;                    /* COMMAND 4 seen: ble_auth_forget after the command (the device's link task) */
static int pair_fail;                           /* PAIRFAIL: this many more pairings fail as the dashcam's own */
static uint64_t rng_state;

static const char *const TERM_TXT[] = {"auth", "seal", "proof", "key", "claim", "forget", "replaced"};
static const char *const UNDO_TXT[] = {"-", "cancel", "expired", "max", "window", "wipe"};
static const char *const SRC_TXT[] = {"none", "boot", "button", "console", "command"};
static uint8_t hold_id[8];                      /* the provisional phone, from its PAIRED line */
static uint8_t view_buf[BLE_VIEW_MAX_JPEG];     /* the aiming stream's image buffer (PSRAM on the device) */
static unsigned view_blocked;                   /* bit per conn handle (< 32): VIEW notifies fail */
static unsigned aim_seq;                        /* the camera frame counter the AIM frames carry */

/* the requested continuous sound is critical (tier 3), gated or not: alerts.c sounds no one-shot and no identify sound
 * on the buzzer then (alerts_play_once drops the one-shot, the identify system sound is skipped) */
static int critical_on(void) { return cont_code && cont_tier >= 3; }

static void rand_fill(void *u, uint8_t *out, size_t n)   /* splitmix64: deterministic with --seed */
{
    (void)u;
    for (size_t i = 0; i < n; ++i) {
        if (i % 8 == 0) {
            uint64_t z = (rng_state += 0x9E3779B97F4A7C15ull);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z ^= z >> 31;
            memcpy(out + i, &z, n - i < 8 ? n - i : 8);
        }
    }
}

static void hex_out(const uint8_t *b, size_t n)
{
    for (size_t i = 0; i < n; ++i) printf("%02x", b[i]);
}

static void on_do(void *user, ble_do_t what, uint16_t conn, int arg)
{
    (void)user;
    switch (what) {
    case BLE_DO_GATE: gate = arg; break;
    case BLE_DO_PLAY_ONCE: if (!muted && !critical_on()) printf("PLAY once %d\n", arg); break;
    case BLE_DO_PAIRED_CHIME: printf("PLAY once %d\n", SOUND_PAIRED_CODE); break;
    case BLE_DO_IDENTIFY: if (!critical_on()) printf("PLAY once %d\n", SOUND_IDENTIFY_CODE); break;
    case BLE_DO_TEST_SOUND: printf("PLAY once %d\n", arg); break;
    case BLE_DO_RECALIBRATE: printf("CMD recalibrate %u\n", (unsigned)conn); break;
    case BLE_DO_FORGET: forget_conn = conn; break;
    case BLE_DO_TERMINATE: printf("TERM %u %s\n", (unsigned)conn, arg >= 0 && arg <= BLE_TERM_REPLACED ? TERM_TXT[arg] : "auth"); break;
    case BLE_DO_WINDOW: printf("WINDOW %d\n", arg); break;
    case BLE_DO_UNDO:
        printf("UNDO ");
        hex_out(hold_id, 8);
        printf(" %s\n", arg >= BLE_UNDO_CANCEL && arg <= BLE_UNDO_WIPE ? UNDO_TXT[arg] : "-");
        break;
    case BLE_DO_VIEW:   /* the aiming stream started (1 setup, 2 re-aim: the camera-view sound) / stopped (the device
                         * recalibrates): the status LED's dash-dot follows it */
        if (arg == BLE_VIEW_KIND_REAIM) printf("VIEW %u on reaim\nLED aim 1\nPLAY once %d\n", (unsigned)conn, SOUND_VIEW_CODE);
        else if (arg) printf("VIEW %u on\nLED aim 1\n", (unsigned)conn);
        else printf("VIEW %u off %u\nLED aim 0\nCMD recalibrate %u\n", (unsigned)conn, (unsigned)ble_link_view(L)->last_stop, (unsigned)conn);
        break;
    }
}

static void on_auth(void *user, int what, uint16_t conn, const uint8_t *id)
{
    (void)user;
    switch (what) {
    case BLE_AUTH_EV_UP: printf("AUTH %u up\n", (unsigned)conn); break;
    case BLE_AUTH_EV_REKEY: printf("AUTH %u rekey\n", (unsigned)conn); break;
    case BLE_AUTH_EV_DROPPED: printf("AUTH %u dropped\n", (unsigned)conn); break;
    case BLE_AUTH_EV_PAIRED:   /* provisional: under the setup hold until COMMIT or UNDO */
        memcpy(hold_id, id, 8);
        printf("PAIRED %u ", (unsigned)conn);
        hex_out(id, 8);
        printf("\n");
        break;
    case BLE_AUTH_EV_COMMITTED:
        printf("COMMIT %u ", (unsigned)conn);
        hex_out(id, 8);
        printf("\n");
        break;
    default: break;
    }
}

/* the device's worker, run at once inside the PAIR_OPEN write: the pairing's X25519 and key derivation, then its install.
 * While PAIRFAIL's count lasts, a computation that succeeded is reported as our own failure (as an mbedTLS allocation
 * failure would be), so the phone is answered R_NOT_NOW and keeps the claim. */
static int post_job(void *user, const ble_auth_job_t *job)
{
    (void)user;
    ble_auth_job_t j = *job;
    ble_auth_compute(A, &j);
    if (pair_fail > 0 && j.ok == 1) {
        pair_fail--;
        j.ok = -2;
    }
    ble_auth_install(A, now_ms, &j);   /* wipes j */
    return 0;
}

/* what the buzzer plays now: the requested continuous sound unless muted or gated */
static void report_buzzer(void)
{
    const int code = (cont_code && !muted && !gate) ? cont_code : 0;
    const int level = code ? cont_level : 0;
    if (code == audible_code && level == audible_level) return;
    if (code) printf("PLAY cont %d %d\n", code, level);
    else if (audible_code > 0) printf("STOP\n");
    audible_code = code;
    audible_level = level;
}

/* CLAIM <conn> | CLAIM - when the setup claim's holder changed */
static void report_claim(void)
{
    uint16_t c = 0;
    const int holder = ble_link_claim_conn(L, now_ms, &c) ? (int)c : -1;
    if (holder == claim_shown) return;
    if (holder < 0) printf("CLAIM -\n");
    else printf("CLAIM %d\n", holder);
    claim_shown = holder;
}

/* HOLD <conn> when a setup hold starts or its phone comes back on a link, HOLD - when it ends (not while it is away) */
static void report_hold(void)
{
    ble_link_hold_info_t h;
    ble_link_hold_info(L, now_ms, &h);
    if (h.live && h.conn >= 0 && (!hold_live_shown || h.conn != hold_shown)) printf("HOLD %d\n", h.conn);
    else if (!h.live && hold_live_shown) printf("HOLD -\n");
    hold_live_shown = h.live;
    if (h.conn >= 0 || !h.live) hold_shown = h.live ? h.conn : -1;
}

/* ADV <suffix> when the advertised service changes (0001 closed, 00f0 new, 00f1 setup, 00f2 open) */
static void report_adv(void)
{
    const unsigned u = ble_link_adv_uuid(L, now_ms);
    if (u == adv_shown) return;
    printf("ADV %04x\n", u);
    adv_shown = u;
}

/* the device's deferred work: a forget (the link task), the window's next key pair (the worker) */
static void deferred(void)
{
    if (forget_conn >= 0) {
        const uint16_t c = (uint16_t)forget_conn;
        forget_conn = -1;
        const int before = ble_auth_count(A);
        ble_auth_forget(A, now_ms, c);
        if (before > 0 && ble_auth_count(A) == 0) ble_link_no_phone_window(L, now_ms, BLE_WINDOW_BOOT_MS);   /* the last one */
    }
    if (ble_auth_wants_pair(A, now_ms)) {
        uint8_t b[32], B[32];
        if (ble_auth_make_pair(A, b, B) == 0) ble_auth_give_pair(A, b, B);
        bc_wipe(b, sizeof b);
    }
}

/* the aiming stream's records, after every TX frame waiting for their phone (all of them; the device: 6 a round) */
static void flush_view(void)
{
    ble_view_t *V = ble_link_view(L);
    for (;;) {
        uint8_t rec[BLE_VIEW_REC_MAX], wire[BLE_VIEW_REC_MAX + 20];
        uint16_t conn = 0;
        const int vc = ble_view_conn(V);
        if (vc < 0 || ble_link_tx_pending(L, (uint16_t)vc)) return;
        const int n = ble_view_next(V, now_ms, rec, sizeof rec, &conn);
        if (n <= 0) return;
        const int m = ble_auth_seal_view(A, now_ms, conn, rec, (size_t)n, wire, sizeof wire);
        const int ok = m > 0 && !(conn < 32 && (view_blocked >> conn & 1u));
        ble_view_sent(V, now_ms, ok);
        if (!ok) return;   /* offered again later, sealed with the next counter */
        printf("VX %u ", (unsigned)conn);
        hex_out(wire, (size_t)m);
        printf(" ");
        hex_out(rec, (size_t)n);
        printf("\n");
    }
}

static void flush_tx(void)
{
    ble_tx_t tx;
    unsigned skip = 0;
    deferred();
    report_claim();
    report_hold();
    report_adv();
    while (ble_link_tx_next(L, now_ms, skip, &tx)) {
        uint8_t wire[BLE_SEALED_MAX];
        const int n = ble_auth_seal(A, now_ms, tx.conn, tx.buf, tx.len, wire, sizeof wire);
        if (n < 0) {   /* not authenticated (or its counter ran out): never sent in clear */
            ble_link_tx_done(L, now_ms, &tx, 1);
            continue;
        }
        const int ok = !(tx.conn < 32 && (blocked >> tx.conn & 1u));
        ble_link_tx_done(L, now_ms, &tx, ok);
        if (!ok) {
            skip |= 1u << tx.slot;
            continue;
        }
        printf("TX %u ", (unsigned)tx.conn);
        hex_out(wire, (size_t)n);
        printf(" ");
        hex_out(tx.buf, tx.len);
        printf("\n");
    }
    flush_view();
    report_buzzer();
}

/* VIEWJ's header of n bytes (16-4096) at jpeg[0..n): ff d8; a quantisation-table segment ff db with length n - 14 whose
 * bytes are (seed*13 + i*7 + 1) & 0xff (i = 0, 1, ...); a start-of-scan segment ff da 00 08 01 01 00 00 3f 00.  It
 * depends on seed only (and n). */
static void jpeg_header(uint8_t *jpeg, size_t n, unsigned seed)
{
    const size_t dqt = n - 14u;   /* the DQT segment's length field: itself and its payload (2 + 2 + dqt + 10 = n) */
    size_t p = 2;
    jpeg[p++] = 0xff;
    jpeg[p++] = 0xdb;
    jpeg[p++] = (uint8_t)(dqt >> 8);
    jpeg[p++] = (uint8_t)(dqt & 0xffu);
    for (size_t i = 0; i + 2 < dqt; ++i) jpeg[p++] = (uint8_t)((seed * 13u + i * 7u + 1u) & 0xffu);
    static const uint8_t SOS[10] = {0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00};
    memcpy(jpeg + p, SOS, sizeof SOS);
}

static int parse_hex(const char *s, uint8_t *out, size_t cap, size_t *n)
{
    size_t len = strlen(s);
    if (len % 2 || len / 2 > cap) return -1;
    for (size_t i = 0; i < len / 2; ++i) {
        unsigned v;
        if (sscanf(s + 2 * i, "%2x", &v) != 1) return -1;
        out[i] = (uint8_t)v;
    }
    *n = len / 2;
    return 0;
}

static void sound(const ble_once_t *once, int n)
{
    ble_link_on_sound(L, now_ms, (uint8_t)cont_code, (uint8_t)cont_tier, (uint8_t)cont_level, once, n);
}

static int conn_ok(long c) { return c >= 0 && c < MAX_CONN; }

#ifdef BLE_SIM_EXT
/* an extension compiled into the same file (firmware/host/xiao_sim/xiao_sim_ble.c: the XIAO app around this link):
 * init after the link is up (non-zero = exit 2), and every input line first (-1 = not its command) */
static int ble_sim_ext_init(int argc, char **argv);
static int ble_sim_ext_line(char *line);
#endif

static int handle(char *line)
{
    char cmd[16] = "";
    char hex[1024];
    long a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0;
    if (sscanf(line, "%15s", cmd) != 1) return 0;
    if (!strcmp(cmd, "Q")) return 1;
    if (!strcmp(cmd, "T")) {
        if (sscanf(line, "T %ld", &a) != 1 || a < 0 || (uint32_t)a < now_ms) { printf("ERR time\n"); return 0; }
        now_ms = (uint32_t)a;
        ble_link_tick(L, now_ms);
    } else if (!strcmp(cmd, "C")) {
        const int k = sscanf(line, "C %ld %ld", &a, &b);
        if (k < 1 || !conn_ok(a) || (k == 2 && (b < 23 || b > 517))) { printf("ERR connect\n"); return 0; }
        mtu_of[a] = (uint16_t)(k == 2 ? b : 247);
        ble_link_on_connect(L, now_ms, (uint16_t)a);
        ble_link_set_mtu(L, now_ms, (uint16_t)a, mtu_of[a]);
        ble_auth_on_connect(A, now_ms, (uint16_t)a);
    } else if (!strcmp(cmd, "MTU")) {
        if (sscanf(line, "MTU %ld %ld", &a, &b) != 2 || !conn_ok(a) || b < 23 || b > 517) { printf("ERR mtu\n"); return 0; }
        mtu_of[a] = (uint16_t)b;
        ble_link_set_mtu(L, now_ms, (uint16_t)a, mtu_of[a]);
    } else if (!strcmp(cmd, "D")) {
        if (sscanf(line, "D %ld", &a) != 1 || !conn_ok(a)) { printf("ERR disconnect\n"); return 0; }
        ble_auth_on_disconnect(A, (uint16_t)a);
        ble_link_on_disconnect(L, now_ms, (uint16_t)a);
    } else if (!strcmp(cmd, "INFO")) {
        if (sscanf(line, "INFO %ld", &a) != 1 || !conn_ok(a)) { printf("ERR info\n"); return 0; }
        uint8_t out[BLE_INFO_LEN_V2];
        ble_auth_info(A, now_ms, (uint16_t)a, out);
        printf("INFO %ld ", a);
        hex_out(out, sizeof out);
        printf("\n");
    } else if (!strcmp(cmd, "AW")) {
        uint8_t buf[256];
        size_t n = 0;
        if (sscanf(line, "AW %ld %1023s", &a, hex) != 2 || !conn_ok(a) || parse_hex(hex, buf, sizeof buf, &n)) { printf("ERR aw\n"); return 0; }
        const int st = ble_auth_write(A, now_ms, (uint16_t)a, mtu_of[a], buf, n);
        printf("AW %ld %02x\n", a, (unsigned)st);
    } else if (!strcmp(cmd, "AR")) {
        if (sscanf(line, "AR %ld", &a) != 1 || !conn_ok(a)) { printf("ERR ar\n"); return 0; }
        uint8_t out[BLE_AUTH_PAIR_RESP_LEN];
        const size_t n = ble_auth_read(A, (uint16_t)a, out, sizeof out);
        printf("AR %ld ", a);
        hex_out(out, n);
        printf("\n");
    } else if (!strcmp(cmd, "RX")) {
        uint8_t buf[512], plain[64];
        size_t n = 0;
        if (sscanf(line, "RX %ld %1023s", &a, hex) != 2 || !conn_ok(a) || parse_hex(hex, buf, sizeof buf, &n)) { printf("ERR rx\n"); return 0; }
        const int m = ble_auth_open(A, now_ms, (uint16_t)a, buf, n, plain, sizeof plain);
        if (m > 0) ble_link_on_rx(L, now_ms, (uint16_t)a, plain, (size_t)m);
        else if (m == BLE_AUTH_E_NOT_UP) ble_link_on_rx(L, now_ms, (uint16_t)a, NULL, 0);   /* counted as unauthorized */
        else printf("DROP %ld %s\n", a, m == BLE_AUTH_E_REPLAY ? "replay" : "bad");
    } else if (!strcmp(cmd, "EV")) {
        if (sscanf(line, "EV %ld %ld %ld %ld %ld %ld %ld", &a, &b, &c, &d, &e, &f, &g) != 7) { printf("ERR event\n"); return 0; }
        ble_event_rec_t r;
        memset(&r, 0, sizeof r);
        r.ev = (uint8_t)a;
        r.tier_aud = (uint8_t)((b & 3) | (c ? 0x80 : 0));
        r.detail = (uint8_t)d;
        r.t_ms = (uint32_t)e;
        r.dur_ds = (uint16_t)f;
        r.value_x10 = (int16_t)g;
        ble_link_on_event(L, now_ms, &r);
    } else if (!strcmp(cmd, "SND")) {
        if (sscanf(line, "SND %ld %ld %ld", &a, &b, &c) != 3 || a < 1 || a > 6 || a == 5 || b < 1 || b > 3 || c < 0 || c > 3) {
            printf("ERR sound\n");
            return 0;
        }
        cont_code = (int)a;
        cont_tier = (int)b;
        cont_level = (int)c;
        sound(NULL, 0);
    } else if (!strcmp(cmd, "SNDOFF")) {
        cont_code = cont_tier = cont_level = 0;
        sound(NULL, 0);
    } else if (!strcmp(cmd, "ONCE")) {
        if (sscanf(line, "ONCE %ld", &a) != 1 || a < 1 || a > 5) { printf("ERR once\n"); return 0; }
        const ble_once_t o = {(int)a, (uint8_t)a};
        sound(&o, 1);
    } else if (!strcmp(cmd, "STATE")) {
        long fps = 0, temp = 0;
        if (sscanf(line, "STATE %ld %ld %ld %ld", &a, &b, &fps, &temp) < 2) { printf("ERR state\n"); return 0; }
        ble_link_set_device(L, now_ms, (uint8_t)a, (uint8_t)b, (uint8_t)fps, (int8_t)temp);
    } else if (!strcmp(cmd, "MUTE")) {
        if (sscanf(line, "MUTE %ld", &a) != 1) { printf("ERR mute\n"); return 0; }
        muted = a != 0;
        ble_link_set_muted(L, now_ms, muted);
    } else if (!strcmp(cmd, "PAIRWIN")) {
        if (sscanf(line, "PAIRWIN %ld", &a) != 1) { printf("ERR pairwin\n"); return 0; }
        if (a) ble_link_open_window(L, now_ms, BLE_WINDOW_MS, BLE_WSRC_CONSOLE);
        else ble_link_close_window(L, now_ms);
    } else if (!strcmp(cmd, "PAIRFAIL")) {
        if (sscanf(line, "PAIRFAIL %ld", &a) != 1 || a < 0 || a > 255) { printf("ERR pairfail\n"); return 0; }
        pair_fail = (int)a;
    } else if (!strcmp(cmd, "WIPE")) {   /* 10 presses' first half / "ble unpair": every phone forgotten, every link ended */
        ble_auth_forget_all(A, now_ms);
        ble_link_no_phone_window(L, now_ms, BLE_WINDOW_BOOT_MS);   /* no phone left: silent window until 10 min from now */
        printf("PHONES 0\n");
    } else if (!strcmp(cmd, "PRESS5")) {   /* the button 5 times: the window for 120 s (a setup in progress undone) */
        ble_link_open_window(L, now_ms, BLE_WINDOW_MS, BLE_WSRC_BUTTON);
    } else if (!strcmp(cmd, "PRESS10")) {   /* 10 times within 6 s: every phone forgotten, then the window */
        ble_auth_forget_all(A, now_ms);
        ble_link_open_window(L, now_ms, BLE_WINDOW_MS, BLE_WSRC_BUTTON);   /* 120 s with the button's source ... */
        ble_link_no_phone_window(L, now_ms, BLE_WINDOW_BOOT_MS);            /* ... then silent until 10 min from now */
    } else if (!strcmp(cmd, "FACE")) {
        if (sscanf(line, "FACE %ld", &a) != 1 || a < 0 || a > 3600000) { printf("ERR face\n"); return 0; }
        ble_link_note_face(L, now_ms, (uint32_t)a);
    } else if (!strcmp(cmd, "HOLDQ")) {
        ble_link_hold_info_t h;
        ble_link_hold_info(L, now_ms, &h);
        if (!h.live) printf("HOLD - none 0\n");
        else if (h.conn < 0) printf("HOLD - %s %u\n", SRC_TXT[h.src >= 0 && h.src <= BLE_WSRC_COMMAND ? h.src : 0], (unsigned)(h.left_ms / 1000u));
        else printf("HOLD %d %s %u\n", h.conn, SRC_TXT[h.src >= 0 && h.src <= BLE_WSRC_COMMAND ? h.src : 0], (unsigned)(h.left_ms / 1000u));
    } else if (!strcmp(cmd, "PHONES")) {
        printf("PHONES %d", ble_auth_count(A));
        for (int i = 0; i < ble_auth_count(A); ++i) {
            uint8_t id[8];
            ble_auth_record_id(A, i, id);
            printf(" ");
            hex_out(id, 8);
        }
        printf("\n");
    } else if (!strcmp(cmd, "BLOCK")) {
        if (sscanf(line, "BLOCK %ld %ld", &a, &b) != 2 || a < 0 || a > 31) { printf("ERR block\n"); return 0; }
        if (b) blocked |= 1u << a;
        else blocked &= ~(1u << a);
    } else if (!strcmp(cmd, "AIMF")) {   /* the engine's aim result for the next frame (the AIM frame's fields) */
        if (sscanf(line, "AIMF %ld %ld %ld %ld %ld %ld", &a, &b, &c, &d, &e, &f) != 6 || a < 0 || a > 255 || b < 0 || b > 255 ||
            c < 0 || c > 255 || d < 0 || d > 255 || e < -128 || e > 127 || f < -128 || f > 127) {
            printf("ERR aimf\n");
            return 0;
        }
        const ble_view_aim_t r = {(uint8_t)(aim_seq++ & 0xffu), (uint8_t)a, (uint8_t)b, (uint8_t)c, (uint8_t)d, (int8_t)e, (int8_t)f};
        ble_link_view_aim(L, now_ms, &r);
    } else if (!strcmp(cmd, "VIEWF") || !strcmp(cmd, "VIEWJ")) {
        /* the vision board offers a picture: when one is wanted, the stand-in JPEG of len bytes.  VIEWF <len> [k]: ff d8, then
         * (i*31 + frame*7) & 0xff for i = 2 .. len-3, then ff d9.  VIEWJ <len> <hdr_len> [hdr_seed] [k]: a header of hdr_len
         * bytes (jpeg_header) in place of the first hdr_len of those.  k: the quarter turns it was made at (default unknown) */
        const int j = cmd[4] == 'J';
        long hl = 0, seed = 0;
        b = -1;
        const int got = j ? sscanf(line, "VIEWJ %ld %ld %ld %ld", &a, &hl, &seed, &b) : sscanf(line, "VIEWF %ld %ld", &a, &b);
        if (got < (j ? 2 : 1) || a < 4 || a > 8192 || (j && (hl < 16 || hl > 4096 || hl + 3 > a || seed < 0 || seed > 255))) {
            printf(j ? "ERR viewj\n" : "ERR viewf\n");
            return 0;
        }
        ble_view_t *V = ble_link_view(L);
        const uint32_t tok = ble_view_begin_frame(V, now_ms);
        if (tok) {
            static uint8_t jpeg[8192];
            /* the number this image gets: a picture waiting for a credit is replaced under its number */
            const unsigned fr = V->img_ready && !V->img_started ? V->img_frame : V->frame == 255 ? 1u : V->frame + 1u;
            jpeg[0] = 0xff;
            jpeg[1] = 0xd8;
            for (long i = 2; i < a - 2; ++i) jpeg[i] = (uint8_t)(((unsigned long)i * 31u + fr * 7u) & 0xffu);
            jpeg[a - 2] = 0xff;
            jpeg[a - 1] = 0xd9;
            if (j) jpeg_header(jpeg, (size_t)hl, (unsigned)seed);
            ble_view_put_image_k(V, now_ms, tok, jpeg, (size_t)a, (int)b);   /* over 6144 bytes: dropped, as the encoder's overflow */
        }
    } else if (!strcmp(cmd, "CAM")) {   /* the camera delivering frames to the engine (gate camera) */
        if (sscanf(line, "CAM %ld", &a) != 1) { printf("ERR cam\n"); return 0; }
        ble_link_view_device(L, now_ms, a != 0, 0, 1);
    } else if (!strcmp(cmd, "VIEWQ")) {
        ble_view_info_t vi;
        ble_link_view_info(L, now_ms, &vi);
        printf("VIEWS %d ", vi.on);
        if (vi.conn < 0) printf("- "); else printf("%d ", vi.conn);
        printf("%u %u %u\n", vi.unacked, (unsigned)ble_link_view(L)->st.images, (unsigned)vi.left_s);
    } else if (!strcmp(cmd, "VIEWRUN")) {   /* the current (or last) stream's diagnostics, as "ble" shows them */
        ble_view_run_info_t ri;
        ble_view_run_info(ble_link_view(L), now_ms, &ri);
        printf("VIEWRUN mode=%d mtu=%u offered=%u gated=%u busy=%u taken=%u replaced=%u waits=%u sent=%u acked=%u lost=%u whole=%u "
               "compact=%u records=%u hdr_saved=%u\n",
               ble_link_view(L)->compact ? 3 : 1, (unsigned)ri.r.mtu, (unsigned)ri.r.offered, (unsigned)ri.r.gated, (unsigned)ri.r.busy,
               (unsigned)ri.r.taken, (unsigned)ri.r.replaced, (unsigned)ri.r.credit_waits, (unsigned)ri.r.sent, (unsigned)ri.r.acked,
               (unsigned)ri.r.lost, (unsigned)ri.r.whole, (unsigned)ri.r.compact, (unsigned)ri.r.records, (unsigned)ri.r.hdr_saved);
    } else if (!strcmp(cmd, "VIEWBLOCK")) {
        if (sscanf(line, "VIEWBLOCK %ld %ld", &a, &b) != 2 || a < 0 || a > 31) { printf("ERR viewblock\n"); return 0; }
        if (b) view_blocked |= 1u << a;
        else view_blocked &= ~(1u << a);
    } else if (!strcmp(cmd, "CTXQ")) {
        double sp, lm;
        ble_link_context(L, now_ms, &sp, &lm);
        printf("CTX ");
        if (isnan(sp)) printf("nan "); else printf("%.3f ", sp);
        if (isnan(lm)) printf("nan\n"); else printf("%.3f\n", lm);
    } else {
        printf("ERR unknown command\n");
        return 0;
    }
    flush_tx();
    return 0;
}

static int hexarg(const char *s, uint8_t *out, size_t want)
{
    size_t n = 0;
    return parse_hex(s, out, want, &n) == 0 && n == want ? 0 : -1;
}

int main(int argc, char **argv)
{
    ble_link_config_t cfg = {0, BLE_ACK_MS_DEFAULT, 0};
    ble_auth_config_t ac;
    memset(&ac, 0, sizeof ac);
    static const uint8_t DEFAULT_MAC[6] = {0xf4, 0x12, 0xfa, 0x0c, 0x9e, 0x01};
    memcpy(ac.mac, DEFAULT_MAC, 6);
    uint8_t blob[BLE_AUTH_BLOB_MAX];
    int have_boot = 0, have_seed = 0, n_phones = 0;
    size_t blob_n = 6;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--boot-id")) { cfg.boot_id = (uint32_t)strtoul(argv[i + 1], NULL, 16); have_boot = 1; }
        else if (!strcmp(argv[i], "--ack-ms")) cfg.ack_ms = (uint32_t)strtoul(argv[i + 1], NULL, 10);
        else if (!strcmp(argv[i], "--mac")) {
            if (hexarg(argv[i + 1], ac.mac, 6)) { fprintf(stderr, "--mac: 12 hex digits\n"); return 2; }
        } else if (!strcmp(argv[i], "--seed")) {
            rng_state = strtoull(argv[i + 1], NULL, 16);
            have_seed = 1;
        } else if (!strcmp(argv[i], "--phone")) {   /* id:key, a pairing stored before boot (records as ble_auth_serialize) */
            const char *colon = strchr(argv[i + 1], ':');
            char id_hex[17] = "";
            if (!colon || colon - argv[i + 1] != 16 || n_phones >= BLE_AUTH_MAX_PHONES) { fprintf(stderr, "--phone: 16HEX:64HEX, 4 at most\n"); return 2; }
            memcpy(id_hex, argv[i + 1], 16);
            uint8_t *r = blob + blob_n;
            if (hexarg(id_hex, r, 8) || hexarg(colon + 1, r + 8, 32)) { fprintf(stderr, "--phone: 16HEX:64HEX\n"); return 2; }
            const uint32_t order = (uint32_t)(n_phones + 1);
            memcpy(r + 40, &order, 4);   /* little-endian host (x86, the e2e's WSL) */
            blob_n += 44;
            n_phones++;
        }
    }
    if (!have_boot || !cfg.boot_id) {   /* the device draws a random non-zero boot id every boot */
        uint32_t x = (uint32_t)time(NULL) ^ ((uint32_t)getpid() << 16) ^ (uint32_t)clock();
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        cfg.boot_id = x ? x : 1;
    }
    if (!have_seed) rng_state = (uint64_t)time(NULL) * 0x2545F4914F6CDD1Dull ^ (uint64_t)getpid() ^ (uint64_t)cfg.boot_id << 32;
    cfg.bond_count = (uint8_t)n_phones;
    L = (ble_link_t *)calloc(1, ble_link_sizeof());
    A = (ble_auth_t *)calloc(1, ble_auth_sizeof());
    if (!L || !A) return 1;
    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("BOOT %08x\n", (unsigned)cfg.boot_id);
    ble_link_init(L, &cfg, on_do, NULL, 0);
    ble_link_set_view_buffer(L, view_buf, sizeof view_buf);
    ac.rand = rand_fill;
    ac.notify = on_auth;
    ac.post_job = post_job;
    ac.fw_major = BLE_FW_MAJOR;
    ac.fw_minor = BLE_FW_MINOR;
    ble_auth_init(A, &ac, L);
    if (n_phones) {
        blob[0] = BLE_AUTH_RECORD_VERSION;
        blob[1] = (uint8_t)n_phones;
        const uint32_t counter = (uint32_t)n_phones;
        memcpy(blob + 2, &counter, 4);
        const uint32_t crc = bc_crc32(blob, blob_n);
        memcpy(blob + blob_n, &crc, 4);
        if (ble_auth_load(A, blob, blob_n + 4) != 0) { fprintf(stderr, "--phone: unreadable records\n"); return 2; }
    }
    flush_tx();
#ifdef BLE_SIM_EXT
    if (ble_sim_ext_init(argc, argv)) return 2;
#endif
    char line[1200];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
#ifdef BLE_SIM_EXT
        const int r = ble_sim_ext_line(line);
        if (r > 0) break;
        if (r == 0) {
            flush_tx();
            fflush(stdout);
            continue;
        }
#endif
        if (handle(line)) break;
        fflush(stdout);
    }
    free(L);
    free(A);
    return 0;
}
