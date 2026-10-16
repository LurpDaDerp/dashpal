/* DashPal BLE link simulator: the firmware's real ble_link.c + ble_proto.c behind a line protocol on
 * stdin / stdout, for the cross-repository test (RoadWise npm run e2e:dashpal) and by hand.  The
 * protocol is documented in docs/BLE_PROTOCOL.md section 9.
 *
 *   gcc -O2 -std=c99 -Wall -Wextra -Werror -I../xiao_esp32s3_sense/main ble_sim.c \
 *       ../xiao_esp32s3_sense/main/ble_link.c ../xiao_esp32s3_sense/main/ble_proto.c -lm -o build/ble_sim
 *   build/ble_sim [--boot-id HEX] [--ack-ms N] [--bonds N]
 *
 * NimBLE is replaced by "every notify succeeds" (BLOCK <conn> 1 makes a phone's notifies fail, as with
 * ENOMEM).  The buzzer is replaced by PLAY / STOP lines: what it audibly plays.  ID <conn> <value> is a write
 * to the IDENTIFY characteristic (answered ID <conn> ok|busy|closed), and a CLAIM <conn>|- line reports every
 * change of the setup claim's holder. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "ble_link.h"

#define SOUND_PAIRED_CODE 6     /* PLAY once codes beyond the ALERT sounds */
#define SOUND_IDENTIFY_CODE 7

static ble_link_t *L;
static uint32_t now_ms;
static int muted, gate;
static int cont_code, cont_tier, cont_level;   /* what the engine requests */
static int audible_code = -1, audible_level = -1;
static unsigned blocked;                        /* bit per conn handle (< 32): notifies fail */
static uint8_t bonds;
static int claim_shown = -1;                    /* the conn holding the setup claim as last reported, -1 none */

/* the requested continuous sound is critical (tier 3), gated or not: alerts.c sounds no one-shot and no identify sound
 * on the buzzer then (alerts_play_once drops the one-shot, the identify system sound is skipped) */
static int critical_on(void) { return cont_code && cont_tier >= 3; }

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
    case BLE_DO_FORGET: printf("TERM %u forget\n", (unsigned)conn); break;
    case BLE_DO_TERMINATE: printf("TERM %u auth\n", (unsigned)conn); break;
    case BLE_DO_UNPAIR_TERMINATE: printf("TERM %u unpair\n", (unsigned)conn); break;
    case BLE_DO_WINDOW: printf("WINDOW %d\n", arg); break;
    }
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

static void flush_tx(void)
{
    ble_tx_t tx;
    unsigned skip = 0;
    report_claim();
    while (ble_link_tx_next(L, now_ms, skip, &tx)) {
        const int ok = !(tx.conn < 32 && (blocked >> tx.conn & 1u));
        ble_link_tx_done(L, now_ms, &tx, ok);
        if (!ok) {
            skip |= 1u << tx.slot;
            continue;
        }
        printf("TX %u ", (unsigned)tx.conn);
        for (int i = 0; i < tx.len; ++i) printf("%02x", tx.buf[i]);
        printf("\n");
    }
    report_buzzer();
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
        if (sscanf(line, "C %ld %ld %ld", &a, &b, &c) != 3 || a < 0 || a > 0xFFFF) { printf("ERR connect\n"); return 0; }
        ble_link_on_connect(L, now_ms, (uint16_t)a);
        if (c) ble_link_on_security(L, now_ms, (uint16_t)a, b != 0);
    } else if (!strcmp(cmd, "D")) {
        if (sscanf(line, "D %ld", &a) != 1) { printf("ERR disconnect\n"); return 0; }
        ble_link_on_disconnect(L, now_ms, (uint16_t)a);
    } else if (!strcmp(cmd, "RX")) {
        uint8_t buf[512];
        size_t n = 0;
        if (sscanf(line, "RX %ld %1023s", &a, hex) != 2 || parse_hex(hex, buf, sizeof buf, &n)) { printf("ERR rx\n"); return 0; }
        ble_link_on_rx(L, now_ms, (uint16_t)a, buf, n);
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
        if (a) ble_link_open_window(L, now_ms, BLE_WINDOW_MS);
        else ble_link_close_window(L, now_ms);
    } else if (!strcmp(cmd, "ID")) {
        if (sscanf(line, "ID %ld %ld", &a, &b) != 2 || a < 0 || a > 0xFFFF || b < 0 || b > 255) { printf("ERR identify\n"); return 0; }
        const int r = ble_link_on_identify(L, now_ms, (uint16_t)a, (uint8_t)b);
        printf("ID %ld %s\n", a, r == BLE_ID_OK ? "ok" : r == BLE_ID_BUSY ? "busy" : "closed");
    } else if (!strcmp(cmd, "BOND")) {
        if (sscanf(line, "BOND %ld", &a) != 1) { printf("ERR bond\n"); return 0; }
        if (ble_link_on_bonded(L, now_ms, (uint16_t)a)) {
            if (bonds < 4) bonds++;
            ble_link_set_bonds(L, now_ms, bonds);
            ble_link_on_security(L, now_ms, (uint16_t)a, 1);
        }
    } else if (!strcmp(cmd, "BLOCK")) {
        if (sscanf(line, "BLOCK %ld %ld", &a, &b) != 2 || a < 0 || a > 31) { printf("ERR block\n"); return 0; }
        if (b) blocked |= 1u << a;
        else blocked &= ~(1u << a);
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

int main(int argc, char **argv)
{
    ble_link_config_t cfg = {0, BLE_ACK_MS_DEFAULT, 1};
    int have_boot = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--boot-id")) { cfg.boot_id = (uint32_t)strtoul(argv[i + 1], NULL, 16); have_boot = 1; }
        else if (!strcmp(argv[i], "--ack-ms")) cfg.ack_ms = (uint32_t)strtoul(argv[i + 1], NULL, 10);
        else if (!strcmp(argv[i], "--bonds")) cfg.bond_count = (uint8_t)strtoul(argv[i + 1], NULL, 10);
    }
    if (!have_boot || !cfg.boot_id) {   /* the device draws a random non-zero boot id every boot */
        uint32_t x = (uint32_t)time(NULL) ^ ((uint32_t)getpid() << 16) ^ (uint32_t)clock();
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        cfg.boot_id = x ? x : 1;
    }
    bonds = cfg.bond_count;
    L = (ble_link_t *)calloc(1, ble_link_sizeof());
    if (!L) return 1;
    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("BOOT %08x\n", (unsigned)cfg.boot_id);
    ble_link_init(L, &cfg, on_do, NULL, 0);
    flush_tx();
    char line[1200];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        if (handle(line)) break;
        fflush(stdout);
    }
    free(L);
    return 0;
}
