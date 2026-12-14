/* UART0 debug console: see dpv_console.h. Plain C, no hardware (the platform glue is in dpv_main.c), so the host tests run
 * this very file (tests/test_we2_console.py). */
#include "dpv_config.h"

#if defined(DPV_CONSOLE) && DPV_CONSOLE
#if defined(__arm__)
#pragma GCC optimize("Os")   /* console builds: ITCM room (no per-frame arithmetic here; the host build keeps its flags) */
#endif

#include "dpv_console.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint32_t dpv_crc32(uint32_t crc, const uint8_t *p, uint32_t n)
{
    uint32_t i;
    int k;
    crc = ~crc;
    for (i = 0; i < n; ++i) {
        crc ^= p[i];
        for (k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

static void say(dpv_console_t *c, const char *s)
{
    if (c->env.print) c->env.print(c->env.ctx, s);
}

static uint32_t now(dpv_console_t *c)
{
    return c->env.now_ms ? c->env.now_ms(c->env.ctx) : 0u;
}

void dpv_console_init(dpv_console_t *c, const dpv_console_env_t *env)
{
    memset(c, 0, sizeof(*c));
    c->env = *env;
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
    c->cam_mode = 1;
#endif
}

static int hexval(char ch)
{
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

/* whole token as an unsigned number (base 10, or 16 when hex); -1 on anything else */
static int parse_u32(const char *s, int hex, uint32_t *out)
{
    char *end = NULL;
    unsigned long v;
    if (!s || !*s) return -1;
    v = strtoul(s, &end, hex ? 16 : 10);
    if (!end || *end) return -1;
    *out = (uint32_t)v;
    return 0;
}

#define MAX_TOK 10
static int split(char *s, char *tok[MAX_TOK])
{
    int n = 0;
    while (*s && n < MAX_TOK) {
        while (*s == ' ' || *s == '\t') ++s;
        if (!*s) break;
        tok[n++] = s;
        while (*s && *s != ' ' && *s != '\t') ++s;
        if (*s) *s++ = '\0';
    }
    while (*s == ' ' || *s == '\t') ++s;
    return *s ? -1 : n;   /* -1: too many tokens */
}

static void cmd_fl(dpv_console_t *c, char *tok[], int n)
{
    char out[64];
    uint32_t off = 0, crc = 0, nb, i;
    const char *hex;
    size_t hl;
    if (n != 4 || parse_u32(tok[1], 0, &off) != 0) {
        say(c, "fl err ? usage");
        c->loads_bad++;
        return;
    }
    hex = tok[2];
    hl = strlen(hex);
    if (hl == 0 || (hl & 1u) || hl > 2048u || strlen(tok[3]) != 8 || parse_u32(tok[3], 1, &crc) != 0) {
        snprintf(out, sizeof(out), "fl err %lu format", (unsigned long)off);
        say(c, out);
        c->loads_bad++;
        return;
    }
    nb = (uint32_t)(hl / 2u);
    if (off > c->env.buf_bytes || nb > c->env.buf_bytes - off) {
        snprintf(out, sizeof(out), "fl err %lu range", (unsigned long)off);
        say(c, out);
        c->loads_bad++;
        return;
    }
    {   /* decode into a scratch copy first: a bad line never touches the buffer */
        static uint8_t tmp[1024];
        for (i = 0; i < nb; ++i) {
            const int a = hexval(hex[2u * i]), b = hexval(hex[2u * i + 1u]);
            if (a < 0 || b < 0) {
                snprintf(out, sizeof(out), "fl err %lu hex", (unsigned long)off);
                say(c, out);
                c->loads_bad++;
                return;
            }
            tmp[i] = (uint8_t)(a * 16 + b);
        }
        if (dpv_crc32(0u, tmp, nb) != crc) {
            snprintf(out, sizeof(out), "fl err %lu crc", (unsigned long)off);
            say(c, out);
            c->loads_bad++;
            return;
        }
        memcpy(c->env.buf + off, tmp, nb);
    }
    c->loads_ok++;
    snprintf(out, sizeof(out), "fl ok %lu", (unsigned long)off);
    say(c, out);
}

static void cmd_fstill(dpv_console_t *c, char *tok[], int n)
{
    uint32_t feeds = 0, mx = 0, bits;
    float lens[6];
    int i;
    if (n != 9 || parse_u32(tok[1], 0, &feeds) != 0 || parse_u32(tok[2], 0, &mx) != 0 || feeds < 1u || mx < feeds || mx > 64u) {
        say(c, "fstill err usage");
        return;
    }
    for (i = 0; i < 6; ++i) {
        if (strlen(tok[3 + i]) != 8 || parse_u32(tok[3 + i], 1, &bits) != 0) {
            say(c, "fstill err lens");
            return;
        }
        memcpy(&lens[i], &bits, 4);
    }
    if (c->still_on || c->run_on) {
        say(c, "fstill err busy");
        return;
    }
    c->still_on = 1;
    c->still_feeds = (int)feeds;
    c->still_max = (int)mx;
    c->still_n = 0;
    c->still_face_at = -1;
    if (c->env.still_begin) c->env.still_begin(c->env.ctx, lens);
    say(c, "fstill on");
}

#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
static void cmd_fclk(dpv_console_t *c, char *tok[], int n)   /* camera twin: no clock experiments (ITCM room) */
{
    (void)tok;
    (void)n;
    say(c, "fclk unavailable");
}
#else
static void cmd_fclk(dpv_console_t *c, char *tok[], int n)
{
    char out[160];
    uint32_t src = 0, div = 0, qhz = 0, shz = 0, med = 0, mn = 0, mxu = 0;
    if (!c->env.fclk_get || !c->env.fclk_set || !c->env.bench || !c->env.model_ok) {
        say(c, "fclk unavailable");
        return;
    }
    if (n == 1) {
        if (c->env.fclk_get(c->env.ctx, &src, &div, &qhz, &shz) != 0) {
            say(c, "fclk err get");
            return;
        }
        snprintf(out, sizeof(out), "fclk src=%lu div=%lu qspi_hz=%lu spi_hz=%lu changed=%d", (unsigned long)src, (unsigned long)div,
                 (unsigned long)qhz, (unsigned long)shz, c->clock_changed);
        say(c, out);
        return;
    }
    if (n == 2 && strcmp(tok[1], "bench") == 0) {
        if (c->env.bench(c->env.ctx, 20, &med, &mn, &mxu) != 0) {
            say(c, "fclk bench err");
            return;
        }
        snprintf(out, sizeof(out), "fclk bench n=20 med_us=%lu min_us=%lu max_us=%lu", (unsigned long)med, (unsigned long)mn,
                 (unsigned long)mxu);
        say(c, out);
        return;
    }
    if (n == 2 && strcmp(tok[1], "arm") == 0) {
        c->armed = 1;
        c->armed_until_ms = now(c) + DPV_CON_ARM_MS;
        say(c, "fclk armed 10 s: fclk set <src> <div> [spi_hz]");
        return;
    }
    if (n == 2 && strcmp(tok[1], "restore") == 0) {
        const int rc = c->env.fclk_restore ? c->env.fclk_restore(c->env.ctx) : -1;
        if (rc == 0) c->clock_changed = 0;
        say(c, rc == 0 ? "fclk restored" : "fclk err restore");
        return;
    }
    if ((n == 4 || n == 5) && strcmp(tok[1], "set") == 0) {
        const int armed = c->armed && (int32_t)(c->armed_until_ms - now(c)) > 0;
        int ok;
        c->armed = 0;   /* one set per arm */
        if (!armed) {
            say(c, "fclk err not armed (fclk arm first, then set within 10 s)");
            return;
        }
        if (c->still_on || c->run_on) {
            say(c, "fclk err injection running");
            return;
        }
        if (parse_u32(tok[2], 0, &src) != 0 || parse_u32(tok[3], 0, &div) != 0 || (n == 5 && parse_u32(tok[4], 0, &shz) != 0)) {
            say(c, "fclk err usage");
            return;
        }
        if (c->env.bench(c->env.ctx, 20, &med, &mn, &mxu) == 0) {
            snprintf(out, sizeof(out), "fclk before n=20 med_us=%lu min_us=%lu max_us=%lu", (unsigned long)med, (unsigned long)mn,
                     (unsigned long)mxu);
            say(c, out);
        }
        if (c->env.fclk_set(c->env.ctx, src, div, shz) != 0) {
            if (c->env.fclk_restore) c->env.fclk_restore(c->env.ctx);
            say(c, "fclk err set: boot clock restored");
            return;
        }
        c->clock_changed = 1;
        if (c->env.fclk_get(c->env.ctx, &src, &div, &qhz, &shz) == 0) {
            snprintf(out, sizeof(out), "fclk now src=%lu div=%lu qspi_hz=%lu spi_hz=%lu", (unsigned long)src, (unsigned long)div,
                     (unsigned long)qhz, (unsigned long)shz);
            say(c, out);
        }
        ok = c->env.model_ok(c->env.ctx);
        if (ok != 1) {
            if (c->env.fclk_restore && c->env.fclk_restore(c->env.ctx) == 0) c->clock_changed = 0;
            say(c, "fclk hash_ok=0: XIP reads wrong at this clock; boot clock restored");
            return;
        }
        if (c->env.bench(c->env.ctx, 20, &med, &mn, &mxu) != 0) {
            say(c, "fclk hash_ok=1 bench err");
            return;
        }
        snprintf(out, sizeof(out), "fclk after hash_ok=1 n=20 med_us=%lu min_us=%lu max_us=%lu", (unsigned long)med, (unsigned long)mn,
                 (unsigned long)mxu);
        say(c, out);
        return;
    }
    say(c, "fclk err usage");
}
#endif

#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
static void cmd_snap(dpv_console_t *c, char *tok[], int n)
{
    uint32_t v[4];
    int raw, i, x, y, w, h;
    char out[96];
    if (!c->env.snap) {
        say(c, "snap unavailable");
        return;
    }
    if ((n != 2 && n != 6) || (strcmp(tok[1], "y") != 0 && strcmp(tok[1], "raw") != 0)) {
        say(c, "snap err usage");
        return;
    }
    raw = strcmp(tok[1], "raw") == 0;
    if (n == 6) {
        for (i = 0; i < 4; ++i)
            if (parse_u32(tok[2 + i], 0, &v[i]) != 0 || v[i] > 2000u) {
                say(c, "snap err usage");
                return;
            }
        x = (int)v[0];
        y = (int)v[1];
        w = (int)v[2];
        h = (int)v[3];
    } else {
        w = 640;
        h = 480;
        x = raw && c->cam_mode == 2 ? 320 : 0;
        y = raw && c->cam_mode == 2 ? 240 : 0;
    }
    if (!raw && (w < 1 || h < 1 || x + w > 640 || y + h > 480)) {
        say(c, "snap err region");
        return;
    }
    if (c->still_on || c->run_on || c->lrun_on) {
        say(c, "snap err busy");
        return;
    }
    if (c->env.snap(c->env.ctx, raw, x, y, w, h) != 0) {
        say(c, "snap err region");
        return;
    }
    snprintf(out, sizeof(out), "snap queued %s x=%d y=%d w=%d h=%d", raw ? "raw" : "y", x, y, w, h);
    say(c, out);
}
#endif

/* ---------------------------------------------------------------------------------------------- camera switches */
static const uint16_t k_cam_regs[7] = {0x380E, 0x380F, 0x3A02, 0x3A03, 0x3A14, 0x3A15, 0x3A00};

static int cam_rd16(dpv_console_t *c, uint16_t r, uint32_t *v)
{
    uint8_t a = 0, b = 0;
    if (c->env.cam_rd(c->env.ctx, r, &a) != 0 || c->env.cam_rd(c->env.ctx, (uint16_t)(r + 1u), &b) != 0) return -1;
    *v = ((uint32_t)a << 8) | b;
    return 0;
}

static int cam_wr16(dpv_console_t *c, uint16_t r, uint32_t v)
{
    return (c->env.cam_wr(c->env.ctx, r, (uint8_t)(v >> 8)) | c->env.cam_wr(c->env.ctx, (uint16_t)(r + 1u), (uint8_t)v)) ? -1 : 0;
}

static void cam_state(dpv_console_t *c, const char *what)
{
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
    uint8_t lk = 0;
#endif
    char out[300];
    uint32_t vts = 0, hts = 0, a60 = 0, a50 = 0, e_hi = 0, e_lo = 0, g = 0, luma = 0, frames = 0, expo, expo_us;
    uint8_t a00 = 0;
    int ok = cam_rd16(c, 0x380E, &vts) == 0 && cam_rd16(c, 0x380C, &hts) == 0 && cam_rd16(c, 0x3A02, &a60) == 0 &&
             cam_rd16(c, 0x3A14, &a50) == 0 && c->env.cam_rd(c->env.ctx, 0x3A00, &a00) == 0 && cam_rd16(c, 0x3500, &e_hi) == 0 &&
             cam_rd16(c, 0x3502, &e_lo) == 0 && cam_rd16(c, 0x350A, &g) == 0;
    if (!ok) {
        say(c, "cam err read");
        return;
    }
    expo = ((e_hi & 0x0F00u) << 8) | ((e_hi & 0xFFu) << 8) | ((e_lo >> 8) & 0xFFu);   /* 0x3500[3:0] 0x3501 0x3502: 1/16 line */
    expo_us = (uint32_t)(((uint64_t)expo * DPV_CAM_LINE_NS) / 16000u);
    if (c->env.cam_stats) c->env.cam_stats(c->env.ctx, &luma, &frames);
    snprintf(out, sizeof(out),
             "cam%s%s vts=%lu hts=%lu frame_us=%lu aec60=0x%04lx/%lu aec50=0x%04lx/%lu aec_max_us=%lu night=%d expo=0x%05lx/%lu/%lu "
             "gain_x16=%lu luma=%lu frames=%lu changed=0x%x",
             what[0] ? " " : "", what, (unsigned long)vts, (unsigned long)hts,
             (unsigned long)(((uint64_t)vts * DPV_CAM_LINE_NS) / 1000u), (unsigned long)a60, (unsigned long)(a60 / 16u),
             (unsigned long)a50, (unsigned long)(a50 / 16u), (unsigned long)(((uint64_t)a60 * DPV_CAM_LINE_NS) / 16000u),
             (a00 >> 2) & 1, (unsigned long)expo, (unsigned long)(expo / 16u), (unsigned long)expo_us, (unsigned long)(g & 0x3FFu),
             (unsigned long)luma, (unsigned long)frames, c->cam_changed);
    say(c, out);
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
    (void)c->env.cam_rd(c->env.ctx, 0x3503, &lk);
    snprintf(out, sizeof(out), "cam twin mode=%d lock=0x%02x lrun=%d", (int)c->cam_mode, (unsigned)lk, (int)c->lrun_on);
    say(c, out);
#endif
}

void dpv_console_poll(dpv_console_t *c)
{
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
    if (c->lrun_on && (int32_t)(now(c) - c->lrun_until_ms) >= 0) {
        c->lrun_on = 0;
        if (c->env.lrun) c->env.lrun(c->env.ctx, 0, 1);   /* prints "lrun off rows=<n>" */
    }
#endif
    if (c->cam_report && (int32_t)(now(c) - c->cam_report_ms) >= 0) {
        c->cam_report = 0;
        if (c->env.cam_rd) cam_state(c, "settled");
    }
}

static void cam_due(dpv_console_t *c)
{
    c->cam_report = 1;
    c->cam_report_ms = now(c) + DPV_CAM_SETTLE_MS;
}

static int cam_save(dpv_console_t *c)
{
    int i;
    if (c->cam_saved) return 0;
    for (i = 0; i < 7; ++i)
        if (c->env.cam_rd(c->env.ctx, k_cam_regs[i], &c->cam_boot[i]) != 0) return -1;
    c->cam_saved = 1;
    return 0;
}

static int cam_restore(dpv_console_t *c)
{
    int i, rc = 0;
    if (!c->cam_saved) return 0;
    for (i = 0; i < 7; ++i) rc |= c->env.cam_wr(c->env.ctx, k_cam_regs[i], c->cam_boot[i]);
    if (rc == 0) c->cam_changed = 0;
    return rc ? -1 : 0;
}

static void cmd_cam(dpv_console_t *c, char *tok[], int n)
{
    uint32_t v = 0, vts = 0, back = 0, back2 = 0;
    uint8_t a00 = 0, b = 0;
    int bad = 0;
    if (!c->env.cam_rd || !c->env.cam_wr) {
        say(c, "cam unavailable");
        return;
    }
    if (n == 1) {
        cam_state(c, "");
        if (!c->cam_saved && !c->cam_report_ms) cam_due(c);   /* the first one (boot): again once frames have come */
        return;
    }
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
    if (n == 2 && (strcmp(tok[1], "lock") == 0 || strcmp(tok[1], "unlock") == 0)) {
        const uint8_t want = strcmp(tok[1], "lock") == 0 ? 0x03u : 0x00u;
        uint8_t got = 0xFFu;
        if (c->env.cam_wr(c->env.ctx, 0x3503, want) != 0 || c->env.cam_rd(c->env.ctx, 0x3503, &got) != 0 || got != want) {
            (void)c->env.cam_wr(c->env.ctx, 0x3503, 0x00u);
            say(c, "cam err readback: unlocked");
        }
        cam_state(c, tok[1]);
        return;
    }
    if (n == 3 && strcmp(tok[1], "mode") == 0) {
        uint32_t m = 0;
        if (parse_u32(tok[2], 0, &m) != 0 || (m != 1u && m != 2u) || !c->env.cam_mode) {
            say(c, "cam err usage mode 1|2");
            return;
        }
        if (c->still_on || c->run_on || c->lrun_on) {
            say(c, "cam err busy");
            return;
        }
        if (c->env.cam_mode(c->env.ctx, (int)m) != 0) {
            say(c, "cam err mode");
            return;
        }
        c->cam_mode = (uint8_t)m;
        c->cam_saved = 0;   /* 'cam restore' now means this mode's table values */
        c->cam_changed = 0;
        cam_state(c, "mode");
        cam_due(c);
        return;
    }
    if ((n == 3 || n == 4) && strcmp(tok[1], "reg") == 0) {   /* one sensor register, hex: read, or write and read back */
        uint32_t a = 0, w = 0;
        uint8_t got = 0;
        char out[32];
        if (hexval(tok[2][0]) < 0 || parse_u32(tok[2], 1, &a) != 0 || a > 0xFFFFu ||
            (n == 4 && (hexval(tok[3][0]) < 0 || parse_u32(tok[3], 1, &w) != 0 || w > 0xFFu))) {
            say(c, "cam err usage reg <addr> [<value>]");
            return;
        }
        if (n == 4) {
            if (c->still_on || c->run_on || c->lrun_on) {
                say(c, "cam err busy");
                return;
            }
            if (c->env.cam_wr(c->env.ctx, (uint16_t)a, (uint8_t)w) != 0) {
                say(c, "cam err write");
                return;
            }
        }
        if (c->env.cam_rd(c->env.ctx, (uint16_t)a, &got) != 0) {
            say(c, "cam err read");
            return;
        }
        snprintf(out, sizeof(out), "cam reg 0x%04lx 0x%02x", (unsigned long)a, (unsigned)got);
        say(c, out);
        return;
    }
#endif
    if (n == 2 && strcmp(tok[1], "restore") == 0) {
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
        (void)c->env.cam_wr(c->env.ctx, 0x3503, 0x00u);   /* unlocked, as the tables boot */
#endif
        say(c, cam_restore(c) == 0 ? "cam restored" : "cam err restore");
        cam_state(c, "restore");
        cam_due(c);
        return;
    }
    if (n != 3 || parse_u32(tok[2], 0, &v) != 0) {
        say(c, "cam err usage");
        return;
    }
    if (cam_save(c) != 0 || cam_rd16(c, 0x380E, &vts) != 0) {
        say(c, "cam err read");
        return;
    }
    if (strcmp(tok[1], "vts") == 0) {
        if (v < 984u || v > 1968u) {
            say(c, "cam err range vts 984..1968");
            return;
        }
        bad = cam_wr16(c, 0x380E, v) != 0 || cam_rd16(c, 0x380E, &back) != 0 || back != v;
        if (!bad) c->cam_changed |= 1u;
    } else if (strcmp(tok[1], "aec") == 0) {
        if (v < 4u || v + 4u > vts) {
            say(c, "cam err range aec 4..vts-4");
            return;
        }
        bad = cam_wr16(c, 0x3A02, v * 16u) != 0 || cam_wr16(c, 0x3A14, v * 16u) != 0 || cam_rd16(c, 0x3A02, &back) != 0 ||
              cam_rd16(c, 0x3A14, &back2) != 0 || back != v * 16u || back2 != v * 16u;
        if (!bad) c->cam_changed |= 2u;
    } else if (strcmp(tok[1], "night") == 0) {
        if (v > 1u || c->env.cam_rd(c->env.ctx, 0x3A00, &a00) != 0) {
            say(c, "cam err usage");
            return;
        }
        a00 = (uint8_t)(v ? (a00 | 0x04u) : (a00 & ~0x04u));
        bad = c->env.cam_wr(c->env.ctx, 0x3A00, a00) != 0 || c->env.cam_rd(c->env.ctx, 0x3A00, &b) != 0 || b != a00;
        if (!bad) c->cam_changed |= 4u;
    } else {
        say(c, "cam err usage");
        return;
    }
    if (bad) {   /* the sensor did not take it: back to the boot values at once */
        (void)cam_restore(c);
        say(c, "cam err readback: restored");
        cam_state(c, "restore");
        cam_due(c);
        return;
    }
    cam_state(c, tok[1]);
    cam_due(c);
}

void dpv_console_line(dpv_console_t *c, const char *line)
{
    char buf[DPV_CON_LINE_MAX + 1];
    char *tok[MAX_TOK];
    int n;
    strncpy(buf, line, DPV_CON_LINE_MAX);
    buf[DPV_CON_LINE_MAX] = '\0';
    n = split(buf, tok);
    if (n == 0) return;
    if (n < 0) {
        say(c, "err too many arguments");
        return;
    }
    if (strcmp(tok[0], "fl") == 0) {
        cmd_fl(c, tok, n);
    } else if (strcmp(tok[0], "fsum") == 0) {
        char out[48];
        snprintf(out, sizeof(out), "fsum crc=%08lx", (unsigned long)dpv_crc32(0u, c->env.buf, c->env.buf_bytes));
        say(c, out);
    } else if (strcmp(tok[0], "fstill") == 0) {
        cmd_fstill(c, tok, n);
    } else if (strcmp(tok[0], "frun") == 0) {
        uint32_t s = 0;
        if (n != 2 || parse_u32(tok[1], 0, &s) != 0 || s > 3600u) {
            say(c, "frun err usage");
        } else if (s == 0u) {
            const int was = c->run_on;
            c->run_on = 0;
            say(c, "frun off");
            if (was && c->env.run_hist) c->env.run_hist(c->env.ctx, 0);
        } else if (c->still_on) {
            say(c, "frun err busy");
        } else {
            c->run_on = 1;
            c->run_until_ms = now(c) + s * 1000u;
            if (c->env.run_hist) c->env.run_hist(c->env.ctx, 1);
            say(c, "frun on");
        }
    } else if (strcmp(tok[0], "fclk") == 0) {
        cmd_fclk(c, tok, n);
    } else if (strcmp(tok[0], "fdump") == 0) {
        if (!c->env.tdump) {
            say(c, "fdump unavailable");
        } else if (c->still_on || c->run_on) {
            say(c, "fdump err busy");
        } else {
            say(c, "fdump on");
            c->env.tdump(c->env.ctx);
        }
    } else if (strcmp(tok[0], "fdbg") == 0) {
        uint32_t on = 0;
        if (!c->env.sd_on) {
            say(c, "fdbg unavailable");
        } else if (n != 2 || parse_u32(tok[1], 0, &on) != 0 || on > 1u) {
            say(c, "fdbg err usage");
        } else {
            c->env.sd_on(c->env.ctx, (int)on);
            say(c, on ? "fdbg on" : "fdbg off");
        }
    } else if (strcmp(tok[0], "cam") == 0) {
        cmd_cam(c, tok, n);
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
    } else if (strcmp(tok[0], "snap") == 0) {
        cmd_snap(c, tok, n);
    } else if (strcmp(tok[0], "lrun") == 0) {
        uint32_t s = 0, k = 1;
        if (!c->env.lrun) {
            say(c, "lrun unavailable");
        } else if ((n != 2 && n != 3) || parse_u32(tok[1], 0, &s) != 0 || s > 3600u ||
                   (n == 3 && (parse_u32(tok[2], 0, &k) != 0 || k < 1u || k > 30u))) {
            say(c, "lrun err usage");
        } else if (s == 0u) {
            if (c->lrun_on) {
                c->lrun_on = 0;
                c->env.lrun(c->env.ctx, 0, 1);
            } else {
                say(c, "lrun off rows=0");
            }
        } else if (c->still_on || c->run_on || c->lrun_on) {
            say(c, "lrun err busy");
        } else {
            c->lrun_on = 1;
            c->lrun_until_ms = now(c) + s * 1000u;
            c->env.lrun(c->env.ctx, 1, (int)k);   /* prints "lrun on ..." */
        }
#endif
    } else if (strcmp(tok[0], "x") == 0) {
        char out[256];
        long v = 0;
        char *end = NULL;
        out[0] = '\0';
        if (!c->env.xset) {
            say(c, "x unavailable");
        } else if (n == 1) {
            c->env.xset(c->env.ctx, NULL, 0, out, (int)sizeof(out));
            say(c, out);
        } else if (n == 3 && (v = strtol(tok[2], &end, 10), end && *end == '\0' && end != tok[2])) {
            if (c->env.xset(c->env.ctx, tok[1], (int32_t)v, out, (int)sizeof(out)) != 0) say(c, "x err key or value");
            say(c, out);
        } else {
            say(c, "x err usage");
        }
    } else if (strcmp(tok[0], "run") == 0) {
        say(c, c->env.run && c->env.run(c->env.ctx) == 0 ? "run ok" : "run err");
    } else if (strcmp(tok[0], "help") == 0) {
        say(c, "commands: run | fclk [bench|arm|set <src> <div> [spi_hz]|restore] | fl <off> <hex> <crc32> | fsum | "
               "fstill <feeds> <max> <6 x f32 hex> | frun <s> | cam [vts <l>|aec <l>|night <0|1>|restore] | x [<key> <int>]");
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
        say(c, "twin: snap y|raw [x y w h] | cam lock|unlock | cam mode 1|2 | cam reg <addr> [<val>] | lrun <s> [k]");
#endif
    } else {
        say(c, "err unknown command");
    }
}

void dpv_console_feed(dpv_console_t *c, const uint8_t *p, uint32_t n)
{
    uint32_t i;
    for (i = 0; i < n; ++i) {
        const char ch = (char)p[i];
        if (ch == '\r') continue;
        if (ch == '\n') {
            if (c->overflow) say(c, "err line too long");
            else if (c->len) {
                c->line[c->len] = '\0';
                dpv_console_line(c, c->line);
            }
            c->len = 0;
            c->overflow = 0;
            continue;
        }
        if (c->len < DPV_CON_LINE_MAX) c->line[c->len++] = ch;
        else c->overflow = 1;
    }
}

int dpv_console_inject(dpv_console_t *c)
{
    if (c->run_on && (int32_t)(now(c) - c->run_until_ms) >= 0) {
        c->run_on = 0;
        say(c, "frun off");
        if (c->env.run_hist) c->env.run_hist(c->env.ctx, 0);
    }
    return c->still_on || c->run_on;
}

void dpv_console_after_frame(dpv_console_t *c, int face)
{
    if (!c->still_on) return;
    c->still_n++;
    if (face && c->still_face_at < 0) c->still_face_at = c->still_n;
    if (c->still_n >= c->still_feeds && (face || c->still_n >= c->still_max)) {
        c->still_on = 0;
        if (c->env.still_end) c->env.still_end(c->env.ctx, c->still_n, c->still_face_at);
    }
}

#endif /* DPV_CONSOLE */
