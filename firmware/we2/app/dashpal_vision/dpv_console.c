/* UART0 debug console: see dpv_console.h. Plain C, no hardware (the platform glue is in dpv_main.c), so the host tests run
 * this very file (tests/test_we2_console.py). */
#include "dpv_config.h"

#if defined(DPV_CONSOLE) && DPV_CONSOLE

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
            c->run_on = 0;
            say(c, "frun off");
        } else if (c->still_on) {
            say(c, "frun err busy");
        } else {
            c->run_on = 1;
            c->run_until_ms = now(c) + s * 1000u;
            say(c, "frun on");
        }
    } else if (strcmp(tok[0], "fclk") == 0) {
        cmd_fclk(c, tok, n);
    } else if (strcmp(tok[0], "run") == 0) {
        say(c, c->env.run && c->env.run(c->env.ctx) == 0 ? "run ok" : "run err");
    } else if (strcmp(tok[0], "help") == 0) {
        say(c, "commands: run | fclk [bench|arm|set <src> <div> [spi_hz]|restore] | fl <off> <hex> <crc32> | fsum | "
               "fstill <feeds> <max> <6 x f32 hex> | frun <s>");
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
