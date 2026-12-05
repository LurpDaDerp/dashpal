/* Host driver of the UART0 console (dpv_console.c, built with -DDPV_CONSOLE=1) for tests/test_we2_console.py and the
 * loopback test of tools/hw/inject_face.py: stdin bytes go to the console exactly as UART0 delivers them; replies go to
 * stdout. Stub platform: a 640 x 480 Y buffer, a clock that advances 1 ms per call, and lines starting with '!' that play the
 * camera and the hardware:
 *   !frame <face 0|1>   one camera frame: when the console injects, it counts as an injected frame
 *   !advance <ms>       the clock moves on
 *   !hash <0|1>         what the landmark model's re-hash reports after a clock change
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../dpv_console.h"

static uint8_t Y[640 * 480];
static uint32_t T_MS = 1000;
static int HASH_OK = 1;
static uint32_t SRC = 1, DIV = 0;

static void pr(void *ctx, const char *s)
{
    (void)ctx;
    printf("%s\n", s);
    fflush(stdout);
}
static uint32_t now_ms(void *ctx)
{
    (void)ctx;
    return T_MS;
}
static int fget(void *ctx, uint32_t *s, uint32_t *d, uint32_t *q, uint32_t *h)
{
    (void)ctx;
    *s = SRC;
    *d = DIV;
    *q = 96000000u / (DIV + 1u);
    *h = *q / 2u;
    return 0;
}
static int fset(void *ctx, uint32_t s, uint32_t d, uint32_t hz)
{
    (void)ctx;
    printf("stub fclk_set %u %u %u\n", s, d, hz);
    SRC = s;
    DIV = d;
    return 0;
}
static int frestore(void *ctx)
{
    (void)ctx;
    printf("stub fclk_restore\n");
    SRC = 1;
    DIV = 0;
    return 0;
}
static int model_ok(void *ctx)
{
    (void)ctx;
    return HASH_OK;
}
static int bench(void *ctx, int n, uint32_t *med, uint32_t *mn, uint32_t *mx)
{
    (void)ctx;
    *med = 1000u + DIV;
    *mn = 900u;
    *mx = 1100u;
    return n == 20 ? 0 : -1;
}
static int run(void *ctx)
{
    (void)ctx;
    return 0;
}
static void sbegin(void *ctx, const float lens[6])
{
    (void)ctx;
    printf("stub still_begin %.6g %.6g %.6g %.6g %.6g %.6g\n", lens[0], lens[1], lens[2], lens[3], lens[4], lens[5]);
}
static void send_(void *ctx, int frames, int face_at)
{
    (void)ctx;
    printf("inj n=%d face_at=%d crc=%08lx\n", frames, face_at, (unsigned long)dpv_crc32(0u, Y, sizeof(Y)));
    printf("inj end none\n");
}

int main(void)
{
    dpv_console_t c;
    dpv_console_env_t e;
    static char line[4096];
    memset(&e, 0, sizeof(e));
    e.print = pr;
    e.now_ms = now_ms;
    e.buf = Y;
    e.buf_bytes = sizeof(Y);
    e.fclk_get = fget;
    e.fclk_set = fset;
    e.fclk_restore = frestore;
    e.model_ok = model_ok;
    e.bench = bench;
    e.run = run;
    e.still_begin = sbegin;
    e.still_end = send_;
    dpv_console_init(&c, &e);
    while (fgets(line, sizeof(line), stdin)) {
        if (line[0] == '!') {
            int v = 0;
            if (sscanf(line, "!frame %d", &v) == 1) {
                if (dpv_console_inject(&c)) {
                    printf("stub frame injected\n");
                    dpv_console_after_frame(&c, v);
                } else {
                    printf("stub frame camera\n");
                }
            } else if (sscanf(line, "!advance %d", &v) == 1) {
                T_MS += (uint32_t)v;
            } else if (sscanf(line, "!hash %d", &v) == 1) {
                HASH_OK = v;
            }
            fflush(stdout);
            continue;
        }
        dpv_console_feed(&c, (const uint8_t *)line, (uint32_t)strlen(line));
        fflush(stdout);
    }
    return 0;
}
