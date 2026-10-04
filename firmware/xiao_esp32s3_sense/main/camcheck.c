/* "camcheck N": camera-frame integrity test on live frames while the pipeline runs (camcheck.h). */
#include "camcheck.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "app_config.h"
#include "esp_heap_caps.h"
#include "esp_log.h"

static const char *TAG = "camcheck";

#define FRAME_BYTES ((size_t)APP_FRAME_W * APP_FRAME_H * 2)
#define SETTLE_FRAMES 4    /* the sensor switches to the colour bars within a frame or two */
#define CH_TOL 40          /* per channel, 8-bit scale: a clean frame repeats the pattern but for ~100 scattered pixels off by <= 32; a corruption is off by ~250 */

static volatile int s_request = 0;
static int s_pattern = 0x82;
static int s_left = 0, s_settle = 0, s_ref_ok = 0, s_index = 0, s_flagged = 0, s_checked = 0, s_exact = 0, s_ref_tries = 0;
static int s_worst_rows = 0;
static uint8_t *s_ref = NULL;

void camcheck_request(int frames, int pattern)
{
    if (pattern > 0) s_pattern = pattern & 0xFF;
    s_request = frames > 5000 ? 5000 : frames;
}
int camcheck_active(void) { return s_left > 0 || s_request > 0; }

/* OV3660 / OV5640 PRE_ISP_TEST_SETTING_1 (0x503D): bit 7 test enable, bit 6 rolling (off: static),
 * bits 1:0 = 10 "square data": a checkerboard of coloured squares that varies along x and y (so a
 * lost byte, a shifted row and a substituted ring half all show) and repeats bit for bit (measured:
 * 400 of 400 frames bit-exact).  0x8C (gradual change along y) and 0x88 (along x) also work but
 * carry +-32 of ISP noise; the default colour bars are constant along y.  Other sensors: their
 * colour bars. */
static void set_bars(int on)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s) return;
    if ((s->id.PID == OV3660_PID || s->id.PID == OV5640_PID) && s->set_reg) s->set_reg(s, 0x503D, 0xFF, on ? s_pattern : 0x00);
    else if (s->set_colorbar) s->set_colorbar(s, on);
}

/* differing pixels of one row (any channel off by more than CH_TOL), and the largest channel difference */
static int s_big = 0;   /* pixels off by more than 120 in the frame being compared */
static int row_diff(const uint8_t *a, const uint8_t *b, int *maxd)
{
    if (!memcmp(a, b, APP_FRAME_W * 2)) return 0;
    int n = 0;
    for (int x = 0; x < APP_FRAME_W; ++x) {
        const unsigned va = (unsigned)a[2 * x] << 8 | a[2 * x + 1], vb = (unsigned)b[2 * x] << 8 | b[2 * x + 1];
        if (va == vb) continue;
        const int dr = abs((int)((va >> 11) & 31) - (int)((vb >> 11) & 31)) * 8;
        const int dg = abs((int)((va >> 5) & 63) - (int)((vb >> 5) & 63)) * 4;
        const int db = abs((int)(va & 31) - (int)(vb & 31)) * 8;
        int d = dr > dg ? dr : dg;
        d = d > db ? d : db;
        if (d > *maxd) *maxd = d;
        if (d > 120) s_big++;
        if (d > CH_TOL) n++;
    }
    return n;
}

void camcheck_frame(const camera_fb_t *fb)
{
    if (s_request > 0) {
        if (!s_ref) s_ref = heap_caps_malloc(FRAME_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!s_ref) { ESP_LOGE(TAG, "no PSRAM for the reference frame"); s_request = 0; return; }
        s_left = s_request;
        s_request = 0;
        s_settle = SETTLE_FRAMES;
        s_ref_ok = s_index = s_flagged = s_checked = s_exact = s_ref_tries = s_worst_rows = 0;
        set_bars(1);
        ESP_LOGI(TAG, "camera colour-bar test pattern on: checking %d live frames against a reference frame", s_left);
    }
    if (s_left <= 0 || !fb || !fb->buf || fb->len < FRAME_BYTES) return;
    if (s_settle > 0) { s_settle--; return; }
    if (!s_ref_ok) {
        /* the reference: a frame the next one repeats exactly */
        int bad_rows = 0, first_bad = -1, last_bad = -1, maxd = 0, bad_px = 0;
        if (s_ref_tries > 0) {
            for (int y = 0; y < APP_FRAME_H; ++y) {
                const size_t o = (size_t)y * APP_FRAME_W * 2;
                int n = row_diff(fb->buf + o, s_ref + o, &maxd);
                if (n > 0) { bad_rows++; bad_px += n; if (first_bad < 0) first_bad = y; last_bad = y; }
            }
            printf("{\"camcheck_ref\":%d,\"bad_rows\":%d,\"bad_px\":%d,\"rows\":[%d,%d],\"max_diff\":%d}\n", s_ref_tries, bad_rows, bad_px, first_bad,
                   last_bad, maxd);
        }
        if (s_ref_tries > 0 && bad_rows == 0) {
            s_ref_ok = 1;
            ESP_LOGI(TAG, "reference frame confirmed (attempt %d, largest channel difference %d)", s_ref_tries, maxd);
        } else {
            memcpy(s_ref, fb->buf, FRAME_BYTES);
            if (++s_ref_tries > 30) {
                ESP_LOGE(TAG, "no two consecutive frames identical in 30 tries: test pattern not static (or every frame corrupted)");
                s_left = 1;
                goto done;
            }
        }
        return;
    }
    {
        int bad_rows = 0, first_bad = -1, last_bad = -1, maxd = 0, bad_px = 0;
        s_big = 0;
        for (int y = 0; y < APP_FRAME_H; ++y) {
            const size_t o = (size_t)y * APP_FRAME_W * 2;
            int n = row_diff(fb->buf + o, s_ref + o, &maxd);
            if (n > 0) {
                bad_rows++;
                bad_px += n;
                if (first_bad < 0) first_bad = y;
                last_bad = y;
            }
        }
        s_checked++;
        if (bad_rows) s_flagged++;
        if (!maxd) s_exact++;
        if (bad_rows > s_worst_rows) s_worst_rows = bad_rows;
        if (bad_rows || s_index % 50 == 0) {
            int64_t ts = (int64_t)fb->timestamp.tv_sec * 1000000 + fb->timestamp.tv_usec;
            printf("{\"camcheck\":%d,\"ts_ms\":%lld,\"bad_rows\":%d,\"bad_px\":%d,\"rows\":[%d,%d],\"max_diff\":%d,\"px_over_120\":%d}\n", s_index,
                   (long long)(ts / 1000), bad_rows, bad_px, first_bad, last_bad, maxd, s_big);
        }
        s_index++;
    }
done:
    if (--s_left == 0) {
        set_bars(0);
        printf("{\"camcheck_done\":{\"checked\":%d,\"corrupted\":%d,\"bit_exact\":%d,\"worst_bad_rows\":%d,\"tolerance\":%d}}\n", s_checked, s_flagged,
               s_exact, s_worst_rows, CH_TOL);
        ESP_LOGI(TAG, "%d live frames checked: %d corrupted (a pixel off by more than %d), %d bit-exact; test pattern off", s_checked, s_flagged,
                 CH_TOL, s_exact);
        heap_caps_free(s_ref);
        s_ref = NULL;
    }
}
