/* See bhv_preproc_fast.h. */
#include "bhv_preproc_fast.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#include "bhv_preproc.h"

#ifdef ESP_PLATFORM
#include "esp_attr.h"
#define BHV_TABLE_ATTR EXT_RAM_BSS_ATTR   /* PSRAM (cached while the crop runs): internal RAM is the per-frame models' */
#else
#define BHV_TABLE_ATTR
#endif

/* bhv_preprocess, bit for bit, faster on the device: the gray of an RGB565 pixel as the sum of two
 * 256-entry tables (77 R + 150 G + 29 B splits into a high-byte and a low-byte part: R and G's top
 * bits from the high byte, G's low bits and B from the low byte), no per-sample bounds test when
 * the whole crop lies inside the frame (the usual case; otherwise the reference runs).
 * bench ("behavior" line) checks it against bhv_preprocess on the bench frame. */
_Static_assert(BHV_SS == 4, "behavior_preprocess unrolls 4 samples per output pixel");
BHV_TABLE_ATTR static uint16_t s_gray_hb[256], s_gray_lb[256];
static int s_gray_ready = 0;

static void gray_tables(void)
{
    for (int v = 0; v < 256; ++v) {
        s_gray_hb[v] = (uint16_t)(77u * (v & 0xF8u) + 150u * ((v & 0x07u) << 5));
        s_gray_lb[v] = (uint16_t)(150u * ((v & 0xE0u) >> 3) + 29u * ((v & 0x1Fu) << 3));
    }
    s_gray_ready = 1;
}

static int32_t fdiv256(int32_t a) { return a >= 0 ? a / 256 : -((-a + 255) / 256); }

int behavior_preprocess(const uint8_t *frame, int width, int height, float cx, float cy, float side, int8_t *out)
{
    if (!(side >= 8.0f) || !(side < 1e5f) || !(fabsf(cx) < 1e5f) || !(fabsf(cy) < 1e5f)) return -1;
    const int32_t cx8 = (int32_t)lrintf(cx * 256.0f), cy8 = (int32_t)lrintf(cy * 256.0f), side8 = (int32_t)lrintf(side * 256.0f);
    const int32_t ext8 = (int32_t)(((int64_t)side8 * BHV_EXTENT8 + 128) >> 8);
    const int32_t step8 = (ext8 + BHV_N / 2) / BHV_N;
    const int32_t x08 = cx8 - ext8 / 2, y08 = cy8 - ext8 / 2;
    uint16_t xo[BHV_N * BHV_SS];   /* byte offsets of the sample columns */
    int16_t ys[BHV_N * BHV_SS];
    for (int u = 0; u < BHV_N; u++) {
        for (int j = 0; j < BHV_SS; j++) {
            const int32_t off = ((2 * j + 1) * step8) / (2 * BHV_SS);
            const int32_t x = fdiv256(x08 + u * step8 + off), y = fdiv256(y08 + u * step8 + off);
            if (x < 0 || x >= width || y < 0 || y >= height) return bhv_preprocess(frame, width, height, cx, cy, side, out);
            xo[u * BHV_SS + j] = (uint16_t)(2 * x);
            ys[u * BHV_SS + j] = (int16_t)y;
        }
    }
    if (!s_gray_ready) gray_tables();
    uint16_t acc[BHV_N];
    for (int v = 0; v < BHV_N; v++) {
        memset(acc, 0, sizeof acc);
        for (int jy = 0; jy < BHV_SS; jy++) {
            const uint8_t *row = frame + (size_t)ys[v * BHV_SS + jy] * (size_t)width * 2u;
            const uint16_t *xp = xo;
            for (int u = 0; u < BHV_N; u++, xp += BHV_SS) {
                const uint8_t *p0 = row + xp[0], *p1 = row + xp[1], *p2 = row + xp[2], *p3 = row + xp[3];
                const uint32_t s = ((s_gray_hb[p0[0]] + s_gray_lb[p0[1]] + 128u) >> 8) + ((s_gray_hb[p1[0]] + s_gray_lb[p1[1]] + 128u) >> 8) +
                                   ((s_gray_hb[p2[0]] + s_gray_lb[p2[1]] + 128u) >> 8) + ((s_gray_hb[p3[0]] + s_gray_lb[p3[1]] + 128u) >> 8);
                acc[u] = (uint16_t)(acc[u] + s);
            }
        }
        const int Y = v / BHV_S2D, dy = v % BHV_S2D;
        for (int u = 0; u < BHV_N; u++) {
            const int g = (acc[u] + (BHV_SS * BHV_SS) / 2) / (BHV_SS * BHV_SS);
            out[((Y * (BHV_N / BHV_S2D)) + u / BHV_S2D) * (BHV_S2D * BHV_S2D) + dy * BHV_S2D + u % BHV_S2D] = (int8_t)(g - 128);
        }
    }
    return 0;
}

