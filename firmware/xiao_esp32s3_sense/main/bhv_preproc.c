/* See bhv_preproc.h.  All geometry is integer after one exact float -> Q8 rounding per ROI value
 * (a multiplication by 256 is exact in binary floating point, so no FMA contraction or FPU mode
 * can change the result), which keeps the Python twin bit-exact. */
#include "bhv_preproc.h"

#include <math.h>
#include <stddef.h>

static int32_t floor_div256(int32_t a) { return a >= 0 ? a / 256 : -((-a + 255) / 256); }

int bhv_preprocess(const uint8_t *frame, int width, int height, float cx, float cy, float side, int8_t *out)
{
    int16_t xs[BHV_N * BHV_SS], ys[BHV_N * BHV_SS];
    uint16_t acc[BHV_N];
    if (!(side >= 8.0f) || !(side < 1e5f) || !(fabsf(cx) < 1e5f) || !(fabsf(cy) < 1e5f))
        return -1;
    const int32_t cx8 = (int32_t)lrintf(cx * 256.0f);
    const int32_t cy8 = (int32_t)lrintf(cy * 256.0f);
    const int32_t side8 = (int32_t)lrintf(side * 256.0f);
    const int32_t ext8 = (int32_t)(((int64_t)side8 * BHV_EXTENT8 + 128) >> 8);
    const int32_t step8 = (ext8 + BHV_N / 2) / BHV_N;
    const int32_t x08 = cx8 - ext8 / 2, y08 = cy8 - ext8 / 2;
    for (int u = 0; u < BHV_N; u++) {
        for (int j = 0; j < BHV_SS; j++) {
            const int32_t off = ((2 * j + 1) * step8) / (2 * BHV_SS);
            int32_t x = floor_div256(x08 + u * step8 + off);
            int32_t y = floor_div256(y08 + u * step8 + off);
            xs[u * BHV_SS + j] = (int16_t)((x >= 0 && x < width) ? x : -1);
            ys[u * BHV_SS + j] = (int16_t)((y >= 0 && y < height) ? y : -1);
        }
    }
    for (int v = 0; v < BHV_N; v++) {
        for (int u = 0; u < BHV_N; u++)
            acc[u] = 0;
        for (int jy = 0; jy < BHV_SS; jy++) {
            const int y = ys[v * BHV_SS + jy];
            if (y < 0)
                continue;
            const uint8_t *row = frame + (size_t)y * (size_t)width * 2u;
            const int16_t *xp = xs;
            for (int u = 0; u < BHV_N; u++) {
                uint32_t s = 0;
                for (int jx = 0; jx < BHV_SS; jx++, xp++) {
                    const int x = *xp;
                    if (x < 0)
                        continue;
                    const uint32_t hb = row[2 * x], lb = row[2 * x + 1];
                    const uint32_t r = hb & 0xF8u, g = ((hb & 0x07u) << 5) | ((lb & 0xE0u) >> 3), b = (lb & 0x1Fu) << 3;
                    s += (77u * r + 150u * g + 29u * b + 128u) >> 8;
                }
                acc[u] = (uint16_t)(acc[u] + s);
            }
        }
        /* space-to-depth: (Y, X, dy * S2D + dx) */
        const int Y = v / BHV_S2D, dy = v % BHV_S2D;
        for (int u = 0; u < BHV_N; u++) {
            const int g = (acc[u] + (BHV_SS * BHV_SS) / 2) / (BHV_SS * BHV_SS);
            const int X = u / BHV_S2D, dx = u % BHV_S2D;
            out[((Y * (BHV_N / BHV_S2D)) + X) * (BHV_S2D * BHV_S2D) + dy * BHV_S2D + dx] = (int8_t)(g - 128);
        }
    }
    return 0;
}
