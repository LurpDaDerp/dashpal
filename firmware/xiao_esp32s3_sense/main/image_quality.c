/* Face-box brightness and Laplacian-variance blur metric on big-endian RGB565 (integer sums, so
 * the result does not depend on the summation order). */
#include "image_quality.h"

#include <stddef.h>

int iq_luma_at(const uint8_t *p)
{
    int hb = p[0], lb = p[1];
    int r = hb & 0xF8;
    int g = ((hb & 0x07) << 5) | ((lb & 0xE0) >> 3);
    int b = (lb & 0x1F) << 3;
    return (77 * r + 150 * g + 29 * b) >> 8;
}

int iq_luma_stats_rgb565(const uint16_t *px, int w, int h, int x0, int y0, int x1, int y1, int step,
                         float *mean, float *laplacian_var)
{
    if (mean) *mean = 0.0f;
    if (laplacian_var) *laplacian_var = 0.0f;
    if (!px || w <= 0 || h <= 0) return 0;
    if (step < 1) step = 1;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > w) x1 = w;
    if (y1 > h) y1 = h;
    if (x1 <= x0 || y1 <= y0) return 0;

    const uint8_t *img = (const uint8_t *)px;
    const size_t stride = (size_t)w * 2;
    int64_t sum = 0, lsum = 0, lsum2 = 0;
    int n = 0, nl = 0;
    for (int y = y0; y < y1; y += step) {
        const uint8_t *row = img + (size_t)y * stride;
        const int inner_y = (y > 0 && y < h - 1);
        for (int x = x0; x < x1; x += step) {
            const uint8_t *p = row + (size_t)x * 2;
            int c = iq_luma_at(p);
            sum += c;
            n++;
            if (inner_y && x > 0 && x < w - 1) {
                int lap = iq_luma_at(p - 2) + iq_luma_at(p + 2) + iq_luma_at(p - stride) + iq_luma_at(p + stride) - 4 * c;
                lsum += lap;
                lsum2 += (int64_t)lap * lap;
                nl++;
            }
        }
    }
    if (mean) *mean = (float)((double)sum / n);
    if (laplacian_var && nl > 0) {
        double m = (double)lsum / nl;
        double v = (double)lsum2 / nl - m * m;
        *laplacian_var = (float)(v > 0.0 ? v : 0.0);
    }
    return n;
}
