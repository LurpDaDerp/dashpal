/* Face-box brightness and Laplacian-variance blur metric on big-endian RGB565 (integer sums, so
 * the result does not depend on the summation order). */
#include "image_quality.h"

#include <stddef.h>

/* luma = (77 r + 150 g + 29 b) >> 8 with r = hb & 0xF8, g = (hb & 7) << 5 | (lb & 0xE0) >> 3,
 * b = (lb & 0x1F) << 3 (the two halves of g are disjoint bits, so | is +): the weighted sum splits
 * exactly into a high-byte term and a low-byte term, two 256-entry tables */
static uint16_t s_hi[256], s_lo[256];
static int s_tables = 0;

static void make_tables(void)
{
    for (int v = 0; v < 256; ++v) {
        s_hi[v] = (uint16_t)(77 * (v & 0xF8) + 150 * ((v & 0x07) << 5));
        s_lo[v] = (uint16_t)(150 * ((v & 0xE0) >> 3) + 29 * ((v & 0x1F) << 3));
    }
    s_tables = 1;
}

static inline int luma_at(const uint8_t *p) { return (s_hi[p[0]] + s_lo[p[1]]) >> 8; }

int iq_luma_at(const uint8_t *p)
{
    if (!s_tables) make_tables();
    return luma_at(p);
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
    if (!s_tables) make_tables();

    const uint8_t *img = (const uint8_t *)px;
    const size_t stride = (size_t)w * 2;
    /* per row in 32 bits (|lap| <= 1020: a row of up to 4096 samples sums lap^2 below 2^32), per
     * image in 64: the same totals as 64-bit accumulation throughout */
    if (w > 4096) return 0;
    int64_t sum = 0, lsum = 0, lsum2 = 0;
    int n = 0, nl = 0;
    const int xi0 = x0 > 1 ? x0 : 1, xi1 = x1 < w - 1 ? x1 : w - 1;   /* the samples with both x neighbours */
    /* step 2 (the face box): a sample's right neighbour (x + 1) is the next sample's left one, and its
     * lower neighbour row (y + 1) the next sample row's upper one - each luma once, not twice (3 instead
     * of 5 per sample; the same values, so the same integer sums).  below[k]: luma at (y + 1, k-th
     * interior sample) of the previous sample row y (on the stack: up to 512 samples a row, a 1024-px
     * wide box; a wider one takes the general loop). */
    uint8_t below[512];
    const int fast2 = step == 2 && (xi1 - xi0) / 2 + 1 <= (int)sizeof below;
    int below_row = -1;   /* the row below[] holds (-1: none) */
    for (int y = y0; y < y1; y += step) {
        const uint8_t *row = img + (size_t)y * stride;
        int32_t rsum = 0, rl = 0;
        uint32_t rl2 = 0;
        int x = x0;
        if (y > 0 && y < h - 1) {
            for (; x < xi0; x += step) { rsum += luma_at(row + (size_t)x * 2); n++; }
            if (fast2) {
                const int have_above = below_row == y - 1;
                int left = -1, k = 0;
                for (; x < xi1; x += 2, ++k) {
                    const uint8_t *p = row + (size_t)x * 2;
                    const int c = luma_at(p);
                    const int l = left >= 0 ? left : luma_at(p - 2);
                    const int r = luma_at(p + 2);
                    const int u = have_above ? below[k] : luma_at(p - stride);
                    const int d = luma_at(p + stride);
                    below[k] = (uint8_t)d;
                    left = r;
                    const int lap = l + r + u + d - 4 * c;
                    rsum += c;
                    rl += lap;
                    rl2 += (uint32_t)(lap * lap);
                    n++;
                    nl++;
                }
                below_row = y + 1;
            } else {
                for (; x < xi1; x += step) {
                    const uint8_t *p = row + (size_t)x * 2;
                    const int c = luma_at(p);
                    const int lap = luma_at(p - 2) + luma_at(p + 2) + luma_at(p - stride) + luma_at(p + stride) - 4 * c;
                    rsum += c;
                    rl += lap;
                    rl2 += (uint32_t)(lap * lap);
                    n++;
                    nl++;
                }
            }
        }
        for (; x < x1; x += step) { rsum += luma_at(row + (size_t)x * 2); n++; }
        sum += rsum;
        lsum += rl;
        lsum2 += rl2;
    }
    if (mean) *mean = (float)((double)sum / n);
    if (laplacian_var && nl > 0) {
        double m = (double)lsum / nl;
        double v = (double)lsum2 / nl - m * m;
        *laplacian_var = (float)(v > 0.0 ? v : 0.0);
    }
    return n;
}

int iq_luma_mean_rgb565(const uint16_t *px, int w, int h, int x0, int y0, int x1, int y1, int step, float *mean)
{
    if (mean) *mean = 0.0f;
    if (!px || w <= 0 || h <= 0) return 0;
    if (step < 1) step = 1;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > w) x1 = w;
    if (y1 > h) y1 = h;
    if (x1 <= x0 || y1 <= y0) return 0;
    if (!s_tables) make_tables();

    /* the samples of iq_luma_stats_rgb565 (x0 + k step < x1 on every row y0 + j step < y1) and its integer
     * sum, without the Laplacian's neighbour reads: the same mean */
    const uint8_t *img = (const uint8_t *)px;
    const size_t stride = (size_t)w * 2;
    int64_t sum = 0;
    int n = 0;
    for (int y = y0; y < y1; y += step) {
        const uint8_t *p = img + (size_t)y * stride + (size_t)x0 * 2;
        const size_t dp = (size_t)step * 2;
        int32_t rsum = 0;
        int x = x0;
        for (; x < x1; x += step, p += dp) rsum += luma_at(p);
        n += (x1 - x0 + step - 1) / step;
        sum += rsum;
    }
    if (mean) *mean = (float)((double)sum / n);
    return n;
}
