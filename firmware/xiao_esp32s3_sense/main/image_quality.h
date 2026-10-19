/* Image-quality statistics on the camera's RGB565 frame (face-box brightness and blur).  Pure C99,
 * host-tested by tests/test_fw_pure.py. */
#ifndef IMAGE_QUALITY_H
#define IMAGE_QUALITY_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Luma statistics over the box [x0, x1) x [y0, y1) of a w x h RGB565 frame, clamped to the frame,
 * sampling every `step`-th pixel in both directions (step < 1 counts as 1).
 *
 * Pixels are esp32-camera RGB565: HIGH byte first in memory (the byte order main/glue/mp_glue.c and
 * esp32-camera's fmt2rgb888 use), expanded without low-bit replication (5-bit 31 -> 248, 6-bit
 * 63 -> 252), so pure white reads ~250, not 255.  Luma = (77 R + 150 G + 29 B) / 256 (BT.601).
 *
 * *mean = mean luma of the sampled pixels (0..255).  *laplacian_var = variance of the 4-neighbour
 * Laplacian [0 1 0; 1 -4 1; 0 1 0] of the luma at the sampled pixels whose neighbours (one pixel
 * away, full resolution) lie inside the frame: the usual "variance of the Laplacian" sharpness
 * metric, low = blurred / flat.  Either output pointer may be NULL.  Returns the number of pixels
 * in the mean (0 when the clamped box is empty; both outputs are then 0). */
int iq_luma_stats_rgb565(const uint16_t *px, int w, int h, int x0, int y0, int x1, int y1, int step,
                         float *mean, float *laplacian_var);

/* The same *mean as iq_luma_stats_rgb565 (the same samples and integer sum, so the same float) without the
 * Laplacian: a third of the frame reads.  Returns the number of pixels in the mean (0: an empty box, *mean 0). */
int iq_luma_mean_rgb565(const uint16_t *px, int w, int h, int x0, int y0, int x1, int y1, int step, float *mean);

/* Luma of one pixel (the same expansion); p points at the pixel's first byte. */
int iq_luma_at(const uint8_t *p);

#ifdef __cplusplus
}
#endif
#endif
