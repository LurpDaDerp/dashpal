/* Behaviour model input from the VGA RGB565 camera frame (C99, no dependencies).
 *
 * A face-anchored, upright square crop of BHV_EXTENT8 / 256 face-ROI sides around the tracking
 * ROI centre, box-filtered (BHV_SS x BHV_SS point samples per output pixel) to BHV_N x BHV_N gray,
 * written as the model's int8 input tensor (gray - 128) in space-to-depth layout
 * (1, BHV_N / BHV_S2D, BHV_N / BHV_S2D, BHV_S2D * BHV_S2D).  Pixels outside the frame are black.
 * Python twin: behavior/device_crop.py (bit-exact; tests/test_parity.py).
 */
#ifndef BHV_PREPROC_H
#define BHV_PREPROC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BHV_N 96          /* crop side, output pixels */
#define BHV_S2D 4         /* space-to-depth block */
#define BHV_SS 4          /* point samples per output pixel per axis */
#define BHV_EXTENT8 410   /* crop side in face-ROI sides, Q8 (410 = 1.6, the shipped model) */
#define BHV_INPUT_BYTES (BHV_N * BHV_N)

/* frame: width x height big-endian RGB565 (2 bytes per pixel, high byte first, as esp32-camera
 * delivers PIXFORMAT_RGB565), row stride width * 2 bytes.
 * cx, cy, side: the face tracking ROI (pixels; side = 1.5 x the landmark bounding box's long side,
 * the same ROI the landmark model uses; its rotation is not used).
 * out: BHV_INPUT_BYTES int8, the model's input tensor data.
 * Returns 0, or -1 if the ROI is degenerate (side < 8 px or non-finite). */
int bhv_preprocess(const uint8_t *frame, int width, int height, float cx, float cy, float side, int8_t *out);

#ifdef __cplusplus
}
#endif

#endif
