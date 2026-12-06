/*
 * F4 two-stage landmark stage (run-through 3, track F4): the 192 px face mesh R192 as a chain of three Vela parts
 * (a: input to a backbone cut, b: cut to the head input, h: the landmark and presence heads), then the slim eye network
 * E64m (a16w8) on a 64 x 64 grey crop of each eye, whose 16 lid/corner points, iris centre and 4 iris edges replace the
 * mesh's own eye and iris points (x and y; the mesh's z is kept). Pure C, host-tested (tests/test_we2_f4.py); dpv_pipe.c
 * calls it, dpv_main.c wires the WE2 nets, host/dpv_host.c the host ones.
 *
 * Chain: dpv_chain_t.net is an ordinary dpv_net_t for the pipeline: its input is part a's input, its outputs are part h's,
 * and its invoke runs a, moves a's output into b's input (memmove: the parts share one arena), runs b, moves into h, runs h.
 *
 * Eye crop (tools/models/eye/build_data.py crop, the rule E64m was trained with, exactly): corners 33/133 (subject's right
 * eye, image left; mirrored) and 362/263 (left eye), corner points in OpenCV pixels (landmark * size - 0.5), centre = the
 * corner midpoint, x axis along the corner line, side 2.3 x corner distance, sampled 64 x 64 as cv2.warpAffine(INTER_LINEAR
 * | WARP_INVERSE_MAP, BORDER_REPLICATE) on the Y plane: the same fixed-point coordinates (1/1024, rounded to 1/32 px) and
 * 15-bit integer bilinear weights, so the crop is byte for byte OpenCV 4.13's (tests). The map is built in double as the
 * Python reference builds it. Points: the network's 21 outputs (crop units = corner distances) mapped back to the frame;
 * the 4 iris edges go to the mesh indices whose own edges sort to the same place by angle (tools/gaze_eval/arms/
 * rt3_eyenet.py edge_order).
 *
 * Eye band (capture overlap): the crops need the frame after the landmark model, but with the frame released before the
 * landmark Invoke the next capture overwrites it. dpv_eye_band copies, before the release, the Y pixels of a box that holds
 * both eye crops: the ROI's box u in [-DPV_EYE_BAND_U, +DPV_EYE_BAND_U], v in [DPV_EYE_BAND_V0, DPV_EYE_BAND_V1] (ROI
 * units, rotated with the ROI), as a physical axis-aligned rectangle plus 2 px. When it does not fit the buffer the
 * caller keeps the frame until the eye crops are taken (no overlap on that frame, counted as late). A crop tap outside the
 * band is clamped to the band's edge and counted (clip); inside the band the crop equals the full-frame crop.
 */
#ifndef DPV_F4_H
#define DPV_F4_H

#include <stdint.h>

#include "dpv_pipe.h"
#include "mpgraph.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DPV_EYE_PX 64
#define DPV_EYE_NPTS 21
#define DPV_EYE_BAND_U 0.45f
#define DPV_EYE_BAND_V0 (-0.42f)
#define DPV_EYE_BAND_V1 0.25f

typedef struct dpv_chain {
    dpv_net_t net;                      /* what the pipeline invokes */
    dpv_net_t *part[3];                 /* a, b, h */
    uint32_t (*now_us)(void *ctx);      /* NULL: parts not timed */
    void *ctx;
    uint32_t t_sum[3], t_max[3], n;     /* per-part Invoke time (us), console 'x' */
} dpv_chain_t;

/* Wire a -> b -> h. Returns 0, or -1 when a part is missing or the cuts do not match (a.out[0] / b.in[0] and b.out[0] /
 * h.in[0] must have the same byte size); net.ready is set only on 0. */
int dpv_chain_init(dpv_chain_t *c, dpv_net_t *a, dpv_net_t *b, dpv_net_t *h);

typedef struct dpv_eye {
    dpv_net_t *net;                     /* E64m: input 64 x 64 x 1 (int8 or float), output 42 (int16, int8 or float) */
    uint8_t *buf;                       /* eye band buffer (bytes cap) */
    uint32_t cap;
    int bx, by, bw, bh;                 /* band rectangle in physical pixels; bw = 0: no band (crops read the frame) */
    uint32_t (*now_us)(void *ctx);
    void *ctx;
    /* counters since the last clear (console 'x') */
    uint32_t n_band, n_late, n_run, n_fail, n_clip, n_skip;
    uint32_t band_us, crop_us, net_us, net_max_us;
    /* last frame (tests): crops and points (OpenCV pixels of the virtual image), per eye 0 = right (33/133), 1 = left */
    uint8_t crop[2][DPV_EYE_PX * DPV_EYE_PX];
    float pts[2][DPV_EYE_NPTS][2];
    uint8_t ok[2];
} dpv_eye_t;

/* Copy the eye band of the frame for this ROI (virtual pixels) into e->buf. Returns 0, or -1 when it does not fit (bw = 0;
 * the caller must keep the frame alive until dpv_eye_run). */
int dpv_eye_band(dpv_eye_t *e, const mpg_image_t *img, const mpg_roi_t *roi);
/* Forget the band: the next dpv_eye_run reads the frame. */
void dpv_eye_no_band(dpv_eye_t *e);
/* Both eyes: crop (from the band, or from img's Y plane when there is none), invoke, and write the 21 points of each eye
 * into lm (478 x 3, image-normalised, x and y only). Returns 0, or -1 when an Invoke failed (that eye keeps the mesh's
 * points). An eye whose corner distance is below 2 px or not finite is skipped (n_skip). */
int dpv_eye_run(dpv_eye_t *e, const mpg_image_t *img, float *lm, int vw, int vh);

/* The 64 x 64 crop alone (tests): Y plane y (physical w x h, stride), the band rectangle (bx, by, bw, bh) the bytes at y
 * cover (the whole plane: 0, 0, w, h), M = crop pixel -> physical pixel (2 x 3, OpenCV order). Returns the number of taps
 * clamped to the band but inside the frame. */
uint32_t dpv_eye_warp(const uint8_t *y, int stride, int w, int h, int bx, int by, int bw, int bh, const double M[6],
                      uint8_t *out);

#ifdef __cplusplus
}
#endif

#endif /* DPV_F4_H */
