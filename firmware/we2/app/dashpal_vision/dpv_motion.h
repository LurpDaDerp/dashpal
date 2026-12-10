/*
 * Scene-motion level (FRAME bits 13-15, HELLO capability bit 5, docs/LINK_PROTOCOL.md): how much the picture OUTSIDE the
 * driver changed since the last frame, folded into the scene-luma read of every normal frame.
 *
 * Frame pass (dpv_motion_sample, inside the pipeline's frame reads, while the camera frame is alive): the Y plane is read on
 * the grid scene_luma always used (every 8th pixel of every 8th physical row: 80 x 60 = 4800 samples of a 640 x 480 frame);
 * the samples' sum gives scene_luma exactly as mpg_luma_mean(whole frame, step 8) did (same samples, same sum, same float
 * division). Each sample's difference to the same sample of the previous frame is kept (int8, saturated to -128..127) and the
 * sample replaces the stored one (4800 bytes each). No other read of the frame, no division and no float per sample.
 *
 * Analysis (dpv_motion_analyse, at the end of the frame, after the frame is released; only on the stored samples):
 *   1. Driver mask, per sample. The driver box is the tracker ROI of this frame (virtual upright pixels, about 1.5 x the
 *      face; its rotation folded into an axis-aligned half-extent ex, ey): the head part spans DPV_MOT_HEAD_HW x ex on each
 *      side of the ROI centre, from DPV_MOT_HEAD_TOP x ey above the centre down to the ROI's bottom edge (centre + ey); the
 *      body part spans DPV_MOT_BODY_HW x ex on each side, from the ROI's bottom edge down to the bottom of the upright
 *      picture (neck, torso, arms, hands on the wheel). Both boxes are mapped to the physical frame for the mount
 *      quarter-turn; samples inside either are left out of every step below. Without an ROI the last ROI's boxes are held
 *      for DPV_MOT_MASK_HOLD_MS (the driver is still there when the face is lost, e.g. turned away or looking down). With
 *      DPV_MOT_NEED_BOX (default) there is no valid level without a box (before the first ROI and once the hold ran out):
 *      the driver's own movement could not be told from the scene's.
 *   2. Common change per physical sensor row (exposure, gain and auto-exposure steps, mains-light banding that drifts: all
 *      act along sensor rows): the median of the row's unmasked differences (rows with fewer than DPV_MOT_ROW_MIN unmasked
 *      samples take the row above's median) is subtracted; the residual |d - median| (0..254) of each unmasked sample is kept.
 *   3. Noise: the lower quartile of the residuals of the unmasked samples whose value is DPV_MOT_CLIP_LO .. DPV_MOT_CLIP_HI
 *      (a 256-bin histogram, interpolated inside the quartile's bin, in 1/16 DN; clipped black and saturated samples have no
 *      noise and would pull it down; a quartile rather than the median so that a picture in which much of the scene moves
 *      still measures the noise of the part that does not). Threshold = noise x DPV_MOT_THR_MUL_Q4 / 16 (rounded) plus
 *      DPV_MOT_THR_ADD, clamped to DPV_MOT_THR_MIN .. DPV_MOT_THR_MAX.
 *   4. Cells of 10 x 10 samples (80 x 80 pixels: 8 x 6 cells at 640 x 480, physical grid). A cell with fewer than
 *      DPV_MOT_CELL_MIN unmasked samples does not count; a counted cell is active when at least DPV_MOT_ACT_PCT % of its
 *      unmasked samples have a residual above the threshold.
 *   5. Level from the number of active cells: 0 below DPV_MOT_L1, 1 below DPV_MOT_L2, 2 below DPV_MOT_L3, else 3.
 *   The level is valid (DP_FF_MOTION_OK) only when the stored samples are the previous frame's (not on the first frame, not
 *   after dpv_motion_invalidate: start, pause, tracker reset, aim mode; not when the quarter-turn or the grid changed or more
 *   than DPV_MOT_MAX_GAP_MS passed since the stored frame) and at least DPV_MOT_MIN_CELLS cells count.
 */
#ifndef DPV_MOTION_H
#define DPV_MOTION_H

#include <stdint.h>

#include "mpgraph.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DPV_MOT_STEP 8           /* sample spacing in pixels: scene_luma's grid (mpg_luma_mean step 8) */
#define DPV_MOT_MAX_GW 80        /* samples per physical row at most (640 px) */
#define DPV_MOT_MAX_GH 80        /* sample rows at most (640 px) */
#define DPV_MOT_MAX_SAMPLES 4800 /* 80 x 60 (640 x 480 or 480 x 640); a larger frame: scene_luma only, no level */
#define DPV_MOT_CELL 10          /* cell side in samples (80 px) */
#define DPV_MOT_MAX_CX 8
#define DPV_MOT_MAX_CY 8

/* Tunable values (dpv_motion_init sets the dpv_config.h defaults; the host evaluation changes them). */
typedef struct {
    int32_t thr_mul_q4;          /* threshold = thr_mul_q4 / 16 x noise quartile + thr_add, then clamped */
    int32_t thr_add, thr_min, thr_max;
    int32_t act_pct;             /* a cell is active with at least this share (%) of its samples above the threshold */
    int32_t l1, l2, l3;          /* active-cell counts for levels 1, 2, 3 */
    int32_t min_cells;           /* fewer unmasked cells: no valid level */
    int32_t row_min;             /* unmasked samples a row needs for its own median */
    int32_t cell_min;            /* unmasked samples a cell needs to count */
    int32_t max_gap_ms;          /* stored samples older than this: no valid level */
    int32_t hold_ms;             /* mask hold after the last ROI */
    int32_t need_box;            /* 1: no valid level without a driver box (this frame's ROI or the held one) */
    float head_hw, head_top, body_hw;   /* mask geometry in ROI half-extents (above) */
} dpv_motion_prm_t;

typedef struct {
    dpv_motion_prm_t prm;
    /* stored frame */
    uint8_t valid;               /* prev holds a frame's samples */
    uint8_t have_diff;           /* this frame's diff[] is against the previous frame (set by sample, used by analyse) */
    uint8_t k;                   /* quarter-turn of the stored frame */
    uint16_t gw, gh;             /* sample grid of the stored frame */
    int W, H;                    /* physical frame size of the stored frame */
    uint32_t t_ms;
    /* driver box of this frame (virtual pixels x0, y0, x1, y1 of the head and the body part) and the held one */
    uint8_t have_box, box_k;
    uint32_t t_box_ms;
    float box[8];
    uint8_t use_box;             /* this frame: 1 = mask from box */
    /* results of the last analysed frame */
    uint8_t level, ok, active, unmasked, noise, thr;   /* unmasked = cells that count; noise = quartile, whole DN */
    uint64_t masked;             /* cells that do not count (too few unmasked samples), bit cy * DPV_MOT_MAX_CX + cx */
    uint64_t act;                /* active cells, same bits */
    /* counters of analysed frames: valid, level >= 1, >= 2, >= 3 */
    uint32_t n_ok, n_l1, n_l2, n_l3;
    uint16_t hist[256];
    uint8_t prev[DPV_MOT_MAX_SAMPLES];
    int8_t diff[DPV_MOT_MAX_SAMPLES];   /* differences, then (analysis) the residuals as uint8 */
} dpv_motion_t;

void dpv_motion_init(dpv_motion_t *m);
/* the stored samples are stale (start, pause, tracker reset, aim mode): the next frame has no valid level */
void dpv_motion_invalidate(dpv_motion_t *m);
/* The frame pass: returns the whole frame's mean luma on the step-8 grid, the value mpg_luma_mean(img, 0, 0, vw, vh, 8)
 * returns (bit for bit, every format and quarter-turn), and keeps the samples and their differences. roi: this frame's
 * tracker ROI (virtual pixels) or NULL. */
float dpv_motion_sample(dpv_motion_t *m, const mpg_image_t *img, const mpg_roi_t *roi, uint32_t t_ms);
/* The analysis of the last sampled frame: FRAME flag bits (DP_FF_MOTION_OK and the level in DP_FF_MOTION_MASK) or 0. */
uint16_t dpv_motion_analyse(dpv_motion_t *m);

#ifdef __cplusplus
}
#endif

#endif /* DPV_MOTION_H */
