/*
 * Face clipping gate (docs/CLIP_BENCH.md): decides per face frame, from the face mesh's own landmarks and before the eye
 * stage, whether the face is cut off by the frame edge so far that gaze, eyelid or head pose output is no longer accurate.
 * dpv_pipe.c then does not run the eye network and the gaze stage on that frame and clears the outputs (LINK_PROTOCOL.md,
 * "Clipped face"). Pure C, no state outside dpv_clip_t, host-tested (tests/test_we2_clip.py).
 *
 * Measure: the per-side overhang of the landmark box past the frame edge, in box widths (left, right) or heights (top,
 * bottom): with the box x0, y0, x1, y1 normalised to the frame (not clamped), w = x1 - x0, h = y1 - y0:
 *   left = -x0 / w, right = (x1 - 1) / w, top = -y0 / h, bottom = (y1 - 1) / h          (<= 0: that side is inside)
 * The box is the min / max of the 468 face-mesh points (the FRAME's face_box over the image size; the eye network's points
 * and the iris never set its edge, so it equals the FRAME's lm_box overhang the XIAO computes, CLIP_BENCH.md "Pipeline").
 *
 * Rules (thresholds in dpv_config.h, DPV_CLIP_*):
 *   - overhang: an output is gated while any side is past its cut-off (per output and side: gaze, head, lid x L/R, top,
 *     bottom; corners are caught by their L/R side). Hysteresis: once gated, the output is re-enabled only when every side
 *     is at or below its cut-off - DPV_CLIP_HYST.
 *   - box shrink (mesh collapse; gates gaze): a mesh that pulls itself inside the frame hides its clip from the overhang,
 *     but its box shrinks. The check is armed once a size is held: the held size is an exponential mean (weight
 *     DPV_CLIP_HOLD_EW) of sqrt(w h) over the frames of this track with every side <= DPV_CLIP_HOLD_OVH and no shrink. A
 *     frame whose box is near an edge (the largest side > -DPV_CLIP_SHRINK_EDGE) and whose sqrt(w h) is below
 *     DPV_CLIP_SHRINK x the held size is gated; it stays gated until the ratio is back at DPV_CLIP_SHRINK_EXIT or the box
 *     leaves the edge. The edge condition keeps a driver who leans back in mid-frame from being gated (and from stopping
 *     the held size from following him): a collapsed mesh lies against the edge that cuts the face.
 *   - iris (gates gaze and lids): every one of an eye's 16 contour points (lids and corners, the eye crop's points,
 *     dpv_f4.c) outside the frame means its iris is out of the picture. Purely geometric: a closed eye keeps its points
 *     inside the frame, so a closure is never gated (drowsiness keeps its samples).
 * State is per track: dpv_clip_reset on every frame without a tracked face, on a new track and on a tracker reset.
 */
#ifndef DPV_CLIP_H
#define DPV_CLIP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { DPV_CLIP_L = 0, DPV_CLIP_R = 1, DPV_CLIP_T = 2, DPV_CLIP_B = 3 };

/* reasons (dpv_clip_res_t.why, bits) */
enum {
    DPV_CLIP_WHY_GAZE = 1u << 0,   /* overhang past the gaze cut-off (with hysteresis) */
    DPV_CLIP_WHY_LID = 1u << 1,    /* overhang past the lid cut-off */
    DPV_CLIP_WHY_HEAD = 1u << 2,   /* overhang past the head cut-off */
    DPV_CLIP_WHY_SHRINK = 1u << 3, /* box shrink against the held size (gaze) */
    DPV_CLIP_WHY_IRIS = 1u << 4    /* one eye's contour wholly outside the frame (gaze and lids) */
};

/* per-output cut-offs, by side (L, R, T, B) */
typedef struct {
    float gaze[4], head[4], lid[4];
    float hyst;                    /* re-enable at cut-off - hyst */
    float shrink, shrink_exit;     /* box-shrink ratio to gate / to re-enable */
    float shrink_edge;             /* the shrink check needs the largest side > -shrink_edge */
    float hold_ovh;                /* frames with every side <= hold_ovh feed the held size */
    float hold_ew;                 /* weight of a new frame in the held size */
    uint8_t hold_min;              /* frames held before the shrink check is armed */
} dpv_clip_cfg_t;

typedef struct {
    dpv_clip_cfg_t cfg;
    /* per track */
    uint8_t gaze_on, head_on, lid_on, shrink_on;   /* hysteresis state: the output is gated */
    uint8_t hold_n;                /* frames in the held size (saturates at 255) */
    float held;                    /* held box size sqrt(w h), normalised; 0 = none */
    /* counters since boot (console, host tests) */
    uint32_t frames, n_gaze, n_head, n_lid, n_shrink, n_iris, resets;
} dpv_clip_t;

typedef struct {
    float o[4];                    /* overhang L, R, T, B (NaN when the box is unusable) */
    float size;                    /* sqrt(w h) of the box */
    uint8_t gaze, head, lid;       /* 1 = the output is gated on this frame */
    uint8_t iris;                  /* bit 0: subject's right eye (landmark 33 side) out, bit 1: left eye (263 side) */
    uint8_t why;                   /* DPV_CLIP_WHY_* */
} dpv_clip_res_t;

/* The cut-offs of dpv_config.h (DPV_CLIP_*). */
void dpv_clip_default_cfg(dpv_clip_cfg_t *c);
/* Init with the given cut-offs (NULL: the defaults); counters zeroed. */
void dpv_clip_init(dpv_clip_t *s, const dpv_clip_cfg_t *cfg);
/* Forget the track (hysteresis and held size); counters kept. */
void dpv_clip_reset(dpv_clip_t *s);
/* Min / max of the first n points of lm (x, y, z per point, normalised) into box (x0, y0, x1, y1). Returns 0, or -1 when n
 * <= 0 or the result is not finite (box NaN). Meant for finite landmarks, as the tracker passes them: a NaN point is
 * ignored. */
int dpv_clip_box(const float *lm, int n, float box[4]);
/* Per-side overhang of box (formula above); NaN for every side when the box has no positive width and height. */
void dpv_clip_overhang(const float box[4], float o[4]);
/* Iris rule on 478-point (or at least 468) landmarks: bit 0 / bit 1 as dpv_clip_res_t.iris. */
uint8_t dpv_clip_iris_out(const float *lm);
/* One face frame: box (dpv_clip_box of the mesh) and iris (dpv_clip_iris_out) -> *r; updates the hysteresis and the held
 * size. An unusable box (non-finite, no area) resets the track and gates nothing. */
void dpv_clip_step(dpv_clip_t *s, const float box[4], uint8_t iris, dpv_clip_res_t *r);
/* dpv_clip_box + dpv_clip_iris_out + dpv_clip_step on the mesh landmarks (468 box points, eye contours). */
void dpv_clip_frame(dpv_clip_t *s, const float *lm, dpv_clip_res_t *r);

#ifdef __cplusplus
}
#endif

#endif /* DPV_CLIP_H */
