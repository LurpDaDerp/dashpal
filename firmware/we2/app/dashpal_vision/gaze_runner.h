/*
 * Gaze stage (docs/rewrite/ARCHITECTURE.md sections 3.5 and 4 item 5), from track T2's firmware/we2/models/gaze_manifest.json:
 * two int16 graphs (A: head tokens [40, 2] -> a6 [1, 6]; B: eye tokens [62, 4] + R [1, 9] -> e3 [1, 3]) run through TFLM
 * (dpv_net_t handles from dpv_tflm.cc; their attention BATCH_MATMULs run on the Cortex-M55 through CMSIS-NN), with the C side
 * of dpv_gaze.h around them: rule a, features, rule b, gathers, int16 quantisation, rot6d (rule c), post (rule d) and
 * ray_to_cam with mpg_measure's camera->face ray.
 *
 * Validity (manifest "validity"): any rule failing gives gaze invalid (FRAME bit 1 off, gaze NaN). FRAME bit 10 means "the
 * gaze stage decided this frame" (dpv_pipe.c): it is set on every face frame except one the rate skipped (why
 * DPV_GZ_SKIPPED), so a frame judged unreadable (stage off, rule a or b failed, no ray, or a face clipped by the frame edge:
 * gaze_runner_gate, why DPV_GZ_CLIPPED) is never taken by the XIAO's engine
 * for a rate skip (bits 10 and 1 clear), whose gaze it would fill from the previous frame. gaze_result_t.ran (the graphs
 * ran) drives only the stage timings. Graph B is not run when rule c fails
 * (its input R would be degenerate). Besides rules a-d the stage needs the camera->face ray (mpg_measure MPG_M_RAY) for
 * ray_to_cam; without it the graphs are not run and the gaze is invalid.
 *
 * C head (DPV_GAZE_CHEAD=1, dpv_config.h; head_sel = 1): the landmark head of dpv_gaze_ridge.h (ridge or small MLP) replaces
 * graphs A and B: after rules a and b and the rate, g_ray = head(features, Rn(ray) head_R) (head_R missing: why
 * DPV_GZ_RULE_C; a non-finite or zero output: DPV_GZ_RULE_D), then ray_to_cam as above. With head_sel = 1 the stage is present
 * without graphs; t_a_us holds the head's time. DPV_GAZE_RIDGE=1 is the C head at boot (DPV_GAZE_HEAD_BOOT 1).
 *
 * Rate (ARCHITECTURE section 3.5, track T10): every frame when the measured frame time allows 15 fps, otherwise every second
 * frame. The decision uses measured times only: gaze_runner_note_frame is called once per processed frame with the frame's
 * period (start of the previous frame to the start of this one, so it holds the capture wait too) and the gaze time spent in
 * the previous frame. The stage keeps running means (EWMA, weight 1/8) of t_rest = period - gaze time over all frames and of
 * t_gaze over the frames whose graphs ran, and predicts the frame time with the gaze on every frame as t_rest + t_gaze. It
 * runs the gaze every frame while the prediction is at most full_rate_us (66,667 us = 15 fps); above it, on every second
 * face frame. Back to every frame only when the prediction falls to 95 % of full_rate_us (hysteresis). Until 4 frames are
 * measured the stage runs every frame. A frame skipped by the rate has bit 10 and bit 1 off.
 * Dependency on the XIAO engine: on a skipped frame the engine reuses the last gaze only while it is at most 0.25 s old
 * (docs/ENGINE.md, gaze hold); older, the frame counts as head-only, and on-road blips of 0.3 s or more end an eyes-only
 * glance. The held gaze is one period old (the prediction above), so the stage never skips when the prediction is above
 * skip_max_us (DPV_GAZE_SKIP_MAX_US, 225 ms = the 0.25 s hold less 10 % for jitter): it drops to every second frame only
 * while full_rate_us < prediction <= 95 % of skip_max_us, and returns to every frame above skip_max_us. If the engine's hold
 * time changes, change DPV_GAZE_SKIP_MAX_US with it.
 * No-gain guard (T10): when the camera capture, not the processing, sets the frame period (estimated for the a16w8 build,
 * whose capture is serialised after the landmark model and overlaps the gaze stage), skipping the gaze does not shorten the
 * frame. While at every second frame the stage therefore also measures the periods that follow a frame whose graphs ran and
 * a frame it skipped (running means); after DPV_GAZE_GAIN_SAMPLES of each, if skipping saves less than a quarter of the
 * measured gaze time, it returns to every frame and holds that for DPV_GAZE_HOLD_FRAMES frames before trying again. The
 * hold ends early (and the rate is decided again at once) when, after DPV_GAZE_HOLD_SETTLE frames, the predicted frame time
 * stays more than half the gaze time above the period measured when the hold started for DPV_GAZE_GAIN_SAMPLES frames in a
 * row (one long frame does not count): the frame has become
 * compute-bound (for example VIEW streaming started), so skipping may now shorten it.
 *
 * Memory: on the a16w8 build gaze_runner_run is called after the camera frame is released, while WDMA3 already writes the
 * next frame into the top of the shared TFLM arena (dpv_config.h). Both graphs must keep their arena use at or below
 * arena_limit; dpv_main.c checks that at boot (DPV_ERR_ARENA) and leaves the stage off (graph pointers NULL) otherwise.
 */
#ifndef GAZE_RUNNER_H
#define GAZE_RUNNER_H

#include <stdint.h>

#include "dpv_gaze.h"
#include "mpgraph.h"

#ifdef __cplusplus
extern "C" {
#endif

/* why the gaze is not valid on a frame (gaze_result_t.why) */
enum {
    DPV_GZ_OK = 0,
    DPV_GZ_OFF = 1,        /* stage not present */
    DPV_GZ_RULE_A = 2,
    DPV_GZ_RULE_B = 3,
    DPV_GZ_RULE_C = 4,
    DPV_GZ_RULE_D = 5,
    DPV_GZ_NO_RAY = 6,
    DPV_GZ_SKIPPED = 7,    /* the rate skipped this frame */
    DPV_GZ_NET = 8,        /* an Invoke failed */
    DPV_GZ_CLIPPED = 9     /* the face clipping gate held the stage back (dpv_clip.h, gaze_runner_gate) */
};

enum { DPV_GZ_RATE_AUTO = 0, DPV_GZ_RATE_EVERY = 1, DPV_GZ_RATE_HALF = 2 };

typedef struct {
    uint8_t ran;           /* the gaze graphs ran on this frame (timings; FRAME bit 10 is why != DPV_GZ_SKIPPED) */
    uint8_t valid;         /* gaze_cam is valid (FRAME flag bit 1) */
    uint8_t why;           /* DPV_GZ_* */
    float gaze_cam[3];     /* NaN when not valid */
    uint32_t t_us;         /* whole stage on this frame: C side + both graphs (HEALTH t_gaze) */
    uint32_t t_a_us;       /* graph A Invoke (NPU segments and its CPU ops) */
    uint32_t t_b_us;       /* graph B Invoke */
    uint32_t t_cpu_a_us;   /* CPU operators (BATCH_MATMUL) inside graph A's Invoke, part of t_a_us */
    uint32_t t_cpu_b_us;   /* the same inside graph B's Invoke, part of t_b_us */
} gaze_result_t;

struct dpv_net;            /* dpv_pipe.h */

typedef struct {
    struct dpv_net *graph_a;   /* NULL = stage off */
    struct dpv_net *graph_b;
    uint32_t (*now_us)(void *ctx);
    void *ctx;
    uint32_t arena_limit;      /* bytes of the shared arena a graph may use (checked by dpv_main.c) */
    uint8_t present;           /* HELLO capability bit 0; set by gaze_runner_init and gaze_runner_set_head */
    uint8_t head_rfit;         /* C head only: 1 = H from the rigid mesh fit's R_fit (MPG_M_RESID) instead of head_R
                                * (console 'x hr 0|1'; the shipped V9 weights were fitted on head_R) */
    uint8_t head_sel;          /* 0 = graphs A and B, 1 = the C head (DPV_GAZE_CHEAD builds), 2 = Track G's per-eye binned
                                * head (DPV_GAZE_EYE builds: dpv_gze.h features, dpv_gz_eye_fuse_bins, g = R_fit e'),
                                * 3 = E1 (builds with both): gaze_cam = normalise(c + e) of the two heads' unit camera gaze
                                * c (C head) and e (eye head); eye head invalid -> c unchanged; C head invalid -> the
                                * frame is invalid (the C head's why); gaze_runner_set_head */
    uint8_t graphs_ok;         /* the graphs passed the I/O check (gaze_runner_init) */
    /* resolved I/O (indices into the dpv_net_t arrays) */
    int a_in, a_out, b_tok, b_R, b_out;
    /* rate */
    uint8_t rate_mode;         /* DPV_GZ_RATE_* (AUTO on the device; the tests force the others) */
    uint8_t every_frame;       /* current decision */
    uint8_t ran_last;          /* the graphs ran on the previous face frame */
    uint32_t full_rate_us;     /* frame time that still allows 15 fps (DPV_GAZE_FULL_RATE_US) */
    float ew_rest_us, ew_gaze_us;
    uint32_t n_rest, n_gaze, rate_switches;
    float ew_per_ran_us, ew_per_skip_us;   /* at every second frame: periods after a frame whose graphs ran / were skipped */
    uint32_t n_per_ran, n_per_skip, hold_frames, no_gain_switches;
    float hold_ref_us;         /* frame period when the guard started its hold */
    uint32_t hold_reprobes;    /* holds ended early because the frame grew (see the header comment) */
    uint32_t hold_grown;       /* consecutive hold frames with the frame grown */
    uint32_t skip_max_us;      /* longest period at which a frame may be skipped (DPV_GAZE_SKIP_MAX_US) */
    /* counters */
    uint32_t frames, runs, skipped, invalid[10];
    /* scratch (the last frame's values, readable by the host tests) */
    float feat[DPV_GZ_TOKENS * DPV_GZ_FEATS];
    float head[DPV_GZ_HEAD_N * 2], eye[DPV_GZ_EYE_N * 4];
    float a6[6], R[9], e3[3], e[3], g_ray[3];
    /* eye head (head_sel 2, DPV_GAZE_EYE): set by the pipeline before gaze_runner_run */
    const float *lm_me;        /* the landmark model's own points before the eye network's substitution (F4), else NULL */
    float K[4];                /* lens fx, fy, cx, cy of the frame the landmarks are in */
    float gze_x[2][2 * 73 + 1], gze_vis[2], gze_ray[3];   /* last eye-head inputs (host tests) */
    uint8_t e1_eye_ok;         /* head_sel 3: the eye head was valid on the last frame (else the C head alone) */
} gaze_runner_t;

/* Checks the two graphs' I/O against the manifest's shapes (int16; 80 -> 6 values; 248 + 9 -> 3 values) and resets the rate
 * state. Returns 0 if the stage can run (present = 1), -1 otherwise (present = 0, gaze always invalid). Set graph_a,
 * graph_b, now_us and ctx first. */
int gaze_runner_init(gaze_runner_t *g);
/* The gaze head this build boots with ("graphs A and B", or "<kind> <arm> (weights <sha>)" with DPV_GAZE_HEAD_BOOT 1). */
const char *gaze_runner_head_name(void);
/* The C head's name ("<kind> <arm> (weights <sha>)"), or "none" without DPV_GAZE_CHEAD. */
const char *gaze_runner_chead_name(void);
/* Track G's eye head's name ("eye <line> (weights <sha>)"), or "none" without DPV_GAZE_EYE. */
const char *gaze_runner_eye_name(void);
/* Run-time head (F2): 0 = graphs A and B, 1 = the C head. Returns 0 if taken (present updated), -1 if this build cannot
 * (no C head compiled in). Resets nothing else; the rate state keeps its measurements. */
int gaze_runner_set_head(gaze_runner_t *g, int head);
/* Measured frame time (see the header comment): period_us from the previous frame's start to this one's, prev_gaze_us the
 * gaze time spent in the previous frame (0 if its graphs did not run), prev_skipped 1 if the rate skipped the previous
 * frame's graphs. */
void gaze_runner_note_frame(gaze_runner_t *g, uint32_t period_us, uint32_t prev_gaze_us, int prev_skipped);
/* One frame that has landmarks. lm: 478 x 3 image-normalised landmarks of the virtual upright image img_w x img_h; m: this
 * frame's measurements (for the camera->face ray). Returns 0, or -1 if an Invoke failed (out->ran = 1, valid = 0). */
/* E1's combining step (head_sel 3; DPV_GAZE_CHEAD and DPV_GAZE_EYE builds): out = normalise(c + e) of the C head's and
 * the eye head's unit camera gaze (float32: sum, sqrtf of the left-to-right sum of squares, divide); eye_ok 0: out = c
 * unchanged (e is not read). Exposed for the host tests. */
void gaze_e1_combine(const float c[3], const float e[3], int eye_ok, float out[3]);
int gaze_runner_run(gaze_runner_t *g, const float *lm, int img_w, int img_h, const mpg_measure_t *m, gaze_result_t *out);
/* A face frame the face clipping gate (dpv_clip.h) keeps from the stage, instead of gaze_runner_run: nothing runs, out is
 * invalid with why DPV_GZ_CLIPPED (t_us 0, ran 0), counted in frames and invalid[]; like a rule-a failure it is not a rate
 * skip, so the next face frame runs (ran_last 0) and the rate's measurements see a frame without gaze time. */
void gaze_runner_gate(gaze_runner_t *g, gaze_result_t *out);

#ifdef __cplusplus
}
#endif

#endif /* GAZE_RUNNER_H */
