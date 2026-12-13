/*
 * The per-frame vision pipeline (docs/rewrite/ARCHITECTURE.md sections 3 and 6): camera frame -> MediaPipe front end
 * (mpgraph tracker, detector when needed, orientation search) -> landmark model -> face clipping gate (dpv_clip.h: a face cut
 * off by the frame edge skips the eye network and the gaze stage and has the inaccurate outputs cleared) -> F4 eye network
 * -> face geometry -> measurements -> gaze stage -> one dp_link FRAME.
 *
 * Networks are reached through dpv_net_t: input and output tensors (type, shape, quantisation, data pointer) and an invoke
 * function. On the WE2 dpv_tflm.cc fills them from the TFLM interpreters after AllocateTensors (shapes and quantisation are
 * read from the .tflite flatbuffers at run time, nothing is hard-coded); on the host the tests fill them with numpy buffers
 * and a callback that runs LiteRT. The crops are written straight into the model input tensors (float, or int8 with the
 * tensor's own scale and zero point).
 *
 * Memory sharing on the WE2 (dpv_main.c): the camera frame sits at the top of the TFLM arena. While the frame is alive only
 * the detector (bottom of the arena) runs. The landmark crop goes straight into the landmark input tensor when that tensor
 * does not overlap the frame (decided at boot, lmk_stage = NULL); otherwise it goes to a staging buffer below the frame
 * and is moved into the input tensor after the last read of the frame (crop, aiming picture, lumas). The landmark model
 * may use the whole arena, frame region included. The frame is released (callback) after that model's Invoke; the platform
 * then encodes the aiming picture and starts the next capture, which overlaps the measurements, the gaze stage and the
 * link traffic of this frame.
 */
#ifndef DPV_PIPE_H
#define DPV_PIPE_H

#include <stdint.h>

#include "dp_link.h"
#include "dpv_acq.h"
#include "dpv_clip.h"
#include "dpv_motion.h"
#include "dpv_orient.h"
#include "dpv_view.h"
#include "gaze_runner.h"
#include "mpgraph.h"

#ifndef DPV_CROP_PROF
#define DPV_CROP_PROF 0   /* 1: crop profile per warp kind in the stage stats and a "crp" line after "tim" (needs MPG_WARP_STATS) */
#endif
enum { DPV_CRP_LMK = 4, DPV_CRP_KINDS = 5 };   /* DPV_WIN_FULL, _FACE, _TILE, _LAST detector letterboxes, then the landmark crop */

#ifdef __cplusplus
extern "C" {
#endif

enum { DPV_T_F32 = 0, DPV_T_I8 = 1, DPV_T_I16 = 2, DPV_T_U8 = 3, DPV_T_I32 = 4, DPV_T_OTHER = 15 };

typedef struct {
    uint8_t type;            /* DPV_T_* */
    uint8_t ndims;
    int32_t dims[4];
    float scale;             /* int types: real = scale * (q - zero_point) */
    int32_t zero_point;
    void *data;
    uint32_t bytes;
    const char *name;        /* from the flatbuffer (may be NULL) */
} dpv_tensor_t;

#define DPV_NET_MAX_IO 4
typedef struct dpv_net {
    const char *name;
    int n_in, n_out;
    dpv_tensor_t in[DPV_NET_MAX_IO];
    dpv_tensor_t out[DPV_NET_MAX_IO];
    int (*invoke)(struct dpv_net *n);   /* 0 on success */
    void *impl;
    uint32_t cpu_us;                    /* time spent in CPU operators (not ETHOSU) during the last invoke; 0 = not measured */
    uint8_t ready;
} dpv_net_t;

uint32_t dpv_tensor_elems(const dpv_tensor_t *t);

/* A camera frame (planar I420 as written by the WE2 datapath, or any mpgraph format on the host). */
typedef struct {
    mpg_image_t img;         /* orient_k is overwritten by the pipeline */
    uint32_t frame_id;
    uint64_t t_cap_us;
    uint32_t t_ms;           /* pipeline time base (for the tracker, orientation and view timers) */
} dpv_camframe_t;

/* Per-stage timing (track T10), for HEALTH and the 10 s timing LOG. Every stage is wall-clock time on the CPU's clock:
 *   WAIT    capture wait: end of the previous frame's processing to this frame's start (dpv_core.c)
 *   DET     detector Invoke(s) (more than one while the orientation search tries another quarter-turn, while a full-frame
 *           miss is followed by an acquisition window, and on the full-frame refresh of the face window, dpv_acq.h) with
 *           the decode, weighted NMS and projection of each; HEALTH's detector time is the mean Invoke (the model time)
 *   CROP    CPU image work on the camera frame: detector letterbox(es), landmark crop, aiming picture, lumas, IR flag
 *   LMK     landmark model Invoke
 *   MEAS    landmark decode, face geometry, measurements, and the gaze stage's C side (features, quantisation, rot6d,
 *           post, ray_to_cam)
 *   GAZE_A  gaze graph A Invoke without its CPU operators (NPU segments and hand-overs)
 *   MATMUL  CPU operators inside both gaze Invokes (the int16 attention BATCH_MATMULs, CMSIS-NN)
 *   GAZE_B  gaze graph B Invoke without its CPU operators
 *   TX      FRAME (and VIEW chunk) encoding and queueing (the UART DMA itself runs in the background)
 *   JPEG    aiming-picture JPEG encode at the frame release (dpv_core.c core_release_frame; only while VIEW runs and a
 *           picture was captured on this frame; on the WE2 the hardware encoder borrows the datapath, so the CPU waits)
 *   PERIOD  frame period, start of the previous frame to the start of this one
 * sum and max over the window, n = frames in which the stage ran. */
enum {
    DPV_ST_WAIT = 0, DPV_ST_DET, DPV_ST_CROP, DPV_ST_LMK, DPV_ST_MEAS, DPV_ST_GAZE_A, DPV_ST_MATMUL, DPV_ST_GAZE_B, DPV_ST_TX,
    DPV_ST_JPEG, DPV_ST_PERIOD, DPV_ST_COUNT
};
typedef struct {
    uint32_t sum_us[DPV_ST_COUNT], max_us[DPV_ST_COUNT], n[DPV_ST_COUNT];
    uint32_t frames, gaze_ran;
    uint32_t det_runs[4];    /* detector Invokes per window kind (DPV_WIN_FULL, _FACE, _TILE, _LAST; track T11) */
#if DPV_TIM_AGE
    uint32_t gaze_skipped;   /* frames with a face whose gaze stage the rate skipped (DPV_GZ_SKIPPED) */
    uint32_t age_sum_us, age_max_us, age_n;   /* camera frame age when its FRAME was queued (dpv_core.c) */
    uint32_t view_pics, view_bytes, view_skips;   /* aiming pictures queued, their JPEG bytes, pictures not sent */
    uint32_t view_caps, view_cap_us;   /* aiming-picture captures (DPV_AIM_SIDE square, dpv_view.h) and their time */
#endif
#if DPV_CROP_PROF
    uint32_t crp_n[DPV_CRP_KINDS], crp_us[DPV_CRP_KINDS], crp_vec[DPV_CRP_KINDS], crp_fill[DPV_CRP_KINDS],
        crp_scal[DPV_CRP_KINDS], crp_bord[DPV_CRP_KINDS];
    uint32_t crp_fr_n, crp_fr_us;   /* the rest of the crop stage: face luma, frame_reads, staging memmove */
#endif
    uint32_t aim_frames;     /* frames processed in aim mode (dpv_pipe_aim_frame); the tim line adds aim=<n> when not 0 */
    /* face clipping gate (dpv_clip.h): face frames with gaze / lids / head pose gated (head: past its cut-off, cleared only
     * with the head gate on) and frames whose eye network did not run for it; the tim line adds clip=<g>/<l>/<h>/<e> */
    uint32_t clip_gaze, clip_lid, clip_head, clip_eye;
} dpv_stage_stats_t;
void dpv_stage_add(dpv_stage_stats_t *s, int stage, uint32_t us);

/* Console builds: per-frame histograms over a frun (dpv_console.h), for the median / p95 / worst the 10 s tim means cannot
 * give. per: the frame period (start to start) in 0.5 ms bins up to 512 ms; st: each stage's time per frame (the frame's
 * share of the stage sums between two frame starts, so TX and JPEG of the frame before count) in 1 ms bins up to 256 ms;
 * the last bin of each holds everything at or above that ceiling (printed as ovf=), the exact maxima are kept. The first frame after the start and a frame
 * whose stage sums were cleared by the 10 s timing line are left out of st (n_st); counts saturate at 65535. */
#if defined(DPV_CONSOLE) && DPV_CONSOLE
#define DPV_RUN_HIST 1
#define DPV_RH_PER_BINS 1024
#define DPV_RH_PER_BIN_US 500u
#define DPV_RH_ST_BINS 256
#define DPV_RH_ST_BIN_US 1000u
typedef struct {
    uint8_t on, have_snap;
    uint32_t frames, n_st, per_max, snap_frames;
    uint32_t st_max[DPV_ST_PERIOD], snap[DPV_ST_PERIOD];
    uint16_t per[DPV_RH_PER_BINS];
    uint16_t st[DPV_ST_PERIOD][DPV_RH_ST_BINS];
} dpv_run_hist_t;
extern dpv_run_hist_t g_dpv_rh;
void dpv_run_hist_reset(int on);
#else
#define DPV_RUN_HIST 0
#endif

/* Model I/O problems found by dpv_pipe_check_nets (bits). */
enum {
    DPV_NETERR_DET_IN = 1u << 0,
    DPV_NETERR_DET_OUT = 1u << 1,
    DPV_NETERR_LMK_IN = 1u << 2,
    DPV_NETERR_LMK_OUT = 1u << 3,
    DPV_NETERR_DET_MISSING = 1u << 4,
    DPV_NETERR_LMK_MISSING = 1u << 5
};

#define DPV_MAX_DETS 64

/* Aim mode (while VIEW runs, ARCHITECTURE.md section 8): a light per-frame path instead of dpv_pipe_frame, which is not
 * changed by it. Per frame: the face detector on the whole frame at the current quarter-turn k (no tracker, landmark model,
 * eye network, gaze stage or mesh fit), then one FRAME with DP_FF_AIM. Order, so the next capture overlaps the Invoke:
 *   1. every read of the camera frame: the detector letterbox into its input tensor, the aiming picture (dpv_view.h), the
 *      scene luma, the IR flag and a luma grid of 16 x 16 pixel cells (every 4th pixel of every 4th row) for the face luma;
 *   2. release (dpv_core.c: the JPEG encode, which borrows the datapath, then the next capture starts);
 *   3. the detector Invoke, decode, weighted NMS and projection (the detector's tensors lie below the frame in the arena:
 *      the boot check DPV_ERR_ARENA guarantees it), the FRAME fields and the orientation rules below.
 * FRAME of an aim frame (virtual upright image of k, conventions as normal frames): flags DP_FF_AIM, DP_FF_DET_RAN when the
 * detector ran at the reported k, DP_FF_FACE when it found a face (score >= the normal threshold, the largest such face),
 * DP_FF_IR, DP_FF_MIRRORED; face_box (px) and lm_box (share of img_w, img_h) = the detector box; eye_px = midpoint of the
 * two eye keypoints; iod_px = their distance x DPV_AIM_IOD_SCALE; head_ypr_deg = (NaN, NaN, eye-line roll: atan2(dy, dx) of
 * the subject's right eye keypoint to the left one in degrees, y down, positive when the head tilts clockwise on screen, as
 * normal frames' roll); det_score = the best detection score; presence NaN (no landmark model); face_luma = mean of the
 * luma grid cells whose centre lies inside the box (the cell holding the box centre if none); scene_luma, orient_k, img_w,
 * img_h, proc_ms as normal frames; every other field NaN / clear.
 * Orientation (dpv_orient_t is only read and switched here; k is never locked while aiming). A frame never has more than
 * one detector run (the capture overlap stays): the search and the probe run it at another quarter-turn INSTEAD of k, in
 * the order: the side the last face at k leaned to (roll >= 35 degrees: k+1, <= -35: k+3) first, else the half-turn k+2
 * first; then the half-turn (or k+1), then the last one; each round of three keeps its order.
 *   - roll: an eye-line roll beyond DPV_AIM_ROLL_DEG (55) suggesting the same quarter-turn (modulo 4: -180 and +180 are one)
 *     for DPV_AIM_ROLL_MS (200 ms; misses shorter than DPV_AIM_ROLL_GAP_MS tolerated) moves k to it from the next frame,
 *     unless it is the quarter-turn k last left (a face whose eye keypoints the detector misreads, a head turned far to
 *     the side, can read beyond 55 degrees at two quarter-turns in turn, or the probe's scores said the face is more
 *     upright here: without this the picture would turn to and fro; the probe still turns back when the face there
 *     reads upright with a clearly higher score);
 *   - probe (a face at k): after a frame with a face at k, the next frame probes one other quarter-turn; the first
 *     DPV_AIM_PROBE_BURST (3) probes after the view starts or k changes go on every second frame, then one frame in
 *     DPV_AIM_PROBE_EVERY (8). A face there that reads within DPV_AIM_PROBE_ROLL_DEG (35) of upright and whose detector odds
 *     s / (1 - s) are DPV_AIM_PROBE_FAST (2.117) times those of the last frame at k switches k at once (that FRAME reports it
 *     at the new k; the picture, made at the old k, is not sent); one at least DPV_AIM_PROBE_MARGIN (1.419) times is a
 *     candidate, and at the end of a round of three probes the best candidate (highest ratio) wins. A probe frame that does
 *     not switch sends no FRAME and no picture (aim.skip: dpv_core.c), so the AIM never flickers to "no face";
 *   - search: no face at k for DPV_AIM_SEARCH_MS (200 ms): every second frame runs the detector at the next other
 *     quarter-turn; a hit switches k at once to the hit's quarter-turn turned by its own roll (the roll rule's nearest
 *     quarter-turn beyond 55 degrees, so a sideways face found there goes straight to upright); a hit at the hit's
 *     quarter-turn is reported by that FRAME at the new k (the picture is not sent); otherwise, and for a miss, the FRAME has
 *     no face and no DP_FF_DET_RAN at k (a hit that turns back to k itself only restarts the search clock);
 *   - lock: dpv_pipe_aim_end (VIEW_STOP, PAUSE) locks k as dpv_orient_report does (orient.locked = 1) when a face was seen
 *     at k for DPV_AIM_LOCK_FACE_MS (1 s) in total since the view started or k last changed (a probe frame that kept k
 *     counts as face time when the frame before it had the face); otherwise k stays automatic. */
#define DPV_AIM_GRID_MAX 40   /* luma grid: up to 40 x 40 cells of 16 x 16 pixels (640 x 640) */
typedef struct {
    uint8_t on;                 /* aim mode active */
    uint8_t k;                  /* the quarter-turn the state below belongs to */
    uint8_t try_step;           /* place (0..2) of the next other quarter-turn in the round's order */
    uint8_t alt_phase;          /* searching: 1 = this frame runs the alternative */
    int8_t roll_q;              /* quarter-turn (1..3, modulo 4) suggested by the current roll run (0 = none) */
    uint8_t alt_first;          /* the round's first other quarter-turn offset (1..3) */
    uint8_t probe_n;            /* probes left on every second frame (DPV_AIM_PROBE_BURST after a k change) */
    uint8_t probe_cd;           /* frames at k before the next probe */
    uint8_t best_off;           /* the round's best probe candidate (offset 1..3, 0 = none) */
    uint8_t k_ok;               /* the last frame at k had a face (k_odds holds its detector odds) */
    uint8_t skip;               /* this frame: a probe that kept k, no FRAME and no picture (dpv_core.c) */
    uint8_t left_k;             /* the quarter-turn k last left (4 = none since the view started): the roll rule never goes
                                 * back to it */
    float k_odds, best_ratio;   /* odds s / (1 - s) of the last face at k; the candidate's odds over k's */
    uint8_t gw, gh;             /* luma grid size of the last frame (0 = none) */
    uint8_t have_prev;
    uint32_t t_roll_ms, t_roll_last_ms;   /* start and last frame of the roll run */
    uint32_t t_face_ms;         /* last face at k (search clock; the view start or the k change before any face) */
    uint32_t face_ms;           /* face time at k (lock rule) */
    uint32_t t_prev_ms;         /* previous aim frame */
    float roll_deg;             /* the last face's eye-line roll (console) */
    uint32_t frames, alt_runs, roll_switches, search_switches, locks;   /* counters (tests, console) */
    uint32_t probe_runs, probe_switches;
    uint16_t grid[DPV_AIM_GRID_MAX * DPV_AIM_GRID_MAX];   /* luma sums per cell (16 samples of a full cell) */
} dpv_aim_t;

typedef struct {
    /* wiring */
    dpv_net_t *det, *lmk;
    gaze_runner_t *gaze;
    uint32_t (*now_us)(void *ctx);
    void (*release_frame)(void *ctx);
    void *ctx;
    /* configuration */
    mpg_lens_t lens_phys;          /* physical camera, 640 x 480 */
    mpg_measure_opts_t mopts;
    int interp;                    /* MPG_INTERP_CV8U */
    void *lmk_stage;               /* NULL, or a buffer of the landmark input's size outside the camera frame (dpv_main.c) */
    uint8_t release_before_lmk;    /* 1 = the camera frame has its own buffer (qat8 build): release it (start the next
                                    * capture) right after the last frame read, before the landmark Invoke; 0 = the frame
                                    * shares SRAM with the arena (a16w8 build): release it after the landmark Invoke */
    uint8_t fit_every;             /* 1 (default, as gaze-deploy) = the rigid mesh fit (mpg_mesh_fit: resid, R_fit) on every
                                    * face frame, run and timed here after mpg_measure; 0 = only as mpg_measure's head
                                    * fallback when there is no usable face matrix (console 'x fit 0|1') */
    uint32_t fit_sum, fit_max, fit_n;   /* time of those separate fits (us), console 'x' fit=<mean>/<max> */
    /* resolved model I/O (indices into the dpv_net_t arrays) */
    int det_reg, det_cls, lmk_lm, lmk_presence;
    mpg_detection_t wlast;         /* the last face-window detection (refresh frames compare the full frame's face with it) */
    int have_wlast;
    int lmk_n;                     /* landmark input size n (n x n x 3, from the model: 256 shipped, 192 R192), 0 = unusable */
    uint32_t net_errors;           /* DPV_NETERR_* */
    uint8_t fe_invoke_failed;      /* this frame: a detector or landmark Invoke failed (dpv_core.c sends no FRAME then) */
    /* state */
    mpg_tracker_t tr;
    dpv_acq_t acq;                 /* face window and acquisition (track T11, dpv_acq.h) */
    dpv_orient_t orient;
    float anchors[MPG_NUM_ANCHORS][2];
    /* scratch */
    mpg_detection_t dets[DPV_MAX_DETS], merged[DPV_MAX_DETS], proj[DPV_MAX_DETS];
    int idx_work[DPV_MAX_DETS];
    float lm[MPG_NUM_LANDMARKS * 3];
    float matrix[16];
    /* int16 model outputs are dequantised here before decoding (mpgraph decodes float or int8 tensors) */
    float det_reg_f[MPG_NUM_ANCHORS * MPG_DET_COORDS];
    float det_cls_f[MPG_NUM_ANCHORS];
    float lmk_raw_f[MPG_NUM_LANDMARKS * 3];
    float lmk_pres_f[1];
    mpg_measure_t meas;
    /* statistics for HEALTH (sums since the last dpv_pipe_take_stats) */
    uint32_t sum_det_us, n_det, sum_lmk_us, n_lmk, sum_gaze_us, n_gaze;
    uint32_t frames, npu_errors, npu_errors_since;
    uint8_t ir_last;
    /* per-stage timing (10 s window, read and cleared by dpv_core.c) and the gaze rate's frame clock */
    dpv_stage_stats_t st;
    uint32_t t_prev_start_us, prev_gaze_us;
    uint8_t have_prev_start, prev_gaze_skipped;
    gaze_result_t last_gaze;       /* the last frame's gaze stage result (tests) */
    /* F4 two-stage landmark stage (dpv_f4.h): with eye set, lmk is the R192 chain, the eye network's points replace the
     * mesh's eye and iris points before the measurements and the gaze stage, and the face matrix and the rigid mesh fit use
     * the mesh's own points (lm_mesh). NULL = configuration C (one landmark model). */
    struct dpv_eye *eye;
    float lm_mesh[MPG_NUM_LANDMARKS * 3];
    dpv_aim_t aim;                 /* aim mode (above) */
    dpv_motion_t mot;              /* scene-motion level of normal frames (dpv_motion.h): sampled in the frame reads, analysed
                                    * after the release; stale (invalidated) after a tracker reset and around aim mode */
    /* face clipping gate (dpv_clip.h), judged on the mesh's own points before the eye stage of every tracked face frame */
    dpv_clip_t clip;
    dpv_clip_res_t clip_last;      /* this frame's decision (zeroed on frames without a judged face) */
    uint8_t clip_on;               /* gate on (DPV_CLIP_GATE); 0 = every output on every face frame */
    uint8_t clip_head;             /* head gate on (DPV_CLIP_HEAD_GATE, console 'x cgh') */
    uint8_t clip_eye_skipped;      /* this frame: the eye network did not run because of the gate (tests) */
} dpv_pipe_t;

void dpv_pipe_init(dpv_pipe_t *p, dpv_net_t *det, dpv_net_t *lmk, gaze_runner_t *gaze, uint32_t t_ms);
/* Default physical lens: OV5647 stock module estimate (pinhole, 62 degrees diagonal at 640 x 480; T6.md). */
void dpv_pipe_default_lens(mpg_lens_t *L);
/* SET_LENS: pinhole fx, fy, cx, cy, k1, k2 for the 640 x 480 frame. */
void dpv_pipe_set_lens(dpv_pipe_t *p, float fx, float fy, float cx, float cy, float k1, float k2);
/* Check the model I/O against what the pipeline needs; resolves output roles. Returns DPV_NETERR_* bits (0 = fine). */
uint32_t dpv_pipe_check_nets(dpv_pipe_t *p);
void dpv_pipe_reset_tracker(dpv_pipe_t *p);
/* Process one frame into *out (all FRAME fields). view may be NULL. Returns 0, or -1 if a network failed (out still holds
 * a valid FRAME with what was measured). */
int dpv_pipe_frame(dpv_pipe_t *p, const dpv_camframe_t *f, dpv_view_t *view, dp_frame_t *out);
/* Aim mode (above). begin: at VIEW_START (k unlocked, aim state reset). end: at VIEW_STOP / PAUSE: the lock rule, the
 * tracker reset (the normal pipeline acquires afresh), the frame clock restarted, the luma grid wiped; returns 1 if it
 * locked k. aim_frame: one frame, as dpv_pipe_frame (0, or -1 if the detector failed; fe_invoke_failed as there). */
void dpv_pipe_aim_begin(dpv_pipe_t *p, uint32_t t_ms);
int dpv_pipe_aim_end(dpv_pipe_t *p, uint32_t t_ms);
int dpv_pipe_aim_frame(dpv_pipe_t *p, const dpv_camframe_t *f, dpv_view_t *view, dp_frame_t *out);

#ifdef __cplusplus
}
#endif

#endif /* DPV_PIPE_H */
