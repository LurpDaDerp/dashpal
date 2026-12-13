/*
 * Host harness for the dashpal_vision core (tests only, never built for the WE2).
 *
 * Exposes flat functions for ctypes (tests/we2app_lib.py): one simulated WE2 with a fake camera (the test passes I420
 * frames), fake networks (the test fills the tensor descriptors with numpy buffers and runs LiteRT in a callback), a fake
 * JPEG encoder (callback), a host clock the test sets, and the transmit queue drained into a byte buffer that the test
 * decodes with dms/dp_link.py.
 */
#include "../dpv_stagedbg.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dpv_clock.h"
#include "dpv_config.h"
#include "dpv_core.h"
#include "dpv_pipe.h"
#include "dpv_gaze.h"
#include "dpv_f4.h"
#include "dpv_gaze_ridge.h"
#include "dpv_gze.h"
#include "dpv_clip.h"
#include "dpv_sha256.h"
#include "gaze_runner.h"

typedef int (*dpvh_invoke_cb)(int net_id);
typedef int (*dpvh_jpeg_cb)(const uint8_t *grey, int w, int h, int q, uint8_t *out, uint32_t cap, uint32_t *len);

static struct {
    dpv_core_t core;
    dpv_pipe_t pipe;
    dpv_net_t net[8];             /* detector, landmarks, gaze A, gaze B; F4: R192 parts a, b, h, eye network */
    dpv_chain_t chain;
    dpv_eye_t eye;
    gaze_runner_t gaze;
    dpv_txslot_t slots[DPV_TXQ_SLOTS];
    uint8_t rx[DPV_RX_RING_BYTES];
    uint8_t aim[DPV_AIM_SRC_BYTES];
    uint8_t jpeg[DPV_JPEG_BUF_BYTES];
    char names[8][2][DPV_NET_MAX_IO][32];
    uint64_t now_us;
    int camera_on, camera_run_calls, camera_restarts, releases, temp_ok;
    int release_scribble;         /* 1: the release overwrites the landmark outputs (the next capture's DMA) */
    dpvh_invoke_cb invoke;
    dpvh_jpeg_cb jpeg_cb;
    char last_console[256];
} H;

static uint64_t h_now(void *ctx)
{
    (void)ctx;
    return H.now_us;
}
static uint32_t h_now32(void *ctx)
{
    (void)ctx;
    return (uint32_t)H.now_us;
}
static int h_camera_run(void *ctx, int on)
{
    (void)ctx;
    H.camera_on = on;
    H.camera_run_calls++;
    return 0;
}
static int s_restart_rc;
static int h_camera_restart(void *ctx)
{
    (void)ctx;
    H.camera_restarts++;
    return s_restart_rc;
}
static void h_release(void *ctx)
{
    int i;
    (void)ctx;
    H.releases++;
    if (H.release_scribble)   /* as if the landmark outputs lay in the frame region that the next capture writes */
        for (i = 0; i < H.net[1].n_out; ++i)
            if (H.net[1].out[i].data) memset(H.net[1].out[i].data, 0x7F, H.net[1].out[i].bytes);
}
static int h_jpeg(void *ctx, const uint8_t *grey, int w, int h, int q, uint8_t *out, uint32_t cap, uint32_t *len)
{
    (void)ctx;
    return H.jpeg_cb ? H.jpeg_cb(grey, w, h, q, out, cap, len) : -1;
}
static int h_temp(void *ctx, int8_t *out)
{
    (void)ctx;
    *out = 42;
    return H.temp_ok ? 0 : -1;
}
/* DMA-buffer wipe hook: counts calls and wipes that left a non-zero byte (there must be none). */
static uint32_t s_wiped_calls, s_wiped_dirty;
static void h_dma_wiped(void *ctx, void *p, uint32_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    uint32_t i;
    (void)ctx;
    s_wiped_calls++;
    for (i = 0; i < n; ++i)
        if (b[i]) {
            s_wiped_dirty++;
            break;
        }
}
void dpvh_wiped(uint32_t *calls, uint32_t *dirty);
void dpvh_wiped(uint32_t *calls, uint32_t *dirty)
{
    *calls = s_wiped_calls;
    *dirty = s_wiped_dirty;
}

static void h_console(void *ctx, const char *s)
{
    (void)ctx;
    snprintf(H.last_console, sizeof(H.last_console), "%s", s);
}
static uint32_t s_net_cpu_us[8];
static int h_invoke(dpv_net_t *n)
{
    const int id = (int)(n - H.net);
    int rc;
    if (!H.invoke || id < 0 || id >= 8) return -1;
    rc = H.invoke(id);
    n->cpu_us = s_net_cpu_us[id];
    return rc;
}

void dpvh_reset(uint64_t t0_us, int with_jpeg);
void dpvh_reset(uint64_t t0_us, int with_jpeg)
{
    dpv_platform_t plat;
    dpv_core_mem_t mem;
    static const uint8_t z[8] = {0};
    memset(&H, 0, sizeof(H));
    s_restart_rc = 0;
    s_wiped_calls = s_wiped_dirty = 0;
    memset(s_net_cpu_us, 0, sizeof(s_net_cpu_us));
    H.now_us = t0_us;
    H.camera_on = 1;
    H.temp_ok = 1;
    H.net[0].name = "detector";
    H.net[1].name = "landmarks";
    H.net[2].name = "gaze A";
    H.net[3].name = "gaze B";
    H.net[0].invoke = h_invoke;
    H.net[1].invoke = h_invoke;
    H.net[2].invoke = h_invoke;
    H.net[3].invoke = h_invoke;
    {
        static const char *const f4n[4] = {"R192 a", "R192 b", "R192 h", "eye E64m"};
        int k;
        for (k = 0; k < 4; ++k) {
            H.net[4 + k].name = f4n[k];
            H.net[4 + k].invoke = h_invoke;
        }
    }
    H.gaze.graph_a = &H.net[2];
    H.gaze.graph_b = &H.net[3];
    H.gaze.now_us = h_now32;
    gaze_runner_init(&H.gaze);   /* no gaze nets yet: stage off until dpvh_gaze_init */
    dpv_pipe_init(&H.pipe, &H.net[0], &H.net[1], &H.gaze, (uint32_t)(t0_us / 1000u));
    H.pipe.now_us = h_now32;
    memset(&plat, 0, sizeof(plat));
    plat.now_us = h_now;
    plat.camera_run = h_camera_run;
    plat.camera_restart = h_camera_restart;
    plat.release_frame = h_release;
    plat.jpeg_encode = with_jpeg ? h_jpeg : NULL;
    plat.temp_c = h_temp;
    plat.console = h_console;
    plat.dma_wiped = h_dma_wiped;
    mem.tx_slots = H.slots;
    mem.rx_buf = H.rx;
    mem.aim_src = H.aim;
    mem.jpeg = H.jpeg;
    dpv_core_init(&H.core, &plat, &mem, &H.pipe, z, z, z);
}

void dpvh_set_time(uint64_t us);
void dpvh_set_time(uint64_t us)
{
    H.now_us = us;
}
void dpvh_set_invoke(dpvh_invoke_cb cb);
void dpvh_set_invoke(dpvh_invoke_cb cb)
{
    H.invoke = cb;
}
void dpvh_set_jpeg(dpvh_jpeg_cb cb);
void dpvh_set_jpeg(dpvh_jpeg_cb cb)
{
    H.jpeg_cb = cb;
}
/* Landmark crop staging buffer (the WE2's frame-sharing path). */
static uint8_t s_stage[256 * 256 * 3 * 4];
void dpvh_use_stage(int on);
void dpvh_use_stage(int on)
{
    H.pipe.lmk_stage = on ? s_stage : NULL;
}

void dpvh_set_temp_ok(int ok);
void dpvh_set_temp_ok(int ok)
{
    H.temp_ok = ok;
}

void dpvh_net_io(int net, int is_out, int idx, int type, int ndims, const int32_t *dims, float scale, int32_t zp, void *data,
                 uint32_t bytes, const char *name);
void dpvh_net_io(int net, int is_out, int idx, int type, int ndims, const int32_t *dims, float scale, int32_t zp, void *data,
                 uint32_t bytes, const char *name)
{
    dpv_net_t *n = &H.net[net];
    dpv_tensor_t *t = is_out ? &n->out[idx] : &n->in[idx];
    int i;
    memset(t, 0, sizeof(*t));
    t->type = (uint8_t)type;
    t->ndims = (uint8_t)ndims;
    for (i = 0; i < ndims && i < 4; ++i) t->dims[i] = dims[i];
    t->scale = scale;
    t->zero_point = zp;
    t->data = data;
    t->bytes = bytes;
    if (name) {
        snprintf(H.names[net][is_out][idx], sizeof(H.names[net][is_out][idx]), "%s", name);
        t->name = H.names[net][is_out][idx];
    }
    if (is_out && idx + 1 > n->n_out) n->n_out = idx + 1;
    if (!is_out && idx + 1 > n->n_in) n->n_in = idx + 1;
    n->ready = 1;
}

/* F4 (dpv_f4.h): 192 = the R192 chain (nets 4, 5, 6) and the eye network (net 7) with the WE2 F4 image's band capacity and
 * an early frame release, as 'x lm 192' on the board; 256 = configuration C (net 1). Returns 0, or -1 (nets missing; C kept). */
static uint8_t s_band[DPV_F4_BAND_BYTES];
int dpvh_lm_mode(int n);
int dpvh_lm_mode(int n)
{
    if (n == 192) {
        if (dpv_chain_init(&H.chain, &H.net[4], &H.net[5], &H.net[6]) != 0 || !H.net[7].ready) return -1;
        H.chain.now_us = h_now32;
        memset(&H.eye, 0, sizeof(H.eye));
        H.eye.net = &H.net[7];
        H.eye.buf = s_band;
        H.eye.cap = DPV_F4_BAND_BYTES;
        H.eye.now_us = h_now32;
        H.pipe.lmk = &H.chain.net;
        H.pipe.eye = &H.eye;
        H.pipe.lmk_stage = NULL;
        H.pipe.release_before_lmk = 1;
    } else {
        H.pipe.lmk = &H.net[1];
        H.pipe.eye = NULL;
        H.pipe.release_before_lmk = 0;
    }
    mpg_track_reset(&H.pipe.tr);
    return dpv_pipe_check_nets(&H.pipe) == 0 ? 0 : -1;
}
/* Release order (as 'x fs 0|1'). */
void dpvh_release_early(int on);
void dpvh_release_early(int on)
{
    H.pipe.release_before_lmk = (uint8_t)(on ? 1 : 0);
}
/* The last frame's eye stage: crops (2 x 64 x 64), points (2 x 21 x 2, OpenCV pixels), ok flags (2), the mesh's own
 * landmarks before the merge (478 x 3) and the counters n_band, n_late, n_run, n_fail, n_clip, n_skip. */
void dpvh_eye_last(uint8_t *crops, float *pts, uint8_t *ok, float *lm_mesh, uint32_t *cnt);
void dpvh_eye_last(uint8_t *crops, float *pts, uint8_t *ok, float *lm_mesh, uint32_t *cnt)
{
    if (crops) memcpy(crops, H.eye.crop, sizeof(H.eye.crop));
    if (pts) memcpy(pts, H.eye.pts, sizeof(H.eye.pts));
    if (ok) memcpy(ok, H.eye.ok, sizeof(H.eye.ok));
    if (lm_mesh) memcpy(lm_mesh, H.pipe.lm_mesh, sizeof(H.pipe.lm_mesh));
    if (cnt) {
        cnt[0] = H.eye.n_band;
        cnt[1] = H.eye.n_late;
        cnt[2] = H.eye.n_run;
        cnt[3] = H.eye.n_fail;
        cnt[4] = H.eye.n_clip;
        cnt[5] = H.eye.n_skip;
    }
}
/* dpv_eye_warp on a caller's plane (tests against cv2.warpAffine). */
uint32_t dpvh_eye_warp(const uint8_t *y, int stride, int w, int h, int bx, int by, int bw, int bh, const double *M, uint8_t *out);
uint32_t dpvh_eye_warp(const uint8_t *y, int stride, int w, int h, int bx, int by, int bw, int bh, const double *M, uint8_t *out)
{
    return dpv_eye_warp(y, stride, w, h, bx, by, bw, bh, M, out);
}

/* Track G's eye head pieces (dpv_gze.h, dpv_gaze_ridge.h) for the parity tests against rt3_feats / rt3_chead. */
int dpvh_gze_features(const float *lm, int w, int h, const float *K, const float *ray, const float *R, float *x, float *vis);
int dpvh_gze_features(const float *lm, int w, int h, const float *K, const float *ray, const float *R, float *x, float *vis)
{
    return dpv_gze_features(lm, w, h, K, ray, R, (float(*)[DPV_GZE_NF])x, vis);
}
int dpvh_gze_ray(const float *lm, int w, int h, const float *K, float *ray);
int dpvh_gze_ray(const float *lm, int w, int h, const float *K, float *ray)
{
    return dpv_gze_ray(lm, w, h, K, ray);
}
/* dims: n_layers + 1 values; W, b (and Wm, bm with a gate, else NULL): n_layers pointers each. */
int dpvh_eye_bins(int n_layers, const int *dims, const float *const *W, const float *const *b, const float *const *Wm,
                  const float *const *bm, float gk, float gb, const float *centers, int nb, const float *x_r, const float *x_l,
                  float vis_r, float vis_l, const float *R, float *g);
int dpvh_eye_bins(int n_layers, const int *dims, const float *const *W, const float *const *b, const float *const *Wm,
                  const float *const *bm, float gk, float gb, const float *centers, int nb, const float *x_r, const float *x_l,
                  float vis_r, float vis_l, const float *R, float *g)
{
    dpv_gz_head_t net, me;
    int l;
    if (n_layers < 1 || n_layers > DPV_GZH_MAX_LAYERS) return 0;
    memset(&net, 0, sizeof(net));
    net.n_layers = n_layers;
    net.out_mode = 1;
    for (l = 0; l <= n_layers; ++l) net.dims[l] = dims[l];
    for (l = 0; l < n_layers; ++l) {
        net.W[l] = W[l];
        net.b[l] = b[l];
    }
    me = net;
    if (Wm)
        for (l = 0; l < n_layers; ++l) {
            me.W[l] = Wm[l];
            me.b[l] = bm[l];
        }
    return dpv_gz_eye_fuse_bins(&net, Wm ? &me : NULL, gk, gb, centers, nb, x_r, x_l, vis_r, vis_l, R, g);
}

uint32_t dpvh_check_nets(void);
uint32_t dpvh_check_nets(void)
{
    const uint32_t e = dpv_pipe_check_nets(&H.pipe);
    if (e) dpv_core_set_err(&H.core, DPV_ERR_MODEL);
    return e;
}

void dpvh_start(void);
void dpvh_start(void)
{
    dpv_core_start(&H.core);
}

/* One planar I420 frame (Y w*h, U, V (w/2)*(h/2)), contiguous. */
void dpvh_frame_i420(const uint8_t *buf, int w, int h, uint32_t frame_id, int yuv_fast);
void dpvh_frame_i420(const uint8_t *buf, int w, int h, uint32_t frame_id, int yuv_fast)
{
    dpv_camframe_t f;
    memset(&f, 0, sizeof(f));
    f.img.fmt = MPG_FMT_YUV420;
    f.img.w = w;
    f.img.h = h;
    f.img.p0 = buf;
    f.img.stride0 = w;
    f.img.u = buf + w * h;
    f.img.v = buf + w * h + (w / 2) * (h / 2);
    f.img.stride_uv = w / 2;
    f.img.uv_step = 1;
    f.img.yuv_matrix = DPV_YUV_MATRIX;
    f.img.yuv_fast = yuv_fast;
    f.frame_id = frame_id;
    f.t_cap_us = H.now_us;
    f.t_ms = (uint32_t)(H.now_us / 1000u);
    dpv_core_on_frame(&H.core, &f);
}

int dpvh_poll(void);
int dpvh_poll(void)
{
    return dpv_core_poll(&H.core);
}

void dpvh_rx(const uint8_t *b, int n);
void dpvh_rx(const uint8_t *b, int n)
{
    int i;
    for (i = 0; i < n; ++i) dpv_core_rx_isr(&H.core, b[i], (uint32_t)H.now_us);
}

/* Drain the transmit queue (as the UART DMA would), concatenating the packets. Returns the number of bytes. */
uint32_t dpvh_tx_take(uint8_t *out, uint32_t cap);
uint32_t dpvh_tx_take(uint8_t *out, uint32_t cap)
{
    uint32_t n = 0;
    uint16_t len;
    const uint8_t *p;
    while ((p = dpv_txq_front(&H.core.txq, &len)) != NULL) {
        if (n + len > cap) {
            H.core.txq.in_flight = 0;
            break;
        }
        memcpy(out + n, p, len);
        n += len;
        dpv_txq_pop(&H.core.txq);
    }
    return n;
}

/* Number of packets waiting. */
uint32_t dpvh_tx_count(void);
uint32_t dpvh_tx_count(void)
{
    return dpv_txq_count(&H.core.txq);
}

/* Does any buffer that held picture bytes still contain this byte string? (slots, picture buffers, decoder buffer) */
int dpvh_memory_contains(const uint8_t *needle, int n);
int dpvh_memory_contains(const uint8_t *needle, int n)
{
    const struct {
        const uint8_t *p;
        size_t len;
    } areas[] = {{(const uint8_t *)H.slots, sizeof(H.slots)}, {H.aim, sizeof(H.aim)}, {H.jpeg, sizeof(H.jpeg)}};
    size_t a, i;
    for (a = 0; a < sizeof(areas) / sizeof(areas[0]); ++a)
        for (i = 0; i + (size_t)n <= areas[a].len; ++i)
            if (memcmp(areas[a].p + i, needle, (size_t)n) == 0) return 1;
    return 0;
}

/* State for the tests: fills v[] and returns the number of values. */
int dpvh_state(uint32_t *v, int cap);
int dpvh_state(uint32_t *v, int cap)
{
    const uint32_t s[] = {
        H.core.running,           H.core.control_seen,       H.core.view.rate,        H.core.view.state,
        H.pipe.orient.k,          H.pipe.orient.locked,      H.pipe.tr.has_roi,       H.core.controls,
        H.core.acks,              H.core.frames_processed,   H.core.frames_dropped,   H.core.err_state,
        H.camera_on,              H.camera_run_calls,        H.camera_restarts,       H.releases,
        H.core.view.pictures,     H.core.view.skipped_big,   H.core.view.enc_errors,  (uint32_t)H.core.wdt_feed,
        H.core.dec.stats.packets, H.core.dec.stats.err_crc,  H.core.dec.stats.skipped, H.core.txq.dropped,
        H.core.stall_restarts,    H.pipe.orient.switches,    H.core.view.qtable_used, H.core.view.stops,
        H.pipe.n_det,             H.pipe.n_lmk,              H.pipe.net_errors,       H.core.dec.stats.err_timeout};
    int i, n = (int)(sizeof(s) / sizeof(s[0]));
    for (i = 0; i < n && i < cap; ++i) v[i] = s[i];
    return n;
}

/* Aim mode state (dpv_pipe.h dpv_aim_t) for the tests: fills v[] and returns the number of values. */
int dpvh_aim_state(uint32_t *v, int cap);
int dpvh_aim_state(uint32_t *v, int cap)
{
    const dpv_aim_t *a = &H.pipe.aim;
    const uint32_t s[] = {a->on, a->k, a->try_step, a->alt_phase, (uint32_t)(int32_t)a->roll_q, a->face_ms, a->frames,
                          a->alt_runs, a->roll_switches, a->search_switches, a->locks, a->gw, a->gh,
                          H.pipe.st.aim_frames, H.core.hello.caps, a->probe_runs, a->probe_switches, a->alt_first};
    int i, n = (int)(sizeof(s) / sizeof(s[0]));
    for (i = 0; i < n && i < cap; ++i) v[i] = s[i];
    return n;
}

/* Lens as the pipeline holds it (fx, fy, cx, cy, k1, k2). */
void dpvh_lens(float *o);
void dpvh_lens(float *o)
{
    o[0] = H.pipe.lens_phys.fx;
    o[1] = H.pipe.lens_phys.fy;
    o[2] = H.pipe.lens_phys.cx;
    o[3] = H.pipe.lens_phys.cy;
    o[4] = H.pipe.lens_phys.k[0];
    o[5] = H.pipe.lens_phys.k[1];
}

/* The last landmarks (478 x 3, virtual image normalised) for the tests. */
void dpvh_landmarks(float *o);
void dpvh_landmarks(float *o)
{
    memcpy(o, H.pipe.lm, sizeof(H.pipe.lm));
}

void dpvh_sha256(const uint8_t *d, uint32_t n, uint8_t *out);
void dpvh_sha256(const uint8_t *d, uint32_t n, uint8_t *out)
{
    dpv_sha256(d, n, out);
}

/* ---- gaze stage (track T10) ---- */
/* (Re)initialise the gaze stage after the test wired nets 2 and 3; updates HELLO caps and HEALTH bit 13. Returns present. */
int dpvh_gaze_init(void);
int dpvh_gaze_init(void)
{
    gaze_runner_init(&H.gaze);
    dpv_core_refresh_caps(&H.core);
    return H.gaze.present;
}
/* Rate mode (DPV_GZ_RATE_*) and the 15 fps frame-time budget in us (0 = keep). */
void dpvh_gaze_rate(int mode, uint32_t full_rate_us);
void dpvh_gaze_rate(int mode, uint32_t full_rate_us)
{
    H.gaze.rate_mode = (uint8_t)mode;
    if (full_rate_us) H.gaze.full_rate_us = full_rate_us;
}
/* Gaze stage state: every_frame, runs, skipped, rate_switches, frames, present, the last result's ran/valid/why, n_rest,
 * n_gaze, ew_rest_us, ew_gaze_us (rounded), no_gain_switches, hold_frames, hold_reprobes, skip_max_us. */
int dpvh_gaze_state(uint32_t *v, int cap);
int dpvh_gaze_state(uint32_t *v, int cap)
{
    const gaze_runner_t *g = &H.gaze;
    const gaze_result_t *r = &H.pipe.last_gaze;
    const uint32_t s[] = {g->every_frame, g->runs, g->skipped, g->rate_switches, g->frames, g->present, r->ran, r->valid, r->why,
                          g->n_rest, g->n_gaze, (uint32_t)(g->ew_rest_us + 0.5f), (uint32_t)(g->ew_gaze_us + 0.5f),
                          g->no_gain_switches, g->hold_frames, g->hold_reprobes, g->skip_max_us};
    int i, n = (int)(sizeof(s) / sizeof(s[0]));
    for (i = 0; i < n && i < cap; ++i) v[i] = s[i];
    return n;
}
/* The last frame's gaze intermediates: feat (392), a6 (6), R (9), e3 (3), e (3), g_ray (3). */
void dpvh_gaze_last(float *feat, float *a6, float *R, float *e3, float *e, float *g_ray);
void dpvh_gaze_last(float *feat, float *a6, float *R, float *e3, float *e, float *g_ray)
{
    memcpy(feat, H.gaze.feat, sizeof(H.gaze.feat));
    memcpy(a6, H.gaze.a6, sizeof(H.gaze.a6));
    memcpy(R, H.gaze.R, sizeof(H.gaze.R));
    memcpy(e3, H.gaze.e3, sizeof(H.gaze.e3));
    memcpy(e, H.gaze.e, sizeof(H.gaze.e));
    memcpy(g_ray, H.gaze.g_ray, sizeof(H.gaze.g_ray));
}
/* Run the gaze stage on given landmarks and camera ray (the golden test): returns the stage's return code; out: ran, valid,
 * why; gaze[3]. */
int dpvh_gaze_run(const float *lm, int w, int h, const float *ray, uint32_t *out, float *gaze);
int dpvh_gaze_run(const float *lm, int w, int h, const float *ray, uint32_t *out, float *gaze)
{
    static mpg_measure_t m;
    gaze_result_t r;
    int rc, i;
    memset(&m, 0, sizeof(m));
    if (ray && ray[0] == ray[0]) {
        m.flags = MPG_M_RAY;
        for (i = 0; i < 3; ++i) m.ray[i] = ray[i];
    }
    rc = gaze_runner_run(&H.gaze, lm, w, h, &m, &r);
    out[0] = r.ran;
    out[1] = r.valid;
    out[2] = r.why;
    for (i = 0; i < 3; ++i) gaze[i] = r.gaze_cam[i];
    return rc;
}
/* Rigid mesh fit on every face frame (console 'x fit 0|1'; 0: no fit, so no MPG_M_RESID unless the matrix head fails). */
void dpvh_fit_every(int on);
void dpvh_fit_every(int on)
{
    H.pipe.fit_every = (uint8_t)(on != 0);
}
/* Re-run the gaze stage on the last frame's landmarks and measurement (the pipeline's own inputs, every-frame rate) with the
 * measurement flags in clear removed and head (-1: as set) selected (w x h: the frame's virtual image size), then put the head and rate back: forces a head invalid
 * through the real gaze_runner_run (MPG_M_RESID: no rigid mesh fit -> the eye head's rule C; MPG_M_HEAD_R: no matrix head ->
 * the C head's rule C). out: ran, valid, why, e1_eye_ok; gaze[3]. Returns gaze_runner_run's code, or -1 if the head is refused. */
int dpvh_gaze_rerun(uint32_t clear, int head, int w, int h, uint32_t *out, float *gaze);
int dpvh_gaze_rerun(uint32_t clear, int head, int w, int h, uint32_t *out, float *gaze)
{
    static mpg_measure_t m;
    gaze_result_t r;
    const uint8_t head0 = H.gaze.head_sel, rate0 = H.gaze.rate_mode;
    int rc, i;
    if (head >= 0 && gaze_runner_set_head(&H.gaze, head) != 0) return -1;
    m = H.pipe.meas;
    m.flags &= ~clear;
    H.gaze.rate_mode = DPV_GZ_RATE_EVERY;
    rc = gaze_runner_run(&H.gaze, H.pipe.lm, w, h, &m, &r);   /* w x h: the frame's virtual size */
    H.gaze.rate_mode = rate0;
    (void)gaze_runner_set_head(&H.gaze, head0);
    out[0] = r.ran;
    out[1] = r.valid;
    out[2] = r.why;
#if DPV_GAZE_CHEAD && DPV_GAZE_EYE
    out[3] = H.gaze.e1_eye_ok;
#else
    out[3] = 0;
#endif
    for (i = 0; i < 3; ++i) gaze[i] = r.gaze_cam[i];
    return rc;
}
/* E1's combining step (gaze_e1_combine; 0 and NaNs in builds without both heads). */
void dpvh_e1_combine(const float *c, const float *e, int eye_ok, float *out);
void dpvh_e1_combine(const float *c, const float *e, int eye_ok, float *out)
{
#if DPV_GAZE_CHEAD && DPV_GAZE_EYE
    gaze_e1_combine(c, e, eye_ok, out);
#else
    (void)c;
    (void)e;
    (void)eye_ok;
    out[0] = out[1] = out[2] = 0.0f / 0.0f;   /* NaN */
#endif
}
/* Pure C side (dpv_gaze.h), for the golden vectors. */
int dpvh_gz_features(const float *lm, int w, int h, float *feat);
int dpvh_gz_features(const float *lm, int w, int h, float *feat)
{
    if (!dpv_gz_landmarks_ok(lm, w, h)) return 0;   /* rule a */
    dpv_gz_features(lm, w, h, feat);
    return dpv_gz_inputs_in_range(feat) ? 2 : 1;    /* 2 = rule b holds too */
}
void dpvh_gz_gather(const float *feat, float *head, float *eye);
void dpvh_gz_gather(const float *feat, float *head, float *eye)
{
    dpv_gz_gather(feat, head, eye);
}
void dpvh_gz_quantize16(const float *x, int n, float scale, int32_t zp, int16_t *q);
void dpvh_gz_quantize16(const float *x, int n, float scale, int32_t zp, int16_t *q)
{
    dpv_gz_quantize16(x, n, scale, zp, q);
}
float dpvh_gz_dequant16(int16_t q, float scale, int32_t zp);
float dpvh_gz_dequant16(int16_t q, float scale, int32_t zp)
{
    return dpv_gz_dequant16(q, scale, zp);
}
int dpvh_gz_rot6d(const float *a6, float *R);
int dpvh_gz_rot6d(const float *a6, float *R)
{
    return dpv_gz_rot6d(a6, R);
}
int dpvh_gz_post(const float *R, const float *e3, float *e, float *g);
int dpvh_gz_post(const float *R, const float *e3, float *e, float *g)
{
    return dpv_gz_post(R, e3, e, g);
}
void dpvh_ray_to_cam(const float *g_ray, const float *ray, float *g_cam);
void dpvh_ray_to_cam(const float *g_ray, const float *ray, float *g_cam)
{
    mpg_ray_to_cam(g_ray, ray, g_cam);
}
/* mpgraph's token builder, for the equivalence check against dpv_gz_features. */
int dpvh_mpg_tokens(const float *lm, int w, int h, float *tok);
int dpvh_mpg_tokens(const float *lm, int w, int h, float *tok)
{
    return mpg_gaze_tokens(lm, w, h, tok);
}
/* Token tables (dpv_gaze.c) for the manifest check: 98 landmark indices, then 40 head-token indices. */
void dpvh_gz_tables(int32_t *out);
void dpvh_gz_tables(int32_t *out)
{
    int i;
    for (i = 0; i < DPV_GZ_TOKENS; ++i) out[i] = dpv_gz_token_lm[i];
    for (i = 0; i < DPV_GZ_HEAD_N; ++i) out[DPV_GZ_TOKENS + i] = dpv_gz_head_tokens[i];
}

/* ---- front end and memory plan switches (track T10) ---- */
/* Detector on every frame (1, the default) or the tracker with a det_refresh_ms refresh (0). */
/* MediaPipe's association threshold (mpg_track_opts_t.assoc_iou; 0 = off; the build default DPV_TRACK_ASSOC_IOU = 0.5) */
void dpvh_track_assoc(float iou);
void dpvh_track_assoc(float iou)
{
    H.pipe.tr.opt.assoc_iou = iou;
}
/* Gaze head at run time (F2): 0 = graphs A and B, 1 = the C head (DPV_GAZE_CHEAD builds). Returns 0 if taken. */
int dpvh_gaze_head(int head);
int dpvh_gaze_head(int head)
{
    const int rc = gaze_runner_set_head(&H.gaze, head);
    if (rc == 0) dpv_core_refresh_caps(&H.core);
    return rc;
}
/* Tracker-only mode (F1, mpgraph.h): on, periodic check (ms, 0 = none), conf_presence, conf_frames, jump_size, jump_pos,
 * drift_size; a negative value keeps that option as it is. */
void dpvh_track_only(int on, int redetect_ms, float conf_presence, int conf_frames, float jump_size, float jump_pos,
                     float drift_size);
void dpvh_track_only(int on, int redetect_ms, float conf_presence, int conf_frames, float jump_size, float jump_pos,
                     float drift_size)
{
    mpg_track_opts_t *o = &H.pipe.tr.opt;
    if (on >= 0) o->track_only = on;
    if (redetect_ms >= 0) o->redetect_ms = (uint32_t)redetect_ms;
    if (conf_presence >= 0.0f) o->conf_presence = conf_presence;
    if (conf_frames >= 0) o->conf_frames = conf_frames;
    if (jump_size >= 0.0f) o->jump_size = jump_size;
    if (jump_pos >= 0.0f) o->jump_pos = jump_pos;
    if (drift_size >= 0.0f) o->drift_size = drift_size;
}
/* Tracking ROI rule: mode 0 MediaPipe, 1 detector-equivalent with deq[4] (NULL keeps it). */
void dpvh_track_roi_mode(int mode, const float *deq);
void dpvh_track_roi_mode(int mode, const float *deq)
{
    int i;
    H.pipe.tr.opt.roi_mode = mode;
    if (deq)
        for (i = 0; i < 4; ++i) H.pipe.tr.opt.deq[i] = deq[i];
}
/* The last detection ROI (cx, cy, w, h, rotation; px) and whether there is one. */
int dpvh_track_last_det(float *out);
int dpvh_track_last_det(float *out)
{
    const mpg_roi_t *r = &H.pipe.tr.last_det_roi;
    out[0] = r->cx;
    out[1] = r->cy;
    out[2] = r->w;
    out[3] = r->h;
    out[4] = r->rotation;
    return H.pipe.tr.have_det_roi;
}
/* Tracker-only statistics: n_redet[MPG_REDET_N], n_track_frames, n_det_frames; returns the count written. */
int dpvh_track_stats(uint32_t *v, int cap);
int dpvh_track_stats(uint32_t *v, int cap)
{
    int i, n = 0;
    for (i = 0; i < MPG_REDET_N && n < cap; ++i) v[n++] = H.pipe.tr.n_redet[i];
    if (n < cap) v[n++] = H.pipe.tr.n_track_frames;
    if (n < cap) v[n++] = H.pipe.tr.n_det_frames;
    return n;
}
void dpvh_det_every_frame(int on, uint32_t refresh_ms);
void dpvh_det_every_frame(int on, uint32_t refresh_ms)
{
    H.pipe.tr.opt.det_every_frame = on;
    H.pipe.tr.opt.det_refresh_ms = on ? 0u : refresh_ms;
}
/* 1 = the qat8 plan (own frame buffer: release before the landmark Invoke), 0 = a16w8 (release after it). */
void dpvh_release_before_lmk(int on);
void dpvh_release_before_lmk(int on)
{
    H.pipe.release_before_lmk = (uint8_t)(on != 0);
}
/* Releases seen so far and how many of them came before the landmark Invoke (the test's invoke callback records order). */
/* 1 = every frame release overwrites the landmark model's output tensors (test of the a16w8 read-before-release order). */
void dpvh_release_scribble(int on);
void dpvh_release_scribble(int on)
{
    H.release_scribble = on != 0;
}
uint32_t dpvh_releases(void);
uint32_t dpvh_releases(void)
{
    return (uint32_t)H.releases;
}
/* Per-stage timing window (dpv_pipe.h DPV_ST_*): sum, max, n (DPV_ST_COUNT each), then frames and gaze_ran. which = 0: the
 * window in progress, 1: the window of the last timing LOG. */
int dpvh_stage_stats(int which, uint32_t *v, int cap);
int dpvh_stage_stats(int which, uint32_t *v, int cap)
{
    const dpv_stage_stats_t *s = which ? &H.core.last_timing : &H.pipe.st;
    int i, n = 0;
    for (i = 0; i < DPV_ST_COUNT && n < cap; ++i) v[n++] = s->sum_us[i];
    for (i = 0; i < DPV_ST_COUNT && n < cap; ++i) v[n++] = s->max_us[i];
    for (i = 0; i < DPV_ST_COUNT && n < cap; ++i) v[n++] = s->n[i];
    if (n < cap) v[n++] = s->frames;
    if (n < cap) v[n++] = s->gaze_ran;
    for (i = 0; i < 4 && n < cap; ++i) v[n++] = s->det_runs[i];
    return n;
}
/* Timing LOG line for given stats (the test checks the format and its length). */
int dpvh_timing_line(const uint32_t *sum, const uint32_t *mx, const uint32_t *n, uint32_t frames, uint32_t gaze_ran,
                     uint32_t window_ms, char *buf, int cap);
int dpvh_timing_line(const uint32_t *sum, const uint32_t *mx, const uint32_t *n, uint32_t frames, uint32_t gaze_ran,
                     uint32_t window_ms, char *buf, int cap)
{
    dpv_stage_stats_t s;
    int i;
    memset(&s, 0, sizeof(s));
    for (i = 0; i < DPV_ST_COUNT; ++i) {
        s.sum_us[i] = sum[i];
        s.max_us[i] = mx[i];
        s.n[i] = n[i];
    }
    s.frames = frames;
    s.gaze_ran = gaze_ran;
    return dpv_core_timing_line(&s, window_ms, buf, cap);
}
/* Set the CPU-operator time a gaze net reports for its next invokes (net 2 or 3), as dpv_tflm.cc does on the WE2. */
void dpvh_net_cpu_us(int net, uint32_t us);
void dpvh_net_cpu_us(int net, uint32_t us)
{
    if (net >= 0 && net < 4) s_net_cpu_us[net] = us;
}

/* Orientation search tuning for fast tests. */
void dpvh_orient_times(uint32_t search_ms, uint32_t lock_ms);
void dpvh_orient_times(uint32_t search_ms, uint32_t lock_ms)
{
    H.pipe.orient.search_ms = search_ms;
    H.pipe.orient.lock_ms = lock_ms;
}

/* Orientation behaviours outside the contract (build flags DPV_ORIENT_ROLL_CORRECT / DPV_ORIENT_SEARCH_LOCKED on the WE2). */
void dpvh_orient_flags(int roll_correct, int search_when_locked);
void dpvh_orient_flags(int roll_correct, int search_when_locked)
{
    H.pipe.orient.roll_correct = (uint8_t)(roll_correct != 0);
    H.pipe.orient.search_when_locked = (uint8_t)(search_when_locked != 0);
}

/* dpv_main.c clears this after a boot that follows the stall watchdog's reset. */
void dpvh_set_wdt_reset_allowed(int allowed);
void dpvh_set_wdt_reset_allowed(int allowed)
{
    H.core.wdt_reset_allowed = (uint8_t)(allowed != 0);
}

/* Camera restart result for the stall tests (0 = success). */
void dpvh_set_restart_rc(int rc);
void dpvh_set_restart_rc(int rc)
{
    s_restart_rc = rc;
}

/* A simulated SysTick for dpv_clock.h: wrap counter, VAL and the pending flag, as an interrupt would see them. The
 * optional "wrap_at_read" makes the counter wrap between the reader's first pending read and its VAL read. */
static struct {
    uint32_t loops, val, pending, reads, wrap_at_read;
} S;
static uint32_t sim_loops(void)
{
    return S.loops;
}
static uint32_t sim_pending(void)
{
    S.reads++;
    if (S.wrap_at_read && S.reads == S.wrap_at_read) {   /* the counter reloads right after this read */
        S.pending = 1;
        S.val = 0xFFFFFFu - 5u;
        return 0;
    }
    return S.pending;
}
static uint32_t sim_val(void)
{
    return S.val;
}
uint64_t dpvh_clock_cycles(uint32_t loops, uint32_t val, uint32_t pending, uint32_t wrap_at_read);
uint64_t dpvh_clock_cycles(uint32_t loops, uint32_t val, uint32_t pending, uint32_t wrap_at_read)
{
    static const dpv_clock_src_t src = {sim_loops, sim_val, sim_pending};
    S.loops = loops;
    S.val = val;
    S.pending = pending;
    S.reads = 0;
    S.wrap_at_read = wrap_at_read;
    return dpv_clock_cycles(&src);
}

/* The core and pipeline settings that the tests compare against. */
uint32_t dpvh_const(int which);
uint32_t dpvh_const(int which)
{
    switch (which) {
    case 0: return DPV_TXQ_SLOTS;
    case 1: return DPV_AIM_SIDE;
    case 2: return DPV_AIM_SIDE;
    case 3: return DPV_SRAM_TOTAL_BYTES;
    case 4: return DPV_SRAM_REGION_BYTES;
    case 5: return DPV_ARENA_BYTES;
    case 6: return DPV_ARENA_SHARED_LIMIT;
    case 7: return (uint32_t)(DPV_ORIENT_ROLL_CORRECT * 2 + DPV_ORIENT_SEARCH_LOCKED);
    case 8: return DPV_DET_EVERY_FRAME;
    case 9: return DPV_GAZE_FULL_RATE_US;
    case 10: return DPV_FRAME_IN_ARENA;
    case 11: return DPV_PERSIST_DET_BYTES;
    case 12: return DPV_PERSIST_LMK_BYTES;
    case 13: return DPV_PERSIST_GAZE_A_BYTES;
    case 14: return DPV_PERSIST_GAZE_B_BYTES;
    case 15: return DPV_TIMING_LOG_MS;
    case 16: return DPV_LOG_MAX_CHARS;
    default: return 0;
    }
}

/* Track T11: face window and acquisition (dpv_acq.h). Enable or disable (0 = track T10's full-frame detector only). */
void dpvh_acq_enable(int on);
void dpvh_acq_enable(int on)
{
    H.pipe.acq.enabled = (uint8_t)(on != 0);
}

/* Acquisition state for the tests: detector runs per window kind (full, face, tile, last), tile_i, have_last, have_full,
 * tracker has_roi, and the window sides of DPV_ACQ_* as integers. Returns the number of values. */
int dpvh_acq_state(uint32_t *v, int cap);
int dpvh_acq_state(uint32_t *v, int cap)
{
    const uint32_t s[] = {H.pipe.acq.runs[0], H.pipe.acq.runs[1], H.pipe.acq.runs[2], H.pipe.acq.runs[3], H.pipe.acq.tile_i,
                          H.pipe.acq.have_last, H.pipe.acq.have_full, H.pipe.tr.has_roi, (uint32_t)H.pipe.acq.n_tiles};
    int i, n = (int)(sizeof(s) / sizeof(s[0]));
    for (i = 0; i < n && i < cap; ++i) v[i] = s[i];
    return n;
}

/* The tracked ROI (cx, cy, w, h, rotation) and the acquisition window list (cx, cy, side per tile; up to cap tiles) for
 * the given virtual size. */
int dpvh_acq_tiles(int vw, int vh, float *out, int cap);
int dpvh_acq_tiles(int vw, int vh, float *out, int cap)
{
    dpv_acq_t a;
    mpg_roi_t w;
    int i, n;
    dpv_acq_init(&a, 1);
    dpv_acq_next(&a, vw, vh, 0u, &w);   /* builds the list */
    n = a.n_tiles;
    for (i = 0; i < n && i < cap; ++i) {
        out[3 * i] = a.tiles[i].cx;
        out[3 * i + 1] = a.tiles[i].cy;
        out[3 * i + 2] = a.tiles[i].w;
    }
    return n;
}

/* The face window for a ROI: returns 1 and writes (cx, cy, side), or 0 (full frame). */
int dpvh_acq_face_window(const float *roi, int vw, int vh, float *out);
int dpvh_acq_face_window(const float *roi, int vw, int vh, float *out)
{
    mpg_roi_t r, w;
    r.cx = roi[0];
    r.cy = roi[1];
    r.w = roi[2];
    r.h = roi[3];
    r.rotation = roi[4];
    dpv_acq_t a;
    dpv_acq_init(&a, 1);
    if (!dpv_acq_face_window(&a, &r, vw, vh, &w)) return 0;
    out[0] = w.cx;
    out[1] = w.cy;
    out[2] = w.w;
    return 1;
}

void dpvh_roi(float *o);
void dpvh_roi(float *o)
{
    o[0] = H.pipe.tr.roi.cx;
    o[1] = H.pipe.tr.roi.cy;
    o[2] = H.pipe.tr.roi.w;
    o[3] = H.pipe.tr.roi.h;
    o[4] = H.pipe.tr.roi.rotation;
}

/* per-stage CRCs of the last frame (dpv_stagedbg.h): on = 1 records from the next frame on */
void dpvh_sd_on(int on);
void dpvh_sd_on(int on)
{
    g_dpv_sd.on = (uint8_t)on;
}
int dpvh_sd_get(uint32_t *crc, uint32_t *bytes, uint32_t *calls);
int dpvh_sd_get(uint32_t *crc, uint32_t *bytes, uint32_t *calls)
{
    int i;
    for (i = 0; i < DPV_SD_N; ++i) {
        crc[i] = g_dpv_sd.crc[i];
        bytes[i] = g_dpv_sd.bytes[i];
        calls[i] = g_dpv_sd.calls[i];
    }
    return DPV_SD_N;
}

/* ---- scene-motion level on its own (dpv_motion.h; tests/test_we2_motion.py, tools/we2/motion_eval.py) ---- */
static dpv_motion_t s_mot;
void dpvh_mot_reset(void);
void dpvh_mot_reset(void)
{
    dpv_motion_init(&s_mot);
}
void dpvh_mot_invalidate(void);
void dpvh_mot_invalidate(void)
{
    dpv_motion_invalidate(&s_mot);
}
/* tunables: 14 integers (motion_eval.py INT_KEYS order: ..., hold_ms, cell_min, need_box), then 3 floats (head_hw, head_top,
 * body_hw) */
void dpvh_mot_params(const int32_t *iv, const float *fv);
void dpvh_mot_params(const int32_t *iv, const float *fv)
{
    dpv_motion_prm_t *q = &s_mot.prm;
    q->thr_mul_q4 = iv[0];
    q->thr_add = iv[1];
    q->thr_min = iv[2];
    q->thr_max = iv[3];
    q->act_pct = iv[4];
    q->l1 = iv[5];
    q->l2 = iv[6];
    q->l3 = iv[7];
    q->min_cells = iv[8];
    q->row_min = iv[9];
    q->max_gap_ms = iv[10];
    q->hold_ms = iv[11];
    q->cell_min = iv[12];
    q->need_box = iv[13];
    q->head_hw = fv[0];
    q->head_top = fv[1];
    q->body_hw = fv[2];
}
void dpvh_mot_get_params(int32_t *iv, float *fv);
void dpvh_mot_get_params(int32_t *iv, float *fv)
{
    const dpv_motion_prm_t *q = &s_mot.prm;
    const int32_t a[14] = {q->thr_mul_q4, q->thr_add, q->thr_min, q->thr_max, q->act_pct, q->l1, q->l2, q->l3, q->min_cells,
                           q->row_min, q->max_gap_ms, q->hold_ms, q->cell_min, q->need_box};
    memcpy(iv, a, sizeof(a));
    fv[0] = q->head_hw;
    fv[1] = q->head_top;
    fv[2] = q->body_hw;
}
static mpg_image_t mot_img(const uint8_t *p, int fmt, int w, int h, int stride, int k)
{
    mpg_image_t img;
    memset(&img, 0, sizeof(img));
    img.fmt = fmt;
    img.w = w;
    img.h = h;
    img.p0 = p;
    img.stride0 = stride;
    img.orient_k = k;
    return img;
}
/* One frame (physical buffer p: fmt MPG_FMT_*, stride bytes per row; quarter-turn k; roi = cx, cy, w, h, rotation in virtual
 * pixels or NULL). Writes the luma (dpv_motion_sample's float) and diag = flags, level, ok, active, unmasked, noise, thr,
 * masked low 32 bits, masked high 32 bits, active cells low, high. Returns the flags. */
int dpvh_mot_frame(const uint8_t *p, int fmt, int w, int h, int stride, int k, const float *roi, uint32_t t_ms, float *luma,
                   uint32_t *diag);
int dpvh_mot_frame(const uint8_t *p, int fmt, int w, int h, int stride, int k, const float *roi, uint32_t t_ms, float *luma,
                   uint32_t *diag)
{
    const mpg_image_t img = mot_img(p, fmt, w, h, stride, k);
    mpg_roi_t r;
    uint16_t fl;
    if (roi) {
        r.cx = roi[0];
        r.cy = roi[1];
        r.w = roi[2];
        r.h = roi[3];
        r.rotation = roi[4];
    }
    *luma = dpv_motion_sample(&s_mot, &img, roi ? &r : NULL, t_ms);
    fl = dpv_motion_analyse(&s_mot);
    diag[0] = fl;
    diag[1] = s_mot.level;
    diag[2] = s_mot.ok;
    diag[3] = s_mot.active;
    diag[4] = s_mot.unmasked;
    diag[5] = s_mot.noise;
    diag[6] = s_mot.thr;
    diag[7] = (uint32_t)s_mot.masked;
    diag[8] = (uint32_t)(s_mot.masked >> 32);
    diag[9] = (uint32_t)s_mot.act;
    diag[10] = (uint32_t)(s_mot.act >> 32);
    return fl;
}
/* mpg_luma_mean of the whole virtual frame, step 8 (the scene_luma reference) */
float dpvh_luma_ref(const uint8_t *p, int fmt, int w, int h, int stride, int k);
float dpvh_luma_ref(const uint8_t *p, int fmt, int w, int h, int stride, int k)
{
    const mpg_image_t img = mot_img(p, fmt, w, h, stride, k);
    int vw, vh;
    mpg_image_virtual_size(&img, &vw, &vh);
    return mpg_luma_mean(&img, 0.0f, 0.0f, (float)vw, (float)vh, 8);
}
/* the pipeline's own motion state: level, ok, active, unmasked, noise, thr, n_ok, n_l1, n_l2, n_l3 */
int dpvh_pipe_mot(uint32_t *v, int cap);
int dpvh_pipe_mot(uint32_t *v, int cap)
{
    const dpv_motion_t *m = &H.pipe.mot;
    const uint32_t s[] = {m->level, m->ok, m->active, m->unmasked, m->noise, m->thr, m->n_ok, m->n_l1, m->n_l2, m->n_l3};
    int i, n = (int)(sizeof(s) / sizeof(s[0]));
    for (i = 0; i < n && i < cap; ++i) v[i] = s[i];
    return n;
}

/* ---- face clipping gate (dpv_clip.h) ---- */
/* The pipeline's gate: on (0/1), head gate (0/1); a negative value keeps that switch. */
void dpvh_clip_cfg(int on, int head);
void dpvh_clip_cfg(int on, int head)
{
    if (on >= 0) H.pipe.clip_on = (uint8_t)(on != 0);
    if (head >= 0) H.pipe.clip_head = (uint8_t)(head != 0);
}
static int clip_state(const dpv_clip_t *k, const dpv_clip_res_t *r, uint8_t eye_skipped, uint32_t *v, int cap)
{
    const uint32_t s[] = {k->frames, k->n_gaze, k->n_head, k->n_lid, k->n_shrink, k->n_iris, k->resets, k->gaze_on, k->head_on,
                          k->lid_on, k->shrink_on, k->hold_n, r->gaze, r->head, r->lid, r->iris, r->why, eye_skipped};
    int i, n = (int)(sizeof(s) / sizeof(s[0]));
    for (i = 0; i < n && i < cap; ++i) v[i] = s[i];
    return n;
}
/* The pipeline's gate state (tests/we2app_lib.py CLIP_STATE) and the last frame's overhangs, size and the held size. */
int dpvh_clip_state(uint32_t *v, int cap, float *f);
int dpvh_clip_state(uint32_t *v, int cap, float *f)
{
    int i;
    if (f) {
        for (i = 0; i < 4; ++i) f[i] = H.pipe.clip_last.o[i];
        f[4] = H.pipe.clip_last.size;
        f[5] = H.pipe.clip.held;
    }
    return clip_state(&H.pipe.clip, &H.pipe.clip_last, H.pipe.clip_eye_skipped, v, cap);
}
/* A standalone gate for the unit tests: init (cfg NULL = the dpv_config.h cut-offs; else gaze[4], head[4], lid[4], hyst,
 * shrink, shrink_exit, shrink_edge, hold_ovh, hold_ew, hold_min), reset, one step on a box or on landmarks, its state. */
static dpv_clip_t s_clipu;
static dpv_clip_res_t s_clipu_r;
void dpvh_clipu_init(const float *cfg);
void dpvh_clipu_init(const float *cfg)
{
    dpv_clip_cfg_t c;
    int i;
    dpv_clip_default_cfg(&c);
    if (cfg) {
        for (i = 0; i < 4; ++i) {
            c.gaze[i] = cfg[i];
            c.head[i] = cfg[4 + i];
            c.lid[i] = cfg[8 + i];
        }
        c.hyst = cfg[12];
        c.shrink = cfg[13];
        c.shrink_exit = cfg[14];
        c.shrink_edge = cfg[15];
        c.hold_ovh = cfg[16];
        c.hold_ew = cfg[17];
        c.hold_min = (uint8_t)cfg[18];
    }
    dpv_clip_init(&s_clipu, &c);
    memset(&s_clipu_r, 0, sizeof(s_clipu_r));
}
void dpvh_clipu_cfg(float *cfg);
void dpvh_clipu_cfg(float *cfg)
{
    dpv_clip_cfg_t c;
    int i;
    dpv_clip_default_cfg(&c);
    for (i = 0; i < 4; ++i) {
        cfg[i] = c.gaze[i];
        cfg[4 + i] = c.head[i];
        cfg[8 + i] = c.lid[i];
    }
    cfg[12] = c.hyst;
    cfg[13] = c.shrink;
    cfg[14] = c.shrink_exit;
    cfg[15] = c.shrink_edge;
    cfg[16] = c.hold_ovh;
    cfg[17] = c.hold_ew;
    cfg[18] = (float)c.hold_min;
}
void dpvh_clipu_reset(void);
void dpvh_clipu_reset(void)
{
    dpv_clip_reset(&s_clipu);
}
int dpvh_clipu_step(const float *box, int iris, uint32_t *v, int cap, float *f);
int dpvh_clipu_step(const float *box, int iris, uint32_t *v, int cap, float *f)
{
    int i;
    dpv_clip_step(&s_clipu, box, (uint8_t)iris, &s_clipu_r);
    for (i = 0; i < 4; ++i) f[i] = s_clipu_r.o[i];
    f[4] = s_clipu_r.size;
    f[5] = s_clipu.held;
    return clip_state(&s_clipu, &s_clipu_r, 0, v, cap);
}
int dpvh_clipu_frame(const float *lm, uint32_t *v, int cap, float *f);
int dpvh_clipu_frame(const float *lm, uint32_t *v, int cap, float *f)
{
    int i;
    dpv_clip_frame(&s_clipu, lm, &s_clipu_r);
    for (i = 0; i < 4; ++i) f[i] = s_clipu_r.o[i];
    f[4] = s_clipu_r.size;
    f[5] = s_clipu.held;
    return clip_state(&s_clipu, &s_clipu_r, 0, v, cap);
}
int dpvh_clip_box(const float *lm, int n, float *box);
int dpvh_clip_box(const float *lm, int n, float *box)
{
    return dpv_clip_box(lm, n, box);
}
void dpvh_clip_overhang(const float *box, float *o);
void dpvh_clip_overhang(const float *box, float *o)
{
    dpv_clip_overhang(box, o);
}
int dpvh_clip_iris_out(const float *lm);
int dpvh_clip_iris_out(const float *lm)
{
    return dpv_clip_iris_out(lm);
}
