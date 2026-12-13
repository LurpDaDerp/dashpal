/* dashpal_vision core: see dpv_core.h. */
#if ((defined(DPV_TWIN_CAM) && DPV_TWIN_CAM) || (defined(DPV_CONSOLE) && DPV_CONSOLE)) && defined(__arm__)
#pragma GCC optimize("Os")   /* console and camera twins only: ITCM room (dpv_main.c, top); no per-frame arithmetic here */
#endif
#include "dpv_core.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "dpv_config.h"

static uint64_t now_us(const dpv_core_t *c)
{
    return c->plat.now_us ? c->plat.now_us(c->plat.ctx) : 0u;
}

uint32_t dpv_core_ms(const dpv_core_t *c)
{
    return (uint32_t)(now_us(c) / 1000u);
}

static void lock(dpv_core_t *c)
{
    if (c->plat.lock) c->plat.lock(c->plat.ctx);
}

static void unlock(dpv_core_t *c)
{
    if (c->plat.unlock) c->plat.unlock(c->plat.ctx);
}

static void console(dpv_core_t *c, const char *s)
{
    if (c->plat.console) c->plat.console(c->plat.ctx, s);
}

/* ------------------------------------------------------------------------------------------------ packet helpers */
static uint8_t *pkt_begin(dpv_core_t *c)
{
    uint8_t *p = dpv_txq_begin(&c->txq);
    if (!p) c->err_events |= DPV_ERR_TX_FULL;
    return p;
}

static void pkt_commit(dpv_core_t *c, size_t len, uint8_t type)
{
    if (len == 0) return;   /* encoder refused: slot stays free */
    dpv_txq_commit(&c->txq, (uint16_t)len, type);
    c->txq.seq++;
    if (c->plat.tx_kick) c->plat.tx_kick(c->plat.ctx);
}

static void send_hello(dpv_core_t *c)
{
    uint8_t *p = pkt_begin(c);
    if (p) pkt_commit(c, dp_hello_encode(p, DPV_TXQ_SLOT_BYTES, c->txq.seq, &c->hello), DP_T_HELLO);
}

static void send_ack(dpv_core_t *c, uint8_t seq, uint8_t status)
{
    dp_ack_t a;
    uint8_t *p = pkt_begin(c);
    a.ack_seq = seq;
    a.status = status;
    if (p) {
        pkt_commit(c, dp_ack_encode(p, DPV_TXQ_SLOT_BYTES, c->txq.seq, &a), DP_T_ACK);
        c->acks++;
    }
}

void dpv_core_log(dpv_core_t *c, const char *text)
{
    const uint32_t t = dpv_core_ms(c);
    size_t n = strlen(text);
    console(c, text);
    if (n > DPV_LOG_MAX_CHARS) n = DPV_LOG_MAX_CHARS;
    if (c->t_last_log_ms != 0u && (uint32_t)(t - c->t_last_log_ms) < DPV_LOG_MIN_INTERVAL_MS) {
        c->logs_dropped++;
        return;
    }
    {
        dp_log_t m;
        uint8_t *p = pkt_begin(c);
        if (!p) return;
        m.len = (uint16_t)n;
        m.text = text;
        pkt_commit(c, dp_log_encode(p, DPV_TXQ_SLOT_BYTES, c->txq.seq, &m), DP_T_LOG);
        c->t_last_log_ms = t ? t : 1u;
    }
}

/* ------------------------------------------------------------------------------------------------ init */
void dpv_core_init(dpv_core_t *c, const dpv_platform_t *plat, const dpv_core_mem_t *mem, dpv_pipe_t *pipe,
                   const uint8_t hash_det[8], const uint8_t hash_lm[8], const uint8_t hash_gaze[8])
{
    uint32_t t;
    memset(c, 0, sizeof(*c));
    c->plat = *plat;
    c->pipe = pipe;
    dpv_txq_init(&c->txq, mem->tx_slots, DPV_TXQ_SLOTS);
    dpv_rxring_init(&c->rx, mem->rx_buf, DPV_RX_RING_BYTES);
    dp_rx_init(&c->dec);
    dpv_view_init(&c->view, mem->aim_src, mem->jpeg);
    c->view.wiped = plat->dma_wiped;
    c->view.wiped_ctx = plat->ctx;
    c->hello.fw_major = DPV_FW_MAJOR;
    c->hello.fw_minor = DPV_FW_MINOR;
    c->hello.fw_patch = DPV_FW_PATCH;
    c->hello.link_ver = DP_LINK_VERSION;
    memcpy(c->hello.hash_det, hash_det, DP_HASH_LEN);
    memcpy(c->hello.hash_lm, hash_lm, DP_HASH_LEN);
    memcpy(c->hello.hash_gaze, hash_gaze, DP_HASH_LEN);
    c->hello.img_w = DPV_CAM_W;
    c->hello.img_h = DPV_CAM_H;
    c->hello.caps = DP_CAP_ORIENT | DP_CAP_LENS | (DPV_MOT_DISABLE ? 0u : DP_CAP_MOTION) | (plat->jpeg_encode ? DP_CAP_VIEW | DP_CAP_AIM_FAST : 0u);
    c->running = 1;   /* the pipeline runs from boot; PAUSE stops it (T6.md) */
    t = dpv_core_ms(c);
    c->t_boot_ms = t;
    c->t_next_hello_ms = t;
    c->t_next_health_ms = t + DPV_HEALTH_PERIOD_MS;
    c->t_win_ms = t;
    c->t_last_frame_ms = t;
    c->t_last_restart_ms = t;
    c->wdt_feed = 1;
    c->wdt_reset_allowed = 1;
    c->t_next_timing_ms = t + DPV_TIMING_LOG_MS;
    if (pipe) pipe->release_frame = NULL;   /* set by dpv_core_start (needs the core pointer) */
    dpv_core_refresh_caps(c);
}

void dpv_core_refresh_caps(dpv_core_t *c)
{
    const int gaze = c->pipe && c->pipe->gaze && c->pipe->gaze->present;
    c->hello.caps = (uint8_t)((c->hello.caps & ~DP_CAP_GAZE) | (gaze ? DP_CAP_GAZE : 0u));
    if (gaze) c->err_state &= ~DPV_ERR_GAZE_OFF;
    else c->err_state |= DPV_ERR_GAZE_OFF;
}

static void core_release_frame(void *ctx);

void dpv_core_start(dpv_core_t *c)
{
    if (c->pipe) {
        c->pipe->release_frame = core_release_frame;
        c->pipe->ctx = c;
    }
    send_hello(c);
    c->t_next_hello_ms = dpv_core_ms(c) + DPV_HELLO_PERIOD_MS;
}

void dpv_core_set_err(dpv_core_t *c, uint32_t bits)
{
    c->err_state |= bits;
}

void dpv_core_clear_err(dpv_core_t *c, uint32_t bits)
{
    c->err_state &= ~bits;
}

void dpv_core_event(dpv_core_t *c, uint32_t bits)
{
    c->err_events |= bits;
}

void dpv_core_frame_dropped(dpv_core_t *c)
{
    c->frames_dropped++;
}

/* ------------------------------------------------------------------------------------------------ frames and VIEW */
/* Called by the pipeline when it is done with the camera buffer: encode the aiming picture (on the WE2 the hardware JPEG
 * path borrows the datapath, so this must happen before the next capture starts), then let the platform restart capture. */
static void core_release_frame(void *ctx)
{
    dpv_core_t *c = (dpv_core_t *)ctx;
    if (c->view.state == DPV_VIEW_CAPTURED) {
        const uint32_t errs = c->view.enc_errors;
        const uint32_t t0 = (uint32_t)now_us(c);
        dpv_view_encode(&c->view, c->plat.jpeg_encode, c->plat.ctx);
        if (c->pipe) dpv_stage_add(&c->pipe->st, DPV_ST_JPEG, (uint32_t)now_us(c) - t0);
        if (c->view.enc_errors != errs) c->err_events |= DPV_ERR_JPEG;
    }
    if (c->plat.release_frame) c->plat.release_frame(c->plat.ctx);
}

static void send_view(dpv_core_t *c)
{
    dpv_view_t *v = &c->view;
    const uint8_t n = dp_view_nchunks(v->jpeg_len);
    uint8_t i;
    if (n == 0 || DPV_TXQ_SLOTS - 1u - dpv_txq_count(&c->txq) < n) {   /* never send half a picture */
        v->skipped_big++;
        c->err_events |= DPV_ERR_TX_FULL;
#if DPV_TIM_AGE
        if (c->pipe) c->pipe->st.view_skips++;
#endif
        dpv_view_sent(v);
        v->pictures--;   /* not sent */
        return;
    }
    for (i = 0; i < n; ++i) {
        uint8_t *p = pkt_begin(c);
        if (!p) break;
        pkt_commit(c, dp_view_encode_chunk(p, DPV_TXQ_SLOT_BYTES, c->txq.seq, v->pic_id, v->frame_id, v->jpeg, v->jpeg_len, i),
                   DP_T_VIEW);
    }
#if DPV_TIM_AGE
    if (c->pipe) {
        c->pipe->st.view_pics++;
        c->pipe->st.view_bytes += v->jpeg_len;
    }
#endif
    dpv_view_sent(v);
}

void dpv_core_on_frame(dpv_core_t *c, dpv_camframe_t *f)
{
    dp_frame_t fr;
    int skip;
    const uint32_t t = dpv_core_ms(c);
    const uint32_t t_in_us = (uint32_t)now_us(c);
    uint32_t t_tx;
    uint8_t *p;
    c->t_last_frame_ms = t;
    c->stall_restarts = 0;
    c->wdt_feed = 1;
    c->err_state &= ~DPV_ERR_CAM_INIT;   /* a frame arrived: the camera works */
    if (!c->running || !c->pipe) {
        if (c->pipe && c->pipe->release_frame) c->pipe->release_frame(c->pipe->ctx);
        c->frames_dropped++;
        return;
    }
    /* capture wait: from the end of the previous frame's processing to this frame (the main loop idled for the camera) */
    if (c->have_frame_end) {
        const uint32_t w = t_in_us - c->t_frame_end_us;
        if (w < 2000000u) dpv_stage_add(&c->pipe->st, DPV_ST_WAIT, w);
    }
    if (!c->wdt_reset_allowed && (uint32_t)(t - c->t_boot_ms) >= DPV_WDT_REARM_MS) c->wdt_reset_allowed = 1;
    if (c->view.rate) {   /* aim mode while VIEW runs (dpv_pipe.h): detector only, DP_FF_AIM */
        if (dpv_pipe_aim_frame(c->pipe, f, &c->view, &fr) != 0) c->err_events |= DPV_ERR_NPU_INVOKE;
    } else if (dpv_pipe_frame(c->pipe, f, NULL, &fr) != 0) {
        c->err_events |= DPV_ERR_NPU_INVOKE;
    }
#if DPV_CONSOLE
    c->last_pic_len = 0;
#endif
#if DPV_CONSOLE
    c->last_fr = fr;
#endif
    c->frames_processed++;
    c->win_frames++;
    if (c->pipe->fe_invoke_failed) {
        /* a failed detector or landmark Invoke is not a frame without a face: no FRAME (the XIAO's engine must not take it
         * for an absent driver; its stall rule takes over), and after DPV_NPU_FAULT_FRAMES in a row a state bit */
        if (c->fe_fail_run < 0xFFFFFFFFu) c->fe_fail_run++;
        if (c->fe_fail_run >= DPV_NPU_FAULT_FRAMES) c->err_state |= DPV_ERR_NPU_FAULT;
        if (c->view.state == DPV_VIEW_READY) dpv_view_sent(&c->view);   /* its AIM record would be missing */
        c->t_frame_end_us = (uint32_t)now_us(c);
        c->have_frame_end = 1;
        return;
    }
    c->fe_fail_run = 0;
    c->err_state &= ~DPV_ERR_NPU_FAULT;
    /* an aim-mode probe frame (dpv_pipe.h) whose detector ran at another quarter-turn and found nothing to switch to has no
     * face to report at k: no FRAME (the AIM would flicker to "no face") and no picture */
    skip = c->view.rate && c->pipe->aim.skip;
    t_tx = (uint32_t)now_us(c);
#if DPV_TIM_AGE
    if (f->t_cap_us) {   /* frame age when its FRAME is queued: capture (frame-end interrupt) to now */
        const uint64_t age = now_us(c) - f->t_cap_us;
        if (age < 2000000u) {
            c->pipe->st.age_sum_us += (uint32_t)age;
            c->pipe->st.age_n++;
            if ((uint32_t)age > c->pipe->st.age_max_us) c->pipe->st.age_max_us = (uint32_t)age;
        }
    }
#endif
    p = skip ? NULL : pkt_begin(c);
    if (p) pkt_commit(c, dp_frame_encode(p, DPV_TXQ_SLOT_BYTES, c->txq.seq, &fr), DP_T_FRAME);
    if (!skip && c->view.state == DPV_VIEW_READY && c->view.frame_id == fr.frame_id && c->view.k == fr.orient_k) {
#if DPV_CONSOLE
        c->last_pic_len = c->view.jpeg_len;
#endif
        send_view(c);
    } else if (c->view.state == DPV_VIEW_READY) {
        /* a picture of another quarter-turn (the aim search or probe switched k on this frame), of a probe frame (no FRAME)
         * or a stale one: not sent */
        dpv_view_sent(&c->view);
        c->view.pictures--;
    }
    c->t_frame_end_us = (uint32_t)now_us(c);
    c->have_frame_end = 1;
    dpv_stage_add(&c->pipe->st, DPV_ST_TX, c->t_frame_end_us - t_tx);
}

/* ------------------------------------------------------------------------------------------------ timing LOG */
/* mean of a stage over the frames it ran in, in 0.1 ms */
static uint32_t mean_x10(const dpv_stage_stats_t *s, int k)
{
    return s->n[k] ? (s->sum_us[k] / s->n[k] + 50u) / 100u : 0u;
}

int dpv_core_timing_line(const dpv_stage_stats_t *s, uint32_t window_ms, char *buf, int cap)
{
    static const char *const name[DPV_ST_COUNT] = {"wait", "det", "crop", "lmk", "meas", "gA", "mm", "gB", "tx", "jpg",
                                                        "per"};
    int n, k;
    const uint32_t fps_x10 = window_ms ? (s->frames * 10000u + window_ms / 2u) / window_ms : 0u;
    n = snprintf(buf, (size_t)cap, "tim n=%lu fps=%lu.%lu", (unsigned long)s->frames, (unsigned long)(fps_x10 / 10u),
                 (unsigned long)(fps_x10 % 10u));
    for (k = 0; k < DPV_ST_COUNT && n > 0 && n < cap; ++k) {
        const uint32_t m = mean_x10(s, k);
        n += snprintf(buf + n, (size_t)(cap - n), " %s=%lu.%lu", name[k], (unsigned long)(m / 10u), (unsigned long)(m % 10u));
    }
    if (n > 0 && n < cap) {
        const uint32_t mx = (s->max_us[DPV_ST_PERIOD] + 50u) / 100u;
        n += snprintf(buf + n, (size_t)(cap - n), " pmax=%lu.%lu gz=%lu", (unsigned long)(mx / 10u), (unsigned long)(mx % 10u),
                      (unsigned long)s->gaze_ran);
    }
    if (n > 0 && n < cap)   /* detector Invokes: full frame / face window / acquisition windows (track T11) */
        n += snprintf(buf + n, (size_t)(cap - n), " dw=%lu/%lu/%lu", (unsigned long)s->det_runs[0], (unsigned long)s->det_runs[1],
                      (unsigned long)(s->det_runs[2] + s->det_runs[3]));
    if (n > 0 && n < cap && s->aim_frames)   /* frames of the window processed in aim mode (VIEW running) */
        n += snprintf(buf + n, (size_t)(cap - n), " aim=%lu", (unsigned long)s->aim_frames);
#if DPV_TIM_AGE
    if (n > 0 && n < cap) {   /* track L item 5: frame age at send (mean/max ms) and frames the gaze rate skipped */
        const uint32_t am = s->age_n ? (s->age_sum_us / s->age_n + 500u) / 1000u : 0u;
        n += snprintf(buf + n, (size_t)(cap - n), " age=%lu/%lu sk=%lu", (unsigned long)am,
                      (unsigned long)((s->age_max_us + 500u) / 1000u), (unsigned long)s->gaze_skipped);
    }
    if (n > 0 && n < cap && (s->view_pics || s->view_skips || s->view_caps))   /* aiming pictures (UART time = bytes x 10.85 us) */
        n += snprintf(buf + n, (size_t)(cap - n), " vp=%lu/%lu/%lu/%lu", (unsigned long)s->view_pics,
                      (unsigned long)(s->view_pics ? s->view_bytes / s->view_pics : 0u), (unsigned long)s->view_skips,
                      (unsigned long)(s->view_caps ? s->view_cap_us / s->view_caps : 0u));
#endif
    return n < cap ? n : cap - 1;
}

static void send_timing(dpv_core_t *c, uint32_t t)
{
    char line[DPV_LOG_MAX_CHARS + 32];
    if (!c->pipe) return;
    dpv_core_timing_line(&c->pipe->st, DPV_TIMING_LOG_MS, line, (int)sizeof(line));
    c->last_timing = c->pipe->st;
    memset(&c->pipe->st, 0, sizeof(c->pipe->st));
    c->t_last_log_ms = 0;   /* the timing line is never dropped by the LOG rate limit */
    dpv_core_log(c, line);
    if (DPV_CLIP_GATE && (c->last_timing.clip_gaze || c->last_timing.clip_lid || c->last_timing.clip_head || c->last_timing.clip_eye)) {
        /* face clipping gate (dpv_clip.h) over the same window, only when it gated something: face frames with gaze, lids
         * and head pose past their cut-offs (head cleared only with the head gate on), frames without the eye network; the
         * shrink and iris rules' frames and the gate's switches since boot */
        const dpv_clip_t *k = &c->pipe->clip;
        snprintf(line, sizeof(line), "clip g=%lu l=%lu h=%lu e=%lu shrink=%lu iris=%lu hg=%u on=%u",
                 (unsigned long)c->last_timing.clip_gaze, (unsigned long)c->last_timing.clip_lid,
                 (unsigned long)c->last_timing.clip_head, (unsigned long)c->last_timing.clip_eye, (unsigned long)k->n_shrink,
                 (unsigned long)k->n_iris, (unsigned)c->pipe->clip_head, (unsigned)c->pipe->clip_on);
        c->t_last_log_ms = 0;
        dpv_core_log(c, line);
    }
#if !DPV_MOT_DISABLE
    {   /* scene motion over the same window: frames with a valid level, of them at level >= 1 / 2 / 3; the last frame's
         * active cells, counted cells, noise quartile and threshold (counters only: nothing per frame) */
        dpv_motion_t *m = &c->pipe->mot;
        snprintf(line, sizeof(line), "mot ok=%lu l1=%lu l2=%lu l3=%lu act=%u cells=%u noise=%u thr=%u",
                 (unsigned long)m->n_ok, (unsigned long)m->n_l1, (unsigned long)m->n_l2, (unsigned long)m->n_l3,
                 (unsigned)m->active, (unsigned)m->unmasked, (unsigned)m->noise, (unsigned)m->thr);
        m->n_ok = m->n_l1 = m->n_l2 = m->n_l3 = 0;
        c->t_last_log_ms = 0;
        dpv_core_log(c, line);
    }
#endif
    if (c->view.rate && c->view.last_len) {   /* while aiming, the last picture: JPEG header (to the SOS end), 4X file, kept file, table */
        snprintf(line, sizeof(line), "pic hdr=%lu len4=%lu body4=%lu len=%lu q=%u side=%d", (unsigned long)c->view.last_hdr,
                 (unsigned long)c->view.last_len4,
                 (unsigned long)(c->view.last_len4 > c->view.last_hdr ? c->view.last_len4 - c->view.last_hdr : 0u),
                 (unsigned long)c->view.last_len, (unsigned)c->view.qtable_used, DPV_AIM_SIDE);
        c->t_last_log_ms = 0;
        dpv_core_log(c, line);
    }
#if DPV_CROP_PROF
    {   /* per warp kind: calls / mean us / mean pixels by path (Helium, fill, scalar, of which float border) */
        static const char *const kn[DPV_CRP_KINDS] = {"full", "face", "tile", "last", "lmk"};
        const dpv_stage_stats_t *s = &c->last_timing;
        int k, n = 0, half;
        for (half = 0; half < 2; ++half) {
            n = snprintf(line, sizeof(line), "crp%d", half);
            for (k = half ? 3 : 0; k < (half ? DPV_CRP_KINDS : 3) && n > 0 && n < (int)sizeof(line); ++k) {
                const uint32_t m = s->crp_n[k] ? s->crp_n[k] : 1u;
                n += snprintf(line + n, sizeof(line) - (size_t)n, " %s=%lu/%lu/%lu/%lu/%lu/%lu", kn[k], (unsigned long)s->crp_n[k],
                              (unsigned long)(s->crp_us[k] / m), (unsigned long)(s->crp_vec[k] / m),
                              (unsigned long)(s->crp_fill[k] / m), (unsigned long)(s->crp_scal[k] / m),
                              (unsigned long)(s->crp_bord[k] / m));
            }
            if (half && n > 0 && n < (int)sizeof(line))
                n += snprintf(line + n, sizeof(line) - (size_t)n, " fr=%lu/%lu", (unsigned long)s->crp_fr_n,
                              (unsigned long)(s->crp_fr_n ? s->crp_fr_us / s->crp_fr_n : 0u));
            c->t_last_log_ms = 0;
            dpv_core_log(c, line);
        }
    }
#endif
    (void)t;
}

/* ------------------------------------------------------------------------------------------------ controls */
static void stop_view(dpv_core_t *c)
{
    dpv_view_stop(&c->view);
    lock(c);
    dpv_txq_void_type(&c->txq, DP_T_VIEW);
    unlock(c);
    if (c->pipe) dpv_pipe_aim_end(c->pipe, dpv_core_ms(c));   /* the lock rule; the tracker starts afresh */
}

static void handle_control(dpv_core_t *c, const dp_pkt_t *pkt)
{
    dp_control_t m;
    const int rc = dp_control_decode(pkt, &m);
    uint8_t status = dp_control_ack_status(rc);
    const uint32_t t = dpv_core_ms(c);
    const uint8_t seq = pkt->seq;
    int hello_after = 0;
    c->control_seen = 1;   /* HELLO repeats stop at the first CONTROL */
    c->controls++;
    if (rc == DP_OK) {
        switch (m.op) {
        case DP_OP_RUN:
            if (!c->running) {
                if (c->plat.camera_run && c->plat.camera_run(c->plat.ctx, 1) != 0) {
                    c->err_state |= DPV_ERR_CAM_INIT;
                    status = DP_ACK_BUSY;
                } else {
                    c->err_state &= ~DPV_ERR_CAM_INIT;
                }
                c->running = 1;
                c->t_last_frame_ms = t;
                c->t_last_restart_ms = t;
                c->stall_restarts = 0;
            }
            break;
        case DP_OP_PAUSE:
            if (c->running) {
                c->running = 0;
                if (c->plat.camera_run) c->plat.camera_run(c->plat.ctx, 0);
            }
            stop_view(c);   /* nothing of a picture stays in memory while idle */
            if (c->pipe) dpv_pipe_reset_tracker(c->pipe);
            break;
        case DP_OP_VIEW_START:
            if (!c->plat.jpeg_encode) {
                status = DP_ACK_BUSY;
            } else {
                dpv_view_start(&c->view, m.view_rate, t);
                if (c->pipe && !c->pipe->aim.on) dpv_pipe_aim_begin(c->pipe, t);
            }
            break;
        case DP_OP_VIEW_STOP:
            stop_view(c);
            break;
        case DP_OP_SET_ORIENT:
            if (c->pipe) {
                const uint8_t before = c->pipe->orient.k;
                if (dpv_orient_set(&c->pipe->orient, m.orient_k, t) != 0) status = DP_ACK_BAD_ARG;
                else if (c->pipe->orient.k != before) dpv_pipe_reset_tracker(c->pipe);
            }
            break;
        case DP_OP_SET_LENS:
            if (c->pipe) dpv_pipe_set_lens(c->pipe, m.lens.fx, m.lens.fy, m.lens.cx, m.lens.cy, m.lens.k1, m.lens.k2);
            break;
        case DP_OP_RESET_TRACKER:
            if (c->pipe) dpv_pipe_reset_tracker(c->pipe);
            break;
        case DP_OP_HELLO_REQ:
            hello_after = 1;
            break;
        default:
            status = DP_ACK_UNKNOWN_OP;
            break;
        }
    }
    send_ack(c, seq, status);
    if (hello_after) send_hello(c);
}

static void handle_packet(dpv_core_t *c, const dp_pkt_t *pkt)
{
    if (pkt->type == DP_T_CONTROL) handle_control(c, pkt);
    /* other types are not meant for the WE2: ignored */
}

/* ------------------------------------------------------------------------------------------------ health */
static void send_health(dpv_core_t *c, uint32_t t)
{
    dp_health_t h;
    dpv_pipe_t *p = c->pipe;
    int8_t temp = 0;
    const uint32_t win = t - c->t_win_ms;
    uint8_t *pk;
    memset(&h, 0, sizeof(h));
    if (c->plat.temp_c && c->plat.temp_c(c->plat.ctx, &temp) == 0) {
        c->err_state &= ~DPV_ERR_TEMP;
        h.temp_c = temp;
    } else {
        c->err_state |= DPV_ERR_TEMP;
        h.temp_c = INT8_MIN;
    }
    if (win > 0u) {
        const uint32_t f = (c->win_frames * 10000u + win / 2u) / win;
        c->fps_x10 = (uint16_t)(f > 65535u ? 65535u : f);
    }
    h.fps_x10 = c->fps_x10;
    c->win_frames = 0;
    c->t_win_ms = t;
    if (p) {
        h.t_det_x10 = (uint16_t)(p->n_det ? (p->sum_det_us / p->n_det + 50u) / 100u : 0u);
        h.t_lm_x10 = (uint16_t)(p->n_lmk ? (p->sum_lmk_us / p->n_lmk + 50u) / 100u : 0u);
        h.t_gaze_x10 = (uint16_t)(p->n_gaze ? (p->sum_gaze_us / p->n_gaze + 50u) / 100u : 0u);
        p->sum_det_us = p->n_det = p->sum_lmk_us = p->n_lmk = p->sum_gaze_us = p->n_gaze = 0;
        h.orient_k = p->orient.k;
        h.orient_locked = p->orient.locked;
    }
    /* link counters become event bits */
    {
        const dp_rx_stats_t *s = &c->dec.stats;
        const uint32_t rx_err = s->err_ver + s->err_len + s->err_crc + s->err_timeout;
        if (rx_err != c->rx_err_seen) c->err_events |= DPV_ERR_LINK_RX;
        c->rx_err_seen = rx_err;
        if (c->rx.overflow != c->rx_overflow_seen) c->err_events |= DPV_ERR_RX_OVERFLOW;
        c->rx_overflow_seen = c->rx.overflow;
        if (c->txq.dropped != c->tx_dropped_seen) c->err_events |= DPV_ERR_TX_FULL;
        c->tx_dropped_seen = c->txq.dropped;
    }
    h.frames_dropped = c->frames_dropped;
    h.err_flags = c->err_state | c->err_events;
    h.uptime_s = (t - c->t_boot_ms) / 1000u;
    pk = pkt_begin(c);
    if (pk) pkt_commit(c, dp_health_encode(pk, DPV_TXQ_SLOT_BYTES, c->txq.seq, &h), DP_T_HEALTH);
    c->err_events = 0;
    c->last_health = h;
}

/* ------------------------------------------------------------------------------------------------ main-loop service */
int dpv_core_poll(dpv_core_t *c)
{
    const uint64_t us = now_us(c);
    const uint32_t t = (uint32_t)(us / 1000u);
    uint8_t b;
    dp_pkt_t pkt;
    int got = 0;
    /* receive: ring -> decoder -> packets */
    while (dpv_rxring_pop(&c->rx, &b)) {
        dp_rx_push(&c->dec, b);
        got = 1;
        while (dp_rx_poll(&c->dec, &pkt)) handle_packet(c, &pkt);
    }
    /* quiet-line rule: measured from the last byte's arrival (stamped by the UART interrupt) */
    if (!got && dp_rx_pending(&c->dec) && (uint32_t)((uint32_t)us - c->rx.last_us) >= DPV_RX_IDLE_US) {
        /* the line is still quiet, so a candidate uncovered by the rescan cannot complete either: keep failing stale
         * candidates until a packet comes out or nothing is pending (each round consumes at least one byte) */
        size_t guard = dp_rx_pending(&c->dec) + 1u;
        while (dp_rx_pending(&c->dec) && guard-- > 0u) {
            dp_rx_idle(&c->dec);
            while (dp_rx_poll(&c->dec, &pkt)) handle_packet(c, &pkt);
        }
    }
    /* HELLO until the first CONTROL */
    if (!c->control_seen && (int32_t)(t - c->t_next_hello_ms) >= 0) {
        send_hello(c);
        c->t_next_hello_ms = t + DPV_HELLO_PERIOD_MS;
    }
    /* HEALTH at 1 Hz */
    if ((int32_t)(t - c->t_next_health_ms) >= 0) {
        send_health(c, t);
        c->t_next_health_ms += DPV_HEALTH_PERIOD_MS;
        if ((int32_t)(t - c->t_next_health_ms) >= 0) c->t_next_health_ms = t + DPV_HEALTH_PERIOD_MS;   /* after a long stall */
    }
    /* per-stage timing LOG every DPV_TIMING_LOG_MS while frames are processed */
    if ((int32_t)(t - c->t_next_timing_ms) >= 0) {
        if (c->running && c->pipe && c->pipe->st.frames) send_timing(c, t);
        c->t_next_timing_ms = t + DPV_TIMING_LOG_MS;
    }
    /* stall watchdog */
    if (c->running && (uint32_t)(t - c->t_last_frame_ms) >= DPV_STALL_MS) {
        const int gave_up = c->stall_restarts >= DPV_STALL_RESTARTS;
        /* the chip reset only helps a camera that worked this boot: one that never gave a frame since boot (a sensor or
         * datapath setting it does not take) would fail the same way after every reset, a reboot loop */
        const int may_reset = c->wdt_reset_allowed && c->frames_processed > 0u;
        c->err_events |= DPV_ERR_CAM_STALL;
        if ((uint32_t)(t - c->t_last_restart_ms) >= (gave_up && !may_reset ? DPV_STALL_SLOW_RETRY_MS : DPV_STALL_MS)) {
            c->t_last_restart_ms = t;
            if (gave_up && may_reset) {
                c->stall_restarts++;
                c->wdt_feed = 0;   /* let the hardware watchdog reset the chip (once: see wdt_reset_allowed) */
            } else {
                if (gave_up) {
                    /* the watchdog reset was already tried: stay up, report the camera as failed, retry slowly */
                    if (c->stall_restarts == DPV_STALL_RESTARTS)
                        dpv_core_log(c, c->wdt_reset_allowed ? "camera gave no frame since boot: staying up"
                                                             : "camera dead after a watchdog reset: staying up");
                    c->err_state |= DPV_ERR_CAM_INIT;
                } else {
                    dpv_core_log(c, "camera stall: restarting the datapath");
                }
                c->stall_restarts++;
                c->err_events |= DPV_ERR_CAM_RESTART;
                if (c->plat.camera_restart && c->plat.camera_restart(c->plat.ctx) != 0) c->err_state |= DPV_ERR_CAM_INIT;
            }
        }
    } else if (!c->running) {
        c->t_last_frame_ms = t;
        c->stall_restarts = 0;
        c->wdt_feed = 1;
    }
    return c->wdt_feed;
}
