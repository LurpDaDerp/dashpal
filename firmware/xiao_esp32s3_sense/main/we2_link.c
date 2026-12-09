/* See we2_link.h. */
#include "we2_link.h"

#include <string.h>

#define WE2_PAUSED_STALL_US 3000000LL   /* while paused only HEALTH (1 Hz) arrives: silent this long = stall */

static int64_t max64(int64_t a, int64_t b) { return a > b ? a : b; }

static int is_run_op(uint8_t op) { return op == DP_OP_RUN || op == DP_OP_PAUSE; }

/* a CONTROL with this op is queued or waits for its ACK */
static int ctl_has_op(const we2_link_t *L, uint8_t op)
{
    for (uint8_t i = 0; i < L->ctl_n; ++i)
        if (L->ctl[i].c.op == op) return 1;
    return 0;
}

static int ctl_has_run_op(const we2_link_t *L)
{
    for (uint8_t i = 0; i < L->ctl_n; ++i)
        if (is_run_op(L->ctl[i].c.op)) return 1;
    return 0;
}

/* at most once per WE2_FIX_US */
static int fix_due(int64_t last_us, int64_t now_us) { return last_us < 0 || now_us - last_us >= WE2_FIX_US; }

/* ---------------------------------------------------------------- CONTROL sender */

static void control_op(we2_link_t *L, int64_t now_us, uint8_t op);

/* VIEW_START refused at its rate (an older dp_link on either side): the next rate down, 30 -> 12 -> 4, until the next HELLO,
 * so a new XIAO with an old vision image still streams */
static void view_rate_fallback(we2_link_t *L)
{
    L->view_rate = L->view_rate > WE2_VIEW_RATE_MID ? WE2_VIEW_RATE_MID : WE2_VIEW_RATE_OLD;
    L->n.view_rate_fallbacks++;
}

static void ctl_send_head(we2_link_t *L, int64_t now_us)
{
    we2_ctl_slot_t *s = &L->ctl[0];
    const uint8_t seq = L->tx_seq++;
    const size_t n = dp_control_encode(L->tx_buf, sizeof L->tx_buf, seq, &s->c);
    if (!n) return;   /* cannot happen: checked when queued */
    if (s->sends < WE2_CTL_TRIES) s->seqs[s->sends] = seq;
    if (s->sends) L->n.ctl_retries++;
    s->sends++;
    s->t_sent_us = now_us;
    L->n.ctl_sent++;
    if (L->ops.write) L->ops.write(L->ops.user, L->tx_buf, n);
}

static void view_wipe_now(we2_link_t *L)
{
    dp_view_rx_reset(&L->view);
    dp_rx_reset(&L->rx);
    dp_wipe(L->aim, sizeof L->aim);
    memset(L->aim_valid, 0, sizeof L->aim_valid);
    memset(L->aim_frame, 0, sizeof L->aim_frame);
}

static void ctl_done(we2_link_t *L, int64_t now_us, uint8_t status, int *wipe_after)
{
    const we2_ctl_slot_t done = L->ctl[0];
    memmove(&L->ctl[0], &L->ctl[1], sizeof L->ctl[0] * (size_t)(L->ctl_n - 1));
    L->ctl_n--;
    memset(&L->ctl[L->ctl_n], 0, sizeof L->ctl[0]);
    if (status == WE2_CTL_TIMEOUT) L->n.ctl_failed++;
    if (is_run_op(done.c.op)) L->run_done_us = now_us;
    if (done.c.op == DP_OP_VIEW_STOP) {
        /* the WE2 has wiped its buffers and sends no more VIEW: wipe ours after its last VIEW packet */
        L->view_stopping = 0;
        if (wipe_after) *wipe_after = 1;
        else view_wipe_now(L);
    }
    if (L->ops.on_ctl_done) L->ops.on_ctl_done(L->ops.user, done.c.op, status, done.sends);
    if (done.c.op == DP_OP_VIEW_START && status == DP_ACK_BAD_ARG && done.c.view_rate != WE2_VIEW_RATE_OLD) {
        view_rate_fallback(L);   /* the WE2 refused the rate (its glue logged the refusal): once more, one step down */
        if (L->view_on && !L->view_stopping) control_op(L, now_us, DP_OP_VIEW_START);
    }
}

static void ctl_pump(we2_link_t *L, int64_t now_us, int *wipe_after)
{
    while (L->ctl_n) {
        we2_ctl_slot_t *s = &L->ctl[0];
        if (s->sends == 0) {
            ctl_send_head(L, now_us);
            return;
        }
        if (now_us - s->t_sent_us < WE2_CTL_ACK_US) return;
        if (s->sends < WE2_CTL_TRIES) {
            ctl_send_head(L, now_us);
            return;
        }
        ctl_done(L, now_us, WE2_CTL_TIMEOUT, wipe_after);   /* and the next one */
    }
}

int we2_link_control(we2_link_t *L, int64_t now_us, const dp_control_t *c)
{
    uint8_t scratch[DP_CONTROL_MAX_LEN];
    if (!dp_control_pack(c, scratch, sizeof scratch)) return -1;   /* unknown op or bad arguments */
    if (is_run_op(c->op)) {   /* a RUN / PAUSE not sent yet is replaced: only the latest wish matters */
        for (uint8_t i = 0; i < L->ctl_n; ++i)
            if (is_run_op(L->ctl[i].c.op) && L->ctl[i].sends == 0) {
                L->ctl[i].c = *c;
                ctl_pump(L, now_us, NULL);
                return 0;
            }
    }
    if (L->ctl_n >= WE2_CTL_QUEUE) {
        L->n.ctl_dropped++;
        return -1;
    }
    memset(&L->ctl[L->ctl_n], 0, sizeof L->ctl[0]);
    L->ctl[L->ctl_n].c = *c;
    L->ctl_n++;
    ctl_pump(L, now_us, NULL);
    return 0;
}

static void control_op(we2_link_t *L, int64_t now_us, uint8_t op)
{
    dp_control_t c;
    memset(&c, 0, sizeof c);
    c.op = op;
    if (op == DP_OP_VIEW_START) {
        uint8_t scratch[DP_CONTROL_MAX_LEN];
        c.view_rate = L->view_rate;
        while (!dp_control_pack(&c, scratch, sizeof scratch) && c.view_rate != WE2_VIEW_RATE_OLD) {   /* an older dp_link's cap */
            view_rate_fallback(L);
            if (L->ops.on_ctl_done) L->ops.on_ctl_done(L->ops.user, op, DP_ACK_BAD_ARG, 0);   /* logged: refused, never sent */
            c.view_rate = L->view_rate;
        }
    }
    if (op == DP_OP_SET_ORIENT) c.orient_k = L->orient_k;
    if (op == DP_OP_SET_LENS) c.lens = L->lens;
    (void)we2_link_control(L, now_us, &c);
}

/* RUN or PAUSE as wanted; after a RUN the view again if it is on (the WE2 stops its view at every PAUSE) */
static void send_run_state(we2_link_t *L, int64_t now_us)
{
    const uint8_t run = L->pause_reasons == 0;
    control_op(L, now_us, run ? DP_OP_RUN : DP_OP_PAUSE);
    L->run_sent = run;
    if (run && L->view_on && !L->view_stopping) control_op(L, now_us, DP_OP_VIEW_START);
}

/* the WE2 rebooted without its HELLO reaching us (t_cap stepped back, uptime fell): ask for one, so that the boot
 * CONTROLs (SET_ORIENT, SET_LENS, RUN / PAUSE, VIEW_START) go out again */
static void request_hello(we2_link_t *L, int64_t now_us)
{
    if (L->mismatch || ctl_has_op(L, DP_OP_HELLO_REQ) || !fix_due(L->hello_req_us, now_us)) return;
    L->hello_req_us = now_us;
    L->n.hello_reqs++;
    control_op(L, now_us, DP_OP_HELLO_REQ);
}

/* ---------------------------------------------------------------- init and settings */

void we2_link_init(we2_link_t *L, const we2_link_ops_t *ops, int64_t now_us, uint8_t orient_k, const dp_lens_t *lens, double overheat_c,
                   double overheat_clear_c)
{
    memset(L, 0, sizeof *L);
    if (ops) L->ops = *ops;
    dp_rx_init(&L->rx);
    dp_view_rx_init(&L->view);
    link_clock_init(&L->clock);
    L->t_start_us = now_us;
    L->last_frame_us = -1;
    L->last_packet_us = -1;
    L->last_reset_us = -1;
    L->pause_end_us = -1;
    L->last_health_us = -1;
    L->last_hello_us = -1;
    L->first_ver_err_us = -1;
    L->last_ver_err_us = -1;
    L->run_fix_us = -1;
    L->view_fix_us = -1;
    L->run_done_us = -1;
    L->run_sent = 0xFF;
    L->view_rate = WE2_VIEW_RATE;
    L->orient_k = (orient_k <= 3u || orient_k == DP_ORIENT_AUTO) ? orient_k : (uint8_t)DP_ORIENT_AUTO;
    if (lens) {
        L->lens = *lens;
        dp_control_t c;
        memset(&c, 0, sizeof c);
        c.op = DP_OP_SET_LENS;
        c.lens = *lens;
        uint8_t scratch[DP_CONTROL_MAX_LEN];
        L->have_lens = dp_control_pack(&c, scratch, sizeof scratch) != 0;   /* a lens the WE2 would refuse is not sent */
    }
    L->overheat_c = overheat_c;
    L->overheat_clear_c = overheat_clear_c;
    L->hello_req_us = now_us;
    control_op(L, now_us, DP_OP_HELLO_REQ);
}

void we2_link_pause(we2_link_t *L, int64_t now_us, uint8_t reason, int on)
{
    const uint8_t old = L->pause_reasons;
    L->pause_reasons = on ? (uint8_t)(old | reason) : (uint8_t)(old & ~reason);
    if ((old == 0) != (L->pause_reasons == 0) || L->run_sent == 0xFF) {
        if (L->pause_reasons == 0) L->pause_end_us = now_us;   /* the stall clock restarts when the pause ends */
        send_run_state(L, now_us);
    }
}

void we2_link_set_orient(we2_link_t *L, int64_t now_us, uint8_t k)
{
    if (!(k <= 3u || k == DP_ORIENT_AUTO)) return;
    L->orient_k = k;
    control_op(L, now_us, DP_OP_SET_ORIENT);
}

void we2_link_note_reset(we2_link_t *L, int64_t now_us)
{
    L->last_reset_us = now_us;
    L->n.resets++;
}

/* ---------------------------------------------------------------- view relay */

void we2_link_view_wipe(we2_link_t *L) { view_wipe_now(L); }

void we2_link_view(we2_link_t *L, int64_t now_us, int on)
{
    if (on && !L->view_on) {
        L->view_on = 1;
        view_wipe_now(L);   /* a fresh start: nothing of an earlier stream */
        if (L->orient_k != DP_ORIENT_AUTO) {   /* aiming: the camera may have moved; the WE2 searches and locks again */
            L->orient_k = DP_ORIENT_AUTO;
            control_op(L, now_us, DP_OP_SET_ORIENT);
            if (L->ops.on_orient) L->ops.on_orient(L->ops.user, DP_ORIENT_AUTO);
        }
        control_op(L, now_us, DP_OP_VIEW_START);
    } else if (!on && L->view_on) {
        L->view_on = 0;
        L->view_stopping = 1;
        view_wipe_now(L);   /* at once; again after the VIEW_STOP's ACK (the last VIEW packet) */
        control_op(L, now_us, DP_OP_VIEW_STOP);
    }
}

void we2_link_note_aim(we2_link_t *L, uint32_t frame_id, const ble_view_aim_t *aim)
{
    if (!L->view_on) return;
    const uint8_t i = L->aim_next;
    L->aim_frame[i] = frame_id;
    L->aim[i] = *aim;
    L->aim_valid[i] = 1;
    L->aim_orient[i] = L->rx_frame_id == frame_id && L->rx_orient_k <= 3u ? L->rx_orient_k : 0xFFu;
    L->aim_next = (uint8_t)((i + 1) % WE2_AIM_RING);
}

static const ble_view_aim_t *find_aim(const we2_link_t *L, uint32_t frame_id, uint8_t *orient_k)
{
    for (int i = 0; i < WE2_AIM_RING; ++i)
        if (L->aim_valid[i] && L->aim_frame[i] == frame_id) {
            *orient_k = L->aim_orient[i];
            return &L->aim[i];
        }
    return NULL;
}

static void handle_view(we2_link_t *L, int64_t now_us, const dp_view_t *v)
{
    L->n.views++;
    if (!L->view_on || L->view_stopping) {   /* not asked for: refused, nothing kept */
        L->n.view_refused++;
        dp_view_rx_reset(&L->view);
        /* the WE2 still streams with no view on and no VIEW_STOP pending (none of our sends got through): stop it again */
        if (!L->view_on && !ctl_has_op(L, DP_OP_VIEW_STOP) && fix_due(L->view_fix_us, now_us)) {
            L->view_fix_us = now_us;
            L->n.state_fixes++;
            L->view_stopping = 1;
            control_op(L, now_us, DP_OP_VIEW_STOP);
        }
        return;
    }
    const int rc = dp_view_rx_push(&L->view, v);
    if (rc != 1) return;   /* taken, or refused (the reassembler dropped and wiped the picture) */
    size_t len = 0;
    uint32_t frame_id = 0;
    uint16_t pic_id = 0;
    const uint8_t *jpeg = dp_view_rx_picture(&L->view, &len, &frame_id, &pic_id);
    uint8_t orient_k = 0xFF;
    const ble_view_aim_t *aim = jpeg ? find_aim(L, frame_id, &orient_k) : NULL;
    if (jpeg && aim) {
        L->n.pictures++;
        if (L->ops.on_picture) L->ops.on_picture(L->ops.user, jpeg, len, frame_id, aim, orient_k);
    } else {
        L->n.pictures_no_aim++;   /* the picture's FRAME was lost: its hint could not name the picture, so it is not sent */
    }
    dp_view_rx_release(&L->view);   /* wiped */
}

/* ---------------------------------------------------------------- receive */

static void handle_hello(we2_link_t *L, int64_t now_us, const dp_hello_t *h)
{
    L->n.hellos++;
    L->view_rate = WE2_VIEW_RATE;   /* a (re)booted vision board: 30 is asked for again */
    L->hello = *h;
    L->hello_seen = 1;
    L->last_hello_us = now_us;   /* the WE2 is booting: the reset timer restarts (its first FRAME follows) */
    L->hello_mismatch = h->link_ver != DP_LINK_VERSION;
    link_clock_reset(&L->clock);   /* a HELLO = the WE2 (re)booted or has not heard us: its capture clock may have restarted */
    if (L->ops.on_hello) L->ops.on_hello(L->ops.user, h, !L->hello_mismatch);
    if (L->hello_mismatch) {
        L->mismatch = 1;
        return;
    }
    /* the boot CONTROLs (the first one also stops the WE2's HELLO repeats); VIEW_START follows a RUN if a view is on */
    control_op(L, now_us, DP_OP_SET_ORIENT);
    if (L->have_lens) control_op(L, now_us, DP_OP_SET_LENS);
    send_run_state(L, now_us);
}

static void handle_health(we2_link_t *L, int64_t now_us, const dp_health_t *h)
{
    const int had_health = L->health_valid;
    const int64_t prev_health_us = L->last_health_us;
    const uint32_t prev_uptime = L->health.uptime_s;
    L->n.healths++;
    L->health = *h;
    L->health_valid = 1;
    L->last_health_us = now_us;
    /* the uptime fell and no HELLO came since the previous HEALTH: the WE2 rebooted and its HELLO was lost */
    if (had_health && h->uptime_s < prev_uptime && !(L->last_hello_us >= 0 && L->last_hello_us > prev_health_us)) request_hello(L, now_us);
    if (h->temp_c == -128) {   /* the WE2 cannot read its sensor: the pause state is kept (a hot chip is not run blind) */
        if (L->overheated && L->temp_lost_n < 255u) L->temp_lost_n++;
    } else {
        L->temp_lost_n = 0;
        const double t = (double)h->temp_c;
        if (!L->overheated && t >= L->overheat_c) {
            L->overheated = 1;
            we2_link_pause(L, now_us, WE2_PAUSE_OVERHEAT, 1);
        } else if (L->overheated && t < L->overheat_clear_c) {
            L->overheated = 0;
            we2_link_pause(L, now_us, WE2_PAUSE_OVERHEAT, 0);
        }
    }
    /* not while a SET_ORIENT is queued or unacknowledged: this HEALTH may predate it and still report the old k */
    if (h->orient_locked && h->orient_k <= 3u && h->orient_k != L->orient_k && !ctl_has_op(L, DP_OP_SET_ORIENT)) {
        L->orient_k = h->orient_k;
        if (L->ops.on_orient) L->ops.on_orient(L->ops.user, h->orient_k);
    }
    /* up, no camera-path error, but no FRAMEs while it should run: the WE2 may have missed our RUN; send it again */
    if (L->pause_reasons == 0 && L->stall && L->hello_seen && (h->err_flags & WE2_CAMERA_ERR_MASK) == 0 && !ctl_has_run_op(L) &&
        fix_due(L->run_fix_us, now_us) && fix_due(L->run_done_us, now_us)) {
        L->run_fix_us = now_us;
        L->n.state_fixes++;
        send_run_state(L, now_us);
    }
    if (L->ops.on_health) L->ops.on_health(L->ops.user, h);
}

static void handle_packet(we2_link_t *L, int64_t now_us, const dp_pkt_t *p, int *wipe_after)
{
    L->last_packet_us = now_us;
    L->first_ver_err_us = -1;
    L->ver_mismatch = 0;
    L->mismatch = L->hello_mismatch;
    if (L->pause_reasons) L->reset_level = 0;   /* paused and alive: the reset back-off starts again */
    switch (p->type) {
    case DP_T_HELLO: {
        dp_hello_t h;
        if (dp_hello_decode(p, &h) == DP_OK) handle_hello(L, now_us, &h);
        else L->n.bad_msgs++;
        break;
    }
    case DP_T_FRAME: {
        dp_frame_t f;
        if (dp_frame_decode(p, &f) != DP_OK) {
            L->n.bad_msgs++;
            break;
        }
        L->n.frames++;
        L->hello_seen = 1;   /* frames prove the WE2 runs link version 1 even if its HELLO was lost */
        L->last_frame_us = now_us;
        L->reset_level = 0;
        const uint32_t clock_resets = L->clock.resets;
        const int64_t t = link_clock_add(&L->clock, now_us, f.t_cap_us);
        if (L->clock.resets != clock_resets) request_hello(L, now_us);   /* t_cap stepped back: a reboot without its HELLO */
        /* a FRAME while we want the WE2 paused and no RUN / PAUSE is pending: our PAUSE did not get through; again */
        if (L->pause_reasons && !ctl_has_run_op(L) && fix_due(L->run_fix_us, now_us) && fix_due(L->run_done_us, now_us)) {
            L->run_fix_us = now_us;
            L->n.state_fixes++;
            send_run_state(L, now_us);
        }
        L->rx_frame_id = f.frame_id;
        L->rx_orient_k = f.orient_k;
        if (L->ops.on_frame) L->ops.on_frame(L->ops.user, &f, t);
        break;
    }
    case DP_T_HEALTH: {
        dp_health_t h;
        if (dp_health_decode(p, &h) == DP_OK) handle_health(L, now_us, &h);
        else L->n.bad_msgs++;
        break;
    }
    case DP_T_VIEW: {
        dp_view_t v;
        if (dp_view_decode(p, &v) == DP_OK) handle_view(L, now_us, &v);
        else L->n.bad_msgs++;
        break;
    }
    case DP_T_LOG: {
        dp_log_t m;
        if (dp_log_decode(p, &m) == DP_OK) {
            L->n.logs++;
            if (L->ops.on_log) L->ops.on_log(L->ops.user, m.text, m.len);
        } else {
            L->n.bad_msgs++;
        }
        break;
    }
    case DP_T_ACK: {
        dp_ack_t a;
        if (dp_ack_decode(p, &a) != DP_OK) {
            L->n.bad_msgs++;
            break;
        }
        L->n.acks++;
        if (L->ctl_n && L->ctl[0].sends) {
            const we2_ctl_slot_t *s = &L->ctl[0];
            for (uint8_t i = 0; i < s->sends && i < WE2_CTL_TRIES; ++i)
                if (s->seqs[i] == a.ack_seq) {
                    ctl_done(L, now_us, a.status, wipe_after);
                    ctl_pump(L, now_us, wipe_after);
                    break;
                }
        }
        break;
    }
    default: L->n.bad_msgs++; break;   /* unknown type, or a CONTROL echoed: refused */
    }
}

static void check_mismatch(we2_link_t *L, int64_t now_us)
{
    const uint32_t ev = L->rx.stats.err_ver;
    if (ev != L->ver_err_seen) {
        if (L->first_ver_err_us < 0) {   /* a new run of ver errors: counted from here, not since boot */
            L->first_ver_err_us = now_us;
            L->ver_err_base = L->ver_err_seen;
        }
        L->ver_err_seen = ev;
        L->last_ver_err_us = now_us;
    }
    /* first_ver_err_us is cleared by every valid packet, so "no packet since" holds while it is set. The count must still
     * be growing: a few stray errors before a silent line are not a mismatch (the silence is a stall and gets its pulse). */
    if (L->first_ver_err_us >= 0 && now_us - L->first_ver_err_us >= WE2_MISMATCH_US && ev - L->ver_err_base >= WE2_MISMATCH_MIN_ERR &&
        now_us - L->last_ver_err_us < WE2_MISMATCH_RECENT_US)
        L->ver_mismatch = 1;
    if (L->ver_mismatch && now_us - L->last_ver_err_us >= WE2_MISMATCH_US) L->ver_mismatch = 0;   /* the errors stopped */
    L->mismatch = (uint8_t)(L->hello_mismatch || L->ver_mismatch);
}

static void poll_packets(we2_link_t *L, int64_t now_us)
{
    int wipe_after = 0;
    dp_pkt_t p;
    while (dp_rx_poll(&L->rx, &p)) handle_packet(L, now_us, &p, &wipe_after);
    if (wipe_after) view_wipe_now(L);
    check_mismatch(L, now_us);
}

void we2_link_rx(we2_link_t *L, int64_t now_us, const uint8_t *data, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        dp_rx_push(&L->rx, data[i]);
        int wipe_after = 0;
        dp_pkt_t p;
        while (dp_rx_poll(&L->rx, &p)) handle_packet(L, now_us, &p, &wipe_after);
        if (wipe_after) view_wipe_now(L);
    }
    check_mismatch(L, now_us);
}

void we2_link_rx_idle(we2_link_t *L, int64_t now_us)
{
    while (dp_rx_pending(&L->rx)) {
        const uint32_t before = L->rx.stats.err_timeout;
        dp_rx_idle(&L->rx);
        poll_packets(L, now_us);
        if (L->rx.stats.err_timeout == before) break;   /* the head candidate is complete or nothing failed: done */
    }
}

/* ---------------------------------------------------------------- timers */

void we2_link_tick(we2_link_t *L, int64_t now_us)
{
    int wipe_after = 0;
    ctl_pump(L, now_us, &wipe_after);
    if (wipe_after) view_wipe_now(L);
    check_mismatch(L, now_us);

    /* frames flow but the HELLO was lost (the WE2 sends it only until its first CONTROL): ask for it again */
    if (L->n.hellos == 0 && L->n.frames > 0 && !L->mismatch && now_us - L->hello_req_us >= WE2_HELLO_REQ_US) {
        L->hello_req_us = now_us;
        control_op(L, now_us, DP_OP_HELLO_REQ);
    }

    /* the stall: from the last FRAME (any packet while paused) or the end of a pause; never from a reset pulse */
    const int paused = L->pause_reasons != 0;
    int64_t ref = max64(L->t_start_us, L->pause_end_us);
    ref = max64(ref, paused ? L->last_packet_us : L->last_frame_us);
    const int64_t quiet = now_us - ref;
    const int stall = quiet >= (paused ? WE2_PAUSED_STALL_US : WE2_STALL_US);
    if (stall && !L->stall) L->n.stalls++;
    L->stall = (uint8_t)stall;

    /* the reset pulse: 5 s quiet; the timer also restarts at each pulse and at each HELLO; each pulse with no FRAME since
     * doubles the wait (5, 10, 20, 40, then 60 s). Held back while a fresh HEALTH reports a camera-path error. */
    const int held = L->health_valid && now_us - L->last_health_us < WE2_HEALTH_FRESH_US && (L->health.err_flags & WE2_RESET_HOLD_MASK) != 0;
    if (held && !L->reset_held) L->n.resets_held++;
    L->reset_held = (uint8_t)held;
    int64_t interval = WE2_RESET_US;
    for (uint8_t i = 0; i < L->reset_level && interval < WE2_RESET_MAX_US; ++i) interval *= 2;
    if (interval > WE2_RESET_MAX_US) interval = WE2_RESET_MAX_US;
    const int64_t rref = max64(ref, max64(L->last_reset_us, L->last_hello_us));
    if (quiet >= WE2_RESET_US && now_us - rref >= interval && !L->mismatch && !held) {
        const char *why = !L->hello_seen ? "no HELLO or FRAME from the vision board"
                          : paused        ? "the vision board is silent while paused"
                                          : "no FRAME from the vision board";
        L->last_reset_us = now_us;
        L->n.resets++;
        if (L->reset_level < 255u) L->reset_level++;
        if (L->ops.on_reset) L->ops.on_reset(L->ops.user, why);
    }
}

void we2_link_status(const we2_link_t *L, int64_t now_us, we2_link_status_t *st)
{
    memset(st, 0, sizeof *st);
    st->hello_seen = L->hello_seen;
    st->stall = L->stall;
    st->mismatch = L->mismatch;
    st->pause_reasons = L->pause_reasons;
    st->overheated = L->overheated;
    st->view_on = L->view_on;
    st->health_valid = L->health_valid;
    st->health = L->health;
    st->hello = L->hello;
    st->last_frame_us = L->last_frame_us;
    st->health_age_us = L->health_valid ? now_us - L->last_health_us : -1;
    st->reset_held = L->reset_held;
    st->temp_lost = (uint8_t)(L->overheated && L->temp_lost_n >= WE2_TEMP_LOST_N);
    st->clock_offset_us = link_clock_offset(&L->clock);
    st->clock_resets = L->clock.resets;
    st->rx = L->rx.stats;
    st->n = L->n;
    /* a camera-path error bit in a HEALTH at most WE2_HEALTH_FRESH_US old, or the temperature lost while overheated */
    st->camera_err = (uint8_t)((L->health_valid && now_us - L->last_health_us < WE2_HEALTH_FRESH_US &&
                                (L->health.err_flags & WE2_CAMERA_ERR_MASK) != 0) ||
                               st->temp_lost);
}
