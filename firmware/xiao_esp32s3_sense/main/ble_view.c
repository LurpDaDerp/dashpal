/* The aiming stream (ble_view.h, docs/BLE_PROTOCOL.md sections 3.4 and 3.5).  Pure C99. */
#include "ble_view.h"

#include <math.h>
#include <string.h>

static int elapsed(uint32_t now, uint32_t t, uint32_t ms) { return (uint32_t)(now - t) >= ms; }

static unsigned n_unacked(const ble_view_t *V)
{
    unsigned n = 0;
    for (int i = 0; i < BLE_VIEW_CREDITS; ++i) n += V->unacked[i].used;
    return n;
}

/* the budget starts over when the link core's generation moves (a button or console window) */
static void budget_sync(ble_view_t *V, const ble_view_gates_t *g)
{
    if (g->budget_gen != V->gen) {
        V->gen = g->budget_gen;
        V->used_ms = 0;
    }
}

static void account(ble_view_t *V, uint32_t now)
{
    if (!V->on) return;
    const uint32_t d = now - V->acct_ms;
    V->used_ms = V->used_ms + d < V->used_ms ? 0xFFFFFFFFu : V->used_ms + d;
    V->acct_ms = now;
}

void ble_view_init(ble_view_t *V, uint8_t *img, size_t img_cap)
{
    memset(V, 0, sizeof *V);
    V->img = img;
    V->img_cap = img_cap;
    V->device_camera = 1;
    V->device_memory = 1;
    if (img) memset(img, 0, img_cap);
}

void ble_view_set_device(ble_view_t *V, int camera_ok, int usb_busy, int memory_ok)
{
    V->device_camera = camera_ok != 0;
    V->device_usb = usb_busy != 0;
    V->device_memory = memory_ok != 0;
}

/* the gates in their order; tolerant: NO_STATE and CAMERA skipped (the other gates behind them still checked) */
static int gates(ble_view_t *V, uint32_t now, uint16_t conn, const ble_view_gates_t *g, int tolerant)
{
    budget_sync(V, g);
    account(V, now);
    const int streaming = V->on && V->conn == conn;
    /* a re-aim stream (a paired phone's, with no setup hold) or a request with no hold; else the setup's rules */
    const int reaim = streaming ? V->kind == BLE_VIEW_KIND_REAIM : !g->hold_live;
    if (reaim) {
        if (g->hold_live || !g->paired) return BLE_VIEW_R_NOT_ALLOWED;
    } else {
        if (g->hold_live ? !g->hold_link || g->hold_command : !streaming) return BLE_VIEW_R_NOT_ALLOWED;
        if (!g->hold_live) return BLE_VIEW_R_HOLD_ENDED;
    }
    if (g->mtu < BLE_VIEW_MIN_MTU) return BLE_VIEW_R_MTU;
    if (!g->own_fresh && !tolerant) return BLE_VIEW_R_NO_STATE;
    if (g->drive) return BLE_VIEW_R_DRIVE;
    if (g->moving) return BLE_VIEW_R_MOVING;
    if (V->used_ms >= BLE_AIM_BUDGET_MS) return BLE_VIEW_R_BUDGET;
    if ((V->on && !streaming) || V->device_usb) return BLE_VIEW_R_BUSY;
    if (!V->device_camera && !tolerant) return BLE_VIEW_R_CAMERA;
    if (!V->device_memory || !V->img || V->img_cap < BLE_VIEW_MAX_JPEG) return BLE_VIEW_R_MEMORY;
    return BLE_VIEW_R_OK;
}

static int transient_gate(int r) { return r == BLE_VIEW_R_NO_STATE || r == BLE_VIEW_R_CAMERA; }

/* the streaming link inside its grace (ble_view_tick) is answered as the stream is: on */
int ble_view_reason(ble_view_t *V, uint32_t now, uint16_t conn, const ble_view_gates_t *g)
{
    const int r = gates(V, now, conn, g, 0);
    if (transient_gate(r) && V->on && V->conn == conn && V->transient && !elapsed(now, V->transient_ms, BLE_VIEW_GRACE_MS))
        return gates(V, now, conn, g, 1);
    return r;
}

uint32_t ble_view_left_s(ble_view_t *V, uint32_t now, const ble_view_gates_t *g)
{
    budget_sync(V, g);
    account(V, now);
    uint32_t left = V->used_ms < BLE_AIM_BUDGET_MS ? BLE_AIM_BUDGET_MS - V->used_ms : 0;
    if (g->hold_live) {
        if (g->hold_left_ms < left) left = g->hold_left_ms;
    } else if (V->on && V->kind == BLE_VIEW_KIND_SETUP) {
        left = 0;   /* a setup stream whose hold has ended */
    }
    return left / 1000u;
}

static void drop_image(ble_view_t *V)
{
    V->img_ready = V->img_started = 0;
    V->img_len = V->img_off = V->pend_len = 0;
}

int ble_view_start(ble_view_t *V, uint32_t now, uint16_t conn, const ble_view_gates_t *g)
{
    const int r = ble_view_reason(V, now, conn, g);
    if (r != BLE_VIEW_R_OK) {
        V->st.refused[r]++;
        return r;
    }
    if (V->on) return BLE_VIEW_R_OK;   /* already on for this link */
    V->on = 1;
    V->kind = g->hold_live ? BLE_VIEW_KIND_SETUP : BLE_VIEW_KIND_REAIM;
    V->conn = conn;
    V->mtu = g->mtu;
    V->acct_ms = now;
    V->frame = 0;
    V->encoding = 0;
    V->have_capture = 0;
    V->aim_new = V->aim_sent = 0;
    V->transient = 0;
    memset(V->unacked, 0, sizeof V->unacked);
    drop_image(V);
    V->token++;   /* an image begun in an earlier stream is never this one's */
    V->st.starts++;
    return BLE_VIEW_R_OK;
}

int ble_view_stop(ble_view_t *V, uint32_t now, int reason)
{
    if (!V->on) return 0;
    account(V, now);
    V->on = 0;
    V->encoding = 0;
    V->token++;
    drop_image(V);
    memset(V->unacked, 0, sizeof V->unacked);
    memset(&V->aim, 0, sizeof V->aim);
    V->aim_new = V->aim_sent = 0;
    if (V->img) memset(V->img, 0, V->img_cap);   /* nothing of the picture stays */
    V->st.stops++;
    if (reason >= 0 && reason < BLE_VIEW_R_COUNT) V->st.ended[reason]++;
    V->last_stop = (uint8_t)(reason >= 0 && reason < BLE_VIEW_R_COUNT ? reason : BLE_VIEW_R_OK);
    return 1;
}

int ble_view_tick(ble_view_t *V, uint32_t now, const ble_view_gates_t *g)
{
    if (!V->on) return BLE_VIEW_R_OK;
    for (int i = 0; i < BLE_VIEW_CREDITS; ++i)
        if (V->unacked[i].used && V->unacked[i].done && elapsed(now, V->unacked[i].at, BLE_VIEW_ACK_WAIT_MS)) {
            V->unacked[i].used = 0;   /* lost: its credit is free again */
            V->st.lost++;
        }
    if (V->encoding && elapsed(now, V->encode_ms, BLE_VIEW_ENCODE_WAIT_MS)) {
        V->encoding = 0;
        V->st.dropped++;
    }
    const int r = gates(V, now, V->conn, g, 0);
    if (!transient_gate(r)) {
        V->transient = 0;
        return r;
    }
    const int hard = gates(V, now, V->conn, g, 1);   /* the gates behind the transient one: at once */
    if (hard != BLE_VIEW_R_OK) return hard;
    if (!V->transient) {
        V->transient = 1;
        V->transient_ms = now;
    }
    return elapsed(now, V->transient_ms, BLE_VIEW_GRACE_MS) ? r : BLE_VIEW_R_OK;
}

int ble_view_on(const ble_view_t *V) { return V->on; }
int ble_view_kind(const ble_view_t *V) { return V->kind; }
int ble_view_conn(const ble_view_t *V) { return V->on ? (int)V->conn : -1; }

void ble_view_set_mtu(ble_view_t *V, uint16_t conn, uint16_t mtu)
{
    if (V->on && V->conn == conn) V->mtu = mtu;
}

void ble_view_ack(ble_view_t *V, uint32_t now, uint8_t frame)
{
    (void)now;
    if (!V->on || frame == 0) return;
    for (int i = 0; i < BLE_VIEW_CREDITS; ++i)
        if (V->unacked[i].used && V->unacked[i].frame == frame) {
            V->unacked[i].used = 0;
            V->st.acks++;
            if (V->img_ready && V->img_frame == frame) drop_image(V);   /* the phone gave it up: send no more of it */
            return;
        }
}

int ble_view_wants_frame(const ble_view_t *V, uint32_t now)
{
    return V->on && !V->encoding && !V->img_ready && n_unacked(V) < BLE_VIEW_CREDITS &&
           (!V->have_capture || elapsed(now, V->last_capture_ms, BLE_VIEW_MIN_PERIOD_MS));
}

uint32_t ble_view_begin_frame(ble_view_t *V, uint32_t now)
{
    if (!ble_view_wants_frame(V, now)) return 0;
    V->encoding = 1;
    V->encode_ms = now;
    V->have_capture = 1;
    V->last_capture_ms = now;
    if (++V->token == 0) V->token = 1;
    V->enc_token = V->token;
    return V->enc_token;
}

int ble_view_put_image(ble_view_t *V, uint32_t now, uint32_t token, const uint8_t *jpeg, size_t len)
{
    return ble_view_put_image_k(V, now, token, jpeg, len, -1);
}

int ble_view_put_image_k(ble_view_t *V, uint32_t now, uint32_t token, const uint8_t *jpeg, size_t len, int k)
{
    (void)now;
    if (!V->on || !V->encoding || token == 0 || token != V->enc_token) return 0;   /* stopped, or another stream's */
    V->encoding = 0;
    if (!jpeg || len == 0 || len > BLE_VIEW_MAX_JPEG || len > V->img_cap) {
        V->st.dropped++;
        return 0;
    }
    memcpy(V->img, jpeg, len);
    V->frame = (uint8_t)(V->frame == 255 ? 1 : V->frame + 1);   /* 1-255, never 0 */
    V->img_frame = V->frame;
    V->img_orient = (uint8_t)(k >= 0 && k <= 3 ? BLE_VIEW_ORIENT_KNOWN | (unsigned)k : 0u);
    V->img_len = (uint16_t)len;
    V->img_off = 0;
    V->img_ready = 1;
    V->img_started = 0;
    return V->img_frame;
}

int ble_view_next(ble_view_t *V, uint32_t now, uint8_t *out, size_t cap, uint16_t *conn)
{
    (void)now;
    if (!V->on || !V->img_ready || V->mtu < BLE_VIEW_MIN_MTU) return 0;
    const unsigned mtu = V->mtu > BLE_VIEW_MAX_MTU ? BLE_VIEW_MAX_MTU : V->mtu;
    const unsigned room = mtu - 3u - 20u - BLE_VIEW_HDR;
    unsigned n = (unsigned)(V->img_len - V->img_off);
    if (n > room) n = room;
    if (cap < BLE_VIEW_HDR + n) return 0;
    if (!V->img_started) {   /* its first record: the image takes a credit until it is acknowledged or lost */
        for (int i = 0; i < BLE_VIEW_CREDITS; ++i)
            if (!V->unacked[i].used) {
                V->unacked[i].used = 1;
                V->unacked[i].done = 0;
                V->unacked[i].frame = V->img_frame;
                V->unacked[i].at = now;
                break;
            }
        V->img_started = 1;
    }
    out[0] = BLE_VIEW_KIND_JPEG;
    out[1] = 1;
    out[2] = V->img_frame;
    out[3] = V->img_orient;
    out[4] = (uint8_t)(V->img_len & 0xff);
    out[5] = (uint8_t)(V->img_len >> 8);
    out[6] = (uint8_t)(V->img_off & 0xff);
    out[7] = (uint8_t)(V->img_off >> 8);
    memcpy(out + BLE_VIEW_HDR, V->img + V->img_off, n);
    V->pend_len = (uint16_t)n;
    V->pend_frame = V->img_frame;
    *conn = V->conn;
    return (int)(BLE_VIEW_HDR + n);
}

void ble_view_sent(ble_view_t *V, uint32_t now, int ok)
{
    if (!ok || !V->on || !V->img_ready || V->pend_frame != V->img_frame || !V->pend_len) return;   /* offered again */
    V->img_off = (uint16_t)(V->img_off + V->pend_len);
    V->st.records++;
    V->st.bytes += V->pend_len;
    V->pend_len = 0;
    if (V->img_off >= V->img_len) {   /* the image is out: its acknowledgement wait starts now */
        for (int i = 0; i < BLE_VIEW_CREDITS; ++i)
            if (V->unacked[i].used && V->unacked[i].frame == V->img_frame) {
                V->unacked[i].done = 1;
                V->unacked[i].at = now;
            }
        V->st.images++;
        drop_image(V);
    }
}

int ble_view_put_aim(ble_view_t *V, uint32_t now, const ble_view_aim_t *a)
{
    (void)now;
    if (!V->on) return 0;
    V->aim = *a;
    V->aim_new = 1;
    return !V->aim_sent || ((a->flags ^ V->last_face) & BLE_AIM_F_FACE) != 0;
}

int ble_view_aim_due(ble_view_t *V, uint32_t now, ble_view_aim_t *a)
{
    if (!V->on || !V->aim_new) return 0;
    const int face_changed = !V->aim_sent || ((V->aim.flags ^ V->last_face) & BLE_AIM_F_FACE) != 0;
    if (!face_changed && !elapsed(now, V->last_aim_ms, BLE_AIM_PERIOD_MS)) return 0;
    *a = V->aim;
    V->aim_new = 0;
    V->aim_sent = 1;
    V->last_face = (uint8_t)(V->aim.flags & BLE_AIM_F_FACE);
    V->last_aim_ms = now;
    V->st.aims++;
    return 1;
}

void ble_view_info(ble_view_t *V, uint32_t now, const ble_view_gates_t *g, ble_view_info_t *info)
{
    memset(info, 0, sizeof *info);
    info->left_s = ble_view_left_s(V, now, g);
    info->on = V->on;
    info->conn = V->on ? (int)V->conn : -1;
    info->unacked = n_unacked(V);
    info->used_ms = V->used_ms;
}

int ble_view_quality(int q, size_t len, int overflow)
{
    if (overflow || len > BLE_VIEW_MAX_JPEG) q -= 15;
    else if (len > BLE_VIEW_JPEG_TARGET) q -= 8;
    else if (len < BLE_VIEW_JPEG_TARGET * 6u / 10u) q += 4;
    return q < BLE_VIEW_Q_MIN ? BLE_VIEW_Q_MIN : q > BLE_VIEW_Q_MAX ? BLE_VIEW_Q_MAX : q;
}

uint8_t ble_view_score_byte(double score, double good_score)
{
    double p = score > 0.0 ? floor(100.0 * score) : 0.0;   /* NaN: 0 */
    const double g = ceil(100.0 * good_score - 1e-9);      /* the lowest byte that reads good */
    if (score >= good_score) {
        if (p < g) p = g;
    } else if (p >= g) {
        p = g - 1.0;
    }
    return (uint8_t)(p < 0.0 ? 0.0 : p > 100.0 ? 100.0 : p);
}

int ble_view_downscale(const uint8_t *rgb565_be, int w, int h, uint8_t *gray)
{
    const int f = w == 4 * BLE_VIEW_W && h == 4 * BLE_VIEW_H ? 4 : w == 2 * BLE_VIEW_W && h == 2 * BLE_VIEW_H ? 2 : 0;
    if (!f) return -1;
    const size_t stride = (size_t)w * 2u;
    for (int oy = 0; oy < BLE_VIEW_H; ++oy) {
        for (int ox = 0; ox < BLE_VIEW_W; ++ox) {
            unsigned sum = 0;
            for (int dy = 0; dy < f; ++dy) {
                const uint8_t *p = rgb565_be + (size_t)(oy * f + dy) * stride + (size_t)(ox * f) * 2u;
                for (int dx = 0; dx < f; ++dx, p += 2) {
                    const unsigned hb = p[0], lb = p[1];
                    sum += (77u * (hb & 0xF8u) + 150u * (((hb & 0x07u) << 5) | ((lb & 0xE0u) >> 3)) + 29u * ((lb & 0x1Fu) << 3)) >> 8;
                }
            }
            gray[oy * BLE_VIEW_W + ox] = (uint8_t)((sum + (unsigned)(f * f) / 2u) / (unsigned)(f * f));
        }
    }
    return 0;
}
