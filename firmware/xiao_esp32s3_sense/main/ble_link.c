/* DashPal BLE link logic (ble_link.h, docs/BLE_PROTOCOL.md section 5).  Pure C99. */
#include "ble_link.h"

#include <math.h>
#include <string.h>

#define EV_MICROSLEEP 0     /* dms/alerts.py EventType order (frozen) */
#define EV_UNRESPONSIVE 2
#define EV_CRITICAL_STAND_DOWN 31

enum { Q_OTHER = 0, Q_STATUS, Q_HELLO, Q_AIM };   /* the kinds but Q_OTHER: one waiting at a time, replaced in place */

typedef struct {
    uint8_t len, kind, pad[2];
    uint32_t token;
    uint8_t buf[BLE_FRAME_MAX];
} qent_t;

typedef struct {
    uint8_t used, authorized, synced, ev_active, wait_resume, in_window, term_sent;
    uint8_t condemned, cond_reason, auth_ext;   /* a terminating verdict (BLE_TERM_*) at condemned_at; a deadline extension */
    uint8_t ending, end_reason;                 /* ble_link_end_after: ended at end_at (no primary, no commands meanwhile) */
    uint32_t end_at;
    uint16_t conn, mtu;
    uint32_t connect_ms, hello_ms;
    uint32_t condemned_at, auth_ext_ms;         /* auth_ext_ms: not disconnected before it (ble_link_note_auth) */
    uint32_t rx_ms;             /* the last valid RX frame of any type (its connect before the first): primary rule 4 */
    uint8_t have_state, st_flags, st_ttl_ds, have_ack;
    uint16_t st_speed_cms;
    uint32_t st_rx_ms, ack_seq;
    uint32_t ev_next;
    uint8_t status_sent, last_state, last_flags;
    uint32_t last_status_ms;
    qent_t q[BLE_LINK_TXQ];
    uint8_t q_head, q_n;
} link_t;

struct ble_link {
    ble_link_cb_t cb;
    void *user;
    uint32_t boot_id;
    uint8_t bond_count;
    uint8_t window, window_src, win_shown;      /* win_shown: the window state BLE_DO_WINDOW last reported */
    uint32_t window_start, window_len;
    uint8_t undo_reopens;       /* reopens after an undo since the window was last opened */
    uint32_t window_gen;        /* counts the window's openings and reopens (the pairing tick restarts its period) */
    int8_t claim;               /* the setup claim: the link index holding it (-1 none), its fixed end, its source, its requests */
    uint8_t claim_src, claim_n;
    uint32_t claim_end;
    uint8_t hold, hold_src;     /* the setup hold: its link (-1 while its phone is away), since when, away since when */
    int8_t hold_link;
    uint32_t hold_started, hold_away_since;
    uint32_t boot_face_ms;      /* face tracked while a boot window was open with no claim or hold (0 at its every opening) */
    uint8_t np_live;            /* the no-phone window: open (source boot) until np_until while no phone is paired and no */
    uint32_t np_until;          /* deliberate window, claim or hold has it (ble_link_no_phone_window) */
    uint32_t budget_gen;
    ble_link_hold_hooks_t hooks;
    uint8_t dev_state, dev_flags, fps_x10, muted;
    int8_t temp_c;
    link_t links[BLE_LINK_MAX_LINKS];
    int primary;
    /* the continuous sound the engine requests (its alert sound code), and the gate (the no-face alert with no live phone:
     * the buzzer silent) */
    uint8_t cont_on, cont_sound, gate;
    /* events */
    uint32_t next_seq, n_ring;
    ble_event_rec_t ring[BLE_LINK_RING];
    /* context and clock */
    uint8_t have_lm, time_synced, chimed;
    uint16_t lm;
    uint32_t lm_rx_ms, last_ping_ms, last_chime_ms;
    int64_t epoch_off;
    uint32_t token_seq;
    ble_link_stats_t st;
    ble_view_t view;            /* the aiming stream */
};

/* ---- small helpers --------------------------------------------------------------------------- */

static int elapsed(uint32_t now, uint32_t t, uint32_t ms) { return (uint32_t)(now - t) >= ms; }
static int seq_lt(uint32_t a, uint32_t b) { return (int32_t)(a - b) < 0; }
static uint32_t oldest_seq(const ble_link_t *L) { return L->next_seq - L->n_ring; }
static void emit(ble_link_t *L, ble_do_t what, uint16_t conn, int arg)
{
    if (L->cb) L->cb(L->user, what, conn, arg);
}

static int find_link(const ble_link_t *L, uint16_t conn)
{
    for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i)
        if (L->links[i].used && L->links[i].conn == conn) return i;
    return -1;
}

static uint32_t ttl_ms(const link_t *k)
{
    uint32_t ds = k->st_ttl_ds < 10 ? 10u : k->st_ttl_ds > 50 ? 50u : k->st_ttl_ds;
    return ds * 100u;
}

static int state_fresh(const link_t *k, uint32_t now) { return k->have_state && !elapsed(now, k->st_rx_ms, BLE_STATE_FRESH_MS); }

/* the window's own time runs (a setup hold keeps the window open whatever its time) */
static int window_timed_open(const ble_link_t *L, uint32_t now) { return L->window && !elapsed(now, L->window_start, L->window_len); }

int ble_link_window_open(const ble_link_t *L, uint32_t now) { return L->hold || window_timed_open(L, now); }

/* a setup claim is live while its link is connected and its fixed end has not come */
static int claim_live(const ble_link_t *L, uint32_t now)
{
    return L->claim >= 0 && L->links[(int)L->claim].used && (int32_t)(L->claim_end - now) > 0;
}

static void terminate_link(ble_link_t *L, int i, int reason)
{
    link_t *k = &L->links[i];
    if (k->term_sent) return;
    k->term_sent = 1;
    L->st.terminated++;
    emit(L, BLE_DO_TERMINATE, k->conn, reason);
}

/* a connected link: authorized and synced (a hello or RESUME on this connection), and not being ended */
static int connected(const link_t *k) { return k->used && k->authorized && k->synced && !k->ending; }

/* a phone is live: the primary link, its last STATE within its TTL - the no-face alert sounds on the buzzer only then
 * (the user's rule: not connected, no alert) */
static int phone_live(const ble_link_t *L, uint32_t now)
{
    if (L->primary < 0) return 0;
    const link_t *k = &L->links[L->primary];
    return k->used && k->have_state && (uint32_t)(now - k->st_rx_ms) <= ttl_ms(k);
}

/* ---- TX queues ------------------------------------------------------------------------------- */

static void enqueue(ble_link_t *L, int i, int kind, const uint8_t *buf, int len)
{
    link_t *k = &L->links[i];
    if (!k->used || !k->synced || len <= 0) return;
    /* one STATUS, one HELLO and one AIM waiting at a time: a newer one replaces it in place */
    if (kind != Q_OTHER) {
        for (int n = 0; n < k->q_n; ++n) {
            qent_t *e = &k->q[(k->q_head + n) % BLE_LINK_TXQ];
            if (e->kind == kind) {
                memcpy(e->buf, buf, (size_t)len);
                e->len = (uint8_t)len;
                /* a new token: if the old content is being notified right now, its tx_done must not
                 * remove the new content, which still has to go out */
                e->token = ++L->token_seq;
                return;
            }
        }
    }
    if (k->q_n >= BLE_LINK_TXQ) {
        L->st.tx_dropped++;
        return;
    }
    qent_t *e = &k->q[(k->q_head + k->q_n) % BLE_LINK_TXQ];
    memcpy(e->buf, buf, (size_t)len);
    e->len = (uint8_t)len;
    e->kind = (uint8_t)kind;
    e->token = ++L->token_seq;
    k->q_n++;
}

static void send_frame(ble_link_t *L, int i, int type, const int64_t *v)
{
    uint8_t buf[BLE_FRAME_MAX];
    const int kind = type == BLE_STATUS ? Q_STATUS : type == BLE_HELLO ? Q_HELLO : type == BLE_AIM ? Q_AIM : Q_OTHER;
    enqueue(L, i, kind, buf, ble_pack(type, v, buf));
}

static void send_hello(ble_link_t *L, uint32_t now, int i)
{
    const int64_t v[] = {L->boot_id, L->next_seq, oldest_seq(L), now};
    send_frame(L, i, BLE_HELLO, v);
}

static int alert_active(const ble_link_t *L) { return L->cont_on && !L->muted; }

static uint8_t status_flags(const ble_link_t *L, uint32_t now, int i)
{
    uint8_t f = (uint8_t)(L->dev_flags & (BLE_SF_CALIBRATED | BLE_SF_LIVE | BLE_SF_REAIM));
    if (L->muted) f |= BLE_SF_MUTED;
    if (ble_link_window_open(L, now)) f |= BLE_SF_PAIRING;
    if (L->time_synced) f |= BLE_SF_TIME_SYNCED;
    if (L->primary == i) f |= BLE_SF_PRIMARY;
    if (alert_active(L) && !L->gate) f |= BLE_SF_BUZZER;
    return f;
}

static void send_status(ble_link_t *L, uint32_t now, int i)
{
    link_t *k = &L->links[i];
    const uint8_t f = status_flags(L, now, i);
    const int64_t v[] = {now, L->dev_state, f, L->fps_x10, L->temp_c, L->bond_count};
    send_frame(L, i, BLE_STATUS, v);
    k->status_sent = 1;
    k->last_state = L->dev_state;
    k->last_flags = f;
    k->last_status_ms = now;
}

/* STATUS on a change of state / flags (per link), and periodically to links with a recent STATE (every
 * BLE_STATUS_ALERT_PERIOD_MS while an alert sounds) */
static void status_check(ble_link_t *L, uint32_t now)
{
    const uint32_t period = alert_active(L) ? BLE_STATUS_ALERT_PERIOD_MS : BLE_STATUS_PERIOD_MS;
    for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i) {
        link_t *k = &L->links[i];
        if (!k->used || !k->synced) continue;
        if (!k->status_sent || k->last_state != L->dev_state || k->last_flags != status_flags(L, now, i) ||
            (state_fresh(k, now) && elapsed(now, k->last_status_ms, period)))
            send_status(L, now, i);
    }
}

/* ---- the alert sound -------------------------------------------------------------------------- */
/* Every alert sound plays on the buzzer; no alert goes to a phone.  The one exception to the buzzer is the no-face alert
 * (sound 6): it needs a live phone's speed, so the gate holds it silent while no phone is live (a disconnect, or the
 * primary's STATE older than its TTL: within one tick) and opens again, the rhythm in phase, when one is. */
static void update_gate(ble_link_t *L, uint32_t now)
{
    const int g = alert_active(L) && L->cont_sound == BLE_SOUND_NO_FACE && !phone_live(L, now);
    if (g != L->gate) {
        L->gate = (uint8_t)g;
        emit(L, BLE_DO_GATE, 0, g);
    }
}

int ble_link_on_sound(ble_link_t *L, uint32_t now, uint8_t cont_sound)
{
    L->cont_on = cont_sound != 0;
    L->cont_sound = cont_sound;
    update_gate(L, now);
    status_check(L, now);
    return L->gate;
}

void ble_link_set_muted(ble_link_t *L, uint32_t now, int muted)
{
    L->muted = (uint8_t)(muted != 0);
    update_gate(L, now);
    status_check(L, now);
}

/* ---- the aiming stream (ble_view.c) ---------------------------------------------------------- */

/* the gates' inputs for link i */
static void view_gates(const ble_link_t *L, uint32_t now, int i, ble_view_gates_t *g)
{
    memset(g, 0, sizeof *g);
    const link_t *k = &L->links[i];
    g->hold_live = L->hold;
    g->hold_link = L->hold && L->hold_link == i;
    g->hold_command = L->hold_src == BLE_WSRC_COMMAND;
    if (L->hold) {
        const uint32_t used = now - L->hold_started;
        g->hold_left_ms = used < BLE_HOLD_MAX_MS ? BLE_HOLD_MAX_MS - used : 0;
    }
    g->paired = k->authorized && !k->ending && !k->condemned && !k->term_sent && !(L->hold && L->hold_link == i);
    g->mtu = k->mtu;
    g->own_fresh = k->have_state && !elapsed(now, k->st_rx_ms, BLE_VIEW_STATE_FRESH_MS);
    for (int j = 0; j < BLE_LINK_MAX_LINKS; ++j) {   /* any authenticated link's fresh STATE */
        const link_t *o = &L->links[j];
        if (!o->used || !o->authorized || !o->have_state || elapsed(now, o->st_rx_ms, BLE_VIEW_STATE_FRESH_MS)) continue;
        if (o->st_flags & BLE_ST_DRIVE_ACTIVE) g->drive = 1;
        if ((o->st_flags & BLE_ST_SPEED_VALID) && o->st_speed_cms >= BLE_AIM_MOVING_CMS) g->moving = 1;
    }
    g->budget_gen = L->budget_gen;
}

static void view_state(ble_link_t *L, uint32_t now, int i, int on, int reason)
{
    ble_view_gates_t g;
    view_gates(L, now, i, &g);
    const uint32_t left = ble_view_left_s(&L->view, now, &g);
    const int64_t v[] = {on, reason, left > 65535u ? 65535u : left};
    send_frame(L, i, BLE_VIEW_STATE, v);
}

/* stop the stream (no-op when off); tell its link why when it can still hear it */
static void view_stop(ble_link_t *L, uint32_t now, int reason, int tell)
{
    if (!ble_view_on(&L->view)) return;
    const uint16_t conn = (uint16_t)ble_view_conn(&L->view);
    ble_view_stop(&L->view, now, reason);
    emit(L, BLE_DO_VIEW, conn, 0);
    const int i = find_link(L, conn);
    if (tell && i >= 0) view_state(L, now, i, 0, reason);
}

/* the stream's gates and its AIM, after anything that may change them */
static void view_check(ble_link_t *L, uint32_t now)
{
    if (!ble_view_on(&L->view)) return;
    const int i = find_link(L, (uint16_t)ble_view_conn(&L->view));
    if (i < 0 || !L->links[i].authorized || L->links[i].term_sent) {   /* its link is gone: nobody to tell */
        view_stop(L, now, BLE_VIEW_R_HOLD_ENDED, 0);
        return;
    }
    ble_view_gates_t g;
    view_gates(L, now, i, &g);
    const int r = ble_view_tick(&L->view, now, &g);
    if (r != BLE_VIEW_R_OK) {
        view_stop(L, now, r, 1);
        return;
    }
    ble_view_aim_t a;
    if (ble_view_aim_due(&L->view, now, &a)) {
        const int64_t v[] = {a.seq, a.score, a.hint, a.flags, a.iod, a.yaw, a.pitch};
        send_frame(L, i, BLE_AIM, v);
    }
}

/* COMMAND 10: arg 1 start (whole pictures), 3 start (compact pictures too), 0 stop, 2 query; every one answered VIEW_STATE */
static void view_command(ble_link_t *L, uint32_t now, int i, int arg)
{
    const uint16_t conn = L->links[i].conn;
    ble_view_gates_t g;
    view_gates(L, now, i, &g);
    switch (arg) {
    case BLE_VIEW_STOP:
        if (ble_view_conn(&L->view) == (int)conn) view_stop(L, now, BLE_VIEW_R_OK, 0);
        view_state(L, now, i, 0, BLE_VIEW_R_OK);
        break;
    case BLE_VIEW_START:
    case BLE_VIEW_START_COMPACT: {   /* on a running stream: its mode switches */
        const int was = ble_view_on(&L->view);
        const int r = ble_view_start_mode(&L->view, now, conn, &g, arg == BLE_VIEW_START_COMPACT);
        if (r == BLE_VIEW_R_OK && !was) emit(L, BLE_DO_VIEW, conn, ble_view_kind(&L->view));   /* 1 setup, 2 re-aim */
        view_state(L, now, i, r == BLE_VIEW_R_OK, r);
        break;
    }
    case BLE_VIEW_QUERY: {
        const int r = ble_view_reason(&L->view, now, conn, &g);
        view_state(L, now, i, r == BLE_VIEW_R_OK, r);
        break;
    }
    default: L->st.cmd_ignored++; break;
    }
}

/* ---- links ----------------------------------------------------------------------------------- */

/* 1: link i beats the candidate best for a STATE rule of pick_primary (the current primary first, else the newer STATE) */
static int state_beats(const ble_link_t *L, int best, int i)
{
    if (best < 0) return 1;
    if (best == L->primary) return 0;
    if (i == L->primary) return 1;
    return (int32_t)(L->links[i].st_rx_ms - L->links[best].st_rx_ms) > 0;
}

/* The primary link among the connected ones, by the first rule that has a candidate: (1) a STATE under
 * BLE_STATE_FRESH_MS old with drive_active, (2) any STATE under BLE_STATE_FRESH_MS old, in both the current primary if it
 * qualifies, else the newest STATE; (3) the current primary, while it stays connected; (4) the link heard from last (any
 * valid RX frame).  So a phone in a drive wins, a phone that reports beats one gone quiet in the background, and two quiet
 * phones keep the current one.  STATE bits 0 and 1 (can_play, buzzer_too) play no part. */
static void pick_primary(ble_link_t *L, uint32_t now)
{
    int cand[4] = {-1, -1, -1, -1};   /* rules 1-4 */
    for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i) {
        const link_t *k = &L->links[i];
        if (!connected(k)) continue;
        const int fresh = state_fresh(k, now);
        if (fresh && (k->st_flags & BLE_ST_DRIVE_ACTIVE) && state_beats(L, cand[0], i)) cand[0] = i;
        if (fresh && state_beats(L, cand[1], i)) cand[1] = i;
        if (i == L->primary) cand[2] = i;
        if (cand[3] < 0 || (int32_t)(k->rx_ms - L->links[cand[3]].rx_ms) > 0) cand[3] = i;
    }
    L->primary = -1;
    for (int r = 0; r < 4 && L->primary < 0; ++r) L->primary = cand[r];
}

static void refresh(ble_link_t *L, uint32_t now)
{
    pick_primary(L, now);
    update_gate(L, now);
    status_check(L, now);
}

void ble_link_on_connect(ble_link_t *L, uint32_t now, uint16_t conn)
{
    int i = find_link(L, conn);
    if (i < 0)
        for (int n = 0; n < BLE_LINK_MAX_LINKS && i < 0; ++n)
            if (!L->links[n].used) i = n;
    if (i < 0) {   /* both link slots taken */
        L->st.terminated++;
        emit(L, BLE_DO_TERMINATE, conn, BLE_TERM_AUTH);
        return;
    }
    link_t *k = &L->links[i];
    memset(k, 0, sizeof *k);
    k->used = 1;
    k->conn = conn;
    k->connect_ms = now;
    k->rx_ms = now;
    k->mtu = 23;
    k->in_window = (uint8_t)ble_link_window_open(L, now);
}

void ble_link_on_disconnect(ble_link_t *L, uint32_t now, uint16_t conn)
{
    const int i = find_link(L, conn);
    if (i < 0) return;
    if (L->claim == i) L->claim = -1;               /* its setup claim ends with it */
    if (ble_view_conn(&L->view) == (int)conn) view_stop(L, now, BLE_VIEW_R_HOLD_ENDED, 0);   /* its stream with it */
    if (L->hold && L->hold_link == i) {             /* the hold's phone is away: undone unless it is back within the grace */
        L->hold_link = -1;
        L->hold_away_since = now;
    }
    memset(&L->links[i], 0, sizeof L->links[i]);   /* gone: nothing more is queued for it */
    if (L->primary == i) L->primary = -1;
    refresh(L, now);                                /* another primary, the no-face gate */
}

void ble_link_on_security(ble_link_t *L, uint32_t now, uint16_t conn, int authorized)
{
    const int i = find_link(L, conn);
    if (i < 0) return;
    link_t *k = &L->links[i];
    k->authorized = (uint8_t)(authorized != 0);
    if (!k->authorized) {
        if (ble_view_conn(&L->view) == (int)conn) view_stop(L, now, BLE_VIEW_R_HOLD_ENDED, 0);
        k->synced = 0;
        k->q_n = 0;
        k->ev_active = k->wait_resume = 0;
    } else if (L->claim == i) {
        L->claim = -1;   /* a claim holder that authenticated without pairing: its claim is used up */
    }
    refresh(L, now);
}

void ble_link_drop_session(ble_link_t *L, uint32_t now, uint16_t conn) { ble_link_on_security(L, now, conn, 0); }

void ble_link_on_rekey(ble_link_t *L, uint32_t now, uint16_t conn)
{
    const int i = find_link(L, conn);
    if (i < 0) return;
    link_t *k = &L->links[i];
    if (ble_view_conn(&L->view) == (int)conn) view_stop(L, now, BLE_VIEW_R_HOLD_ENDED, 0);   /* the phone starts it again */
    k->synced = 0;   /* nothing is queued to it until its next COMMAND 7 */
    k->q_n = 0;
    k->ev_active = k->wait_resume = 0;
    refresh(L, now);
}

static void window_sync(ble_link_t *L, uint32_t now);

int ble_link_on_paired(ble_link_t *L, uint32_t now, uint16_t conn)
{
    const int i = find_link(L, conn);
    if (i < 0 || !claim_live(L, now) || L->claim != i || L->hold) return 0;
    L->claim = -1;                    /* the claim becomes the setup hold */
    L->hold = 1;
    L->hold_link = (int8_t)i;
    L->hold_src = L->claim_src;
    L->hold_started = now;
    L->chimed = 1;
    L->last_chime_ms = now;
    emit(L, BLE_DO_PAIRED_CHIME, conn, 0);
    ble_link_note_auth(L, now, conn, BLE_AUTH_NOTE_PAIRED);   /* 10 s from now for its first session */
    window_sync(L, now);              /* the hold keeps the window open, also past its time */
    view_check(L, now);               /* a paired phone's re-aim stops at once: the camera is this setup's now */
    status_check(L, now);
    return 1;
}

void ble_link_hold_rejoin(ble_link_t *L, uint32_t now, uint16_t conn)
{
    (void)now;
    const int i = find_link(L, conn);
    if (i >= 0 && L->hold) L->hold_link = (int8_t)i;
}

int ble_link_hold_live(const ble_link_t *L) { return L->hold; }

void ble_link_hold_info(const ble_link_t *L, uint32_t now, ble_link_hold_info_t *h)
{
    memset(h, 0, sizeof *h);
    h->conn = -1;
    if (!L->hold) return;
    h->live = 1;
    if (L->hold_link >= 0) h->conn = L->links[(int)L->hold_link].conn;
    h->src = L->hold_src;
    const uint32_t used = now - L->hold_started;
    h->left_ms = used < BLE_HOLD_MAX_MS ? BLE_HOLD_MAX_MS - used : 0;
}

int ble_link_busy_for(const ble_link_t *L, uint32_t now, uint16_t conn)
{
    if (claim_live(L, now) && L->links[(int)L->claim].conn != conn) return 1;
    return L->hold && (L->hold_link < 0 || L->links[(int)L->hold_link].conn != conn);
}

uint16_t ble_link_adv_uuid(const ble_link_t *L, uint32_t now)
{
    if (L->hold || claim_live(L, now)) return BLE_UUID_PAIRING_SETUP;
    if (ble_link_window_open(L, now)) return L->bond_count ? BLE_UUID_PAIRING_OPEN : BLE_UUID_PAIRING;
    return BLE_UUID_SVC;
}

void ble_link_end_after(ble_link_t *L, uint32_t now, uint16_t conn, uint32_t ms, int reason)
{
    const int i = find_link(L, conn);
    if (i < 0 || L->links[i].term_sent) return;
    link_t *k = &L->links[i];
    if (!k->ending || (int32_t)(now + ms - k->end_at) < 0) {
        k->end_at = now + ms;
        k->end_reason = (uint8_t)reason;
    }
    k->ending = 1;
    if (ble_view_conn(&L->view) == (int)conn) view_stop(L, now, BLE_VIEW_R_HOLD_ENDED, 1);
    if (L->primary == i) L->primary = -1;
    refresh(L, now);   /* it is no primary any more */
}

void ble_link_note_face(ble_link_t *L, uint32_t now, uint32_t ms)
{
    if (!ms || L->hold || claim_live(L, now) || L->window_src != BLE_WSRC_BOOT || !window_timed_open(L, now)) return;
    L->boot_face_ms = L->boot_face_ms + ms < L->boot_face_ms ? 0xFFFFFFFFu : L->boot_face_ms + ms;
    if (L->boot_face_ms >= BLE_WINDOW_FACE_CLOSE_MS) ble_link_close_window(L, now);   /* a driver is using it: no stranger now */
}

uint32_t ble_link_budget_gen(const ble_link_t *L) { return L->budget_gen; }

int ble_link_claim_check(ble_link_t *L, uint32_t now, uint16_t conn)
{
    const int i = find_link(L, conn);
    if (i < 0 || L->links[i].term_sent || L->links[i].ending) return BLE_ID_CLOSED;   /* not in the table, or being ended */
    const int holder = claim_live(L, now) ? L->claim : -1;
    if (holder == i) return L->claim_n >= BLE_PAIR_PER_CLAIM ? BLE_ID_SPENT : BLE_ID_OK;
    if (!ble_link_window_open(L, now)) return BLE_ID_CLOSED;
    if (holder >= 0 || L->hold) {                               /* another phone is setting the dashcam up */
        L->st.claim_busy++;
        return BLE_ID_BUSY;
    }
    return BLE_ID_OK;
}

int ble_link_take_claim(ble_link_t *L, uint32_t now, uint16_t conn)
{
    const int i = find_link(L, conn);
    const int rc = ble_link_claim_check(L, now, conn);
    if (rc == BLE_ID_OK && L->claim != i) {   /* taken now: its end is fixed (a holder taking it again keeps it) */
        L->claim = (int8_t)i;
        L->claim_end = now + BLE_CLAIM_MS;
        L->claim_src = L->window_src;
        L->claim_n = 0;
    }
    if (rc == BLE_ID_OK) L->claim_n++;
    return rc;
}

void ble_link_condemn(ble_link_t *L, uint32_t now, uint16_t conn, int reason)
{
    const int i = find_link(L, conn);
    if (i < 0 || L->links[i].condemned) return;
    L->links[i].condemned = 1;
    L->links[i].cond_reason = (uint8_t)reason;
    L->links[i].condemned_at = now;
}

int ble_link_condemned(const ble_link_t *L, uint16_t conn)
{
    const int i = find_link(L, conn);
    return i >= 0 && L->links[i].condemned;
}

void ble_link_note_auth(ble_link_t *L, uint32_t now, uint16_t conn, int kind)
{
    const int i = find_link(L, conn);
    if (i < 0) return;
    link_t *k = &L->links[i];
    const uint32_t until = kind == BLE_AUTH_NOTE_PAIRED ? now + BLE_AUTH_SESSION_MS : k->connect_ms + BLE_AUTH_SESSION_MS;
    if (!k->auth_ext || (int32_t)(until - k->auth_ext_ms) > 0) {
        k->auth_ext = 1;
        k->auth_ext_ms = until;
    }
}

void ble_link_terminate(ble_link_t *L, uint32_t now, uint16_t conn, int reason)
{
    const int i = find_link(L, conn);
    if (i < 0 || L->links[i].term_sent) return;
    link_t *k = &L->links[i];
    if (ble_view_conn(&L->view) == (int)conn) view_stop(L, now, BLE_VIEW_R_HOLD_ENDED, 0);
    if (k->authorized) {   /* the dashcam ends it: nothing more goes to it */
        k->authorized = k->synced = 0;
        k->q_n = 0;
        k->ev_active = k->wait_resume = 0;
    }
    if (L->claim == i) L->claim = -1;
    terminate_link(L, i, reason);
    refresh(L, now);
}

int ble_link_holds_claim(const ble_link_t *L, uint32_t now, uint16_t conn)
{
    const int i = find_link(L, conn);
    return i >= 0 && claim_live(L, now) && L->claim == i;
}

int ble_link_claim_conn(const ble_link_t *L, uint32_t now, uint16_t *conn)
{
    if (!claim_live(L, now)) return 0;
    if (conn) *conn = L->links[(int)L->claim].conn;
    return 1;
}

static void hello(ble_link_t *L, uint32_t now, int i)
{
    link_t *k = &L->links[i];
    k->synced = 1;
    send_hello(L, now, i);
    send_status(L, now, i);
    k->ev_active = 0;                                 /* live events wait for RESUME (or BLE_RESUME_WAIT_MS) */
    k->wait_resume = 1;
    k->hello_ms = now;
}

static void resume(ble_link_t *L, uint32_t now, int i, uint32_t boot_id, uint32_t next_seq)
{
    link_t *k = &L->links[i];
    k->synced = 1;
    send_hello(L, now, i);
    send_status(L, now, i);
    const uint32_t oldest = oldest_seq(L);
    uint32_t start = oldest;
    if (boot_id == L->boot_id && !seq_lt(L->next_seq, next_seq)) start = seq_lt(next_seq, oldest) ? oldest : next_seq;
    k->ev_next = start;
    k->ev_active = 1;
    k->wait_resume = 0;
}

static void setup_result(ble_link_t *L, int i, int op, int code)
{
    const int64_t v[] = {op, code, L->bond_count};
    send_frame(L, i, BLE_SETUP_RESULT, v);
}

/* COMMAND 8 (setup done): from the hold's link, commit it (the window closes); from any other authenticated link it is
 * already committed (an answer lost): R_OK and nothing changes */
static void setup_done(ble_link_t *L, uint32_t now, int i)
{
    if (!L->hold || L->hold_link != i) {
        setup_result(L, i, BLE_OP_SETUP_DONE, BLE_AUTH_R_OK);
        return;
    }
    const int code = L->hooks.commit ? L->hooks.commit(L->hooks.user, now, L->links[i].conn) : BLE_AUTH_R_OK;
    if (code == BLE_AUTH_R_OK) {
        L->hold = 0;
        L->hold_link = -1;
        L->st.hold_commit++;
        view_stop(L, now, BLE_VIEW_R_HOLD_ENDED, 1);   /* the picture ends with the setup */
        ble_link_close_window(L, now);   /* one window admits one phone */
    }
    setup_result(L, i, BLE_OP_SETUP_DONE, code);
}

/* COMMAND 9 (setup cancel), and COMMAND 4 from the hold's link: SETUP_RESULT first, then the undo (the link ends 1 s later) */
static void setup_cancel(ble_link_t *L, uint32_t now, int i)
{
    if (!L->hold || L->hold_link != i) {
        setup_result(L, i, BLE_OP_SETUP_CANCEL, BLE_AUTH_R_NOT_NOW);
        return;
    }
    setup_result(L, i, BLE_OP_SETUP_CANCEL, BLE_AUTH_R_OK);
    ble_link_undo(L, now, BLE_UNDO_CANCEL);
}

static void command(ble_link_t *L, uint32_t now, int i, int op, int arg)
{
    const uint16_t conn = L->links[i].conn;
    const int holds = L->hold && L->hold_link == i;
    switch (op) {
    case BLE_OP_IDENTIFY: emit(L, BLE_DO_IDENTIFY, conn, 0); break;   /* authorized: the sound */
    case BLE_OP_RECALIBRATE: emit(L, BLE_DO_RECALIBRATE, conn, 0); break;
    case BLE_OP_PAIR_WINDOW:                                           /* Add another phone: no aiming in this window */
        if (holds) L->st.cmd_ignored++;                                /* (a phone still being set up adds nobody) */
        else ble_link_open_window(L, now, BLE_WINDOW_MS, BLE_WSRC_COMMAND);
        break;
    case BLE_OP_FORGET:
        if (holds) {
            setup_cancel(L, now, i);
        } else {   /* its record goes on the device's task; until then the link is being ended: no primary, no more
                    * commands, and no PAIR_OPEN on it (a pairing there would drop its session, and the forget with it) */
            emit(L, BLE_DO_FORGET, conn, 0);
            ble_link_end_after(L, now, conn, BLE_END_AFTER_MS, BLE_TERM_FORGET);
        }
        break;
    case BLE_OP_SETUP_DONE: setup_done(L, now, i); break;
    case BLE_OP_SETUP_CANCEL: setup_cancel(L, now, i); break;
    case BLE_OP_PAIR_CONFIRM: {
        if (!L->chimed || elapsed(now, L->last_chime_ms, BLE_PAIRED_CHIME_MS)) {
            L->chimed = 1;
            L->last_chime_ms = now;
            emit(L, BLE_DO_PAIRED_CHIME, conn, 0);
        }
        const int64_t v[] = {L->bond_count};
        send_frame(L, i, BLE_PAIRED, v);
        break;
    }
    case BLE_OP_TEST_SOUND:
        if (arg >= BLE_SOUND_GLANCE && arg <= BLE_SOUND_CHIME && !alert_active(L)) emit(L, BLE_DO_TEST_SOUND, conn, arg);
        else L->st.cmd_ignored++;
        break;
    case BLE_OP_HELLO: hello(L, now, i); break;
    case BLE_OP_AIM: view_command(L, now, i, arg); break;
    case BLE_OP_VIEW_ACK:
        if (ble_view_conn(&L->view) == (int)conn) ble_view_ack(&L->view, now, (uint8_t)arg);
        else L->st.cmd_ignored++;
        break;
    default: L->st.cmd_ignored++; break;
    }
}

void ble_link_on_rx(ble_link_t *L, uint32_t now, uint16_t conn, const uint8_t *buf, size_t len)
{
    L->st.rx_frames++;
    const int i = find_link(L, conn);
    if (i < 0 || !L->links[i].authorized || L->links[i].ending) {
        L->st.rx_unauthorized++;
        return;
    }
    link_t *k = &L->links[i];
    int type;
    int64_t v[BLE_MAX_FIELDS];
    if (ble_unpack(buf, len, BLE_DIR_RX, &type, v) != BLE_OK) {
        L->st.rx_bad++;
        return;
    }
    k->rx_ms = now;   /* heard from: primary rule 4 (a malformed or unauthorized frame never counts) */
    switch (type) {
    case BLE_STATE:
        k->have_state = 1;
        k->st_flags = (uint8_t)v[BF_STATE_FLAGS];
        k->st_ttl_ds = (uint8_t)v[BF_STATE_TTL_DS];
        k->st_speed_cms = (uint16_t)v[BF_STATE_SPEED_CMS];
        k->st_rx_ms = now;
        if (v[BF_STATE_LOCAL_MIN] < 1440) {
            L->have_lm = 1;
            L->lm = (uint16_t)v[BF_STATE_LOCAL_MIN];
            L->lm_rx_ms = now;
        }
        if ((uint32_t)v[BF_STATE_BOOT_ID] == L->boot_id && v[BF_STATE_ACK_SEQ] != 0) {
            k->have_ack = 1;
            if (seq_lt(k->ack_seq, (uint32_t)v[BF_STATE_ACK_SEQ])) k->ack_seq = (uint32_t)v[BF_STATE_ACK_SEQ];
        }
        refresh(L, now);
        view_check(L, now);   /* a phone reporting the car moving or a drive stops the picture at once */
        break;
    case BLE_ACK:
        if ((uint32_t)v[BF_ACK_BOOT_ID] == L->boot_id) {
            k->have_ack = 1;
            if (seq_lt(k->ack_seq, (uint32_t)v[BF_ACK_ACK_SEQ])) k->ack_seq = (uint32_t)v[BF_ACK_ACK_SEQ];
        } else {
            L->st.rx_ack_ignored++;
        }
        break;
    case BLE_ALERT_ACK: L->st.rx_ack_ignored++; break;   /* no alert goes to a phone: an older app's answer, ignored */
    case BLE_TIME_PING: {
        const int64_t off = v[BF_PING_EPOCH_MS] - (int64_t)now;
        /* the phone's send time over our receive time: the shortest delay in a burst gives the largest offset */
        if (!L->time_synced || elapsed(now, L->last_ping_ms, BLE_PING_BURST_MS) || off > L->epoch_off) L->epoch_off = off;
        L->time_synced = 1;
        L->last_ping_ms = now;
        const int64_t e[] = {v[BF_PING_REQ_ID], now};
        send_frame(L, i, BLE_TIME_ECHO, e);
        status_check(L, now);
        break;
    }
    case BLE_RESUME: resume(L, now, i, (uint32_t)v[BF_RESUME_BOOT_ID], (uint32_t)v[BF_RESUME_NEXT_SEQ]); refresh(L, now); break;
    case BLE_COMMAND: command(L, now, i, (int)v[BF_COMMAND_OP], (int)v[BF_COMMAND_ARG]); refresh(L, now); break;
    default: L->st.rx_bad++; break;
    }
}

/* ---- pairing window -------------------------------------------------------------------------- */

/* BLE_DO_WINDOW on every change of the window's state (its time, a hold, an open or a close) */
static void window_sync(ble_link_t *L, uint32_t now)
{
    const int open = ble_link_window_open(L, now);
    if (open == L->win_shown) return;
    L->win_shown = (uint8_t)open;
    emit(L, BLE_DO_WINDOW, 0, open);
}

/* after a cancel or an expiry: the window until the later of its own end and now + BLE_WINDOW_MS, with the hold's source,
 * at most BLE_UNDO_REOPEN_MAX times per opening (then it keeps its own end, closed if that has passed) */
static void reopen(ble_link_t *L, uint32_t now, uint8_t src)
{
    if (L->undo_reopens >= BLE_UNDO_REOPEN_MAX) return;
    L->undo_reopens++;
    if (!window_timed_open(L, now) || (int32_t)(now + BLE_WINDOW_MS - (L->window_start + L->window_len)) > 0) {
        L->window = 1;
        L->window_start = now;
        L->window_len = BLE_WINDOW_MS;
    }
    L->window_src = src;
    L->window_gen++;
}

void ble_link_undo(ble_link_t *L, uint32_t now, int cause)
{
    if (!L->hold) return;
    const int hl = L->hold_link;
    const uint8_t src = L->hold_src;
    view_stop(L, now, BLE_VIEW_R_HOLD_ENDED, 1);   /* the picture ends with the setup (before the link's end) */
    L->hold = 0;
    L->hold_link = -1;
    L->st.hold_undo++;
    if (L->hooks.undo) L->hooks.undo(L->hooks.user, now, cause);   /* the provisional phone is forgotten */
    emit(L, BLE_DO_UNDO, hl >= 0 ? L->links[hl].conn : 0, cause);
    if (cause == BLE_UNDO_CANCEL || cause == BLE_UNDO_EXPIRED || cause == BLE_UNDO_MAX) reopen(L, now, src);
    if (hl >= 0 && cause != BLE_UNDO_WIPE) ble_link_end_after(L, now, L->links[hl].conn, BLE_END_AFTER_MS, BLE_TERM_CLAIM);
    window_sync(L, now);
    status_check(L, now);
}

void ble_link_open_window(ble_link_t *L, uint32_t now, uint32_t ms, int src)
{
    ble_link_undo(L, now, BLE_UNDO_WINDOW);   /* opening ends a setup in progress (the owner's double press breaks a stuck one) */
    const int was = window_timed_open(L, now);
    const uint32_t left = was ? L->window_len - (uint32_t)(now - L->window_start) : 0;
    /* the no-phone window gives way to a deliberate one for that one's own time, and goes on after it (np_check) */
    const int np_gives_way = was && L->window_src == BLE_WSRC_BOOT && L->np_live && src != BLE_WSRC_BOOT;
    L->claim = -1;                            /* ... and any setup claim */
    if (src == BLE_WSRC_BOOT && (!was || L->window_src != BLE_WSRC_BOOT)) L->boot_face_ms = 0;   /* a boot window anew */
    if (!was || ms > left || np_gives_way) {
        L->window = 1;
        L->window_start = now;
        L->window_len = ms;
    }
    L->window_src = (uint8_t)src;
    L->window_gen++;
    L->undo_reopens = 0;
    if (src == BLE_WSRC_BUTTON || src == BLE_WSRC_CONSOLE) L->budget_gen++;
    window_sync(L, now);
    status_check(L, now);
}

void ble_link_close_window(ble_link_t *L, uint32_t now)
{
    ble_link_undo(L, now, BLE_UNDO_WINDOW);
    L->window = 0;
    L->np_live = 0;  /* the no-phone window too */
    L->claim = -1;   /* an explicit close ends the setup claim too (a timeout does not: ble_link_tick) */
    window_sync(L, now);
    status_check(L, now);
}

/* the button's single press: the window's time is up now, as at its timeout (a setup claim keeps its own end, a setup hold
 * keeps the window open until it commits or is undone), and an undo after it reopens nothing */
void ble_link_end_window(ble_link_t *L, uint32_t now)
{
    L->window = 0;
    L->np_live = 0;   /* a single press ends the no-phone window as well as a deliberate one */
    L->undo_reopens = BLE_UNDO_REOPEN_MAX;
    window_sync(L, now);
    status_check(L, now);
}

/* The no-phone window (ble_link_no_phone_window), when its turn comes: no phone paired, its time not over, and no window,
 * claim or hold has the dashcam now.  Opened with source boot until np_until (its face count starts again). */
static void np_check(ble_link_t *L, uint32_t now)
{
    if (!L->np_live) return;
    if (L->bond_count || (int32_t)(L->np_until - now) <= 0) {
        L->np_live = 0;
        return;
    }
    if (L->hold || claim_live(L, now) || window_timed_open(L, now)) return;
    L->window = 1;
    L->window_start = now;
    L->window_len = L->np_until - now;
    L->window_src = BLE_WSRC_BOOT;
    L->window_gen++;
    L->undo_reopens = 0;
    L->boot_face_ms = 0;
}

void ble_link_no_phone_window(ble_link_t *L, uint32_t now, uint32_t ms)
{
    if (!ms) return;
    const uint32_t until = now + ms;
    if (!L->np_live || (int32_t)(until - L->np_until) > 0) L->np_until = until;   /* never shortened */
    L->np_live = 1;
    if (window_timed_open(L, now) && L->window_src == BLE_WSRC_BOOT && (int32_t)(L->np_until - (L->window_start + L->window_len)) > 0)
        L->window_len = L->np_until - L->window_start;   /* the boot window open now runs to the new end */
    np_check(L, now);
    window_sync(L, now);
    status_check(L, now);
}

int ble_link_no_phone_left_ms(const ble_link_t *L, uint32_t now)
{
    if (!L->np_live || L->bond_count || (int32_t)(L->np_until - now) <= 0) return 0;
    return (int)(L->np_until - now);
}

int ble_link_window_src(const ble_link_t *L) { return L->window_src; }
uint32_t ble_link_window_gen(const ble_link_t *L) { return L->window_gen; }

/* ---- timers ---------------------------------------------------------------------------------- */

void ble_link_tick(ble_link_t *L, uint32_t now)
{
    if (L->window && !window_timed_open(L, now)) L->window = 0;
    /* the setup hold: its phone away for the grace, or its whole time used (the phone, if connected, is told first) */
    if (L->hold && L->hold_link < 0 && elapsed(now, L->hold_away_since, BLE_HOLD_GRACE_MS)) {
        ble_link_undo(L, now, BLE_UNDO_EXPIRED);
    } else if (L->hold && elapsed(now, L->hold_started, BLE_HOLD_MAX_MS)) {
        view_stop(L, now, BLE_VIEW_R_HOLD_ENDED, 1);   /* VIEW_STATE(0, hold_ended) before the SETUP_RESULT */
        if (L->hold_link >= 0) setup_result(L, L->hold_link, BLE_OP_SETUP_CANCEL, BLE_AUTH_R_EXPIRED);
        ble_link_undo(L, now, BLE_UNDO_MAX);
    }
    np_check(L, now);   /* no phone paired: the silent window goes on after a deliberate window, a claim or a hold */
    window_sync(L, now);
    /* a setup claim at its fixed end: dropped, and its link (still not authenticated) with it */
    if (L->claim >= 0 && !claim_live(L, now)) {
        const int c = L->claim;
        L->claim = -1;
        if (L->links[c].used && !L->links[c].authorized) terminate_link(L, c, BLE_TERM_CLAIM);
    }
    const int window = ble_link_window_open(L, now);
    for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i) {
        link_t *k = &L->links[i];
        if (!k->used) continue;
        if (k->ending && !k->term_sent && (int32_t)(now - k->end_at) >= 0) terminate_link(L, i, k->end_reason);
        /* not authenticated (docs/BLE_PROTOCOL.md section 2.2, deadlines): a condemned link 1 s after its verdict; the
         * claim holder at its claim's end (above); a link that connected inside a still-open window (a setup hold keeps it
         * open) 30 s after connecting; any other 5 s after connecting; either later once note_auth extended it */
        if (!k->authorized && !k->term_sent) {
            if (k->condemned) {
                if (elapsed(now, k->condemned_at, BLE_CONDEMN_MS)) terminate_link(L, i, k->cond_reason);
            } else if (L->claim != i) {
                uint32_t until = k->connect_ms + (k->in_window && window ? BLE_AUTH_PAIRING_MS : BLE_AUTH_MS);
                if (k->auth_ext && (int32_t)(k->auth_ext_ms - until) > 0) until = k->auth_ext_ms;
                if ((int32_t)(now - until) >= 0) terminate_link(L, i, BLE_TERM_AUTH);
            }
        }
        if (k->synced && k->wait_resume && elapsed(now, k->hello_ms, BLE_RESUME_WAIT_MS)) {   /* no RESUME: the whole ring */
            k->wait_resume = 0;
            k->ev_active = 1;
            k->ev_next = oldest_seq(L);
        }
    }
    refresh(L, now);
    view_check(L, now);
}

/* ---- TX -------------------------------------------------------------------------------------- */

int ble_link_tx_next(ble_link_t *L, uint32_t now, unsigned skip, ble_tx_t *tx)
{
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i) {
            link_t *k = &L->links[i];
            if (!k->used || !k->q_n || (skip >> i & 1u)) continue;
            qent_t *e = &k->q[k->q_head];
            if (e->kind == Q_HELLO) {
                /* built when it goes out: the ring as it is now (a HELLO that waited behind a congested
                 * link would carry a stale oldest_seq), and the events it announces as gone are skipped */
                const uint32_t oldest = oldest_seq(L);
                const int64_t v[] = {L->boot_id, L->next_seq, oldest, now};
                e->len = (uint8_t)ble_pack(BLE_HELLO, v, e->buf);
                if (k->ev_active && seq_lt(k->ev_next, oldest)) {
                    k->ev_next = oldest;
                    L->st.event_skips++;
                }
            }
            tx->conn = k->conn;
            tx->len = e->len;
            memcpy(tx->buf, e->buf, e->len);
            tx->token = e->token;
            tx->is_event = 0;
            tx->slot = (uint8_t)i;
            return 1;
        }
        if (pass) break;
        for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i) {
            link_t *k = &L->links[i];
            if (!k->used || !k->synced || !k->ev_active || !seq_lt(k->ev_next, L->next_seq) || (skip >> i & 1u)) continue;
            if (seq_lt(k->ev_next, oldest_seq(L))) {   /* fell behind the ring: skip the gap, a HELLO first moves the phone's floor */
                k->ev_next = oldest_seq(L);
                L->st.event_skips++;
                send_hello(L, now, i);
                break;   /* the HELLO goes first (pass 2) */
            }
            const ble_event_rec_t *r = &L->ring[k->ev_next & (BLE_LINK_RING - 1)];
            const int64_t v[] = {r->seq, r->t_ms, r->dur_ds, r->ev, r->tier_aud, r->detail, r->value_x10};
            tx->conn = k->conn;
            tx->len = (uint8_t)ble_pack(BLE_EVENT, v, tx->buf);
            tx->token = r->seq;
            tx->is_event = 1;
            tx->slot = (uint8_t)i;
            return 1;
        }
    }
    return 0;
}

void ble_link_tx_done(ble_link_t *L, uint32_t now, const ble_tx_t *tx, int ok)
{
    (void)now;
    const int i = find_link(L, tx->conn);
    if (i < 0) return;
    link_t *k = &L->links[i];
    if (!ok) {
        L->st.tx_retries++;
        return;
    }
    if (tx->is_event) {
        if (k->ev_next == tx->token) {
            k->ev_next++;
            L->st.tx_frames++;
        }
        return;
    }
    if (!k->q_n || k->q[k->q_head].token != tx->token) return;   /* replaced or dropped meanwhile */
    k->q_head = (uint8_t)((k->q_head + 1) % BLE_LINK_TXQ);
    k->q_n--;
    L->st.tx_frames++;
}

/* ---- device inputs --------------------------------------------------------------------------- */

uint32_t ble_link_on_event(ble_link_t *L, uint32_t now, const ble_event_rec_t *e)
{
    (void)now;
    ble_event_rec_t *r = &L->ring[L->next_seq & (BLE_LINK_RING - 1)];
    *r = *e;
    r->seq = L->next_seq;
    if (L->n_ring < BLE_LINK_RING) L->n_ring++;
    L->st.events++;
    return L->next_seq++;
}

void ble_link_set_device(ble_link_t *L, uint32_t now, uint8_t state, uint8_t dev_flags, uint8_t fps_x10, int8_t temp_c)
{
    L->dev_state = state;
    L->dev_flags = (uint8_t)(dev_flags & (BLE_SF_CALIBRATED | BLE_SF_LIVE | BLE_SF_REAIM));
    L->fps_x10 = fps_x10;
    L->temp_c = temp_c;
    status_check(L, now);
}

void ble_link_set_bonds(ble_link_t *L, uint32_t now, uint8_t bond_count)
{
    (void)now;
    L->bond_count = bond_count;
    if (bond_count) L->np_live = 0;   /* a phone is paired: no no-phone window */
}

/* ---- set-up and queries ---------------------------------------------------------------------- */

size_t ble_link_sizeof(void) { return sizeof(ble_link_t); }

void ble_link_init(ble_link_t *L, const ble_link_config_t *cfg, ble_link_cb_t cb, void *user, uint32_t now)
{
    memset(L, 0, sizeof *L);
    L->cb = cb;
    L->user = user;
    L->boot_id = cfg->boot_id;
    L->bond_count = cfg->bond_count;
    L->primary = -1;
    L->claim = -1;
    L->hold_link = -1;
    ble_view_init(&L->view, NULL, 0);
    if (cfg->bond_count == 0) ble_link_no_phone_window(L, now, BLE_WINDOW_BOOT_MS);
}

void ble_link_set_hold_hooks(ble_link_t *L, const ble_link_hold_hooks_t *hooks)
{
    if (hooks) L->hooks = *hooks;
    else memset(&L->hooks, 0, sizeof L->hooks);
}

int ble_link_gate(const ble_link_t *L) { return L->gate; }
uint32_t ble_link_boot_id(const ble_link_t *L) { return L->boot_id; }

int ble_link_moving(const ble_link_t *L, uint32_t now)
{
    for (int j = 0; j < BLE_LINK_MAX_LINKS; ++j) {   /* the aiming picture's "moving" gate (view_gates), on every link */
        const link_t *o = &L->links[j];
        if (!o->used || !o->authorized || !o->have_state || elapsed(now, o->st_rx_ms, BLE_VIEW_STATE_FRESH_MS)) continue;
        if ((o->st_flags & BLE_ST_SPEED_VALID) && o->st_speed_cms >= BLE_AIM_MOVING_CMS) return 1;
    }
    return 0;
}

int ble_link_drive_state(const ble_link_t *L, uint32_t now)
{
    int stale_drive = 0, idle = 0;
    for (int i = 0; i < BLE_LINK_MAX_LINKS; ++i) {
        const link_t *k = &L->links[i];
        if (!k->used || !k->authorized || k->ending || !k->have_state) continue;
        if (k->st_flags & BLE_ST_DRIVE_ACTIVE) {
            if (state_fresh(k, now)) return BLE_DRIVE_ACTIVE;
            stale_drive = 1;   /* it stopped reporting in a drive */
        } else {
            idle = 1;          /* any age: a phone sends a STATE when its flags change */
        }
    }
    return stale_drive ? BLE_DRIVE_NONE : idle ? BLE_DRIVE_IDLE : BLE_DRIVE_NONE;
}

int ble_link_authorized(const ble_link_t *L, uint16_t conn)
{
    const int i = find_link(L, conn);
    return i >= 0 && L->links[i].authorized;
}

void ble_link_context(const ble_link_t *L, uint32_t now, double *speed_kmh, double *local_min)
{
    *speed_kmh = NAN;
    if (L->primary >= 0) {
        const link_t *k = &L->links[L->primary];
        if (k->used && state_fresh(k, now) && (k->st_flags & BLE_ST_SPEED_VALID)) *speed_kmh = k->st_speed_cms * 0.036;
    }
    if (isnan(*speed_kmh) && L->hold) *speed_kmh = 0.0;   /* setting up: the car is taken as stopped unless a phone says otherwise */
    *local_min = NAN;
    if (L->have_lm) *local_min = fmod(L->lm + (double)(uint32_t)(now - L->lm_rx_ms) / 60000.0, 1440.0);
}

int ble_link_phone_live(const ble_link_t *L, uint32_t now) { return phone_live(L, now); }

void ble_link_set_mtu(ble_link_t *L, uint32_t now, uint16_t conn, uint16_t mtu)
{
    const int i = find_link(L, conn);
    if (i < 0) return;
    L->links[i].mtu = mtu;
    ble_view_set_mtu(&L->view, conn, mtu);
    view_check(L, now);   /* an MTU below BLE_VIEW_MIN_MTU stops the picture */
}

void ble_link_set_view_buffer(ble_link_t *L, uint8_t *buf, size_t cap)
{
    const ble_view_t old = L->view;
    ble_view_init(&L->view, buf, cap);
    ble_view_set_device(&L->view, old.device_camera, old.device_usb, old.device_memory);
}

void ble_link_view_device(ble_link_t *L, uint32_t now, int camera_ok, int usb_busy, int memory_ok)
{
    ble_view_set_device(&L->view, camera_ok, usb_busy, memory_ok);
    view_check(L, now);
}

void ble_link_view_aim(ble_link_t *L, uint32_t now, const ble_view_aim_t *a)
{
    if (ble_view_put_aim(&L->view, now, a)) view_check(L, now);   /* the face came or went: at once */
}

ble_view_t *ble_link_view(ble_link_t *L) { return &L->view; }

void ble_link_view_info(ble_link_t *L, uint32_t now, ble_view_info_t *info)
{
    ble_view_gates_t g;
    const int i = ble_view_on(&L->view) ? find_link(L, (uint16_t)ble_view_conn(&L->view)) : -1;
    if (i >= 0) {
        view_gates(L, now, i, &g);
    } else {
        memset(&g, 0, sizeof g);
        g.budget_gen = L->budget_gen;
        g.hold_live = L->hold;
        if (L->hold) {
            const uint32_t used = now - L->hold_started;
            g.hold_left_ms = used < BLE_HOLD_MAX_MS ? BLE_HOLD_MAX_MS - used : 0;
        }
    }
    ble_view_info(&L->view, now, &g, info);
}

uint32_t ble_link_tx_pending(const ble_link_t *L, uint16_t conn)
{
    const int i = find_link(L, conn);
    if (i < 0) return 0;
    const link_t *k = &L->links[i];
    return k->q_n + (k->ev_active && seq_lt(k->ev_next, L->next_seq) ? L->next_seq - k->ev_next : 0);
}

int ble_link_epoch_ms(const ble_link_t *L, uint32_t uptime_ms, int64_t *epoch_ms)
{
    if (!L->time_synced) return 0;
    *epoch_ms = (int64_t)uptime_ms + L->epoch_off;
    return 1;
}

void ble_link_stats(const ble_link_t *L, uint32_t now, ble_link_stats_t *s)
{
    *s = L->st;
    s->primary = L->primary;
    s->gate = L->gate;
    s->window_open = ble_link_window_open(L, now);
    s->window_left_ms = window_timed_open(L, now) ? L->window_len - (uint32_t)(now - L->window_start) : 0;
    s->next_seq = L->next_seq;
    s->oldest_seq = oldest_seq(L);
    s->time_synced = L->time_synced;
    s->claim = claim_live(L, now) ? L->claim : -1;
}

void ble_link_link_info(const ble_link_t *L, uint32_t now, int i, ble_link_info_t *info)
{
    memset(info, 0, sizeof *info);
    if (i < 0 || i >= BLE_LINK_MAX_LINKS || !L->links[i].used) return;
    const link_t *k = &L->links[i];
    info->used = 1;
    info->conn = k->conn;
    info->authorized = k->authorized;
    info->synced = k->synced;
    info->primary = L->primary == i;
    info->state_age_ms = k->have_state ? (uint32_t)(now - k->st_rx_ms) : 0xFFFFFFFFu;
    info->state_flags = k->st_flags;
    info->unacked = L->next_seq - (k->have_ack ? k->ack_seq : 0);
    info->queued = k->q_n + (k->ev_active && seq_lt(k->ev_next, L->next_seq) ? L->next_seq - k->ev_next : 0);
}

void ble_live_init(ble_live_t *b) { memset(b, 0, sizeof *b); }

int ble_live_update(ble_live_t *b, double t, int eyes_closed)
{
    if (eyes_closed < 0) {
        b->closed = 0;
    } else if (eyes_closed && !b->closed) {
        b->closed = 1;
        b->close_t = t;
    } else if (!eyes_closed && b->closed) {
        b->closed = 0;
        const double dur = t - b->close_t;
        if (dur >= BLE_BLINK_MIN_S - 1e-9 && dur <= BLE_BLINK_MAX_S + 1e-9) {
            b->have_blink = 1;
            b->blink_t = t;
        }
    }
    return b->have_blink && t - b->blink_t <= BLE_LIVE_S;
}

static uint8_t detail_code(int ev, const char *d)
{
    if (!d) return BLE_DETAIL_NONE;
    if (ev == EV_UNRESPONSIVE) {
        if (!strcmp(d, "no_return")) return BLE_DETAIL_NO_RETURN;
        if (!strcmp(d, "eyes_closed")) return BLE_DETAIL_EYES_CLOSED;
        if (!strcmp(d, "no_return_critical")) return BLE_DETAIL_NO_RETURN_CRITICAL;
    }
    if (ev == EV_MICROSLEEP && !strcmp(d, "nod")) return BLE_DETAIL_NOD;
    if (ev == EV_CRITICAL_STAND_DOWN && !strcmp(d, "face_gone")) return BLE_DETAIL_FACE_GONE;
    return BLE_DETAIL_NONE;
}

ble_event_rec_t ble_link_make_event(int ev, int tier, int audible, const char *detail, double t_s, double t_start_s, double value)
{
    ble_event_rec_t r;
    memset(&r, 0, sizeof r);
    r.ev = (uint8_t)(ev >= 0 && ev < 255 ? ev : 255);
    r.tier_aud = (uint8_t)((tier & 3) | (audible ? 0x80 : 0));
    r.detail = detail_code(ev, detail);
    const double ms = isfinite(t_s) && t_s > 0.0 ? floor(t_s * 1000.0 + 0.5) : 0.0;
    r.t_ms = (uint32_t)(uint64_t)fmod(ms, 4294967296.0);   /* uptime ms, wrapping like the u32 clock */
    const double dur = t_s - t_start_s;
    const double ds = isfinite(dur) && dur > 0.0 ? floor(dur * 10.0 + 0.5) : 0.0;
    r.dur_ds = (uint16_t)(ds > 65535.0 ? 65535.0 : ds);
    const double vx = isfinite(value) ? floor(value * 10.0 + 0.5) : 0.0;
    r.value_x10 = (int16_t)(vx > 32767.0 ? 32767.0 : vx < -32768.0 ? -32768.0 : vx);
    return r;
}
