/* DashPal BLE link logic (docs/BLE_PROTOCOL.md sections 2, 3 and 5): the phone links and their
 * authentication deadlines, the pairing window and its source, the setup claim and the setup hold (commit, undo), the
 * advertised pairing state, the primary link and the routing target, alert routing
 * (every tier routed to the connected phone, the buzzer gate, held one-shots, the quiet guard, episode
 * stickiness, buzzer_too), per-alert identity and acknowledgement deadlines, the event ring with
 * hello / RESUME replay, the TX queues (alerts / status / echo before events, kept until NimBLE takes
 * them), STATUS cadence, the engine context (speed, local time) and the clock offset.
 *
 * Pure C99 (no ESP-IDF headers): time is passed in (uptime ms, u32, wrap-safe differences), nothing
 * blocks, and the core takes no lock - the device glue (ble_gatt.c) serialises every call with one
 * mutex.  Side effects go out through one callback (ble_link_cb_t), called with that lock held: it
 * must only set flags or post to queues.  tests/test_ble_link.py drives it on the host, and
 * firmware/host/ble_sim.c wraps it in a line protocol for the cross-repository test. */
#ifndef BLE_LINK_H
#define BLE_LINK_H

#include <stddef.h>
#include <stdint.h>

#include "ble_proto.h"
#include "ble_view.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BLE_LINK_MAX_LINKS 2          /* phones connected at once (CONFIG_BT_NIMBLE_MAX_CONNECTIONS) */
#define BLE_LINK_RING 256             /* events kept for replay (power of two) */
#define BLE_LINK_TXQ 16               /* queued non-event frames per link */
#define BLE_LINK_MAX_ONCE 8           /* one-shots held for the phone at once */

/* timings (ms) */
#define BLE_WINDOW_BOOT_MS 600000u    /* no phone paired: the pairing window is open this long after boot (and after the last
                                       * phone is forgotten, or every phone; ble_link_no_phone_window) */
#define BLE_WINDOW_MS 120000u         /* button / "ble pair" / COMMAND 3; also the floor of a reopen after an undo */
#define BLE_WINDOW_FACE_CLOSE_MS 300000u   /* the boot window closes once a face was tracked this long in total (no claim or hold) */
#define BLE_UNDO_REOPEN_MAX 3u        /* reopens after an undo, per window opening */
#define BLE_AUTH_MS 5000u             /* not authenticated this long after connecting: disconnected ... */
#define BLE_AUTH_SESSION_MS 10000u    /* ... unless a SESSION_REQ was accepted (until this long after connecting) or a pairing
                                       * was stored on it (this long after that) */
#define BLE_AUTH_PAIRING_MS 30000u    /* a link that connected inside the open window: this long, while the window stays open */
#define BLE_CLAIM_MS 15000u           /* the setup claim ends this long after the PAIR_OPEN that took it (never extended) */
#define BLE_PAIR_PER_CLAIM 4u         /* PAIR_OPENs accepted on one claim */
#define BLE_HOLD_GRACE_MS 60000u      /* the setup hold's phone away this long: undone */
#define BLE_HOLD_MAX_MS 600000u       /* a setup hold lasts at most this long from its pairing */
#define BLE_END_AFTER_MS 1000u        /* the hold's link ends this long after an undo (its last SETUP_RESULT goes first) */
#define BLE_CONDEMN_MS 1000u          /* a terminating verdict (a wrong proof, a refused key): disconnected this long after it */
#define BLE_RESUME_WAIT_MS 2000u      /* after a hello, events wait this long for RESUME, then the whole ring goes */
#define BLE_STATE_FRESH_MS 10000u     /* a STATE younger than this: primary candidate, speed context, periodic STATUS */
#define BLE_ONCE_KEEP_MS 3000u        /* a confirmed one-shot still honours ALERT_ACK(0) this long */
#define BLE_STATUS_PERIOD_MS 2000u
#define BLE_STATUS_ALERT_PERIOD_MS 1000u
#define BLE_STATUS_ROUTED_PERIOD_MS 500u   /* STATUS to a link any alert is routed to, whatever the age of its STATE */
#define BLE_PHONE_QUIET_MS 3000u      /* a confirmed continuous alert (not sound 6) whose link sent nothing for longer: the buzzer */
#define BLE_PHONE_QUIET_CRIT_MS 1500u /* ... for a critical (tier 3); the phone sends STATE every 450 ms while it sounds one */
#define BLE_ACK_CRIT_MS 400u          /* a critical alert's ALERT_ACK deadline: min(ack_ms, this) */
#define BLE_PAIRED_CHIME_MS 10000u    /* COMMAND 5 plays the paired chime unless it played this recently */
#define BLE_PING_BURST_MS 2000u       /* TIME_PINGs this close belong to one burst (the best offset wins) */
#define BLE_ACK_MS_DEFAULT 750u
#define BLE_ACK_MS_MIN 300u
#define BLE_ACK_MS_MAX 1500u
#define BLE_ACK_LATE_KEEP 4u          /* no-ACK fallbacks remembered to time a late ALERT_ACK (stats only) */

/* ALERT sound codes (the phone's sounds).  6 no face: the driver not visible while the phone reports the car moving;
 * silent on both outputs with no live phone, and the quiet guard does not apply to it. */
enum { BLE_SOUND_NONE = 0, BLE_SOUND_GLANCE = 1, BLE_SOUND_DROWSY = 2, BLE_SOUND_WAKE = 3, BLE_SOUND_PHONE = 4, BLE_SOUND_CHIME = 5,
       BLE_SOUND_NO_FACE = 6 };

/* the phones' drive state (ble_link_drive_state; track_gate.h TRACK_DRIVE_*, same values) */
enum { BLE_DRIVE_NONE = 0, BLE_DRIVE_IDLE = 1, BLE_DRIVE_ACTIVE = 2 };

/* STATUS state */
enum { BLE_STATE_BOOTING = 0, BLE_STATE_NO_FACE, BLE_STATE_CALIBRATING, BLE_STATE_MONITORING, BLE_STATE_LIMITED, BLE_STATE_PAUSED,
       BLE_STATE_CAMERA_ERROR };
/* STATUS flags */
#define BLE_SF_MUTED 0x01
#define BLE_SF_PAIRING 0x02
#define BLE_SF_TIME_SYNCED 0x04
#define BLE_SF_CALIBRATED 0x08
#define BLE_SF_PRIMARY 0x10
#define BLE_SF_BUZZER 0x20
#define BLE_SF_LIVE 0x40
#define BLE_SF_REAIM 0x80       /* the camera needs re-aiming (the aim watch's flag, kept across power cycles) */
/* STATE flags */
#define BLE_ST_CAN_PLAY 0x01
#define BLE_ST_BUZZER_TOO 0x02
#define BLE_ST_DRIVE_ACTIVE 0x04
#define BLE_ST_SPEED_VALID 0x08
/* ALERT_STOP reasons, ALERT_FALLBACK causes */
enum { BLE_STOP_CLEARED = 0, BLE_STOP_SUPERSEDED = 1, BLE_STOP_MUTED = 2 };
enum { BLE_FB_NO_ACK = 1, BLE_FB_CANNOT = 2, BLE_FB_LOST = 3, BLE_FB_JOIN = 4 /* reserved: never sent */ };
/* BLE_DO_TERMINATE reasons (arg) */
enum { BLE_TERM_AUTH = 0,       /* not authenticated in time, or no free link slot */
       BLE_TERM_SEAL = 1,       /* 32 frames or re-handshake proofs failed in one session, or a counter ran out */
       BLE_TERM_PROOF = 2,      /* a wrong SESSION_FIN or PAIR_FIN proof on a link not authenticated (condemned) */
       BLE_TERM_KEY = 3,        /* a PAIR_OPEN whose key was refused (condemned) */
       BLE_TERM_CLAIM = 4,      /* the setup claim ended by time with no pairing, or the setup hold was undone */
       BLE_TERM_FORGET = 5,     /* the phone's pairing was deleted (COMMAND 4, "ble unpair", the 10-s button hold) */
       BLE_TERM_REPLACED = 6 }; /* the same phone authenticated on the other link */
/* ble_link_note_auth kinds */
enum { BLE_AUTH_NOTE_SESSION = 1, BLE_AUTH_NOTE_PAIRED = 2 };
/* what opened the pairing window (a setup claim and its hold keep the source they were taken in) */
enum { BLE_WSRC_NONE = 0, BLE_WSRC_BOOT = 1, BLE_WSRC_BUTTON = 2, BLE_WSRC_CONSOLE = 3, BLE_WSRC_COMMAND = 4 };
/* why a setup hold was undone (BLE_DO_UNDO arg) */
enum { BLE_UNDO_CANCEL = 1,     /* COMMAND 9 (or 4) from the hold's link */
       BLE_UNDO_EXPIRED = 2,    /* its phone away BLE_HOLD_GRACE_MS */
       BLE_UNDO_MAX = 3,        /* BLE_HOLD_MAX_MS from its pairing */
       BLE_UNDO_WINDOW = 4,     /* the window opened or closed (a double press, "ble pair", COMMAND 3 from another phone) */
       BLE_UNDO_WIPE = 5 };     /* every phone forgotten (the 10-s button hold, "ble unpair") */
/* COMMAND ops */
enum { BLE_OP_IDENTIFY = 1, BLE_OP_RECALIBRATE, BLE_OP_PAIR_WINDOW, BLE_OP_FORGET, BLE_OP_PAIR_CONFIRM, BLE_OP_TEST_SOUND, BLE_OP_HELLO,
       BLE_OP_SETUP_DONE, BLE_OP_SETUP_CANCEL, BLE_OP_AIM, BLE_OP_VIEW_ACK };
/* EVENT detail codes */
enum { BLE_DETAIL_NONE = 0, BLE_DETAIL_NO_RETURN = 1, BLE_DETAIL_EYES_CLOSED = 2, BLE_DETAIL_NO_RETURN_CRITICAL = 3, BLE_DETAIL_NOD = 4,
       BLE_DETAIL_FACE_GONE = 5 };

/* What the core asks of the device (the callback's what). */
typedef enum {
    BLE_DO_GATE = 1,         /* arg 1: the buzzer's continuous sound is routed to the phone (silent), 0: audible */
    BLE_DO_PLAY_ONCE,        /* arg = the one-shot's buzzer sound: play it on the buzzer now (no routing target, or a fallback) */
    BLE_DO_PAIRED_CHIME,     /* a phone paired (its setup hold starts), or COMMAND 5: the paired chime + LED */
    BLE_DO_IDENTIFY,         /* COMMAND 1 from an authenticated phone: the identify melody + LED, ~3 s */
    BLE_DO_TEST_SOUND,       /* COMMAND 6: arg = ALERT sound code 1-5, on the buzzer */
    BLE_DO_RECALIBRATE,      /* COMMAND 2 */
    BLE_DO_FORGET,           /* COMMAND 4: conn: delete this phone's pairing (ble_auth_forget), which disconnects it */
    BLE_DO_TERMINATE,        /* conn: disconnect it; arg = BLE_TERM_* */
    BLE_DO_WINDOW = 10,      /* arg 1: the pairing window opened, 0: it closed (advertising, LED) */
    BLE_DO_UNDO = 11,        /* the setup hold was undone (conn: its link, 0 when away); arg = BLE_UNDO_* */
    BLE_DO_VIEW = 12,        /* arg 1: a setup aiming stream started on conn (the LED), 2: a paired phone's re-aim stream (the LED
                              * and the camera-view sound), 0: it stopped (wipe the encoder's buffers, recalibrate, clear the flag) */
} ble_do_t;

typedef void (*ble_link_cb_t)(void *user, ble_do_t what, uint16_t conn, int arg);

/* The setup hold's two ends in the authentication core (ble_auth.c sets them), called under the same lock: commit on COMMAND 8
 * from the hold's link (store the provisional phone: a BLE_AUTH_R_* code, R_OK or R_STORE_FAILED), undo when the hold is
 * undone for any reason (forget the provisional phone).  NULL: commit answers R_OK, undo does nothing. */
typedef struct {
    int (*commit)(void *user, uint32_t now, uint16_t conn);
    void (*undo)(void *user, uint32_t now, int cause);
    void *user;
} ble_link_hold_hooks_t;

/* One engine event in the replay ring (16 bytes). */
typedef struct {
    uint32_t seq, t_ms;
    uint16_t dur_ds;
    uint8_t ev, tier_aud, detail, pad;
    int16_t value_x10;
    uint16_t pad2;
} ble_event_rec_t;

/* A one-shot the device asks for this frame: its buzzer sound (opaque to the core; handed back in
 * BLE_DO_PLAY_ONCE) and its ALERT sound code (0 = a system sound: never routed, played at once). */
typedef struct {
    int buzzer_sound;
    uint8_t phone_sound;
} ble_once_t;

typedef struct {
    uint32_t boot_id;          /* random, non-zero */
    uint32_t ack_ms;           /* device.ble_ack_ms (clamped to BLE_ACK_MS_MIN..MAX) */
    uint8_t bond_count;        /* phones paired at boot: 0 opens the window for BLE_WINDOW_BOOT_MS */
} ble_link_config_t;

/* Counters and the current state, for the "ble" console status. */
typedef struct {
    uint32_t rx_frames, rx_bad, rx_unauthorized, rx_ack_ignored, cmd_ignored;
    uint32_t tx_frames, tx_retries, tx_dropped, events, event_skips;
    uint32_t alerts, alerts_routed, alerts_confirmed, fallbacks[5];   /* fallbacks[cause]; [4] stays 0 (cause 4 is never sent) */
    uint32_t terminated;
    int primary;               /* link index, -1 none */
    int target;                /* 1: an alert would be routed to the primary now */
    int gate;                  /* 1: the continuous sound is on the phone (buzzer silent) */
    int window_open;
    uint32_t window_left_ms;
    uint32_t next_seq, oldest_seq;
    int time_synced;
    /* ALERT_ACK latency of routed alerts: from the ALERT's hand-off to NimBLE (its creation if the ACK came
     * first) to the phone's first ALERT_ACK for it, either outcome, while the alert was still waiting.
     * Late: an ALERT_ACK for an alert that had already fallen back for no ACK (fallbacks[BLE_FB_NO_ACK]),
     * the last BLE_ACK_LATE_KEEP of them remembered; ack_late_max_ms is its latency the same way. */
    uint32_t ack_n, ack_min_ms, ack_max_ms, ack_sum_ms;
    uint32_t ack_late, ack_late_max_ms;
    uint32_t claim_busy;       /* PAIR_OPENs answered R_BUSY: another link holds the setup claim or the setup hold */
    int claim;                 /* the link index holding a live setup claim, -1 none */
    uint32_t fallback_quiet;   /* cause-3 fallbacks for a phone that went quiet (counted in fallbacks[3] too) */
    uint32_t hold_commit, hold_undo;   /* setup holds committed / undone */
} ble_link_stats_t;

/* The setup hold (ble_link_hold_info) */
typedef struct {
    int live;
    int conn;                  /* its link's handle, -1 while its phone is away */
    int src;                   /* the window source it was taken in (BLE_WSRC_*) */
    uint32_t left_ms;          /* until BLE_HOLD_MAX_MS */
} ble_link_hold_info_t;

typedef struct {
    int used;
    uint16_t conn;
    int authorized, synced, primary, target;   /* target: this link is the routing target */
    uint32_t state_age_ms;      /* 0xFFFFFFFF: no STATE yet */
    uint8_t state_flags;
    uint32_t unacked;           /* events the phone has not acknowledged (next_seq - its ack_seq) */
    uint32_t queued;            /* frames waiting (events included) */
} ble_link_info_t;

typedef struct ble_link ble_link_t;   /* the state: caller memory (PSRAM on the device) */

size_t ble_link_sizeof(void);
void ble_link_init(ble_link_t *L, const ble_link_config_t *cfg, ble_link_cb_t cb, void *user, uint32_t now);
void ble_link_set_hold_hooks(ble_link_t *L, const ble_link_hold_hooks_t *hooks);

/* --- the device (backend task) --- */
/* The engine's sound request for this frame, BEFORE the buzzer is told (alerts_set_continuous /
 * alerts_play_once): the continuous sound's ALERT code (0 none), tier (2-3) and critical level, and the
 * one-shots.  One-shots the buzzer must play now go out through BLE_DO_PLAY_ONCE; the ones held for the
 * phone are not played.  Returns the gate (1 = the continuous sound must stay silent on the buzzer).
 * Every alert, tier 1 to 3, goes to the routing target (route 1) and the buzzer stays silent while the phone has it
 * (docs/BLE_PROTOCOL.md section 5, "Alert routing").
 * BLE_SOUND_NO_FACE sounds only while a phone is live (the primary link, its last STATE within its TTL):
 * otherwise no ALERT goes out and the gate holds the buzzer silent.
 * "Also beep on DashPal" off (ble_link_buzzer_off): no engine sound on the buzzer at all - the gate stays 1 while a
 * continuous sound is requested and no one-shot goes out through BLE_DO_PLAY_ONCE, now or at a fallback; the ALERT frames
 * are unchanged. */
int ble_link_on_sound(ble_link_t *L, uint32_t now, uint8_t cont_sound, uint8_t cont_tier, uint8_t level, const ble_once_t *once,
                      int n_once);
/* An engine event (seq assigned here); returns its seq. */
uint32_t ble_link_on_event(ble_link_t *L, uint32_t now, const ble_event_rec_t *e);
/* The device state for STATUS: state (BLE_STATE_*), dev_flags (BLE_SF_CALIBRATED | BLE_SF_LIVE | BLE_SF_REAIM; other
 * bits ignored), fps x 10, chip temperature. */
void ble_link_set_device(ble_link_t *L, uint32_t now, uint8_t state, uint8_t dev_flags, uint8_t fps_x10, int8_t temp_c);
void ble_link_set_muted(ble_link_t *L, uint32_t now, int muted);
/* the number of phones paired (STATUS / PAIRED bond_count) */
void ble_link_set_bonds(ble_link_t *L, uint32_t now, uint8_t bond_count);
void ble_link_set_ack_ms(ble_link_t *L, uint32_t ack_ms);

/* --- NimBLE (through the ble_link task) --- */
void ble_link_on_connect(ble_link_t *L, uint32_t now, uint16_t conn);
void ble_link_on_disconnect(ble_link_t *L, uint32_t now, uint16_t conn);
/* The link's authentication (ble_auth.c, docs/BLE_PROTOCOL.md section 2.2):
 * authorized 1: its first session completed (SESSION_FIN verified): it may be primary, get frames and send commands; a
 * setup claim it held is used up.  authorized 0: its session is gone: no frames, nothing routed to it, its queue cleared. */
void ble_link_on_security(ble_link_t *L, uint32_t now, uint16_t conn, int authorized);
/* PAIR_OPEN on an authenticated link: the session is dropped first (authorized 0) and the link is a setup link again */
void ble_link_drop_session(ble_link_t *L, uint32_t now, uint16_t conn);
/* A re-handshake completed on an authenticated link: not synced until its next COMMAND 7 (its queue is cleared, alerts
 * routed to it fall back with cause 3) */
void ble_link_on_rekey(ble_link_t *L, uint32_t now, uint16_t conn);
/* A phone paired on conn (a verified PAIR_FIN; the auth core holds it provisionally).  Returns 1 when conn held the live
 * setup claim: the claim becomes the setup hold (its source kept), the paired chime plays and the link has until
 * BLE_AUTH_SESSION_MS from now for its first session; 0 otherwise (nothing changes: the caller pairs only the claimant).
 * While the hold lasts the window counts as open, every other link is busy, and it ends by a commit (COMMAND 8 from its
 * link: the window closes) or an undo (BLE_UNDO_*: the window reopens for at least BLE_WINDOW_MS after a cancel or an
 * expiry, at most BLE_UNDO_REOPEN_MAX times per opening, and the hold's link ends BLE_END_AFTER_MS later). */
int ble_link_on_paired(ble_link_t *L, uint32_t now, uint16_t conn);
/* A session under the provisional record came up on conn: the hold's link is conn again (its phone is back) */
void ble_link_hold_rejoin(ble_link_t *L, uint32_t now, uint16_t conn);
/* Undo the setup hold (no-op without one): BLE_UNDO_WIPE when every phone is forgotten */
void ble_link_undo(ble_link_t *L, uint32_t now, int cause);
int ble_link_hold_live(const ble_link_t *L);
void ble_link_hold_info(const ble_link_t *L, uint32_t now, ble_link_hold_info_t *h);
/* INFO flags bit 1 for the reader conn: another link holds the live claim or the hold (also while the hold's phone is away) */
int ble_link_busy_for(const ble_link_t *L, uint32_t now, uint16_t conn);
/* The advertised service: BLE_UUID_PAIRING_SETUP (a claim or hold live), else BLE_UUID_PAIRING (window open, no phone
 * paired), BLE_UUID_PAIRING_OPEN (window open, phones paired), else BLE_UUID_SVC */
uint16_t ble_link_adv_uuid(const ble_link_t *L, uint32_t now);
/* End conn ms from now with reason (an authenticated link gets nothing routed and sends no more commands meanwhile) */
void ble_link_end_after(ble_link_t *L, uint32_t now, uint16_t conn, uint32_t ms, int reason);
/* The engine tracked a face for ms more (the glue calls it per tracked frame): a boot window with no claim or hold live
 * closes once that adds up to BLE_WINDOW_FACE_CLOSE_MS (counted from 0 at every opening of a boot window) */
void ble_link_note_face(ble_link_t *L, uint32_t now, uint32_t ms);
/* Bumped by every window the button or the console opens: the aiming budget starts over then (never at an undo) */
uint32_t ble_link_budget_gen(const ble_link_t *L);
/* The setup claim (docs/BLE_PROTOCOL.md section 2, "Setup claim"), checks 3-5 of a PAIR_OPEN:
 *   BLE_ID_OK: conn holds the live claim, or the window is open and no other link holds a claim and no hold is live;
 *   BLE_ID_CLOSED: the window is closed and conn does not hold the claim (or conn is unknown or being disconnected);
 *   BLE_ID_BUSY: the window is open and another link holds the live claim, or a hold is live (counted in claim_busy);
 *   BLE_ID_SPENT: conn holds the live claim and BLE_PAIR_PER_CLAIM PAIR_OPENs were accepted on it.
 * ble_link_claim_check only answers; ble_link_take_claim also takes it on OK (and counts the request): the claim's end is
 * fixed when it is taken, now + BLE_CLAIM_MS, and a holder taking it again never moves it.  The claim ends when its link
 * disconnects or becomes authorized, when its phone pairs (it becomes the hold), at its fixed end (its link, not
 * authenticated, is then disconnected: BLE_TERM_CLAIM), and whenever the window is opened or explicitly closed (a window
 * timeout does not end it). */
enum { BLE_ID_OK = 0, BLE_ID_CLOSED, BLE_ID_BUSY, BLE_ID_SPENT };
int ble_link_claim_check(ble_link_t *L, uint32_t now, uint16_t conn);
int ble_link_take_claim(ble_link_t *L, uint32_t now, uint16_t conn);
/* 1 when conn holds a live setup claim (a PAIR_FIN is accepted only then) */
int ble_link_holds_claim(const ble_link_t *L, uint32_t now, uint16_t conn);
/* 1 and *conn = the link holding a live setup claim, 0 = none (INFO flags bit 1) */
int ble_link_claim_conn(const ble_link_t *L, uint32_t now, uint16_t *conn);
/* A terminating verdict on a link not authenticated: disconnected BLE_CONDEMN_MS later with reason (BLE_TERM_KEY /
 * BLE_TERM_PROOF), so the phone can read the verdict first.  Idempotent: the first verdict's time and reason stay. */
void ble_link_condemn(ble_link_t *L, uint32_t now, uint16_t conn, int reason);
int ble_link_condemned(const ble_link_t *L, uint16_t conn);
/* An accepted AUTH request on a link not authenticated extends its deadline: BLE_AUTH_NOTE_SESSION (a SESSION_REQ): until
 * connect + BLE_AUTH_SESSION_MS; BLE_AUTH_NOTE_PAIRED (a stored pairing): until now + BLE_AUTH_SESSION_MS.  Never shortens. */
void ble_link_note_auth(ble_link_t *L, uint32_t now, uint16_t conn, int kind);
/* Disconnect conn now (BLE_DO_TERMINATE with reason), once; an authenticated link stops being one at once (nothing more is
 * routed to it, its alerts fall back with cause 3) */
void ble_link_terminate(ble_link_t *L, uint32_t now, uint16_t conn, int reason);
/* A frame written to RX, already opened from its seal (ble_auth_open): decoded, dispatched; dropped and counted unless
 * conn is authorized (and not ending). */
void ble_link_on_rx(ble_link_t *L, uint32_t now, uint16_t conn, const uint8_t *buf, size_t len);
/* Timers (call at least every 50 ms): window expiry, authorization timeouts, RESUME waits, deadlines, the quiet
 * guard, primary / routing target, STATUS cadence. */
void ble_link_tick(ble_link_t *L, uint32_t now);

/* Pairing window: opened for ms (never shortened, except the no-phone window, which gives way to a deliberate window for
 * that one's time and goes on after it) by src (BLE_WSRC_*), which undoes a setup hold; an explicit close undoes one too
 * and ends the no-phone window.  Open while its time runs or a setup hold lasts. */
void ble_link_open_window(ble_link_t *L, uint32_t now, uint32_t ms, int src);
void ble_link_close_window(ble_link_t *L, uint32_t now);
/* No phone is paired (boot, the last phone forgotten, every phone forgotten): the pairing window stays open, source boot
 * (silent; its 5-minute face rule applies), until ms from now (never shortened) while no phone is paired.  A deliberate
 * window opened meanwhile keeps its own source for its own time, a setup claim or hold runs as always, and when they end
 * the no-phone window opens again for what is left.  A single press, an explicit close, the face rule or a paired phone end
 * it.  The init does it for a config with no phone (bond_count 0). */
void ble_link_no_phone_window(ble_link_t *L, uint32_t now, uint32_t ms);
/* ms left of the no-phone window (0: none) */
int ble_link_no_phone_left_ms(const ble_link_t *L, uint32_t now);
/* The button's single press: the window's time ends now, exactly as when it runs out (ble_link_tick): a setup claim keeps
 * its fixed end, a live setup hold is not affected and keeps the window open until its commit or undo, and an undo after
 * it reopens nothing (until the window is next opened); the no-phone window ends too. */
void ble_link_end_window(ble_link_t *L, uint32_t now);
int ble_link_window_open(const ble_link_t *L, uint32_t now);
int ble_link_window_src(const ble_link_t *L);
/* Changes at every opening of the window and every reopen after an undo (the pairing tick's period starts again) */
uint32_t ble_link_window_gen(const ble_link_t *L);

/* --- the aiming stream (ble_view.h, docs/BLE_PROTOCOL.md section 3.5) ---
 * COMMAND 10 from a link asks: arg 1 start, 0 stop, 2 query, each answered VIEW_STATE (on, reason, left_s); COMMAND 11
 * acknowledges an image.  The core checks the gates on every request, every tick and every STATE, stops the stream with
 * VIEW_STATE(0, reason) when one fails (silently when its link is gone or loses its session), and when the setup hold
 * commits or is undone (reason hold_ended, before the SETUP_RESULT of an expiry), and sends the newest AIM to the
 * streaming link.  BLE_DO_VIEW tells the device when the stream starts and stops. */
/* The link's ATT MTU (the view's mtu gate and record size); a link starts at 23 */
void ble_link_set_mtu(ble_link_t *L, uint32_t now, uint16_t conn, uint16_t mtu);
/* The image buffer (caller memory, PSRAM on the device, at least BLE_VIEW_MAX_JPEG bytes; NULL: the stream refuses with
 * reason memory) */
void ble_link_set_view_buffer(ble_link_t *L, uint8_t *buf, size_t cap);
/* The device's gates: the camera delivering frames to the engine, the USB viewer on, the encoder set up */
void ble_link_view_device(ble_link_t *L, uint32_t now, int camera_ok, int usb_busy, int memory_ok);
/* The newest aim result (the back end, every frame while the stream is on): an AIM goes out at once when the face came
 * or went, else on the tick at most every BLE_AIM_PERIOD_MS */
void ble_link_view_aim(ble_link_t *L, uint32_t now, const ble_view_aim_t *a);
/* The stream's image path (ble_view_wants_frame, _begin_frame, _put_image, _next, _sent), under the same lock */
ble_view_t *ble_link_view(ble_link_t *L);
void ble_link_view_info(ble_link_t *L, uint32_t now, ble_view_info_t *info);
/* frames (events included) waiting for conn: the VIEW records wait while any does */
uint32_t ble_link_tx_pending(const ble_link_t *L, uint16_t conn);

/* --- TX: the next frame to notify, highest priority first; it stays queued until ble_link_tx_done(ok) --- */
typedef struct {
    uint16_t conn;
    uint8_t len;
    uint8_t buf[BLE_FRAME_MAX];
    uint32_t token;
    uint8_t is_event;
    uint8_t slot;          /* the link's index: skip |= 1u << slot after a refused notify */
} ble_tx_t;

/* 1 = a frame in tx, 0 = nothing to send.  skip: a bit per link index whose frames are not wanted now
 * (one whose last notify was refused this round), so a congested phone never holds up the other. */
int ble_link_tx_next(ble_link_t *L, uint32_t now, unsigned skip, ble_tx_t *tx);
/* NimBLE took the frame (ok = 1: it is removed; a routed ALERT arms its deadline) or refused it (ok = 0:
 * kept, retried in order). */
void ble_link_tx_done(ble_link_t *L, uint32_t now, const ble_tx_t *tx, int ok);

/* --- queries --- */
int ble_link_gate(const ble_link_t *L);
/* speed (km/h) and local time (minutes of the day, advanced by uptime); NaN when unknown.  The speed is the primary's
 * fresh valid one; with none, 0 (a known stop) while a setup hold lasts. */
void ble_link_context(const ble_link_t *L, uint32_t now, double *speed_kmh, double *local_min);
/* 1 while a phone is live (the primary link, its last STATE within its TTL), else 0: the engine's phone_live input,
 * the same test that lets the no-face sound (6) play */
int ble_link_phone_live(const ble_link_t *L, uint32_t now);
/* 1 while an authenticated phone's fresh STATE (BLE_VIEW_STATE_FRESH_MS) reports a valid speed of BLE_AIM_MOVING_CMS (5 km/h)
 * or more: the car is moving, and the button may not turn the dashcam off. */
int ble_link_moving(const ble_link_t *L, uint32_t now);
/* The phones' drive state, over the authorized links that are not being ended and have a STATE: BLE_DRIVE_ACTIVE when one's
 * STATE has drive_active and is younger than BLE_STATE_FRESH_MS; else BLE_DRIVE_NONE when one's last STATE has drive_active
 * but is older (the phone stopped reporting in a drive); else BLE_DRIVE_IDLE when one's last STATE (any age) lacks it; else
 * BLE_DRIVE_NONE (no phone reporting). */
int ble_link_drive_state(const ble_link_t *L, uint32_t now);
/* 1 while a phone is present (an authorized link, not being ended, with a STATE younger than BLE_STATE_FRESH_MS: the primary
 * if it is one, else the newest STATE) and its STATE lacks buzzer_too: no engine sound on the buzzer */
int ble_link_buzzer_off(const ble_link_t *L, uint32_t now);
/* epoch ms of an uptime (ms), when a TIME_PING has given the offset: 1, else 0 */
int ble_link_epoch_ms(const ble_link_t *L, uint32_t uptime_ms, int64_t *epoch_ms);
uint32_t ble_link_boot_id(const ble_link_t *L);
void ble_link_stats(const ble_link_t *L, uint32_t now, ble_link_stats_t *s);
void ble_link_link_info(const ble_link_t *L, uint32_t now, int i, ble_link_info_t *info);
/* 1 when conn is an authorized (authenticated) link */
int ble_link_authorized(const ble_link_t *L, uint16_t conn);

/* STATUS "live" (bit 6): a blink - an eye closure of BLE_BLINK_MIN_S..BLE_BLINK_MAX_S - seen in the last
 * BLE_LIVE_S (a real face in front of the camera, not a photo).  Fed every frame. */
#define BLE_BLINK_MIN_S 0.1
#define BLE_BLINK_MAX_S 0.5
#define BLE_LIVE_S 60.0
typedef struct {
    int closed, have_blink;
    double close_t, blink_t;
} ble_live_t;
void ble_live_init(ble_live_t *b);
/* t: the frame's time (s); eyes_closed: the engine's output (1 closed, 0 open, < 0 no face: a closure in
 * progress is dropped).  Returns 1 while a blink was seen in the last BLE_LIVE_S. */
int ble_live_update(ble_live_t *b, double t, int eyes_closed);

/* An engine event as a ring record: type, tier (0-3), audible, the engine's detail text, the times
 * (s) and the value. */
ble_event_rec_t ble_link_make_event(int ev, int tier, int audible, const char *detail, double t_s, double t_start_s, double value);

#ifdef __cplusplus
}
#endif
#endif
