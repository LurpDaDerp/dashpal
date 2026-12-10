/* The DashPal Bluetooth link on the device (docs/BLE_PROTOCOL.md): NimBLE peripheral with no Bluetooth pairing or bonding,
 * GATT table (INFO, IDENTIFY, TX, RX, AUTH, VIEW, the three pairing services, Device Information), advertising, pairing
 * window and setup hold, the paired phones' records (NVS), the "ble_link" task (core 0) that runs the pure link logic
 * (ble_link.c) and notifies its frames sealed (ble_auth.c), and the "ble_auth" worker that computes pairings.
 *
 * Two steps:
 *   ble_gatt_prepare (boot, before the back-end task): the link and auth state (PSRAM), the records, the
 *     mutex and queue.  From then on the back end routes every sound and event through it; with no phone connected that
 *     simply means "the buzzer plays".
 *   ble_gatt_start (the end of app_main): the controller and the NimBLE host, if internal RAM allows;
 *     on any failure Bluetooth is released again and the reason shows in the "ble" status.
 *
 * Threads: every call below is safe from any task (one mutex around the pure cores; nothing here blocks for long, a
 * commit's NVS write excepted).  NimBLE itself is only called from the NimBLE host task and the ble_link task (both
 * internal-RAM stacks on core 0); NVS work runs there too. */
#ifndef BLE_GATT_H
#define BLE_GATT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ble_link.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BLE_FW_MAJOR 4          /* INFO fw_major / fw_minor and the DIS firmware revision: dms-core 4.0.0 (the app's re-aim needs >= 3.6) */
#define BLE_FW_MINOR 0
#define BLE_FW_PATCH 0          /* the DIS string only (INFO carries major and minor) */

/* device.ble_idle_drop_s: while both connections are taken (advertising off), the authenticated link silent longest is
 * ended once its last valid frame is this old; never the routing target or the aiming stream's link; 0 = never.
 * Design choice: 600 s default (a phone that drives sends STATE every few seconds); 60 s floor, far above the 3 s after
 * which a silent phone's routed alert falls to the buzzer, so an ended link never has an alert routed to it. */
#define BLE_IDLE_DROP_S_DEFAULT 600
#define BLE_IDLE_DROP_S_MIN 60
#define BLE_IDLE_DROP_S_MAX 86400

typedef struct {
    uint32_t boot_id;           /* random, non-zero, drawn this boot */
    uint32_t ack_ms;            /* device.ble_ack_ms */
    int typed_sounds;           /* device.alert_sounds (COMMAND 6 test sounds) */
    int idle_drop_s;            /* device.ble_idle_drop_s: > 0 seconds; 0 (left out) = BLE_IDLE_DROP_S_DEFAULT; < 0 = off */
} ble_gatt_config_t;

/* 0, or -1 (no memory: Bluetooth stays off for this boot). */
int ble_gatt_prepare(const ble_gatt_config_t *cfg);
/* 0 = Bluetooth running, -1 = failed (reason in ble_gatt_state); needs ble_gatt_prepare first. */
int ble_gatt_start(size_t internal_budget, size_t internal_floor);
/* Stop advertising, drop the links and stop the host (before deep sleep).  Bounded wait. */
void ble_gatt_stop(void);
bool ble_gatt_prepared(void);
/* "off" (device.ble 0 / not prepared), "starting", "running", "failed", "stopped" + the failure text */
const char *ble_gatt_state(void);
const char *ble_gatt_reason(void);

/* --- the back end --- */
/* The engine's sound request (ble_link_on_sound); one-shots the buzzer must play now are queued to it
 * here, the gate is set before this returns.  Returns the gate, or -1 when not prepared (the caller
 * then drives the buzzer itself). */
int ble_gatt_on_sound(uint8_t cont_sound, uint8_t cont_tier, uint8_t level, const ble_once_t *once, int n_once);
void ble_gatt_on_event(const ble_event_rec_t *e);
void ble_gatt_set_device(uint8_t state, uint8_t dev_flags, uint8_t fps_x10, int8_t temp_c);
void ble_gatt_set_muted(bool muted);
/* speed (km/h) and local time (minutes of the day): NaN when unknown or not prepared; phone_live 1 while a phone is
 * live (ble_link_phone_live), else 0 (also when not prepared) */
void ble_gatt_context(double *speed_kmh, double *local_min, double *phone_live);
/* 1 while a connected phone reports the car moving (5 km/h or more; ble_link_moving): the button may not turn it off */
int ble_gatt_moving(void);
/* The phones' drive state for the tracking gate (ble_link_drive_state: BLE_DRIVE_ACTIVE / IDLE / NONE); NONE while
 * Bluetooth does not run */
int ble_gatt_drive_state(void);
/* 1 while a present phone has "also beep on DashPal" off (ble_link_buzzer_off): the buzzer plays no engine alert; 0 while
 * Bluetooth does not run */
int ble_gatt_buzzer_off(void);
/* true while Bluetooth runs (the button's pairing gestures need it) */
bool ble_gatt_running(void);
/* epoch ms of an uptime, once a phone has sent the time: 1, else 0 */
int ble_gatt_epoch_ms(uint32_t uptime_ms, int64_t *epoch_ms);

/* The engine tracked a face for ms more (the back end, per live frame): a boot window closes after 5 minutes of it */
void ble_gatt_note_face(uint32_t ms);

/* --- the aiming picture (ble_view.h, docs/BLE_PROTOCOL.md section 3.5) --- */
/* true while a phone streams it, in its setup or a paired phone's re-aim (the back end then scores every frame and
 * offers pictures) */
bool ble_gatt_view_on(void);
/* 1 once after an aiming stream that was on stopped (the back end recalibrates and clears the camera's re-aim flag), else 0 */
int ble_gatt_take_view_ended(void);
/* The device's gates (the back end every frame, the pipeline task when frames stop reaching the engine): the camera
 * delivering frames to the engine, the USB viewer on (the encoder's readiness is added here) */
void ble_gatt_view_device(int camera_ok, int usb_busy);
/* This frame's aim result (sent at most every 200 ms, at once when the face comes or goes) */
void ble_gatt_aim_put(const ble_view_aim_t *a);
/* An aiming picture from the vision board (a grey JPEG of at most BLE_VIEW_MAX_JPEG bytes; view_relay.h) and the quarter
 * turns of its FRAME (orient_k 0-3, any other value unknown), when the stream wants one: copied into the view core's
 * buffer (non-blocking); dropped otherwise.  Its records carry the orient byte (ble_view.h BLE_VIEW_ORIENT_KNOWN). */
void ble_gatt_view_offer(const uint8_t *jpeg, size_t len, uint8_t orient_k);
/* The JPEG for token (NULL / 0: dropped): its frame number once the link took it, 0 when it did not (dropped, or the
 * stream that asked for it has stopped) */
int ble_gatt_view_put(uint32_t token, const uint8_t *jpeg, size_t len);

/* --- controls (post to the ble_link task; safe from the alerts task and the console) --- */
void ble_gatt_open_window(void);     /* the button's double press: 120 s, source button (a setup in progress is undone) */
void ble_gatt_console_pair(void);    /* "ble pair": 120 s, source console */
/* "ble unpair" / the button's 10-s hold: every phone forgotten and disconnected, then the window: 120 s with its source
 * (console / button), then silent (source boot) until 10 minutes after; a single press ends it */
void ble_gatt_unpair_all(void);
void ble_gatt_wipe_and_open(void);
void ble_gatt_end_window(void);      /* the button's single press: the window's time ends now (ble_link_end_window) */
/* true while the pairing window is open (as BLE_DO_WINDOW last reported it; a setup hold keeps it open) */
bool ble_gatt_window_open(void);
/* The pairing window for its tick (pair_tick.h): 1 while open, with its source (BLE_WSRC_*), its generation
 * (ble_link_window_gen) and whether a setup hold is live; 0 (and zeros) while closed or Bluetooth is not running */
int ble_gatt_pairing(int *src, uint32_t *gen, int *hold);

/* The "ble" console status: one JSON object (no newline) into buf. */
void ble_gatt_status_json(char *buf, size_t cap);
/* A short block for "stats": "state":..,"phones":..,"links":..,"target":.. (no braces). */
void ble_gatt_stats_json(char *buf, size_t cap);
/* "ble selftest" (docs/BLE_PROTOCOL.md section 8), one JSON object (no newline): the cryptography against published values
 * and the shared vectors, one timed X25519 and one timed pairing answer through the worker. */
void ble_gatt_selftest_json(char *buf, size_t cap);

#ifdef __cplusplus
}
#endif
#endif
