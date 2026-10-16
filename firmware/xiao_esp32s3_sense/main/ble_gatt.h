/* The DashPal Bluetooth link on the device (docs/BLE_PROTOCOL.md): NimBLE peripheral with no Bluetooth pairing or bonding,
 * GATT table (INFO, IDENTIFY, TX, RX, AUTH, the pairing service, Device Information), advertising, pairing window, the
 * pairing code (eFuse) and the paired phones' records (NVS), the "ble_link" task (core 0) that runs the pure link logic
 * (ble_link.c) and notifies its frames sealed (ble_auth.c), and the "ble_auth" worker that computes pairings.
 *
 * Two steps:
 *   ble_gatt_prepare (boot, before the back-end task): the link and auth state (PSRAM), the code and the records, the
 *     mutex and queue.  From then on the back end routes every sound and event through it; with no phone connected that
 *     simply means "the buzzer plays".
 *   ble_gatt_start (the end of app_main): the controller and the NimBLE host, if internal RAM allows;
 *     on any failure Bluetooth is released again and the reason shows in the "ble" status.
 *
 * Threads: every call below is safe from any task (one mutex around the pure cores; nothing here blocks for long, a
 * pairing's NVS write excepted).  NimBLE itself is only called from the NimBLE host task and the ble_link task (both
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

#define BLE_FW_MAJOR 3          /* INFO fw_major / fw_minor and the DIS firmware revision: dms-core 3.4 */
#define BLE_FW_MINOR 4

typedef struct {
    uint32_t boot_id;           /* random, non-zero, drawn this boot */
    uint32_t ack_ms;            /* device.ble_ack_ms */
    int typed_sounds;           /* device.alert_sounds (COMMAND 6 test sounds) */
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
/* epoch ms of an uptime, once a phone has sent the time: 1, else 0 */
int ble_gatt_epoch_ms(uint32_t uptime_ms, int64_t *epoch_ms);

/* --- controls (post to the ble_link task; safe from the alerts task and the console) --- */
void ble_gatt_open_window(void);     /* 5 presses / "ble pair": 120 s */
void ble_gatt_unpair_all(void);      /* "ble unpair": every phone forgotten and disconnected */
void ble_gatt_wipe_and_open(void);   /* 10 presses: every phone forgotten and disconnected, then the window (120 s) */

/* The "ble" console status: one JSON object (no newline) into buf. */
void ble_gatt_status_json(char *buf, size_t cap);
/* A short block for "stats": "state":..,"phones":..,"links":..,"target":.. (no braces). */
void ble_gatt_stats_json(char *buf, size_t cap);
/* The console's pairing-code commands (docs/BLE_PROTOCOL.md section 8), one JSON object each (no newline):
 *   label:    the code, its name and link, only while no phone is paired;
 *   keygen:   burns a new board's code into eFuse once (confirm = 1; 0 prints the usage), then prints as label;
 *   selftest: the cryptography against published values and the v2 vectors, one timed X25519 and one timed pairing
 *             answer through the worker. */
void ble_gatt_label_json(char *buf, size_t cap);
void ble_gatt_keygen_json(int confirm, char *buf, size_t cap);
void ble_gatt_selftest_json(char *buf, size_t cap);

#ifdef __cplusplus
}
#endif
#endif
