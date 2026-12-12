/* The bridge to firmware/components/dms_engine/ (the C twin of dms/, docs/ENGINE.md) in names of its own.
 *
 * dms_engine.h and the old dms_core.h both define dms_config_t, dms_event_t and the DMS_EV_* ids, so no file can include
 * both. app_engine_dms.c includes dms_engine.h only and speaks this header's plain types; app_engine.c includes this
 * header and dms_core.h and fills the dms_output_t that the frozen paths read (alert_sounds.c, ble_link_make_event,
 * the trip log, the console). Pure C99, no ESP-IDF header: the host simulation (firmware/host/xiao_sim) builds it too. */
#ifndef APP_ENGINE_DMS_H
#define APP_ENGINE_DMS_H

#include <stddef.h>
#include <stdint.h>

#include "dp_link.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AED_MAX_EVENTS 24   /* DMS_CAP_EVENTS (checked at build time in app_engine_dms.c) */

typedef struct {
    double t, t_start, value;
    uint8_t id;              /* frozen BLE event id 0-32 */
    uint8_t tier, audible;
    uint8_t detail_code;     /* the engine's BLE detail byte (ble_link.c detail_code gives the same from the text) */
    const char *detail;      /* the detail text ("no_return", "eyes_closed", ..., "" for none; an event name for NUISANCE_TAG) */
} aed_event_t;

typedef struct {
    double speed_kmh;        /* NaN unknown */
    double phone_live;       /* 1 live, 0 none */
    uint8_t muted;           /* shadow mode: the engine reports no sound and no chime (audible unchanged) */
    uint8_t paused;          /* overheat or aiming stream */
    uint8_t link_up;         /* the WE2 has said hello */
} aed_ctx_t;

typedef struct {
    double t;
    double dev_yaw, dev_pitch, head_yaw, head_pitch;
    double glance_s, vats_s, eye_openness, closure_s, perclos, blink_rate_per_min;
    int8_t eyes_closed;      /* 1 closed, 0 open, -1 no face / no lid reading */
    int8_t offroad;          /* -1 unknown, 0 on the road, 1 off */
    uint8_t status;          /* the engine's STATUS state 0-6 */
    uint8_t camera_ok, calibrated, quality, sound, chime, critical_level, aim_state, dropped, head_only_mode;
    uint8_t aim_level;       /* the re-aim severity while aim_state is 2 (1 slight, 2 clipped, 3 off), else 0 */
    uint8_t events_lost;
    int n_events;
    aed_event_t events[AED_MAX_EVENTS];
} aed_out_t;

#define AED_ERR_NOMEM (-2)    /* the engine state (about 1.5 MB) could not be allocated in PSRAM */
#define AED_ERR_CONFIG (-1)   /* the engine refused its built-in configuration (a build fault) */
/* Allocates the engine state once (PSRAM on the device; about 1.5 MB) and initialises it with the generated defaults
 * (dms/config_default.json). 0, AED_ERR_NOMEM or AED_ERR_CONFIG. */
int aed_init(void);
size_t aed_state_bytes(void);
/* One FRAME at t_s (XIAO uptime seconds). Returns 1 when the engine's time rule dropped it. */
int aed_step(const dp_frame_t *f, double t_s, const aed_ctx_t *ctx, aed_out_t *o);
void aed_tick(double t_s, const aed_ctx_t *ctx, aed_out_t *o);
void aed_recalibrate(double t_s);
int aed_tag_last_alert(double t_s);
void aed_reset(void);
uint32_t aed_overflows(void);
uint32_t aed_events_lost(void);
uint32_t aed_dropped(void);

#ifdef __cplusplus
}
#endif
#endif
