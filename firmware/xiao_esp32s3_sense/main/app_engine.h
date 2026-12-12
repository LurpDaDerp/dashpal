/* The integration point between the XIAO platform layer and the driver-monitoring engine.
 *
 * The platform (main.cpp, app_link.c) gives the engine one FRAME at a time, with its capture time already mapped to XIAO
 * uptime seconds, plus the context it cannot know (phone speed, local time, phone live, pause, the WE2's hello). It
 * takes back what the BLE link, the buzzer, the LED and the trip log need. The platform itself decides the STATUS states
 * that are not about the driver (0 booting, 5 paused, 6 camera error, docs/rewrite/ARCHITECTURE.md section 7) and
 * overrides the engine's state with them; the engine decides 1 no face, 2 calibrating, 3 monitoring, 4 limited.
 *
 * app_engine.c wraps firmware/components/dms_engine/ (the C twin of dms/, docs/ENGINE.md) through the bridge
 * app_engine_dms.h (dms_engine.h and dms_core.h cannot meet in one file: both define dms_config_t and dms_event_t). The
 * engine state (about 1.5 MB) is allocated once in PSRAM by app_engine_init; the engine task needs at least 12 KB of
 * stack for dms_engine_step (docs/rewrite/tracks/T7.md; APP_ENGINE_STACK).
 *
 * The output carries the old dms_output_t so the frozen paths keep their input type: alert_sounds.c (sound selection)
 * and the event records (ble_link_make_event) read sound, chime, critical_level, events (ids 0-32, frozen and
 * append-only; tier, audible, detail text, t, t_start, value), eyes_closed, aim_state, calibrated and t. A real engine
 * fills those fields from its own output adapter; every other dms_output_t field may stay 0. Times are XIAO uptime
 * seconds, so event t_ms is XIAO uptime as the app requires.
 *
 * Rules the engine must follow (docs/ENGINE.md, T4 open issue 11): drop a frame whose time is not finite or not later
 * than the last accepted one (dropped = 1, no events); app_engine_tick is called at least every 0.5 s without a frame and
 * must not repeat events; a pause is not a stall. */
#ifndef APP_ENGINE_H
#define APP_ENGINE_H

#include <stdint.h>

#include "app_settings.h"
#include "dms_core.h"
#include "dp_link.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double speed_kmh;     /* the primary phone's fresh speed, NaN unknown (ble_gatt_context) */
    double local_min;     /* local minutes of the day, NaN unknown */
    double phone_live;    /* 1 while a phone is live, else 0 */
    uint8_t paused;       /* overheat pause or the aiming stream: missing frames are not a stall */
    uint8_t hello;        /* the WE2 has said hello (or sent a FRAME) since boot */
    /* No mute here. The engine's muted input is shadow mode (alerts.shadow_mode in config.json), read once by
     * app_engine_init, as the 3.x engine silenced its own output in shadow mode. The console's mute / unmute is the
     * platform's (alerts_set_muted, ble_gatt_set_muted): the engine still reports the sound and the link stops its
     * ALERT with reason "muted". */
} app_engine_ctx_t;

typedef struct {
    dms_output_t out;     /* see above: sound, chime, critical_level, events, eyes_closed, aim_state, calibrated, t */
    uint8_t state;        /* the engine's STATUS state (1-4; 0, 5, 6 when it decides them itself) */
    uint8_t camera_ok;    /* the engine accepts frames (0 = it sees a stall) */
    uint8_t dropped;      /* this frame was dropped (time rule) */
    uint8_t head_only;    /* the engine runs on the head-pose centre (head-only calibration fallback) */
    int8_t offroad;       /* -1 unknown, 0 on the road, 1 off the road */
    uint8_t aim_level;    /* the re-aim severity while out.aim_state is 2 (1 slight, 2 clipped, 3 off), else 0 (dms_out_t;
                           * not in the old dms_output_t) */
} app_engine_out_t;

typedef struct {
    uint32_t frames, ticks, dropped;      /* engine calls; frames dropped by the time rule */
    uint32_t events_truncated;            /* events lost by the wrapper: past DMS_MAX_EVENTS (16) they wait for the next output;
                                           * only a full carry queue (two outputs' worth) or a new trip loses them (never expected) */
    uint32_t events_lost;                 /* events the engine itself could not fit (dms_out_t.events_lost, summed) */
    uint32_t overflows;                   /* dms_engine_overflows(): ring entries dropped (frames faster than 30 fps) */
    uint32_t engine_events_lost;          /* dms_engine_events_lost() */
    uint32_t engine_dropped;              /* dms_engine_dropped() */
    uint32_t state_bytes;                 /* dms_engine_size() */
} app_engine_stats_t;

#define APP_ENGINE_ERR_NOMEM (-2)    /* no PSRAM for the engine state (about 1.5 MB) */
#define APP_ENGINE_ERR_CONFIG (-1)   /* the engine refused its built-in configuration (a build fault; config.json is not read) */
/* 0, APP_ENGINE_ERR_NOMEM or APP_ENGINE_ERR_CONFIG (the boot halts after Bluetooth is up: the engine cannot run) */
int app_engine_init(const app_settings_t *s);
/* A short name for the boot log and "stats" */
const char *app_engine_name(void);
/* One FRAME; t_s = its capture time in XIAO uptime seconds. An output carries at most DMS_MAX_EVENTS (16) events; the
 * engine can give 24 (DMS_CAP_EVENTS), and the rest go out first in the next output (frame, tick or end_trip). */
void app_engine_frame(const dp_frame_t *f, double t_s, const app_engine_ctx_t *ctx, app_engine_out_t *o);
/* No FRAME for a while (called at least every 0.5 s then): an output for t_s with no new events. */
void app_engine_tick(double t_s, const app_engine_ctx_t *ctx, app_engine_out_t *o);
/* Recalibrate (button hold, console "calib", app COMMAND 2, the end of an aiming stream). */
void app_engine_recalibrate(double t_s);
/* Tag the last alert as wrong (button short press, console "tag"): 1 if one was tagged. */
int app_engine_tag_last_alert(double t_s);
/* A new trip: everything cleared. */
void app_engine_new_trip(void);
/* The trip ends (sleep): its closing events (none from this engine; only events still carried from the last output). */
void app_engine_end_trip(double t_s, app_engine_out_t *o);
/* Diagnostics for "stats" and the status line (the T7 glue duties: overflows and lost events are reported). */
void app_engine_get_stats(app_engine_stats_t *st);
/* The trip summary for summary.json: event counts, audible counts, nuisance tags, trip time, time to calibrate, the
 * longest glance; the shares, zones and attention score are not computed by this engine (-1 / 0). */
void app_engine_summary(double t_s, dms_summary_t *s);
/* Clears the summary's counts (a new trip; app_engine_new_trip calls it). */
void app_engine_new_trip_counts(void);

#ifdef __cplusplus
}
#endif
#endif
