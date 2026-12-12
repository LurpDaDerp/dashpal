/* The engine integration point (app_engine.h) around firmware/components/dms_engine/ (the C twin of dms/,
 * docs/ENGINE.md), through the bridge app_engine_dms.h. It turns the engine's output into the dms_output_t that the
 * frozen paths read: alert_sounds.c (sound, chime, critical_level, events), ble_link_make_event (id, tier, audible,
 * detail text, t, t_start, value), the LIVE bit (eyes_closed), the re-aim flag (aim_state), STATUS (calibrated) and the
 * trip log. Pure C (only esp_attr.h on the device, for a PSRAM placement): the host simulation firmware/host/xiao_sim
 * builds this file as it is.
 *
 * Mute: the console's mute / unmute stays the platform's (alerts_set_muted, ble_gatt_set_muted), as in firmware 3.x,
 * so the engine still reports the sound and the link stops its ALERT with reason "muted". Shadow mode (alerts.shadow_mode
 * in config.json) is the engine's muted input, as the 3.x engine silenced its own output in shadow mode. */
#include "app_engine.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "app_engine_dms.h"

#ifdef ESP_PLATFORM
#include "esp_attr.h"
#define APP_ENGINE_PSRAM_BSS EXT_RAM_BSS_ATTR   /* the carry queue (about 3 KB) in PSRAM: internal RAM is Bluetooth's */
#else
#define APP_ENGINE_PSRAM_BSS
#endif

static app_engine_stats_t s_stats;
static aed_out_t s_o;             /* the bridge's output (about 1.3 KB: static, off the engine task's stack) */
static uint8_t s_shadow;
static double s_trip_t0 = NAN;    /* the first output's time this trip (summary) */
static double s_cal_t = NAN;      /* the first CALIBRATED this trip */
static double s_longest_glance;
static int s_counts[DMS_EVENT_COUNT], s_audible[DMS_EVENT_COUNT], s_tags[DMS_EVENT_COUNT];

/* Events carried to the next output. The engine can give AED_MAX_EVENTS (24, DMS_CAP_EVENTS) events in one output, but
 * dms_output_t holds DMS_MAX_EVENTS (16). The rest wait here, in order, and go out first in the next output (a FRAME's
 * or a tick's, at most APP_ENGINE_TICK_MS later) with their own times, so the phone and events.jsonl still get every
 * event. Only an event that finds this queue full, or that a new trip clears, is lost (counted in events_truncated). */
#define CARRY_MAX (2 * AED_MAX_EVENTS)
APP_ENGINE_PSRAM_BSS static dms_event_t s_carry[CARRY_MAX];
static int s_n_carry;

int app_engine_init(const app_settings_t *s)
{
    memset(&s_stats, 0, sizeof s_stats);
    s_shadow = s && s->engine.alerts.shadow_mode != 0.0;
    app_engine_new_trip_counts();
    s_n_carry = 0;
    const int rc = aed_init();
    return rc == AED_ERR_NOMEM ? APP_ENGINE_ERR_NOMEM : rc != 0 ? APP_ENGINE_ERR_CONFIG : 0;
}

const char *app_engine_name(void) { return "dms_engine 4.0 (C twin of dms)"; }

void app_engine_new_trip_counts(void)
{
    s_trip_t0 = NAN;
    s_cal_t = NAN;
    s_longest_glance = 0.0;
    memset(s_counts, 0, sizeof s_counts);
    memset(s_audible, 0, sizeof s_audible);
    memset(s_tags, 0, sizeof s_tags);
}

static void to_ctx(const app_engine_ctx_t *c, aed_ctx_t *d)
{
    d->speed_kmh = c->speed_kmh;
    d->phone_live = c->phone_live;
    d->muted = s_shadow;
    d->paused = c->paused;
    d->link_up = c->hello;
}

/* one bridge event -> the frozen event type */
static void to_event(const aed_event_t *e, dms_event_t *d)
{
    memset(d, 0, sizeof *d);
    d->type = e->id;
    d->t = e->t;
    d->t_start = e->t_start;
    d->value = e->value;
    snprintf(d->detail, sizeof d->detail, "%s", e->detail ? e->detail : "");
    d->tier = e->tier;
    d->audible = e->audible;
    d->clip = 0;
}

/* the output's events: the carried ones first (they are older), then this output's own; whatever does not fit in
 * DMS_MAX_EVENTS waits in s_carry for the next output */
static void put_events(const aed_out_t *a, dms_output_t *out)
{
    int n = 0, k = 0;
    while (k < s_n_carry && n < DMS_MAX_EVENTS) out->events[n++] = s_carry[k++];
    if (k) {
        memmove(s_carry, s_carry + k, (size_t)(s_n_carry - k) * sizeof s_carry[0]);
        s_n_carry -= k;
    }
    const int m = a ? a->n_events : 0;
    for (int i = 0; i < m; ++i) {
        if (n < DMS_MAX_EVENTS && s_n_carry == 0) {
            to_event(&a->events[i], &out->events[n++]);
        } else if (s_n_carry < CARRY_MAX) {
            to_event(&a->events[i], &s_carry[s_n_carry++]);
        } else {
            s_stats.events_truncated++;   /* never expected: the queue holds two full outputs; counted and logged by the glue */
        }
    }
    out->n_events = n;
}

/* the bridge's output -> the platform's (dms_output_t for the frozen paths, plus STATUS, camera_ok, dropped), without
 * the events (put_events) */
static void convert_fields(const aed_out_t *a, app_engine_out_t *o)
{
    memset(o, 0, sizeof *o);
    dms_output_t *out = &o->out;
    out->t = a->t;
    out->quality = a->quality;   /* DMS_QUALITY_* and DMS_Q_* share 0 tracking, 1 head only, 2 lost */
    out->gaze_mode = a->quality == DMS_Q_LOST ? DMS_G_NONE : a->quality == DMS_Q_HEAD_ONLY ? DMS_G_HEAD : DMS_G_VALID;
    out->fps = NAN;
    out->gaze_yaw = out->gaze_pitch = NAN;
    out->head_yaw = out->head_pitch = out->head_roll = NAN;
    out->rel_yaw = a->dev_yaw;           /* model degrees from the attentive centre */
    out->rel_pitch = a->dev_pitch;
    out->head_rel_yaw = a->head_yaw;
    out->head_rel_pitch = a->head_pitch;
    out->zone = -1;
    out->zone_category = -1;
    out->calibrated = a->calibrated;
    out->ready = a->calibrated;
    out->calib_status = a->calibrated ? DMS_CAL_PROVISIONAL : DMS_CAL_NONE;
    out->centre_yaw = out->centre_pitch = out->radius = NAN;
    out->calib_progress = a->calibrated ? 1.0 : 0.0;
    out->speed_kmh = NAN;
    out->buffer_s = out->buffer_max_s = out->prc = NAN;
    out->glance_s = a->glance_s;
    out->vats_s = a->vats_s;
    out->openness = a->eye_openness;
    out->eyes_closed = a->eyes_closed;
    out->closure_s = a->closure_s;
    out->perclos = a->perclos;
    out->blink_rate_pm = a->blink_rate_per_min;
    out->yawns_15min = NAN;
    out->fatigue_score = NAN;
    out->sound = a->sound;               /* DMS_SOUND_* share their values */
    out->chime = a->chime;
    out->critical_level = a->critical_level;
    out->aim_state = a->aim_state;
    out->n_events = 0;
    o->state = a->status;
    o->camera_ok = a->camera_ok;
    o->dropped = a->dropped;
    o->head_only = a->head_only_mode;
    o->offroad = a->offroad;
    o->aim_level = a->aim_level;
}

/* one engine output (its events counted once: the engine's own lost events, and the carry) */
static void convert(const aed_out_t *a, app_engine_out_t *o)
{
    convert_fields(a, o);
    put_events(a, &o->out);
    s_stats.events_lost += a->events_lost;
}

/* the trip summary's counts (summary.json) */
static void count(const app_engine_out_t *o)
{
    const dms_output_t *out = &o->out;
    if (isnan(s_trip_t0) && isfinite(out->t)) s_trip_t0 = out->t;
    for (int i = 0; i < out->n_events; ++i) {
        const dms_event_t *e = &out->events[i];
        if (e->type < 0 || e->type >= DMS_EVENT_COUNT) continue;
        s_counts[e->type]++;
        if (e->audible) s_audible[e->type]++;
        if (e->type == DMS_EV_CALIBRATED && isnan(s_cal_t)) s_cal_t = e->t;
        if ((e->type == DMS_EV_GLANCE || e->type == DMS_EV_LONG_GLANCE) && isfinite(e->value) && e->value > s_longest_glance)
            s_longest_glance = e->value;
        if (e->type == DMS_EV_NUISANCE_TAG) {
            for (int k = 0; k < DMS_EVENT_COUNT; ++k)
                if (!strcmp(e->detail, DMS_EVENT_NAMES[k])) s_tags[k]++;
        }
    }
}

void app_engine_frame(const dp_frame_t *f, double t_s, const app_engine_ctx_t *ctx, app_engine_out_t *o)
{
    aed_ctx_t c;
    to_ctx(ctx, &c);
    aed_step(f, t_s, &c, &s_o);
    convert(&s_o, o);
    s_stats.frames++;
    if (o->dropped) s_stats.dropped++;
    count(o);
}

void app_engine_tick(double t_s, const app_engine_ctx_t *ctx, app_engine_out_t *o)
{
    aed_ctx_t c;
    to_ctx(ctx, &c);
    aed_tick(t_s, &c, &s_o);
    convert(&s_o, o);
    s_stats.ticks++;
    count(o);
}

void app_engine_recalibrate(double t_s) { aed_recalibrate(t_s); }

int app_engine_tag_last_alert(double t_s) { return aed_tag_last_alert(t_s); }

void app_engine_new_trip(void)
{
    aed_reset();
    s_stats.events_truncated += (uint32_t)s_n_carry;   /* the old trip's carried events are cleared with it */
    s_n_carry = 0;
    app_engine_new_trip_counts();
}

void app_engine_end_trip(double t_s, app_engine_out_t *o)
{
    /* dms has no trip-closing events: the last output again, at t_s, with only the events still carried (the engine is
     * not stepped, so nothing is counted or sent twice) */
    convert_fields(&s_o, o);
    o->out.t = t_s;
    put_events(NULL, &o->out);
    count(o);
}

void app_engine_get_stats(app_engine_stats_t *st)
{
    *st = s_stats;
    st->overflows = aed_overflows();
    st->engine_events_lost = aed_events_lost();
    st->engine_dropped = aed_dropped();
    st->state_bytes = (uint32_t)aed_state_bytes();
}

void app_engine_summary(double t_s, dms_summary_t *s)
{
    memset(s, 0, sizeof *s);
    s->trip_s = isfinite(s_trip_t0) && t_s > s_trip_t0 ? t_s - s_trip_t0 : 0.0;
    s->drive_s = s->trip_s;   /* the engine keeps no driving clock: the whole trip */
    s->calibrated_after_s = isfinite(s_cal_t) && isfinite(s_trip_t0) ? s_cal_t - s_trip_t0 : NAN;
    memcpy(s->counts, s_counts, sizeof s_counts);
    memcpy(s->audible, s_audible, sizeof s_audible);
    memcpy(s->tags, s_tags, sizeof s_tags);
    s->longest_glance_s = s_longest_glance;
    s->longest_glance_zone = -1;
    s->glances_over_2s = s_counts[DMS_EV_GLANCE];   /* GLANCE is logged for every glance of 2 s or more */
    s->eyes_off_road_share = s->non_driving_share = s->mirror_checks_per_min = NAN;
    s->attention_score = -1.0;   /* not computed by this engine (summary.json: -1 = unknown) */
}
