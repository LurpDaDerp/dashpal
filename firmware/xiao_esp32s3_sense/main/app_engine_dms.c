/* See app_engine_dms.h: the only file of the XIAO app that includes dms_engine.h. Pure C99. */
#include "app_engine_dms.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "dms_engine.h"

#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#endif

/* the bridge's event list holds every event the engine can give in one output */
typedef char aed_events_fit[(AED_MAX_EVENTS >= DMS_CAP_EVENTS) ? 1 : -1];
/* the FRAME flag bits are the contract's on both sides */
typedef char aed_flags_match[(DMS_F_FACE == DP_FF_FACE && DMS_F_GAZE == DP_FF_GAZE && DMS_F_HEAD_R == DP_FF_HEAD_R &&
                              DMS_F_EYE_OK_R == DP_FF_EYE_OK_R && DMS_F_EYE_OK_L == DP_FF_EYE_OK_L && DMS_F_LID == DP_FF_LID &&
                              DMS_F_R_DROWSY == DP_FF_R_DROWSY && DMS_F_HEAD_PITCH == DP_FF_HEAD_PITCH && DMS_F_DET_RAN == DP_FF_DET_RAN &&
                              DMS_F_IR == DP_FF_IR && DMS_F_GAZE_RAN == DP_FF_GAZE_RAN && DMS_F_MIRRORED == DP_FF_MIRRORED) ? 1 : -1];

static dms_engine_t *s_eng;   /* dms_engine_size() bytes, allocated once at boot and never freed */
static dms_out_t *s_out;      /* the engine's output (about 1 KB; beside the state, off the task stack) */

size_t aed_state_bytes(void) { return dms_engine_size(); }

/* PSRAM only for the state: at about 1.5 MB it can never fit the ESP32-S3's internal RAM (about 200 KB free after boot,
 * idf.py size), so there is no internal fallback. internal_ok: a small block (the output) may fall back to internal RAM. */
static void *alloc_big(size_t n, int internal_ok)
{
#ifdef ESP_PLATFORM
    void *p = heap_caps_calloc(1, n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!p && internal_ok) p = heap_caps_calloc(1, n, MALLOC_CAP_8BIT);
    return p;
#else
    (void)internal_ok;
    return calloc(1, n);
#endif
}

int aed_init(void)
{
    if (!s_eng) s_eng = (dms_engine_t *)alloc_big(dms_engine_size(), 0);
    if (!s_out) s_out = (dms_out_t *)alloc_big(sizeof *s_out, 1);
    if (!s_eng || !s_out) return AED_ERR_NOMEM;
    return dms_engine_init(s_eng, &dms_config_default) == DMS_OK ? 0 : AED_ERR_CONFIG;
}

static void to_ctx(const aed_ctx_t *c, dms_ctx_t *d)
{
    d->speed_kmh = c->speed_kmh;
    d->phone_live = c->phone_live;
    d->muted = c->muted;
    d->paused = c->paused;
    d->link_up = c->link_up;
}

static void from_out(const dms_out_t *s, aed_out_t *o)
{
    memset(o, 0, sizeof *o);
    o->t = s->t;
    o->dev_yaw = s->dev_yaw;
    o->dev_pitch = s->dev_pitch;
    o->head_yaw = s->head_yaw;
    o->head_pitch = s->head_pitch;
    o->glance_s = s->glance_s;
    o->vats_s = s->vats_s;
    o->eye_openness = s->eye_openness;
    o->closure_s = s->closure_s;
    o->perclos = s->perclos;
    o->blink_rate_per_min = s->blink_rate_per_min;
    o->eyes_closed = s->eyes_closed;
    o->offroad = s->offroad;
    o->status = s->status;
    o->camera_ok = s->camera_ok;
    o->calibrated = s->calibrated;
    o->quality = s->quality;
    o->sound = s->sound;
    o->chime = s->chime;
    o->critical_level = s->critical_level;
    o->aim_state = s->aim_state;
    o->aim_level = s->aim_level;
    o->dropped = s->dropped;
    o->head_only_mode = s->head_only_mode;
    o->events_lost = s->events_lost;
    const int n = s->n_events < AED_MAX_EVENTS ? s->n_events : AED_MAX_EVENTS;
    for (int i = 0; i < n; ++i) {
        const dms_event_t *e = &s->events[i];
        aed_event_t *d = &o->events[i];
        d->t = e->t;
        d->t_start = e->t_start;
        d->value = e->value;
        d->id = e->id;
        d->tier = e->tier;
        d->audible = e->audible;
        d->detail_code = e->detail_code;
        d->detail = e->detail == DMS_DETAIL_NONE ? "" : dms_detail_name(e->detail);
    }
    o->n_events = n;
}

int aed_step(const dp_frame_t *f, double t_s, const aed_ctx_t *ctx, aed_out_t *o)
{
    dms_frame_t fr;
    memset(&fr, 0, sizeof fr);
    fr.t = t_s;
    fr.flags = f->flags & (uint16_t)~(DP_FF_MOTION_MASK | DP_FF_MOTION_OK);   /* the scene motion is the tracking gate's only */
    memcpy(fr.gaze, f->gaze, sizeof fr.gaze);
    memcpy(fr.ray, f->ray, sizeof fr.ray);
    memcpy(fr.head_R, f->head_R, sizeof fr.head_R);
    memcpy(fr.lid, f->lid, sizeof fr.lid);
    fr.resid = f->resid;
    fr.r_drowsy = f->r_drowsy;
    fr.head_pitch_deg = f->head_pitch_deg;
    memcpy(fr.face_box, f->face_box, sizeof fr.face_box);
    memcpy(fr.eye_px, f->eye_px, sizeof fr.eye_px);
    fr.iod_px = f->iod_px;
    memcpy(fr.head_ypr_deg, f->head_ypr_deg, sizeof fr.head_ypr_deg);
    memcpy(fr.lm_box, f->lm_box, sizeof fr.lm_box);
    fr.mar = f->mar;
    fr.presence = f->presence;
    fr.det_score = f->det_score;
    fr.img_w = f->img_w;
    fr.img_h = f->img_h;
    fr.orient_k = f->orient_k;   /* a change makes the engine learn its centre again (the virtual camera turned) */
    dms_ctx_t c;
    to_ctx(ctx, &c);
    const int dropped = dms_engine_step(s_eng, &fr, &c, s_out);
    from_out(s_out, o);
    return dropped;
}

void aed_tick(double t_s, const aed_ctx_t *ctx, aed_out_t *o)
{
    dms_ctx_t c;
    to_ctx(ctx, &c);
    dms_engine_tick(s_eng, t_s, &c, s_out);
    from_out(s_out, o);
}

void aed_recalibrate(double t_s) { dms_engine_recalibrate(s_eng, t_s); }

int aed_tag_last_alert(double t_s)
{
    dms_event_t ev;
    return dms_engine_tag_last_alert(s_eng, t_s, &ev);
}

void aed_reset(void) { dms_engine_reset(s_eng); }
uint32_t aed_overflows(void) { return s_eng ? dms_engine_overflows(s_eng) : 0u; }
uint32_t aed_events_lost(void) { return s_eng ? dms_engine_events_lost(s_eng) : 0u; }
uint32_t aed_dropped(void) { return s_eng ? dms_engine_dropped(s_eng) : 0u; }
