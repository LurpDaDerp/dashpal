/* dms-core aim watch: the twin of dms/aim_watch.py.
 *
 * The camera's placement (dms_input_t.aim_place, the aim score without its light part) while the driver faces the
 * road, and the face out of view at speed (on a frame whose placement was measured: aim_limit -1; NaN, a recording from
 * before the placement existed, counts nothing), fill two leaky buckets of seconds: bad_s (bad frames up, good and neutral
 * ones down, 0..aim.watch_raise_s) and good_s (good frames up, bad ones down, 0..aim.watch_clear_s).  The state turns 2
 * (the camera needs re-aiming: CAMERA_AIM, a tier-1 advisory) when bad_s reaches watch_raise_s and 1 when good_s
 * reaches watch_clear_s; the engine restarts it at every trip, driver change and recalibration. */
#include "dms_core_internal.h"

static const char *const PARTS[DMS_AIMWATCH_PARTS] = {"frame", "size", "angle", "roll", "no_face"};

void dms_aimwatch_reset(dms_aimwatch_t *w)
{
    w->bad_s = 0.0;
    w->good_s = 0.0;
    w->state = 0;
    w->since = NAN;
    for (int i = 0; i < DMS_AIMWATCH_PARTS; ++i) w->part_s[i] = 0.0;
}

void dms_aimwatch_step(dms_aimwatch_t *w, const dms_config_t *cfg, double t, double dt, int observed, double place, double limit,
                       int no_face_moving, dms_evlist_t *ev)
{
    int kind, part;
    if (no_face_moving && isfinite(limit)) {   /* NaN: a recording without the placement */
        kind = 2;
        part = DMS_AIMWATCH_PARTS - 1;
    } else if (observed && isfinite(place)) {
        kind = place < cfg->aim.watch_bad_score ? 2 : place >= cfg->aim.watch_ok_score ? 1 : 0;
        part = isfinite(limit) && limit >= 0.0 && limit < DMS_AIMWATCH_PARTS - 1 ? (int)limit : 0;
    } else {
        return;
    }
    if (kind == 2) {   /* bad */
        if (w->bad_s == 0.0) {
            w->since = t;
            for (int i = 0; i < DMS_AIMWATCH_PARTS; ++i) w->part_s[i] = 0.0;
        }
        w->bad_s = dms_py_min(cfg->aim.watch_raise_s, w->bad_s + dt);
        w->good_s = dms_py_max(0.0, w->good_s - dt);
        w->part_s[part] += dt;
    } else if (kind == 1) {   /* good */
        w->good_s = dms_py_min(cfg->aim.watch_clear_s, w->good_s + dt);
        w->bad_s = dms_py_max(0.0, w->bad_s - dt);
    } else {   /* neutral */
        w->bad_s = dms_py_max(0.0, w->bad_s - dt);
    }
    if (w->state != 2 && w->bad_s >= cfg->aim.watch_raise_s) {
        w->state = 2;
        int best = 0;
        for (int i = 1; i < DMS_AIMWATCH_PARTS; ++i)
            if (w->part_s[i] > w->part_s[best]) best = i;
        dms_ev_push(ev, DMS_EV_CAMERA_AIM, t, w->since, w->bad_s, PARTS[best], 1, 0);
        return;
    }
    if (w->state != 1 && w->good_s >= cfg->aim.watch_clear_s) w->state = 1;
}
