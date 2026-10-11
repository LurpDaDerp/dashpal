/* dms-core distraction rules: the twin of dms/distraction.py (D1 attention buffer, D2 VATS,
 * D3 phone pattern, logged glances / mirror checks / cognitive indicators).  A frame's state
 * holds over the interval ENDING at the frame (dt); NONE frames freeze every clock. */
#include "dms_core_internal.h"

#define D_ (cfg->distraction)

static void clear_glance_zones(dms_distraction_t *d)
{
    for (int i = 0; i < d->n_names; ++i) d->glance_zone_s[i] = 0.0;
}

void dms_distraction_reset(dms_distraction_t *d, const dms_config_t *cfg)
{
    d->n_names = cfg->n_zones + 1;
    d->road_centre = 0;
    for (int i = 0; i < cfg->n_zones; ++i)
        if (cfg->zones[i].shape == DMS_SHAPE_CIRCLE) d->road_centre = i;
    d->buffer_s = d->buffer_max_s = D_.buffer_highway_s;
    d->glance_active = 0;
    d->glance_s = 0.0;
    d->glance_zone = -1;
    d->vats_s = 0.0;
    d->shoulder_state = 0;
    d->prc = NAN;
    d->on_road = 0;
    d->initialised = 0;
    d->armed = 1;
    dms_segwin_init(&d->vats, D_.vats_window_s);
    d->vats_armed = 1;
    d->onroad_run = 0.0;
    d->prev_offroad = 0;
    d->zone = -1;
    d->zone_time = 0.0;
    d->shoulder = 0;
    d->glance_start = 0.0;
    clear_glance_zones(d);
    d->lap_time = 0.0;
    d->lap_counted = 0;
    dms_ring_init(&d->lap_r, DMS_CAP_SHORT);
    d->last_phone_t = -1e9;
    d->last_mirror_end = -1e9;
    dms_bucketwin_init(&d->prc_w, (int)nearbyint(D_.prc_window_s), 1.0);
    dms_bucketwin_init(&d->road_w, (int)nearbyint(D_.tentative_share_window_s), 1.0);
    dms_samplering_init(&d->disp, (int)(D_.prc_window_s * 2.0) + 2, 0.5);
    d->last_concentration_t = -1e9;
    d->last_scan_t = NAN;
    d->no_scan_emitted = 0;
}

void dms_distraction_init(dms_distraction_t *d, const dms_config_t *cfg)
{
    d->valid_s = d->offroad_s = d->nondriving_s = 0.0;
    d->glances_over_2s = 0;
    d->longest_glance_s = 0.0;
    d->longest_glance_zone = -1;
    d->mirror_checks = 0;
    for (int i = 0; i <= DMS_MAX_ZONES; ++i) d->zone_s[i] = 0.0;
    dms_distraction_reset(d, cfg);
}

static double budget(const dms_config_t *cfg, const dms_context_t *ctx)
{
    double s = cfg->vehicle.sensitivity;
    double scale = s == DMS_VEHICLE_SENSITIVITY_LOW ? D_.sensitivity_low : (s == DMS_VEHICLE_SENSITIVITY_HIGH ? D_.sensitivity_high : 1.0);
    int low = s == DMS_VEHICLE_SENSITIVITY_LOW;
    if (!ctx->speed_known) {   /* no speed source: the unknown-speed budget */
        double b = D_.buffer_unknown_s * scale;
        return low ? dms_py_min(b, D_.low_cap_highway_s) : b;
    }
    if (ctx->highway) {
        double b = D_.buffer_highway_s * scale;
        return low ? dms_py_min(b, D_.low_cap_highway_s) : b;
    }
    double b = D_.buffer_city_s * scale;
    return low ? dms_py_min(b, D_.low_cap_city_s) : b;
}

static double rate(const dms_config_t *cfg, int drain)
{
    switch (drain) {
    case DMS_DRAIN_DRIVING: return D_.drain_driving;
    case DMS_DRAIN_STANDARD: return D_.drain_standard;
    case DMS_DRAIN_LAP: return D_.drain_lap;
    case DMS_DRAIN_FAR: return D_.drain_far;
    default: return 0.0;
    }
}

static double grace(const dms_distraction_t *d, const dms_config_t *cfg, int drain)
{
    if (drain == DMS_DRAIN_DRIVING) return D_.grace_driving_s;
    if (drain == DMS_DRAIN_FAR && d->shoulder) return D_.grace_shoulder_s;
    return 0.0;
}

/* index of the zone with the most glance time (first maximum; OTHER when nothing is recorded) */
static int glance_zone_best(const dms_distraction_t *d)
{
    int best = d->n_names - 1;
    double best_s = -1.0;
    for (int i = 0; i < d->n_names; ++i) {
        if (d->glance_zone_s[i] > best_s) {
            best = i;
            best_s = d->glance_zone_s[i];
        }
    }
    return best;
}

static void end_glance(dms_distraction_t *d, const dms_config_t *cfg, const dms_zonemap_t *zm, double t_end,
                       dms_evlist_t *ev)
{
    double dur = t_end - d->glance_start;
    int best = glance_zone_best(d);
    if (dur > d->longest_glance_s) {
        d->longest_glance_s = dur;
        d->longest_glance_zone = best;
    }
    if (dur > D_.log_glance_s) {
        d->glances_over_2s++;
        dms_ev_push(ev, DMS_EV_GLANCE, t_end, d->glance_start, dur, best < cfg->n_zones ? cfg->zones[best].name : "OTHER", 0, 0);
    }
    (void)zm;
    d->glance_active = 0;
    clear_glance_zones(d);
    d->lap_time = 0.0;
    d->lap_counted = 0;
}

static void leave_zone(dms_distraction_t *d, const dms_config_t *cfg, double t, const dms_context_t *ctx)
{
    int mirror = d->zone >= 0 && d->zone < cfg->n_zones && strstr(cfg->zones[d->zone].name, "MIRROR") != NULL;
    if (mirror && d->zone_time >= D_.mirror_check_min_s) {
        d->last_mirror_end = t;
        if (ctx->alert_ok) d->mirror_checks++;
    }
}

void dms_distraction_update(dms_distraction_t *d, const dms_config_t *cfg, const dms_zonemap_t *zm,
                            const dms_gaze_view_t *g, const dms_context_t *ctx, dms_evlist_t *ev)
{
    double t = g->t, dt = g->dt;
    double b = budget(cfg, ctx) * g->budget_scale;
    if (!d->initialised) {
        d->buffer_s = b;
        d->initialised = 1;
    }
    d->buffer_max_s = b;
    if (d->buffer_s > b) d->buffer_s = b;
    if (g->gap_reset && d->glance_active) {
        end_glance(d, cfg, zm, t - dt, ev);
        d->onroad_run = 0.0;
    }
    int known = g->mode == DMS_G_VALID || g->mode == DMS_G_HEAD || g->mode == DMS_G_LOOK_BACK;
    d->on_road = known && g->category == DMS_CAT_ON_ROAD;
    if (known) {
        d->valid_s += dt;
        if (g->category == DMS_CAT_ON_ROAD) {
            if (d->zone != g->zone) {
                leave_zone(d, cfg, t, ctx);
                d->zone = g->zone;
                d->zone_time = 0.0;
            }
            double before = d->onroad_run;
            d->onroad_run += dt;
            double refill = d->onroad_run - dms_py_max(before, D_.refill_delay_s);
            if (refill > 0.0) d->buffer_s = dms_py_min(b, d->buffer_s + refill * D_.refill_rate);
            if (d->glance_active && d->onroad_run >= cfg->smoothing.glance_end_s) end_glance(d, cfg, zm, t - d->onroad_run, ev);
            d->shoulder = 0;
        } else {
            /* low frame rates: an off-road sample after an on-road / unknown one proves only a short look */
            if (!d->prev_offroad) dt = dms_py_min(dt, cfg->timing.single_sample_s);
            d->offroad_s += dt;
            if (g->category == DMS_CAT_NON_DRIVING) d->nondriving_s += dt;
            if (!d->glance_active) {
                d->glance_active = 1;
                d->glance_start = t - dt;
            }
            if (d->zone != g->zone) {
                leave_zone(d, cfg, t, ctx);
                d->zone = g->zone;
                d->zone_time = 0.0;
                if (g->drain == DMS_DRAIN_FAR)
                    d->shoulder = g->head_speed >= D_.shoulder_head_speed_dps || t - d->last_mirror_end <= D_.shoulder_after_mirror_s ||
                                  t - ctx->last_pulse_t <= cfg->context.lane_change_window_s;
                else
                    d->shoulder = 0;
            } else if (g->drain == DMS_DRAIN_FAR && !d->shoulder && d->zone_time < D_.grace_shoulder_s) {
                d->shoulder = t - ctx->last_pulse_t <= cfg->context.lane_change_window_s;
            }
            d->onroad_run = 0.0;
            double z0 = d->zone_time;
            d->zone_time += dt;
            double drain_t = d->zone_time - dms_py_max(z0, grace(d, cfg, g->drain));
            if (drain_t > 0.0) d->buffer_s -= drain_t * rate(cfg, g->drain);
            if (g->zone >= 0 && g->zone < d->n_names) d->glance_zone_s[g->zone] += dt;
            if (g->category == DMS_CAT_NON_DRIVING) dms_segwin_add(&d->vats, t - dt, t);
            if (g->drain == DMS_DRAIN_LAP) {
                d->lap_time += dt;
                if (d->lap_time >= D_.phone_glance_s && !d->lap_counted) {
                    d->lap_counted = 1;
                    d->lap_times[dms_ring_push(&d->lap_r)] = t;
                }
            }
        }
        if (g->zone >= 0 && g->zone <= DMS_MAX_ZONES) d->zone_s[g->zone] += dt;
        dms_bucketwin_add(&d->road_w, t, d->on_road ? dt : 0.0, dt);
    }
    d->prev_offroad = known && g->category != DMS_CAT_ON_ROAD;
    d->shoulder_state = d->shoulder;
    d->glance_s = d->glance_active ? t - d->glance_start : 0.0;
    d->glance_zone = d->glance_active ? glance_zone_best(d) : -1;

    /* D1 */
    if (d->buffer_s <= 0.0) {
        d->buffer_s = 0.0;
        if (d->armed && known && !d->on_road) {
            d->armed = 0;
            int trusted = g->confident;
            if (!trusted) {   /* tentative: only if the gaze was mostly on the road by the tentative centre */
                double ra, rb;
                dms_bucketwin_sums(&d->road_w, t, &ra, &rb);
                trusted = rb > 0.0 && ra >= D_.tentative_onroad_share * rb;
            }
            dms_ev_push(ev, DMS_EV_LONG_GLANCE, t, d->glance_start, d->glance_s, dms_zones_name(zm, g->zone),
                        ctx->alert_ok && !ctx->stationary && trusted, 0);
        }
    }
    if (!d->armed && d->buffer_s >= D_.rearm_fraction * b) d->armed = 1;

    /* D2 */
    d->vats_s = dms_segwin_total(&d->vats, t);
    if (d->vats_armed && d->vats_s >= D_.vats_threshold_s && g->calibrated && g->confident) {
        d->vats_armed = 0;
        dms_ev_push(ev, DMS_EV_VATS, t, t - D_.vats_window_s, d->vats_s, "", ctx->alert_ok && !ctx->stationary, 0);
    }
    if (!d->vats_armed && d->vats_s <= D_.vats_rearm_fraction * D_.vats_threshold_s) d->vats_armed = 1;

    /* D3 */
    while (d->lap_r.n > 0 && d->lap_times[d->lap_r.head] < t - D_.phone_window_s) dms_ring_pop(&d->lap_r);
    if (d->lap_r.n >= D_.phone_count && ctx->alert_ok && g->calibrated && g->confident && t - d->last_phone_t >= D_.phone_repeat_s) {
        d->last_phone_t = t;
        dms_ev_push(ev, DMS_EV_PHONE_PATTERN, t, d->lap_times[d->lap_r.head], (double)d->lap_r.n, "", 1, 0);
        dms_ring_clear(&d->lap_r);
    }

    /* logged-only cognitive indicators */
    if (g->mode == DMS_G_VALID && g->calibrated && isfinite(g->yaw)) {
        int in_cone = g->yaw * g->yaw + g->pitch * g->pitch <= D_.prc_radius_deg * D_.prc_radius_deg;
        dms_bucketwin_add(&d->prc_w, t, in_cone ? dt : 0.0, dt);
        dms_samplering_push(&d->disp, t, g->yaw, g->pitch);
        if (g->zone != d->road_centre || !isfinite(d->last_scan_t)) {
            d->last_scan_t = t;
            d->no_scan_emitted = 0;
        }
        if (ctx->alert_ok && !d->no_scan_emitted && t - d->last_scan_t >= D_.no_scan_s) {
            d->no_scan_emitted = 1;
            dms_ev_push(ev, DMS_EV_NO_SCANNING, t, d->last_scan_t, t - d->last_scan_t, "", 0, 0);
        }
    }
    double a, v;
    dms_bucketwin_sums(&d->prc_w, t, &a, &v);
    d->prc = v >= 0.9 * D_.prc_window_s ? a / v : NAN;
    if (isfinite(d->prc) && d->prc >= D_.prc_high && ctx->alert_ok && t - d->last_concentration_t >= D_.prc_window_s) {
        double sd = dms_samplering_dispersion(&d->disp, t, D_.prc_window_s, 10);
        if (isfinite(sd) && sd < D_.prc_max_sd_deg) {
            d->last_concentration_t = t;
            dms_ev_push(ev, DMS_EV_GAZE_CONCENTRATION, t, t - D_.prc_window_s, d->prc, "", 0, 0);
        }
    }
}
