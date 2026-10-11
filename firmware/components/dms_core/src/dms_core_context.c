/* dms-core vehicle context: the twin of dms/context.py (speed gates with the alert_ok hysteresis and
 * the known-stop flag, straight driving, junction turns / curves that extend the forward road,
 * lane-change pulses, drive time, night). */
#include "dms_core_internal.h"

#define C_ (cfg->context)

void dms_context_reset(dms_context_t *c)
{
    memset(c, 0, sizeof *c);
    c->yaw_rate_dps = NAN;
    c->stationary = 1;
    c->last_pulse_t = -1e9;
    c->local_min = NAN;
    c->turn_until = -1e9;
}

void dms_context_update(dms_context_t *s, const dms_config_t *cfg, double t, double dt, double speed_kmh,
                        double yaw_rate_dps, double local_min)
{
    s->speed_known = isfinite(speed_kmh);
    if (s->speed_known) {
        s->speed_kmh = dms_py_max(0.0, speed_kmh);
    } else {
        double assumed = cfg->vehicle.assumed_speed_kmh;
        s->speed_kmh = assumed >= 0.0 ? assumed : 0.0;
    }
    double v = s->speed_kmh;
    if (v >= C_.alert_min_speed_kmh) {
        s->alert_ok = 1;
        s->alert_low_s = 0.0;
    } else if (s->alert_ok) {
        s->alert_low_s = v < C_.alert_off_kmh ? s->alert_low_s + dt : 0.0;
        if (s->alert_low_s >= C_.alert_off_hold_s) {
            s->alert_ok = 0;
            s->alert_low_s = 0.0;
        }
    }
    s->critical_ok = v >= C_.critical_min_speed_kmh;
    s->highway = v >= C_.highway_speed_kmh;
    s->stationary = v < C_.stationary_kmh;
    s->stop_s = s->speed_known && s->stationary ? s->stop_s + dt : 0.0;
    s->stopped = s->speed_known && s->stationary && s->stop_s >= C_.stop_hold_s;
    s->trip_s += dt;
    if (s->alert_ok) s->drive_s += dt;
    s->local_min = local_min;
    if (isfinite(local_min)) {
        double a = cfg->fatigue.night_start_min, b = cfg->fatigue.night_end_min;
        if (a <= b)
            s->night = a <= local_min && local_min < b;
        else
            s->night = local_min >= a || local_min < b;
    } else {
        s->night = 0;
    }

    s->yaw_rate_dps = yaw_rate_dps;
    double ext = 0.0, direction = 0.0;
    int yaw_steady;
    if (isfinite(yaw_rate_dps)) {
        double r = fabs(yaw_rate_dps);
        s->steady_s = r < C_.straight_max_yaw_rate_dps ? s->steady_s + dt : 0.0;
        yaw_steady = s->steady_s >= C_.straight_hold_s;
        /* junction turn (slow) / curve (sustained, at speed) */
        if (v < C_.turn_max_speed_kmh && r > C_.turn_yaw_rate_dps) {
            s->turn_until = t + C_.turn_hold_s;
            s->turn_dir = yaw_rate_dps > 0.0 ? 1.0 : -1.0;
            s->turn_ext = C_.turn_extend_deg;
        }
        if (v >= C_.turn_max_speed_kmh && r > C_.curve_yaw_rate_dps) {
            s->curve_s += dt;
            if (s->curve_s >= C_.curve_hold_s) {
                s->turn_until = t + C_.turn_hold_s;
                s->turn_dir = yaw_rate_dps > 0.0 ? 1.0 : -1.0;
                s->turn_ext = dms_py_min(C_.curve_max_extend_deg, C_.curve_extend_deg_per_dps * r);
            }
        } else {
            s->curve_s = 0.0;
        }
        if (v >= C_.lane_change_min_speed_kmh && C_.lane_change_min_dps <= r && r <= C_.lane_change_max_dps)
            s->last_pulse_t = t;
    } else {
        s->steady_s = 0.0;
        s->curve_s = 0.0;
        yaw_steady = 1;
    }
    if (t <= s->turn_until) {
        ext = s->turn_ext;
        direction = s->turn_dir;
    }
    s->ext_left_deg = direction > 0.0 ? ext : 0.0;
    s->ext_right_deg = direction < 0.0 ? ext : 0.0;
    s->straight = v >= C_.straight_min_speed_kmh && yaw_steady;
    s->calib_ok = v >= cfg->calibration.min_speed_kmh && yaw_steady;
}
