/* dms-core zone map around the road centre: the twin of dms/zones.py (priority classification,
 * widening, turn / curve extension, hysteresis, learned mirror ellipses). */
#include "dms_core_internal.h"

double dms_driver_frame_sign(const dms_config_t *cfg)
{
    double sign = cfg->vehicle.driver_side == DMS_VEHICLE_DRIVER_SIDE_LHD ? -1.0 : 1.0;
    return cfg->vehicle.camera_mirrored != 0.0 ? -sign : sign;
}

double dms_vehicle_left_sign(const dms_config_t *cfg)
{
    return cfg->vehicle.driver_side == DMS_VEHICLE_DRIVER_SIDE_LHD ? -1.0 : 1.0;
}

void dms_zones_init(dms_zonemap_t *z, const dms_config_t *cfg)
{
    z->n = cfg->n_zones;
    memcpy(z->base, cfg->zones, sizeof z->base);
    dms_zones_reset_learned(z);
}

void dms_zones_reset_learned(dms_zonemap_t *z)
{
    memcpy(z->zones, z->base, sizeof z->zones);
}

int dms_zones_index_of(const dms_zonemap_t *z, const char *name)
{
    for (int i = 0; i < z->n; ++i)
        if (strcmp(z->zones[i].name, name) == 0) return i;
    return z->n;
}

void dms_zones_set_learned(dms_zonemap_t *z, int index, double yaw_c, double pitch_c, double yaw_r, double pitch_r)
{
    dms_zone_def_t *d = &z->zones[index];
    d->shape = DMS_SHAPE_ELLIPSE;
    d->yaw_c = yaw_c;
    d->pitch_c = pitch_c;
    d->yaw_r = yaw_r;
    d->pitch_r = pitch_r;
}

int dms_zones_category(const dms_zonemap_t *z, int index)
{
    return index >= 0 && index < z->n ? z->zones[index].category : DMS_CAT_NON_DRIVING;
}

int dms_zones_drain(const dms_zonemap_t *z, int index)
{
    return index >= 0 && index < z->n ? z->zones[index].drain : DMS_DRAIN_STANDARD;
}

const char *dms_zones_name(const dms_zonemap_t *z, int index)
{
    return index >= 0 && index < z->n ? z->zones[index].name : "OTHER";
}

static int contains(const dms_zonemap_t *zm, int index, double yaw, double pitch, double radius, double widen,
                    double ext_pos, double ext_neg, double margin)
{
    const dms_zone_def_t *z = &zm->zones[index];
    double w = z->widen ? widen : 0.0;
    if (z->shape == DMS_SHAPE_CIRCLE) {
        double r = radius + w + margin;
        return yaw * yaw + pitch * pitch <= r * r;
    }
    if (z->shape == DMS_SHAPE_ELLIPSE) {
        double a = z->yaw_r + w + margin;
        double b = z->pitch_r + w + margin;
        double dy = (yaw - z->yaw_c) / a;
        double dp = (pitch - z->pitch_c) / b;
        return dy * dy + dp * dp <= 1.0;
    }
    double ylo = z->yaw_lo <= -DMS_UNBOUNDED ? z->yaw_lo : z->yaw_lo - w - margin - (z->widen ? ext_neg : 0.0);
    double yhi = z->yaw_hi >= DMS_UNBOUNDED ? z->yaw_hi : z->yaw_hi + w + margin + (z->widen ? ext_pos : 0.0);
    double plo = z->pitch_lo <= -DMS_UNBOUNDED ? z->pitch_lo : z->pitch_lo - w - margin;
    double phi = z->pitch_hi >= DMS_UNBOUNDED ? z->pitch_hi : z->pitch_hi + w + margin;
    return ylo <= yaw && yaw <= yhi && plo <= pitch && pitch <= phi;
}

int dms_zones_classify(const dms_zonemap_t *zm, const dms_config_t *cfg, double yaw, double pitch, double radius,
                       double widen, double ext_pos, double ext_neg, int current)
{
    int n = zm->n, raw = n;
    if (ext_pos > 0.0 || ext_neg > 0.0) {
        /* in a turn / curve the extended forward road wins over mirrors and the rest */
        for (int i = 0; i < n; ++i) {
            const dms_zone_def_t *z = &zm->zones[i];
            if (z->widen && z->shape == DMS_SHAPE_RECT && contains(zm, i, yaw, pitch, radius, widen, ext_pos, ext_neg, 0.0)) {
                raw = i;
                break;
            }
        }
    }
    if (raw == n) {
        for (int i = 0; i < n; ++i) {
            if (contains(zm, i, yaw, pitch, radius, widen, ext_pos, ext_neg, 0.0)) {
                raw = i;
                break;
            }
        }
    }
    /* the current zone is left for a lower-priority one only zone_hysteresis_deg past its edge */
    if (current >= 0 && current < n && raw != current && raw > current &&
        contains(zm, current, yaw, pitch, radius, widen, ext_pos, ext_neg, cfg->smoothing.zone_hysteresis_deg))
        return current;
    return raw;
}

void dms_zones_anchor(const dms_zonemap_t *zm, int index, double *yaw, double *pitch)
{
    const dms_zone_def_t *z = &zm->base[index];
    if (z->shape == DMS_SHAPE_RECT) {
        *yaw = 0.5 * (z->yaw_lo + z->yaw_hi);
        *pitch = 0.5 * (z->pitch_lo + z->pitch_hi);
    } else {
        *yaw = z->yaw_c;
        *pitch = z->pitch_c;
    }
}
