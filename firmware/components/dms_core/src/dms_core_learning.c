/* dms-core zone learning: the twin of dms/zone_learning.py (off-road fixations of this trip,
 * DBSCAN in index order, a brief cluster recurring over >= min_span_s near a default mirror box
 * reshapes that mirror into an ellipse). */
#include "dms_core_internal.h"

#define Z_ (cfg->zone_learning)

void dms_learner_reset_candidate(dms_learner_t *l)
{
    l->c_n = 0;
    l->c_y = l->c_p = 0.0;
    l->c_start = 0.0;
    l->c_dur = 0.0;
    l->c_road = 1;
}

void dms_learner_clear(dms_learner_t *l)
{
    dms_ring_init(&l->fix_r, DMS_CAP_FIXATIONS);
}

/* append; beyond max_points the oldest one goes (one per append, as the Python list does) */
void dms_learner_add_fixation(dms_learner_t *l, const dms_config_t *cfg, double yaw, double pitch, double dur, double t)
{
    int full = l->fix_r.n == l->fix_r.cap;
    double *f = l->fix[dms_ring_push(&l->fix_r)];
    f[0] = yaw;
    f[1] = pitch;
    f[2] = dur;
    f[3] = t;
    if (!full && l->fix_r.n > Z_.max_points) dms_ring_pop(&l->fix_r);
}

static void close_candidate(dms_learner_t *l, const dms_config_t *cfg, int road_centre)
{
    if (l->c_n > 0 && l->c_dur >= Z_.fixation_min_s && !road_centre) dms_learner_add_fixation(l, cfg, l->c_y, l->c_p, l->c_dur, l->c_start);
    dms_learner_reset_candidate(l);
}

void dms_learner_observe(dms_learner_t *l, const dms_config_t *cfg, double t, double dt, int has_gaze, double yaw,
                         double pitch, int in_road_centre)
{
    if (Z_.enabled == 0.0) return;
    if (!has_gaze) {
        close_candidate(l, cfg, l->c_road);
        return;
    }
    if (l->c_n > 0) {
        double dy = yaw - l->c_y, dp = pitch - l->c_p;
        if (dy * dy + dp * dp <= Z_.fixation_max_dev_deg * Z_.fixation_max_dev_deg) {
            l->c_n++;
            l->c_y += dy / l->c_n;
            l->c_p += dp / l->c_n;
            l->c_dur += dt;
            l->c_road = l->c_road && in_road_centre;
            return;
        }
        close_candidate(l, cfg, l->c_road);
    }
    l->c_n = 1;
    l->c_y = yaw;
    l->c_p = pitch;
    l->c_dur = 0.0;
    l->c_start = t;
    l->c_road = in_road_centre;
}

/* ------------------------------------------------------------------ DBSCAN */
static const double *fix_at(const dms_learner_t *l, int i) { return l->fix[dms_ring_at(&l->fix_r, i)]; }

static int count_neighbours(const dms_learner_t *l, int n, int i, double eps2)
{
    const double *p = fix_at(l, i);
    int c = 0;
    for (int j = 0; j < n; ++j) {
        const double *q = fix_at(l, j);
        double dx = q[0] - p[0], dy = q[1] - p[1];
        if (dx * dx + dy * dy <= eps2) c++;
    }
    return c;
}

/* labels: -1 noise, 0.. clusters; every point enters the expansion queue at most once */
static int dbscan(dms_learner_t *l, double eps, double min_pts)
{
    int n = l->fix_r.n, cluster = 0;
    double eps2 = eps * eps;
    for (int i = 0; i < n; ++i) l->labels[i] = -2;
    for (int i = 0; i < n; ++i) {
        if (l->labels[i] != -2) continue;
        if (count_neighbours(l, n, i, eps2) < min_pts) {
            l->labels[i] = -1;
            continue;
        }
        l->labels[i] = cluster;
        int qn = 0;
        const double *p = fix_at(l, i);
        for (int j = 0; j < n; ++j) {
            const double *q = fix_at(l, j);
            double dx = q[0] - p[0], dy = q[1] - p[1];
            if (!(dx * dx + dy * dy <= eps2)) continue;
            if (l->labels[j] == -2) {
                l->labels[j] = cluster;
                l->queue[qn++] = j;
            } else if (l->labels[j] == -1) {
                l->labels[j] = cluster;
            }
        }
        for (int k = 0; k < qn; ++k) {
            int j = l->queue[k];
            if (count_neighbours(l, n, j, eps2) < min_pts) continue;
            const double *pj = fix_at(l, j);
            for (int m = 0; m < n; ++m) {
                const double *q = fix_at(l, m);
                double dx = q[0] - pj[0], dy = q[1] - pj[1];
                if (!(dx * dx + dy * dy <= eps2)) continue;
                if (l->labels[m] == -2) {
                    l->labels[m] = cluster;
                    l->queue[qn++] = m;
                } else if (l->labels[m] == -1) {
                    l->labels[m] = cluster;
                }
            }
        }
        cluster++;
    }
    return cluster;
}

void dms_learner_run(dms_learner_t *l, const dms_config_t *cfg, double t, dms_zonemap_t *zm, dms_evlist_t *ev)
{
    l->last_run_t = t;
    if (Z_.enabled == 0.0 || l->fix_r.n < Z_.min_cluster_points) return;
    int n = l->fix_r.n;
    int n_clusters = dbscan(l, Z_.eps_deg, Z_.min_pts);
    for (int c = 0; c < n_clusters; ++c) {
        int k = 0;
        for (int i = 0; i < n; ++i)
            if (l->labels[i] == c) l->members[k++] = i;
        if (k < Z_.min_cluster_points) continue;
        double t0 = fix_at(l, l->members[0])[3], t1 = t0;   /* recurring: the fixations span min_span_s */
        for (int i = 0; i < k; ++i) {
            double ft = fix_at(l, l->members[i])[3];
            t0 = dms_py_min(t0, ft);
            t1 = dms_py_max(t1, ft);
        }
        if (t1 - t0 < Z_.min_span_s) continue;
        for (int i = 0; i < k; ++i) l->durs[i] = fix_at(l, l->members[i])[2];
        dms_sort(l->durs, k);
        double med = k % 2 ? l->durs[k / 2] : 0.5 * (l->durs[k / 2 - 1] + l->durs[k / 2]);
        if (med >= Z_.max_median_s) continue;
        double my = 0.0, mp = 0.0;
        for (int i = 0; i < k; ++i) {
            const double *f = fix_at(l, l->members[i]);
            my += f[0];
            mp += f[1];
        }
        my /= k;
        mp /= k;
        double vy = 0.0, vp = 0.0;
        for (int i = 0; i < k; ++i) {
            const double *f = fix_at(l, l->members[i]);
            vy += dms_py_sq(f[0] - my);
            vp += dms_py_sq(f[1] - mp);
        }
        double sy = sqrt(vy / k), sp = sqrt(vp / k);
        int best = -1;
        double best_d = Z_.anchor_deg;
        for (int i = 0; i < zm->n; ++i) {
            if (!zm->base[i].learnable) continue;
            double ay, ap;
            dms_zones_anchor(zm, i, &ay, &ap);
            double dd = hypot(my - ay, mp - ap);
            if (dd <= best_d) {
                best = i;
                best_d = dd;
            }
        }
        if (best < 0) continue;
        double ry = dms_py_max(Z_.min_axis_deg, Z_.axis_sd * sy) + Z_.margin_deg;
        double rp = dms_py_max(Z_.min_axis_deg, Z_.axis_sd * sp) + Z_.margin_deg;
        const dms_zone_def_t *old = &zm->zones[best];
        int moved = old->shape != DMS_SHAPE_ELLIPSE || hypot(old->yaw_c - my, old->pitch_c - mp) > 1.0;
        dms_zones_set_learned(zm, best, my, mp, ry, rp);
        if (moved) dms_ev_push(ev, DMS_EV_ZONE_LEARNED, t, t, (double)k, zm->zones[best].name, 0, 0);
    }
}
