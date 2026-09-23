/* dms-core time windows and small numeric helpers: the twins of dms/windows.py (BucketWindow,
 * SegmentWindow, SampleRing), calibration.percentile / median and the per-frame event list. */
#include <stdlib.h>

#include "dms_core_internal.h"

int dms_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    if (x < y) return -1;
    if (x > y) return 1;
    if (x == y) return 0;
    return isnan(x) ? (isnan(y) ? 0 : 1) : -1;   /* NaN last */
}

void dms_sort(double *v, int n)
{
    if (n > 1) qsort(v, (size_t)n, sizeof *v, dms_cmp_double);
}

double dms_percentile(const double *sorted_vals, int n, double q)
{
    if (n == 0) return NAN;
    double pos = (n - 1) * q / 100.0;
    int lo = (int)floor(pos);
    int hi = lo + 1 < n ? lo + 1 : n - 1;
    double frac = pos - lo;
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac;
}

double dms_median(double *v, int n)
{
    dms_sort(v, n);
    return dms_percentile(v, n, 50.0);
}

dms_event_t *dms_ev_push(dms_evlist_t *l, int type, double t, double t_start, double value, const char *detail,
                         int audible, int clip)
{
    if (l->n >= DMS_MAX_EVENTS) return NULL;
    dms_event_t *e = &l->ev[l->n++];
    memset(e, 0, sizeof *e);
    e->type = type;
    e->t = t;
    e->t_start = t_start;
    e->value = value;
    if (detail) {
        strncpy(e->detail, detail, sizeof e->detail - 1);
        e->detail[sizeof e->detail - 1] = '\0';
    }
    e->tier = DMS_EVENT_TIER[type];
    e->audible = (unsigned char)(audible != 0);
    e->clip = (unsigned char)(clip != 0);
    return e;
}

/* ------------------------------------------------------------------ BucketWindow */
void dms_bucketwin_init(dms_bucketwin_t *w, int n, double width)
{
    w->n = n < 1 ? 1 : (n > DMS_CAP_BUCKETS ? DMS_CAP_BUCKETS : n);
    w->width = width;
    dms_bucketwin_reset(w);
}

void dms_bucketwin_reset(dms_bucketwin_t *w)
{
    for (int i = 0; i < w->n; ++i) w->a[i] = w->b[i] = 0.0;
    w->has_cur = 0;
    w->cur = 0;
}

static void bucket_advance(dms_bucketwin_t *w, double t)
{
    long long bid = (long long)floor(t / w->width);
    if (!w->has_cur) {
        w->has_cur = 1;
        w->cur = bid;
        return;
    }
    if (bid <= w->cur) return;
    long long steps = bid - w->cur;
    if (steps >= w->n) {
        for (int i = 0; i < w->n; ++i) w->a[i] = w->b[i] = 0.0;
    } else {
        for (long long k = 1; k <= steps; ++k) {
            int i = (int)dms_py_mod(w->cur + k, w->n);
            w->a[i] = w->b[i] = 0.0;
        }
    }
    w->cur = bid;
}

void dms_bucketwin_add(dms_bucketwin_t *w, double t, double a, double b)
{
    bucket_advance(w, t);
    int i = (int)dms_py_mod(w->cur, w->n);
    w->a[i] += a;
    w->b[i] += b;
}

void dms_bucketwin_sums(dms_bucketwin_t *w, double t, double *sa, double *sb)
{
    bucket_advance(w, t);
    double x = 0.0, y = 0.0;
    for (int i = 0; i < w->n; ++i) {
        x += w->a[i];
        y += w->b[i];
    }
    *sa = x;
    *sb = y;
}

/* ------------------------------------------------------------------ SegmentWindow */
void dms_segwin_init(dms_segwin_t *w, double window)
{
    w->window = window;
    dms_ring_init(&w->r, DMS_CAP_SEGMENTS);
}

void dms_segwin_add(dms_segwin_t *w, double a, double b)
{
    if (b <= a) return;
    if (w->r.n > 0) {
        int last = dms_ring_last(&w->r);
        if (fabs(w->b[last] - a) < 1e-9) {
            w->b[last] = b;
            return;
        }
    }
    if (w->r.n == w->r.cap) {   /* the oldest segment merges into the next one */
        double first = w->a[w->r.head];
        dms_ring_pop(&w->r);
        w->a[w->r.head] = first;
    }
    int i = dms_ring_push(&w->r);
    w->a[i] = a;
    w->b[i] = b;
}

double dms_segwin_total(dms_segwin_t *w, double t)
{
    double lo = t - w->window;
    while (w->r.n > 0 && w->b[w->r.head] < lo) dms_ring_pop(&w->r);
    double s = 0.0;
    for (int k = 0; k < w->r.n; ++k) {
        int i = dms_ring_at(&w->r, k);
        double x = dms_py_min(w->b[i], t) - dms_py_max(w->a[i], lo);
        if (x > 0.0) s += x;
    }
    return s;
}

/* ------------------------------------------------------------------ SampleRing */
void dms_samplering_init(dms_samplering_t *s, int cap, double spacing)
{
    dms_ring_init(&s->r, cap < 1 ? 1 : (cap > DMS_CAP_SAMPLE_RING ? DMS_CAP_SAMPLE_RING : cap));
    s->spacing = spacing;
    s->last_t = -1e18;
}

void dms_samplering_reset(dms_samplering_t *s)
{
    dms_ring_clear(&s->r);
    s->last_t = -1e18;
}

void dms_samplering_push(dms_samplering_t *s, double t, double x, double y)
{
    if (t - s->last_t < s->spacing) return;
    s->last_t = t;
    int i = dms_ring_push(&s->r);
    s->t[i] = t;
    s->x[i] = x;
    s->y[i] = y;
}

double dms_samplering_dispersion(const dms_samplering_t *s, double t, double window, int min_count)
{
    int n = 0;
    double mx = 0.0, my = 0.0;
    for (int k = 0; k < s->r.n; ++k) {
        int i = dms_ring_at(&s->r, k);
        if (s->t[i] > t - window) {
            n++;
            mx += s->x[i];
            my += s->y[i];
        }
    }
    if (n < min_count) return NAN;
    mx /= n;
    my /= n;
    double v = 0.0;
    for (int k = 0; k < s->r.n; ++k) {
        int i = dms_ring_at(&s->r, k);
        if (s->t[i] > t - window) v += dms_py_sq(s->x[i] - mx) + dms_py_sq(s->y[i] - my);
    }
    return sqrt(v / n);
}
