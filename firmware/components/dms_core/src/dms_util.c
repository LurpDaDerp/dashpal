#include "dms_util.h"

/* --- angles ----------------------------------------------------------------------------- */
void dms_unit3(const float v[3], float out[3])
{
    float n = dms_norm3(v);
    if (n < 1e-9f) n = 1e-9f;
    out[0] = v[0] / n; out[1] = v[1] / n; out[2] = v[2] / n;
}

float dms_angular_distance_deg(const float a[3], const float b[3])
{
    float ua[3], ub[3];
    dms_unit3(a, ua);
    dms_unit3(b, ub);
    float cx = ua[1] * ub[2] - ua[2] * ub[1];
    float cy = ua[2] * ub[0] - ua[0] * ub[2];
    float cz = ua[0] * ub[1] - ua[1] * ub[0];
    float s = sqrtf(cx * cx + cy * cy + cz * cz);
    float d = ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2];
    return DMS_DEG(atan2f(s, d));
}

void dms_relative_angles(const float gaze[3], const float reference[3], float *dyaw, float *dpitch)
{
    /* R with R e_z = r (Rodrigues); the deviation is read in the frame R^T gaze */
    float r[3], g[3];
    dms_unit3(reference, r);
    dms_unit3(gaze, g);
    float kx = -r[1], ky = r[0], kz = 0.0f;      /* e_z x r */
    float s = sqrtf(kx * kx + ky * ky + kz * kz);
    float c = r[2];
    float R[9];
    if (s < 1e-9f) {
        if (c > 0.0f) { R[0] = 1; R[1] = 0; R[2] = 0; R[3] = 0; R[4] = 1; R[5] = 0; R[6] = 0; R[7] = 0; R[8] = 1; }
        else { R[0] = 1; R[1] = 0; R[2] = 0; R[3] = 0; R[4] = -1; R[5] = 0; R[6] = 0; R[7] = 0; R[8] = -1; }
    } else {
        kx /= s; ky /= s; kz /= s;
        float K[9] = {0.0f, -kz, ky, kz, 0.0f, -kx, -ky, kx, 0.0f};
        float K2[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                K2[i * 3 + j] = K[i * 3 + 0] * K[0 * 3 + j] + K[i * 3 + 1] * K[1 * 3 + j] + K[i * 3 + 2] * K[2 * 3 + j];
        for (int i = 0; i < 9; ++i) R[i] = (i % 4 == 0 ? 1.0f : 0.0f) + s * K[i] + (1.0f - c) * K2[i];
    }
    float v[3] = {R[0] * g[0] + R[3] * g[1] + R[6] * g[2], R[1] * g[0] + R[4] * g[1] + R[7] * g[2], R[2] * g[0] + R[5] * g[1] + R[8] * g[2]};
    dms_vector_to_angles_deg(v, dyaw, dpitch);
}

/* --- 1-D histogram ---------------------------------------------------------------------- */
int dms_hist1d_init(dms_hist1d_t *h, float lo, float hi, float bin, float tau_s)
{
    h->lo = lo; h->hi = hi; h->bin = bin; h->tau = tau_s;
    int n = (int)floorf((hi - lo) / bin + 0.5f);
    if (n < 1) n = 1;
    if (n > DMS_HIST1D_CAP) return -1;
    h->n = n;
    dms_hist1d_reset(h);
    return 0;
}

void dms_hist1d_reset(dms_hist1d_t *h)
{
    memset(h->counts, 0, sizeof(float) * (size_t)h->n);
    h->scale = 1.0f;
    h->has_t = 0;
    h->t_last = 0.0;
}

static void hist1d_advance(dms_hist1d_t *h, double t)
{
    if (h->has_t && h->tau > 0.0f) {
        double dt = t - h->t_last;
        if (dt < 0.0) dt = 0.0;
        h->scale *= expf(-(float)dt / h->tau);
        if (h->scale < 1e-3f) {
            for (int i = 0; i < h->n; ++i) h->counts[i] *= h->scale;
            h->scale = 1.0f;
        }
    }
    h->t_last = t;
    h->has_t = 1;
}

void dms_hist1d_add(dms_hist1d_t *h, float x, double t, float w)
{
    hist1d_advance(h, t);
    if (!(x == x) || !(fabsf(x) < INFINITY) || w <= 0.0f) return;
    int i = (int)((x - h->lo) / h->bin);
    if (i < 0) i = 0;
    if (i > h->n - 1) i = h->n - 1;
    h->counts[i] += w / h->scale;
}

float dms_hist1d_mass(const dms_hist1d_t *h)
{
    float s = 0.0f;
    for (int i = 0; i < h->n; ++i) s += h->counts[i];
    return s * h->scale;
}

int dms_hist1d_quantile(const dms_hist1d_t *h, float q, float *out)
{
    float total = 0.0f;
    for (int i = 0; i < h->n; ++i) total += h->counts[i];
    if (total <= 0.0f) return 0;
    float target = dms_clampf(q, 0.0f, 1.0f) * total;
    float acc = 0.0f;
    for (int i = 0; i < h->n; ++i) {
        acc += h->counts[i];
        if (acc >= target) {
            float prev = acc - h->counts[i];
            float frac = h->counts[i] > 0.0f ? (target - prev) / h->counts[i] : 0.5f;
            *out = h->lo + ((float)i + frac) * h->bin;
            return 1;
        }
    }
    *out = h->hi;
    return 1;
}

/* --- 2-D histogram ---------------------------------------------------------------------- */
int dms_hist2d_init(dms_hist2d_t *h, float x0, float x1, float y0, float y1, float bin, float tau_s)
{
    h->x0 = x0; h->x1 = x1; h->y0 = y0; h->y1 = y1; h->bin = bin; h->tau = tau_s;
    int nx = (int)floorf((x1 - x0) / bin + 0.5f), ny = (int)floorf((y1 - y0) / bin + 0.5f);
    if (nx < 1) nx = 1;
    if (ny < 1) ny = 1;
    if (nx * ny > DMS_HIST2D_CAP) return -1;
    h->nx = nx; h->ny = ny;
    dms_hist2d_reset(h);
    return 0;
}

void dms_hist2d_reset(dms_hist2d_t *h)
{
    memset(h->counts, 0, sizeof(float) * (size_t)(h->nx * h->ny));
    h->scale = 1.0f;
    h->has_t = 0;
    h->t_last = 0.0;
}

void dms_hist2d_copy_from(dms_hist2d_t *h, const dms_hist2d_t *other)
{
    float f = h->scale != 0.0f ? other->scale / h->scale : other->scale;
    int n = h->nx * h->ny;
    for (int i = 0; i < n; ++i) h->counts[i] = other->counts[i] * f;
    h->t_last = other->t_last;
    h->has_t = other->has_t;
}

static void hist2d_advance(dms_hist2d_t *h, double t)
{
    if (h->has_t && h->tau > 0.0f) {
        double dt = t - h->t_last;
        if (dt < 0.0) dt = 0.0;
        h->scale *= expf(-(float)dt / h->tau);
        if (h->scale < 1e-3f) {
            int n = h->nx * h->ny;
            for (int i = 0; i < n; ++i) h->counts[i] *= h->scale;
            h->scale = 1.0f;
        }
    }
    h->t_last = t;
    h->has_t = 1;
}

void dms_hist2d_add(dms_hist2d_t *h, float x, float y, double t, float w)
{
    hist2d_advance(h, t);
    if (!(x == x) || !(y == y) || !(fabsf(x) < INFINITY) || !(fabsf(y) < INFINITY) || w <= 0.0f) return;
    int i = (int)((x - h->x0) / h->bin), j = (int)((y - h->y0) / h->bin);
    if (i < 0) i = 0;
    if (i > h->nx - 1) i = h->nx - 1;
    if (j < 0) j = 0;
    if (j > h->ny - 1) j = h->ny - 1;
    h->counts[i * h->ny + j] += w / h->scale;
}

float dms_hist2d_mass(const dms_hist2d_t *h)
{
    float s = 0.0f;
    int n = h->nx * h->ny;
    for (int i = 0; i < n; ++i) s += h->counts[i];
    return s * h->scale;
}

/* separable blur with clipped edges (no renormalisation), kernel of 2r+1 taps */
static void blur2d(const float *c, int nx, int ny, const float *k, int r, float *tmp, float *out)
{
    memset(tmp, 0, sizeof(float) * (size_t)(nx * ny));
    memset(out, 0, sizeof(float) * (size_t)(nx * ny));
    for (int d = -r; d <= r; ++d) {
        float kv = k[d + r];
        int src0 = d < 0 ? -d : 0, src1 = nx - (d > 0 ? d : 0);
        int dst0 = d > 0 ? d : 0;
        for (int i = src0; i < src1; ++i) {
            const float *s = c + i * ny;
            float *o = tmp + (i - src0 + dst0) * ny;
            for (int j = 0; j < ny; ++j) o[j] += kv * s[j];
        }
    }
    for (int d = -r; d <= r; ++d) {
        float kv = k[d + r];
        int src0 = d < 0 ? -d : 0, src1 = ny - (d > 0 ? d : 0);
        int dst0 = d > 0 ? d : 0;
        for (int i = 0; i < nx; ++i) {
            const float *s = tmp + i * ny;
            float *o = out + i * ny;
            for (int j = src0; j < src1; ++j) o[j - src0 + dst0] += kv * s[j];
        }
    }
}

static int make_kernel(float sigma_bins, int r, float *k)
{
    if (2 * r + 1 > DMS_BLUR_KERNEL_CAP) return -1;
    float sum = 0.0f;
    for (int d = -r; d <= r; ++d) {
        float v = expf(-0.5f * ((float)d / sigma_bins) * ((float)d / sigma_bins));
        k[d + r] = v;
        sum += v;
    }
    for (int i = 0; i < 2 * r + 1; ++i) k[i] /= sum;
    return 0;
}

static void argmax2d(const float *s, int nx, int ny, int *bi, int *bj)
{
    int best = 0;
    float bv = s[0];
    int n = nx * ny;
    for (int i = 1; i < n; ++i)
        if (s[i] > bv) { bv = s[i]; best = i; }
    *bi = best / ny;
    *bj = best % ny;
}

int dms_hist2d_mode(const dms_hist2d_t *h, float sigma_bins, float *scratch, float *x, float *y, float *share)
{
    int nx = h->nx, ny = h->ny, n = nx * ny;
    float total = 0.0f;
    for (int i = 0; i < n; ++i) total += h->counts[i];
    if (total <= 0.0f) return 0;
    float *tmp = scratch, *s = scratch + n;
    if (sigma_bins <= 0.0f) {
        memcpy(s, h->counts, sizeof(float) * (size_t)n);
    } else {
        float k[DMS_BLUR_KERNEL_CAP];
        make_kernel(sigma_bins, 2, k);
        blur2d(h->counts, nx, ny, k, 2, tmp, s);
    }
    int i, j;
    argmax2d(s, nx, ny, &i, &j);
    int i0 = i - 1 < 0 ? 0 : i - 1, i1 = i + 2 > nx ? nx : i + 2;
    int j0 = j - 1 < 0 ? 0 : j - 1, j1 = j + 2 > ny ? ny : j + 2;
    float bs = 0.0f, ci = 0.0f, cj = 0.0f, raw = 0.0f;
    for (int a = i0; a < i1; ++a)
        for (int b = j0; b < j1; ++b) {
            float v = s[a * ny + b];
            bs += v;
            ci += v * (float)a;
            cj += v * (float)b;
            raw += h->counts[a * ny + b];
        }
    if (bs <= 0.0f) return 0;
    *x = h->x0 + (ci / bs + 0.5f) * h->bin;
    *y = h->y0 + (cj / bs + 0.5f) * h->bin;
    *share = raw / total;
    return 1;
}

int dms_hist2d_robust_mode(const dms_hist2d_t *h, float search_sigma_deg, float refine_radius_deg, float *scratch, float *x, float *y, float *share)
{
    int nx = h->nx, ny = h->ny, n = nx * ny;
    float total = 0.0f;
    for (int i = 0; i < n; ++i) total += h->counts[i];
    if (total <= 0.0f) return 0;
    float sigma_bins = search_sigma_deg / h->bin;
    int r = (int)ceilf(2.5f * sigma_bins);
    if (r < 1) r = 1;
    float k[DMS_BLUR_KERNEL_CAP];
    if (make_kernel(sigma_bins, r, k) != 0) return 0;
    float *tmp = scratch, *s = scratch + n;
    blur2d(h->counts, nx, ny, k, r, tmp, s);
    int i, j;
    argmax2d(s, nx, ny, &i, &j);
    int rr = (int)ceilf(refine_radius_deg / h->bin);
    int i0 = i - rr < 0 ? 0 : i - rr, i1 = i + rr + 1 > nx ? nx : i + rr + 1;
    int j0 = j - rr < 0 ? 0 : j - rr, j1 = j + rr + 1 > ny ? ny : j + rr + 1;
    float r2 = refine_radius_deg * refine_radius_deg;
    float ws = 0.0f, ci = 0.0f, cj = 0.0f;
    for (int a = i0; a < i1; ++a)
        for (int b = j0; b < j1; ++b) {
            float d2 = (float)((a - i) * (a - i) + (b - j) * (b - j)) * h->bin * h->bin;
            if (d2 <= r2) {
                float v = h->counts[a * ny + b];
                ws += v;
                ci += v * (float)a;
                cj += v * (float)b;
            }
        }
    if (ws <= 0.0f) return 0;
    *x = h->x0 + (ci / ws + 0.5f) * h->bin;
    *y = h->y0 + (cj / ws + 0.5f) * h->bin;
    *share = ws / total;
    return 1;
}

float dms_hist2d_mass_within(const dms_hist2d_t *h, float x, float y, float radius)
{
    float s = 0.0f, r2 = radius * radius;
    for (int i = 0; i < h->nx; ++i) {
        float dx = h->x0 + ((float)i + 0.5f) * h->bin - x;
        for (int j = 0; j < h->ny; ++j) {
            float dy = h->y0 + ((float)j + 0.5f) * h->bin - y;
            if (dx * dx + dy * dy <= r2) s += h->counts[i * h->ny + j];
        }
    }
    return s * h->scale;
}

/* --- decaying scalar ---------------------------------------------------------------------- */
void dms_dscalar_init(dms_dscalar_t *s, float tau_s) { s->tau = tau_s; s->value = 0.0f; s->t_last = 0.0; s->has_t = 0; }

void dms_dscalar_add(dms_dscalar_t *s, double t, float amount)
{
    if (s->has_t && s->tau > 0.0f) {
        double dt = t - s->t_last;
        if (dt < 0.0) dt = 0.0;
        s->value *= expf(-(float)dt / s->tau);
    }
    s->t_last = t;
    s->has_t = 1;
    s->value += amount > 0.0f ? amount : 0.0f;
}

/* --- time windows ------------------------------------------------------------------------- */
void dms_twin_init(dms_twin_t *w, float window_s, int k, double *ts, float *vals, int cap)
{
    w->window = window_s; w->k = k; w->cap = cap; w->ts = ts; w->vals = vals;
    dms_twin_reset(w);
}

void dms_twin_reset(dms_twin_t *w)
{
    w->head = 0; w->count = 0; w->pushes = 0;
    for (int i = 0; i < DMS_TWIN_MAX_K; ++i) w->sum[i] = 0.0f;
}

static void twin_pop(dms_twin_t *w)
{
    const float *v = w->vals + w->head * w->k;
    for (int c = 0; c < w->k; ++c) w->sum[c] -= v[c];
    w->head = (w->head + 1) % w->cap;
    w->count--;
}

void dms_twin_expire(dms_twin_t *w, double t)
{
    while (w->count > 0 && w->ts[w->head] < t - (double)w->window) twin_pop(w);
}

void dms_twin_push(dms_twin_t *w, double t, const float *values, float dt)
{
    if (w->count == w->cap) twin_pop(w);          /* overflow: drop the oldest sample */
    int slot = (w->head + w->count) % w->cap;
    w->ts[slot] = t;
    float *v = w->vals + slot * w->k;
    for (int c = 0; c < w->k; ++c) {
        v[c] = values[c] * dt;
        w->sum[c] += v[c];
    }
    w->count++;
    dms_twin_expire(w, t);
    if (++w->pushes >= 256) {          /* exact resummation bounds the float32 drift of the incremental sums */
        w->pushes = 0;
        for (int c = 0; c < w->k; ++c) w->sum[c] = 0.0f;
        for (int i = 0; i < w->count; ++i) {
            const float *v = w->vals + ((w->head + i) % w->cap) * w->k;
            for (int c = 0; c < w->k; ++c) w->sum[c] += v[c];
        }
    }
}

float dms_twin_total(const dms_twin_t *w, int channel) { return w->sum[channel] > 0.0f ? w->sum[channel] : 0.0f; }
float dms_twin_sum(const dms_twin_t *w, int channel) { return w->sum[channel]; }

/* --- event counters ----------------------------------------------------------------------- */
void dms_ecount_init(dms_ecount_t *c, float window_s, double *times, int cap) { c->window = window_s; c->cap = cap; c->times = times; dms_ecount_reset(c); }
void dms_ecount_reset(dms_ecount_t *c) { c->head = 0; c->count = 0; }

static void ecount_expire(dms_ecount_t *c, double t)
{
    while (c->count > 0 && c->times[c->head] < t - (double)c->window) { c->head = (c->head + 1) % c->cap; c->count--; }
}

void dms_ecount_push(dms_ecount_t *c, double t)
{
    if (c->count == c->cap) { c->head = (c->head + 1) % c->cap; c->count--; }
    c->times[(c->head + c->count) % c->cap] = t;
    c->count++;
    ecount_expire(c, t);
}

int dms_ecount_count(dms_ecount_t *c, double t) { ecount_expire(c, t); return c->count; }
double dms_ecount_first(const dms_ecount_t *c) { return c->count > 0 ? c->times[c->head] : 0.0; }

/* --- bucketed long-window sums (util.BucketWindowSum) -------------------------------------- */
int dms_bucket_init(dms_bucket_t *s, float window_s, float bucket_s)
{
    s->window = window_s;
    s->bucket = bucket_s;
    int n = (int)ceil((double)window_s / (double)bucket_s) + 1;
    int ok = n <= DMS_BUCKET_CAP;
    s->n = ok ? n : DMS_BUCKET_CAP;
    dms_bucket_reset(s);
    return ok ? 0 : -1;
}

void dms_bucket_reset(dms_bucket_t *s)
{
    memset(s->valid, 0, sizeof s->valid);
    memset(s->a, 0, sizeof s->a);
    memset(s->b, 0, sizeof s->b);
}

void dms_bucket_push(dms_bucket_t *s, double t, double a, double b)
{
    long long k = (long long)floor(t / (double)s->bucket);
    int i = (int)(((k % s->n) + s->n) % s->n);
    if (!s->valid[i] || s->key[i] != k) {   /* a stale bucket (one ring turn old, or empty) is recycled */
        s->valid[i] = 1;
        s->key[i] = k;
        s->a[i] = 0.0;
        s->b[i] = 0.0;
    }
    s->a[i] += a;
    s->b[i] += b;
}

void dms_bucket_totals(const dms_bucket_t *s, double t, double *a, double *b)
{
    long long k_now = (long long)floor(t / (double)s->bucket);
    long long k_min = (long long)ceil((t - (double)s->window) / (double)s->bucket);   /* bucket start >= t - window */
    double sa = 0.0, sb = 0.0;
    for (int i = 0; i < s->n; ++i) {
        if (s->valid[i] && s->key[i] >= k_min && s->key[i] <= k_now) {
            sa += s->a[i];
            sb += s->b[i];
        }
    }
    *a = sa;
    *b = sb;
}

/* --- events ------------------------------------------------------------------------------- */
void dms_events_clear(dms_events_t *e) { e->n = 0; e->dropped = 0; }

void dms_events_push(dms_events_t *e, dms_event_type_t type, double t, double t_start, float value, const char *detail, int eligible)
{
    if (e->n >= DMS_MAX_EVENTS_PER_FRAME) { e->dropped++; return; }
    dms_revent_t *r = &e->items[e->n++];
    r->type = type; r->t = t; r->t_start = t_start; r->value = value; r->eligible = eligible;
    memset(r->detail, 0, sizeof r->detail);
    if (detail) strncpy(r->detail, detail, sizeof(r->detail) - 1);
}
