/* Camera lens (gaze-deploy dms/lens.py), ray rotation (gaze2/geometry.py ray_rotation) and the gaze conversion
 * (dms/lens.py ray_to_cam). */
#include "mpg_internal.h"

static int n_terms(const mpg_lens_t *L)
{
    return L->model == MPG_LENS_PINHOLE ? 3 : 4;
}

/* x of the radial model at theta: tan theta for pinhole, theta for Kannala-Brandt */
static float model_x(const mpg_lens_t *L, float th)
{
    if (L->model == MPG_LENS_PINHOLE) {
        const float lim = 0.5f * MPG_PI - 1e-6f;
        return tanf(th < lim ? th : lim);
    }
    return th;
}

/* normalised image radius r(theta) = x (1 + k1 x^2 + k2 x^4 + ...) */
static float radius(const mpg_lens_t *L, float th)
{
    const float x = model_x(L, th), x2 = x * x;
    float p = 1.0f, s = 1.0f;
    for (int i = 0; i < n_terms(L); ++i) {
        p *= x2;
        s += L->k[i] * p;
    }
    return x * s;
}

/* d r / d x (positive factor sec^2 theta dropped for pinhole): 1 + sum (2i + 1) k_i x^2i */
static float slope(const mpg_lens_t *L, float th)
{
    const float x = model_x(L, th), x2 = x * x;
    float p = 1.0f, s = 1.0f;
    for (int i = 1; i <= n_terms(L); ++i) {
        p *= x2;
        s += (float)(2 * i + 1) * L->k[i - 1] * p;
    }
    return s;
}

/* Lens._find_theta_max: the end of the monotone range of r(theta) (the first fold), capped at the model's limit (pi / 2 for
 * pinhole, pi for Kannala-Brandt). Float: a 4096-step scan of the analytic slope, then bisection on the fold. Python scans
 * r on a 200000-step grid; both give the same value without distortion and agree to about 1e-5 rad at a fold. */
void mpg_lens_finish(mpg_lens_t *L)
{
    const float limit = L->model == MPG_LENS_PINHOLE ? 0.5f * MPG_PI : MPG_PI;
    float tmax = limit;
    int zero = 1;
    for (int i = 0; i < n_terms(L); ++i) zero &= L->k[i] == 0.0f;
    if (!zero) {
        const int n = 4096;
        for (int i = 1; i < n; ++i) {
            const float th = limit * (float)i / (float)n;
            if (!(slope(L, th) > 0.0f)) {
                float lo = limit * (float)(i - 1) / (float)n, hi = th;
                for (int it = 0; it < 40; ++it) {
                    const float mid = 0.5f * (lo + hi);
                    if (slope(L, mid) > 0.0f) lo = mid;
                    else hi = mid;
                }
                tmax = lo;
                break;
            }
        }
    }
    L->theta_max = tmax;
    L->r_max = radius(L, tmax);
}

int mpg_lens_from_fov(mpg_lens_t *L, int model, float diag_fov_deg, int width, int height, const float k[4])
{
    L->model = model;
    L->width = width;
    L->height = height;
    for (int i = 0; i < 4; ++i) L->k[i] = k ? k[i] : 0.0f;
    if (model == MPG_LENS_PINHOLE) L->k[3] = 0.0f;
    L->fx = L->fy = 1.0f;
    L->cx = 0.5f * (float)width;
    L->cy = 0.5f * (float)height;
    mpg_lens_finish(L);
    const float half = diag_fov_deg * (MPG_PI / 360.0f);
    if (!(half < L->theta_max)) return MPG_ERR_ARG;
    const float f = 0.5f * sqrtf((float)width * (float)width + (float)height * (float)height) / radius(L, half);
    L->fx = L->fy = f;
    return MPG_OK;
}

void mpg_lens_scaled(const mpg_lens_t *in, int width, int height, mpg_lens_t *out)
{
    const float sx = (float)width / (float)in->width, sy = (float)height / (float)in->height;
    *out = *in;
    out->width = width;
    out->height = height;
    out->fx = in->fx * sx;
    out->fy = in->fy * sy;
    out->cx = in->cx * sx;
    out->cy = in->cy * sy;
}

/* Lens.theta_of_radius (float, Newton for non-zero distortion) */
static float theta_of_radius(const mpg_lens_t *L, float r)
{
    if (!(r >= 0.0f) || !(r < L->r_max)) return mpg_nanf();
    const int nk = n_terms(L);
    int zero = 1;
    for (int i = 0; i < nk; ++i) zero &= L->k[i] == 0.0f;
    if (zero) return L->model == MPG_LENS_PINHOLE ? atanf(r) : r;
    float xmax;
    if (L->model == MPG_LENS_PINHOLE) xmax = L->theta_max < MPG_PI / 2.0f - 1e-6f ? tanf(L->theta_max) : INFINITY;
    else xmax = L->theta_max;
    float x = r;
    if (isfinite(xmax) && x > xmax * (1.0f - 1e-7f)) x = xmax * (1.0f - 1e-7f);
    for (int it = 0; it < 30; ++it) {
        const float x2 = x * x;
        float f = x, df = 1.0f, p = 1.0f;
        for (int i = 1; i <= nk; ++i) {
            p *= x2;
            f += L->k[i - 1] * p * x;
            df += L->k[i - 1] * (float)(2 * i + 1) * p;
        }
        const float step = (f - r) / (fabsf(df) > 1e-12f ? df : 1e-12f);
        x -= step;
        if (x < 0.0f) x = 0.0f;
        if (isfinite(xmax) && x > xmax) x = xmax;
        if (fabsf(step) <= 1e-7f * (x > 1.0f ? x : 1.0f)) break;
    }
    return L->model == MPG_LENS_PINHOLE ? atanf(x) : x;
}

int mpg_lens_pixel_to_ray(const mpg_lens_t *L, float u, float v, float ray[3])
{
    const float x = (u - L->cx) / L->fx, y = (v - L->cy) / L->fy;
    const float r = sqrtf(x * x + y * y);
    const float th = theta_of_radius(L, r);
    if (!isfinite(th)) {
        ray[0] = ray[1] = ray[2] = mpg_nanf();
        return -1;
    }
    const float cphi = r > 1e-15f ? x / r : 1.0f, sphi = r > 1e-15f ? y / r : 0.0f;
    const float st = sinf(th);
    ray[0] = st * cphi;
    ray[1] = st * sphi;
    ray[2] = cosf(th);
    return 0;
}

void mpg_lens_to_virtual(const mpg_lens_t *p, int k, mpg_lens_t *v)
{
    *v = *p;
    if (k & 1) {
        v->width = p->height;
        v->height = p->width;
        v->fx = p->fy;
        v->fy = p->fx;
    }
    mpg_orient_to_virtual(k, p->width, p->height, p->cx, p->cy, &v->cx, &v->cy);
}

void mpg_ray_rotation(const float ray[3], float Rn[9])
{
    const float n = sqrtf(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]);
    const float a0 = ray[0] / n, a1 = ray[1] / n, c = ray[2] / n;
    /* v = a x (0, 0, 1) = (a1, -a0, 0); R = I + [v]x + [v]x^2 / (1 + c) */
    const float v0 = a1, v1 = -a0;
    const float k = 1.0f / (1.0f + c);
    /* [v]x = [[0, 0, v1], [0, 0, -v0], [-v1, v0, 0]]; [v]x^2 = [[-v1^2, v0 v1, 0], [v0 v1, -v0^2, 0], [0, 0, -(v0^2 + v1^2)]] */
    Rn[0] = 1.0f - v1 * v1 * k;
    Rn[1] = v0 * v1 * k;
    Rn[2] = v1;
    Rn[3] = v0 * v1 * k;
    Rn[4] = 1.0f - v0 * v0 * k;
    Rn[5] = -v0;
    Rn[6] = -v1;
    Rn[7] = v0;
    Rn[8] = 1.0f - (v0 * v0 + v1 * v1) * k;
}

void mpg_ray_to_cam(const float g[3], const float ray[3], float out[3])
{
    float Rn[9];
    mpg_ray_rotation(ray, Rn);
    float o[3];
    for (int i = 0; i < 3; ++i) o[i] = Rn[i] * g[0] + Rn[3 + i] * g[1] + Rn[6 + i] * g[2];   /* Rn^T g */
    const float n = sqrtf(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
    for (int i = 0; i < 3; ++i) out[i] = o[i] / n;
}
