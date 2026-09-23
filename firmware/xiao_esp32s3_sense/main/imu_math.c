/* IMU math: gravity low-pass, yaw rate about "up", stationary gyro-bias learning, motion flag.
 * No mount calibration is needed: whatever the board's orientation, the resting accelerometer
 * points up and the projection of the angular velocity on that axis is the vehicle yaw rate.
 * In a sustained curve the centripetal acceleration tilts the estimate (0.25 g lateral -> 14 deg,
 * a 3 % under-read of the yaw rate), which is negligible for turn detection. */
#include "imu_math.h"

#include <math.h>
#include <string.h>

void imu_math_default_params(imu_math_params_t *p)
{
    p->gravity_tau_s = 2.0f;
    p->yaw_tau_s = 0.25f;
    p->still_time_s = 2.0f;
    p->still_accel_tol_g = 0.04f;
    p->still_gyro_range_dps = 1.5f;
    p->still_gyro_dev_dps = 2.0f;
    p->bias_tau_s = 10.0f;
    p->motion_accel_g = 0.06f;
    p->motion_gyro_dps = 4.0f;
    p->motion_hold_s = 2.0f;
}

void imu_math_init(imu_math_t *m, const imu_math_params_t *p)
{
    memset(m, 0, sizeof(*m));
    if (p) m->p = *p;
    else imu_math_default_params(&m->p);
    m->up[2] = 1.0f;
    m->speed_hint_kmh = -1.0f;
    m->since_motion_s = 1e6f;
}

void imu_math_set_speed_hint(imu_math_t *m, float speed_kmh) { m->speed_hint_kmh = speed_kmh; }

static float alpha(float dt, float tau) { return tau > 0.0f ? 1.0f - expf(-dt / tau) : 1.0f; }

static void window_reset(imu_math_t *m, const float w[3])
{
    for (int i = 0; i < 3; i++) { m->win_min[i] = m->win_max[i] = m->win_sum[i] = w[i]; }
    m->win_n = 1;
    m->still_s = 0.0f;
}

void imu_math_update(imu_math_t *m, const float a[3], const float w[3], float dt)
{
    if (!(dt >= 0.0f)) dt = 0.0f;   /* also catches NaN */
    if (dt > 0.5f) dt = 0.5f;
    float an = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    if (!m->initialized) {
        if (an < 0.3f) return;       /* not a plausible accelerometer sample yet */
        for (int i = 0; i < 3; i++) m->gravity[i] = a[i];
        window_reset(m, w);
        m->initialized = 1;
    } else {
        float k = alpha(dt, m->p.gravity_tau_s);
        for (int i = 0; i < 3; i++) m->gravity[i] += (a[i] - m->gravity[i]) * k;
    }
    float gn = sqrtf(m->gravity[0] * m->gravity[0] + m->gravity[1] * m->gravity[1] + m->gravity[2] * m->gravity[2]);
    if (gn > 1e-3f)
        for (int i = 0; i < 3; i++) m->up[i] = m->gravity[i] / gn;

    float wc[3], dev2 = 0.0f, dyn2 = 0.0f;
    for (int i = 0; i < 3; i++) {
        wc[i] = w[i] - m->bias[i];
        dev2 += wc[i] * wc[i];
        float d = a[i] - m->gravity[i];
        dyn2 += d * d;
    }

    /* stillness window: |a| ~ 1 g, small gyro spread, not far from the current bias, no speed */
    int still = fabsf(an - 1.0f) < m->p.still_accel_tol_g && !(m->speed_hint_kmh >= 3.0f) &&
                (!m->bias_valid || dev2 < m->p.still_gyro_dev_dps * m->p.still_gyro_dev_dps);
    if (still) {
        for (int i = 0; i < 3; i++) {
            float lo = fminf(m->win_min[i], w[i]), hi = fmaxf(m->win_max[i], w[i]);
            if (hi - lo > m->p.still_gyro_range_dps) { still = 0; break; }
        }
    }
    if (!still) {
        window_reset(m, w);
    } else {
        for (int i = 0; i < 3; i++) {
            m->win_min[i] = fminf(m->win_min[i], w[i]);
            m->win_max[i] = fmaxf(m->win_max[i], w[i]);
            m->win_sum[i] += w[i];
        }
        m->win_n++;
        m->still_s += dt;
        if (m->still_s >= m->p.still_time_s) {
            if (!m->bias_valid) {
                for (int i = 0; i < 3; i++) m->bias[i] = m->win_sum[i] / (float)m->win_n;
                m->bias_valid = 1;
            } else {
                float k = alpha(dt, m->p.bias_tau_s);
                for (int i = 0; i < 3; i++) m->bias[i] += (w[i] - m->bias[i]) * k;
            }
            for (int i = 0; i < 3; i++) wc[i] = w[i] - m->bias[i];
        }
    }

    m->yaw_rate_raw_dps = wc[0] * m->up[0] + wc[1] * m->up[1] + wc[2] * m->up[2];
    m->yaw_rate_dps += (m->yaw_rate_raw_dps - m->yaw_rate_dps) * alpha(dt, m->p.yaw_tau_s);

    if (dyn2 > m->p.motion_accel_g * m->p.motion_accel_g || dev2 > m->p.motion_gyro_dps * m->p.motion_gyro_dps) {
        m->since_motion_s = 0.0f;
    } else {
        m->since_motion_s += dt;
    }
    m->moving = m->since_motion_s < m->p.motion_hold_s;
}
