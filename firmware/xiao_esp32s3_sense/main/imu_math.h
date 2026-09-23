/* Mount-independent IMU math: gravity ("up") from a low-passed accelerometer, vehicle yaw rate as
 * the gyro projected on "up", gyro-bias learning while stationary and a motion detector.  Pure
 * C99 (host-tested by tests/test_fw_pure.py through ctypes: keep the layouts in sync).
 *
 * Units: accelerometer in g (a resting sensor reads +1 g pointing UP, away from the earth), gyro
 * in deg/s, both in the same right-handed sensor frame.  Yaw rate is positive counter-clockwise
 * seen from above, i.e. the vehicle turning LEFT. */
#ifndef IMU_MATH_H
#define IMU_MATH_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float gravity_tau_s;       /* low-pass time constant of the gravity estimate (2 s) */
    float yaw_tau_s;           /* smoothing of the reported yaw rate (0.25 s) */
    float still_time_s;        /* stillness needed before the bias may learn (2 s) */
    float still_accel_tol_g;   /* | |a| - 1 g | below this counts as still (0.04 g) */
    float still_gyro_range_dps;/* per-axis gyro peak-to-peak inside the still window (1.5 deg/s) */
    float still_gyro_dev_dps;  /* once a bias exists: |gyro - bias| must stay below this (2 deg/s),
                                  so a steady curve (constant yaw rate, |a| ~ 1 g) never becomes the bias */
    float bias_tau_s;          /* bias learning time constant while still (10 s) */
    float motion_accel_g;      /* |a - gravity| above this = moving (0.06 g) */
    float motion_gyro_dps;     /* |gyro - bias| above this = moving (4 deg/s) */
    float motion_hold_s;       /* moving stays set this long after the last trigger (2 s) */
} imu_math_params_t;

typedef struct {
    imu_math_params_t p;
    int32_t initialized;
    float gravity[3];          /* low-passed accelerometer, g */
    float up[3];               /* unit vector along gravity (sensor frame, pointing up) */
    float bias[3];             /* gyro bias, deg/s */
    int32_t bias_valid;
    float still_s;             /* length of the current still window */
    float win_min[3], win_max[3], win_sum[3];
    int32_t win_n;
    float yaw_rate_raw_dps;    /* this sample */
    float yaw_rate_dps;        /* smoothed */
    int32_t moving;
    float since_motion_s;
    float speed_hint_kmh;      /* external speed (GPS); >= 3 km/h blocks bias learning; < 0 = unknown */
} imu_math_t;

void imu_math_default_params(imu_math_params_t *p);
/* p = NULL for the defaults */
void imu_math_init(imu_math_t *m, const imu_math_params_t *p);
/* One sample; dt_s = time since the previous sample (clamped to 0..0.5 s). */
void imu_math_update(imu_math_t *m, const float accel_g[3], const float gyro_dps[3], float dt_s);
void imu_math_set_speed_hint(imu_math_t *m, float speed_kmh);

#ifdef __cplusplus
}
#endif
#endif
