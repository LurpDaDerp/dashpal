/* 6-axis IMU on I2C (MPU-6050 / 6500 / 9250 family or ST LSM6DS3 / DS3TR-C / DSL / DSO, detected by
 * WHO_AM_I): a 100 Hz background task feeding imu_math (yaw rate about gravity, motion flag), and
 * the chip's wake-on-motion interrupt for deep sleep.  Any mounting orientation works. */
#ifndef IMU_H
#define IMU_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    bool present;              /* a supported chip answered and is being read */
    char chip[16];             /* "MPU-6050", "LSM6DSO", ... ("" when absent) */
    uint8_t address;
    float yaw_rate_dps;        /* + = turning left (CCW seen from above); NaN when absent */
    float up[3];               /* unit gravity direction in the sensor frame */
    bool moving;               /* vibration / acceleration / rotation seen in the last 2 s */
    bool bias_valid;           /* the gyro bias has been learned (>= 2 s at rest since boot) */
    float temperature_c;       /* die temperature; NaN when absent */
    float accel_g[3], gyro_dps[3];   /* latest raw sample (gyro bias not removed) */
    uint32_t samples, errors;
    float age_s;               /* since the latest sample */
} imu_state_t;

/* Probe 0x68 / 0x69 / 0x6A / 0x6B on the I2C port / pins of app_config.h, configure the chip
 * (+-4 g, +-500 deg/s, ~100 Hz, ~41 Hz low-pass) and start the reader task (core 0).  Returns 0
 * with an IMU, -1 without (logged once; imu_get then reports present = false). */
int imu_init(void);
void imu_get(imu_state_t *out);
/* GPS speed for the bias learner (>= 3 km/h freezes the bias); < 0 = unknown. */
void imu_set_speed_hint(float speed_kmh);
/* Stop the reader, put the chip in its low-power accelerometer mode with the motion interrupt on
 * INT / INT1 (push-pull, active high, latched until the next boot's init), threshold_g <= 0 ->
 * 0.06 g.  Returns 0 when armed; then call power_deep_sleep(APP_IMU_INT_GPIO, ...). */
int imu_arm_wake_on_motion(float threshold_g);

#ifdef __cplusplus
}
#endif
#endif
