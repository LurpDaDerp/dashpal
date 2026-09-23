/* GPS receiver on UART1 (NMEA 0183, u-blox NEO-6M / M8N class): speed for the alert speed gate,
 * course-over-ground rate as a yaw-rate fallback, UTC time for local-time fatigue priors and log
 * timestamps.  A missing or silent receiver is not an error: present = false, speed = -1. */
#ifndef GPS_H
#define GPS_H
#include <stdbool.h>
#include <stdint.h>

#include "nmea.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    bool present;              /* a checksum-valid NMEA sentence arrived in the last 5 s */
    bool fix;                  /* a valid fix was reported in the last 3 s */
    float fix_age_s;           /* since the last valid fix; INFINITY when never */
    float speed_kmh;           /* ground speed; -1 without a fix in the last 3 s */
    float course_deg;          /* course over ground (valid with has_course) */
    bool has_course;
    float cog_rate_dps;        /* course change rate with the IMU sign convention (+ = turning LEFT);
                                  NaN below 15 km/h, without a recent fix or before two samples */
    int sats, fix_quality;     /* -1 unknown */
    float hdop;                /* -1 unknown */
    double lat_deg, lon_deg;
    bool has_position;
    nmea_utc_t utc;            /* UTC of the last sentence carrying time ... */
    float utc_age_s;           /* ... received this long ago (INFINITY when never) */
    uint32_t sentences_ok, sentences_bad;
} gps_state_t;

/* Install the UART1 driver on the pins of app_config.h (RX GPIO44, TX GPIO43) and start the reader
 * task (core 0).  baud <= 0 -> 9600.  Returns 0 when the UART is running (a GPS need not be wired). */
int gps_init(int baud);
void gps_get(gps_state_t *out);
/* Unix time now (seconds, extrapolated from the last NMEA date/time with the monotonic clock);
 * -1 when no dated time was received this boot. */
double gps_unix_time_now(void);
/* Local minutes since midnight (0..1439) now, from the GPS UTC and tz_offset_min; -1 unknown. */
int gps_local_minutes_now(int tz_offset_min);

#ifdef __cplusplus
}
#endif
#endif
