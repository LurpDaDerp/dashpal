/* NMEA 0183 line assembler and parser for the GPS module (RMC, GGA, VTG from any talker:
 * GP / GN / GL / GA / GB / BD).  Pure C99, no ESP headers: tests/test_fw_pure.py drives it on the
 * host through ctypes, so keep the struct layouts in sync with that file. */
#ifndef NMEA_H
#define NMEA_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define NMEA_MAX_LINE 100   /* NMEA caps a sentence at 82 characters; a little slack for non-standard talkers */

/* return codes of nmea_parse_sentence */
#define NMEA_OTHER      0   /* checksum OK, sentence type not used here (GSV, GSA, TXT, ...) */
#define NMEA_RMC        1
#define NMEA_GGA        2
#define NMEA_VTG        3
#define NMEA_ERR_CHECKSUM  (-1)
#define NMEA_ERR_FORMAT    (-2)

typedef struct {
    int32_t has_date;       /* year / month / day valid (RMC) */
    int32_t has_time;       /* hour / minute / second / millisecond valid (RMC or GGA) */
    int32_t year, month, day;
    int32_t hour, minute, second, millisecond;
} nmea_utc_t;

typedef struct {
    int32_t valid;          /* the receiver reports a position fix (RMC status A, mode not N; GGA quality > 0) */
    float speed_kmh;        /* ground speed; -1 when unknown or no fix */
    float course_deg;       /* course over ground, degrees clockwise from true north */
    int32_t has_course;     /* course_deg is meaningful (the field was present with a valid fix) */
    nmea_utc_t utc;         /* time of the last sentence that carried a time */
    int32_t sats;           /* satellites used (GGA); -1 unknown */
    float hdop;             /* GGA; -1 unknown */
    int32_t fix_quality;    /* GGA: 0 none, 1 GPS, 2 DGPS, ...; -1 unknown */
    double lat_deg, lon_deg;   /* +N / +E; valid with has_position */
    int32_t has_position;
    double last_update_s;   /* caller clock (now_s) of the last sentence that changed this struct */
    double last_valid_s;    /* caller clock of the last sentence that reported a valid fix; -1 never */
    double last_sentence_s; /* caller clock of the last checksum-valid sentence of any type; -1 never */
    double last_speed_s;    /* caller clock of the last speed update under a valid fix; -1 never */
    double last_course_s;   /* caller clock of the last course update under a valid fix; -1 never */
    double last_time_s;     /* caller clock when utc was last set; -1 never */
    uint32_t n_ok, n_bad;   /* checksum-valid / rejected sentences */
} nmea_fix_t;

typedef struct {
    char line[NMEA_MAX_LINE + 1];
    int32_t len;            /* -1 = discarding until the next '$' */
    nmea_fix_t fix;
} nmea_parser_t;

void nmea_init(nmea_parser_t *p);
/* Feed raw UART bytes.  Complete sentences are parsed into p->fix with timestamp now_s (any
 * monotonic seconds).  Returns the number of checksum-valid sentences completed in this chunk. */
int nmea_feed(nmea_parser_t *p, const char *data, size_t n, double now_s);
/* Parse one sentence ("$...*hh", trailing CR/LF allowed) into fix.  Returns NMEA_RMC / NMEA_GGA /
 * NMEA_VTG / NMEA_OTHER, or a negative NMEA_ERR_* (fix untouched except n_bad). */
int nmea_parse_sentence(nmea_fix_t *fix, const char *sentence, double now_s);
/* Local minutes since midnight (0..1439) from the UTC time and a zone offset in minutes (east
 * positive, e.g. -300 for UTC-5); wraps across midnight.  -1 when the time is unknown. */
int nmea_local_minutes(const nmea_utc_t *utc, int tz_offset_min);
/* Unix epoch seconds of the UTC date and time (integer seconds; add millisecond / 1000 for the
 * fraction).  -1 when the date or time is unknown. */
int64_t nmea_unix_seconds(const nmea_utc_t *utc);

#ifdef __cplusplus
}
#endif
#endif
