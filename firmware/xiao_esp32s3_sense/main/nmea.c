/* NMEA 0183 parser (RMC / GGA / VTG).  Numbers are parsed by hand (no strtod: locale-free and
 * an empty field is distinguishable from 0), every sentence must carry a valid checksum. */
#include "nmea.h"

#include <string.h>

#define MAX_FIELDS 24
#define KNOTS_TO_KMH 1.852

void nmea_init(nmea_parser_t *p)
{
    memset(p, 0, sizeof(*p));
    p->len = -1;
    nmea_fix_t *f = &p->fix;
    f->speed_kmh = -1.0f;
    f->sats = -1;
    f->hdop = -1.0f;
    f->fix_quality = -1;
    f->last_update_s = f->last_valid_s = f->last_sentence_s = f->last_speed_s = f->last_course_s = f->last_time_s = -1.0;
}

static int hexval(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

/* Decimal "[-]ddd[.ddd]" -> *out.  0 when the field is empty or malformed. */
static int parse_num(const char *s, double *out)
{
    int neg = 0, digits = 0;
    double v = 0.0, scale = 1.0;
    if (*s == '-') { neg = 1; s++; } else if (*s == '+') s++;
    for (; *s >= '0' && *s <= '9'; s++, digits++) v = v * 10.0 + (*s - '0');
    if (*s == '.') {
        for (s++; *s >= '0' && *s <= '9'; s++, digits++) { scale *= 0.1; v += (*s - '0') * scale; }
    }
    if (!digits || *s) return 0;
    *out = neg ? -v : v;
    return 1;
}

static int two_digits(const char *s)
{
    if (s[0] < '0' || s[0] > '9' || s[1] < '0' || s[1] > '9') return -1;
    return (s[0] - '0') * 10 + (s[1] - '0');
}

/* "hhmmss[.sss]" */
static int parse_time(const char *s, nmea_utc_t *u)
{
    if (strlen(s) < 6) return 0;
    int h = two_digits(s), m = two_digits(s + 2), sec = two_digits(s + 4);
    if (h < 0 || h > 23 || m < 0 || m > 59 || sec < 0 || sec > 60) return 0;
    int ms = 0;
    if (s[6] == '.') {
        int scale = 100;
        for (const char *q = s + 7; *q >= '0' && *q <= '9'; q++) { ms += (*q - '0') * scale; scale /= 10; }
    } else if (s[6]) {
        return 0;
    }
    u->hour = h; u->minute = m; u->second = sec; u->millisecond = ms;
    u->has_time = 1;
    return 1;
}

/* "ddmmyy" */
static int parse_date(const char *s, nmea_utc_t *u)
{
    if (strlen(s) != 6) return 0;
    int d = two_digits(s), mo = two_digits(s + 2), y = two_digits(s + 4);
    if (d < 1 || d > 31 || mo < 1 || mo > 12 || y < 0) return 0;
    u->day = d; u->month = mo;
    u->year = (y < 80) ? 2000 + y : 1900 + y;
    u->has_date = 1;
    return 1;
}

/* "ddmm.mmmm" / "dddmm.mmmm" + hemisphere -> signed degrees */
static int parse_coord(const char *v, const char *hemi, double *out)
{
    double x;
    if (!parse_num(v, &x) || x < 0.0) return 0;
    int deg = (int)(x / 100.0);
    double d = deg + (x - deg * 100.0) / 60.0;
    if (*hemi == 'S' || *hemi == 'W') d = -d;
    else if (*hemi != 'N' && *hemi != 'E') return 0;
    *out = d;
    return 1;
}

static void set_no_fix(nmea_fix_t *f)
{
    f->valid = 0;
    f->speed_kmh = -1.0f;
    f->has_course = 0;
}

static void set_position(nmea_fix_t *f, const char *lat, const char *ns, const char *lon, const char *ew)
{
    double la, lo;
    if (parse_coord(lat, ns, &la) && parse_coord(lon, ew, &lo)) {
        f->lat_deg = la; f->lon_deg = lo; f->has_position = 1;
    }
}

static void set_motion(nmea_fix_t *f, double speed_kmh, int has_speed, const char *course, double now_s)
{
    if (has_speed) { f->speed_kmh = (float)speed_kmh; f->last_speed_s = now_s; }
    double c;
    if (parse_num(course, &c) && c >= 0.0 && c <= 360.0) {
        f->course_deg = (float)(c >= 360.0 ? c - 360.0 : c);
        f->has_course = 1;
        f->last_course_s = now_s;
    } else {
        f->has_course = 0;
    }
}

int nmea_parse_sentence(nmea_fix_t *fix, const char *s, double now_s)
{
    char buf[NMEA_MAX_LINE + 1];
    char *field[MAX_FIELDS];
    if (*s != '$') { fix->n_bad++; return NMEA_ERR_FORMAT; }
    s++;
    /* checksum: XOR of every character between '$' and '*' */
    uint8_t sum = 0;
    size_t n = 0;
    while (s[n] && s[n] != '*' && s[n] != '\r' && s[n] != '\n') {
        if (n >= NMEA_MAX_LINE) { fix->n_bad++; return NMEA_ERR_FORMAT; }
        sum ^= (uint8_t)s[n];
        buf[n] = s[n];
        n++;
    }
    buf[n] = 0;
    if (s[n] != '*') { fix->n_bad++; return NMEA_ERR_FORMAT; }
    int hi = hexval(s[n + 1]), lo = (hi >= 0) ? hexval(s[n + 2]) : -1;
    if (hi < 0 || lo < 0) { fix->n_bad++; return NMEA_ERR_FORMAT; }
    if (((hi << 4) | lo) != sum) { fix->n_bad++; return NMEA_ERR_CHECKSUM; }

    int nf = 0;
    char *p = buf;
    field[nf++] = p;
    for (; *p; p++) {
        if (*p == ',') {
            *p = 0;
            if (nf < MAX_FIELDS) field[nf++] = p + 1;
        }
    }
    static char empty[1] = {0};
    for (int i = nf; i < MAX_FIELDS; i++) field[i] = empty;

    fix->n_ok++;
    fix->last_sentence_s = now_s;
    const char *id = field[0];
    if (strlen(id) != 5) return NMEA_OTHER;   /* talker (2) + type (3); proprietary $P... ignored */
    const char *type = id + 2;

    if (!strcmp(type, "RMC")) {
        /* 1 time, 2 status, 3-6 position, 7 speed kn, 8 course, 9 date, 10-11 magvar, 12 mode */
        nmea_utc_t u = fix->utc;
        if (parse_time(field[1], &u)) {
            if (parse_date(field[9], &u) == 0) u.has_date = 0;
            fix->utc = u;
            fix->last_time_s = now_s;
        }
        int valid = (field[2][0] == 'A') && field[12][0] != 'N';
        if (valid) {
            double kn = 0.0;
            int has_speed = parse_num(field[7], &kn) && kn >= 0.0;
            fix->valid = 1;
            fix->last_valid_s = now_s;
            if (!has_speed) fix->speed_kmh = -1.0f;
            set_motion(fix, kn * KNOTS_TO_KMH, has_speed, field[8], now_s);
            set_position(fix, field[3], field[4], field[5], field[6]);
        } else {
            set_no_fix(fix);
        }
        fix->last_update_s = now_s;
        return NMEA_RMC;
    }
    if (!strcmp(type, "GGA")) {
        /* 1 time, 2-5 position, 6 quality, 7 satellites, 8 HDOP, 9 altitude */
        nmea_utc_t u = fix->utc;
        if (parse_time(field[1], &u)) {
            /* GGA has no date: across midnight the stored date is stale until the next RMC */
            int old_s = fix->utc.hour * 3600 + fix->utc.minute * 60 + fix->utc.second;
            if (fix->utc.has_time && u.hour * 3600 + u.minute * 60 + u.second < old_s) u.has_date = 0;
            fix->utc = u;
            fix->last_time_s = now_s;
        }
        double q, ns, hd;
        fix->fix_quality = parse_num(field[6], &q) ? (int32_t)q : -1;
        fix->sats = parse_num(field[7], &ns) ? (int32_t)ns : -1;
        fix->hdop = parse_num(field[8], &hd) ? (float)hd : -1.0f;
        if (fix->fix_quality == 0) {
            set_no_fix(fix);
        } else if (fix->fix_quality > 0) {
            fix->valid = 1;
            fix->last_valid_s = now_s;
            set_position(fix, field[2], field[3], field[4], field[5]);
        }
        fix->last_update_s = now_s;
        return NMEA_GGA;
    }
    if (!strcmp(type, "VTG")) {
        /* NMEA 2.3+: 1 course T, 2 "T", 3 course M, 4 "M", 5 speed kn, 6 "N", 7 speed km/h, 8 "K", 9 mode.
         * NMEA 2.0 (no unit letters): 1 course T, 2 course M, 3 speed kn, 4 speed km/h. */
        int lettered = !strcmp(field[2], "T") || nf >= 9;
        const char *course = field[1];
        const char *kn_f = lettered ? field[5] : field[3];
        const char *kmh_f = lettered ? field[7] : field[4];
        char mode = lettered ? field[9][0] : 0;
        if (mode == 'N') {
            set_no_fix(fix);
            fix->last_update_s = now_s;
            return NMEA_VTG;
        }
        /* without a mode indicator VTG says nothing about the fix: trust it only under a valid fix */
        if (!mode && !fix->valid) return NMEA_VTG;
        double v = 0.0;
        int has_speed = 0;
        if (parse_num(kmh_f, &v) && v >= 0.0) has_speed = 1;
        else if (parse_num(kn_f, &v) && v >= 0.0) { v *= KNOTS_TO_KMH; has_speed = 1; }
        if (mode) { fix->valid = 1; fix->last_valid_s = now_s; }
        set_motion(fix, v, has_speed, course, now_s);
        fix->last_update_s = now_s;
        return NMEA_VTG;
    }
    return NMEA_OTHER;
}

int nmea_feed(nmea_parser_t *p, const char *data, size_t n, double now_s)
{
    int ok = 0;
    for (size_t i = 0; i < n; i++) {
        char c = data[i];
        if (c == '$') {             /* a '$' always starts a new sentence (recovers from a lost line end) */
            p->len = 0;
            p->line[p->len++] = c;
            continue;
        }
        if (p->len < 0) continue;
        if (c == '\r' || c == '\n') {
            if (p->len > 1) {
                p->line[p->len] = 0;
                if (nmea_parse_sentence(&p->fix, p->line, now_s) >= 0) ok++;
            }
            p->len = -1;
            continue;
        }
        if ((unsigned char)c < 0x20 || (unsigned char)c > 0x7E || p->len >= NMEA_MAX_LINE) {
            p->fix.n_bad++;         /* binary noise (e.g. UBX) or an overlong line: drop it */
            p->len = -1;
            continue;
        }
        p->line[p->len++] = c;
    }
    return ok;
}

int nmea_local_minutes(const nmea_utc_t *utc, int tz_offset_min)
{
    if (!utc->has_time) return -1;
    int m = (utc->hour * 60 + utc->minute + tz_offset_min) % 1440;
    return m < 0 ? m + 1440 : m;
}

/* days since 1970-01-01 of a proleptic Gregorian date (H. Hinnant's days_from_civil) */
static int64_t days_from_civil(int64_t y, int m, int d)
{
    y -= m <= 2;
    int64_t era = (y >= 0 ? y : y - 399) / 400;
    int64_t yoe = y - era * 400;
    int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

int64_t nmea_unix_seconds(const nmea_utc_t *utc)
{
    if (!utc->has_date || !utc->has_time) return -1;
    return days_from_civil(utc->year, utc->month, utc->day) * 86400 + utc->hour * 3600 + utc->minute * 60 + utc->second;
}
