/* Portable parts of the hardware-in-the-loop replay (see hil_proto.h). */
#include "hil_proto.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const char *const CODEC_NAMES[HIL_CODEC_COUNT] = {"raw", "zlib", "jpeg"};

const char *hil_codec_name(int codec) { return (codec >= 0 && codec < HIL_CODEC_COUNT) ? CODEC_NAMES[codec] : "?"; }

int hil_codec_from_name(const char *name)
{
    for (int i = 0; i < HIL_CODEC_COUNT; ++i)
        if (name && !strcmp(name, CODEC_NAMES[i])) return i;
    return -1;
}

/* ---- the header line ----------------------------------------------------------------------- */
static const char *skip_spaces(const char *p)
{
    while (*p == ' ' || *p == '\t') p++;
    return p;
}

/* the next token: [p, *end) non-empty, no spaces */
static const char *next_token(const char *p, const char **end)
{
    p = skip_spaces(p);
    const char *e = p;
    while (*e && *e != ' ' && *e != '\t' && *e != '\r' && *e != '\n') e++;
    *end = e;
    return e > p ? p : NULL;
}

static int parse_u64(const char *p, const char *e, int base, unsigned long long max, unsigned long long *out)
{
    if (p == e || e - p > 20) return -1;
    char tmp[24];
    memcpy(tmp, p, (size_t)(e - p));
    tmp[e - p] = 0;
    char *stop = NULL;
    unsigned long long v = strtoull(tmp, &stop, base);
    if (!stop || *stop || tmp[0] == '-' || tmp[0] == '+' || v > max) return -1;
    *out = v;
    return 0;
}

int hil_parse_header(const char *line, hil_header_t *h)
{
    const char *e;
    const char *p = next_token(line, &e);
    if (!p || e - p != 4 || strncmp(p, "hilf", 4)) return -1;
    unsigned long long v[4];
    /* seq, t_us */
    for (int i = 0; i < 2; ++i) {
        p = next_token(e, &e);
        if (!p || parse_u64(p, e, 10, i == 0 ? 0xFFFFFFFFull : 0x7FFFFFFFFFFFFFFFull, &v[i]) != 0) return -1;
    }
    p = next_token(e, &e);
    if (!p || e - p > 8) return -1;
    char name[9];
    memcpy(name, p, (size_t)(e - p));
    name[e - p] = 0;
    int codec = hil_codec_from_name(name);
    if (codec < 0) return -1;
    p = next_token(e, &e);
    if (!p || parse_u64(p, e, 10, 0xFFFFFFFFull, &v[2]) != 0) return -1;
    p = next_token(e, &e);
    if (!p || e - p > 8 || parse_u64(p, e, 16, 0xFFFFFFFFull, &v[3]) != 0) return -1;
    unsigned long long chunk = 0;
    p = next_token(e, &e);
    if (p && parse_u64(p, e, 10, 0xFFFFFFFFull, &chunk) != 0) return -1;
    if (p && next_token(e, &e)) return -1;   /* trailing garbage */
    h->seq = (uint32_t)v[0];
    h->t_us = (int64_t)v[1];
    h->codec = codec;
    h->len = (uint32_t)v[2];
    h->crc = (uint32_t)v[3];
    h->chunk = (uint32_t)chunk;
    return 0;
}

/* ---- the lossless codec's filter ----------------------------------------------------------- */
void hil_filter_sub16(uint8_t *frame, int width, int height)
{
    for (int y = 0; y < height; ++y) {
        uint8_t *row = frame + (size_t)y * width * 2;
        for (int x = width - 1; x > 0; --x) {   /* right to left: the left neighbour is still unfiltered */
            unsigned v = ((unsigned)row[2 * x] << 8 | row[2 * x + 1]) - ((unsigned)row[2 * x - 2] << 8 | row[2 * x - 1]);
            row[2 * x] = (uint8_t)(v >> 8);
            row[2 * x + 1] = (uint8_t)v;
        }
    }
}

void hil_unfilter_sub16(uint8_t *frame, int width, int height)
{
    for (int y = 0; y < height; ++y) {
        uint8_t *row = frame + (size_t)y * width * 2;
        unsigned prev = (unsigned)row[0] << 8 | row[1];
        for (int x = 1; x < width; ++x) {
            prev = (prev + ((unsigned)row[2 * x] << 8 | row[2 * x + 1])) & 0xFFFFu;
            row[2 * x] = (uint8_t)(prev >> 8);
            row[2 * x + 1] = (uint8_t)prev;
        }
    }
}

uint32_t hil_crc32_soft(uint32_t crc, const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    crc = ~crc;
    while (n--) {
        crc ^= *p++;
        for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

/* ---- the result line: fixed-point formatting (printf's software double costs ~5 ms a line on the S3) ---- */
typedef struct {
    char *p, *end;
    int overflow;
} jb_t;

static void j_raw(jb_t *b, const char *s, size_t n)
{
    if ((size_t)(b->end - b->p) < n) {
        b->overflow = 1;
        n = (size_t)(b->end - b->p);
    }
    memcpy(b->p, s, n);
    b->p += n;
}

static void j_str(jb_t *b, const char *s) { j_raw(b, s, strlen(s)); }

/* a JSON string body: quotes, backslashes and control characters become '?' */
static void j_text(jb_t *b, const char *s)
{
    for (; s && *s; ++s) {
        char c = (*s == '"' || *s == '\\' || (unsigned char)*s < 32) ? '?' : *s;
        j_raw(b, &c, 1);
    }
}

static void j_uint(jb_t *b, unsigned long long v)
{
    char t[24];
    int n = 0;
    do {
        t[n++] = (char)('0' + (int)(v % 10));
        v /= 10;
    } while (v);
    char o[24];
    for (int i = 0; i < n; ++i) o[i] = t[n - 1 - i];
    j_raw(b, o, (size_t)n);
}

static void j_int(jb_t *b, long long v)
{
    if (v < 0) {
        j_str(b, "-");
        v = -v;
    }
    j_uint(b, (unsigned long long)v);
}

/* v with dec (0-4) decimals, rounded half away from zero; null when not finite */
static void j_num(jb_t *b, double v, int dec)
{
    static const long long P10[] = {1, 10, 100, 1000, 10000};
    if (!isfinite(v) || fabs(v) >= 1e14) {
        j_str(b, "null");
        return;
    }
    long long q = llround(v * (double)P10[dec]);
    if (q < 0) {
        j_str(b, "-");
        q = -q;
    }
    j_uint(b, (unsigned long long)(q / P10[dec]));
    if (dec) {
        char t[6];
        long long f = q % P10[dec];
        for (int i = dec - 1; i >= 0; --i) {
            t[i] = (char)('0' + (int)(f % 10));
            f /= 10;
        }
        t[0 + dec] = 0;
        j_str(b, ".");
        j_str(b, t);
    }
}

static void j_key(jb_t *b, const char *k)
{
    j_str(b, ",\"");
    j_str(b, k);
    j_str(b, "\":");
}

static void j_b64(jb_t *b, const uint8_t *p, size_t n)
{
    static const char A[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char q[4];
    for (size_t i = 0; i < n; i += 3) {
        uint32_t v = (uint32_t)p[i] << 16 | (i + 1 < n ? (uint32_t)p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        q[0] = A[(v >> 18) & 63];
        q[1] = A[(v >> 12) & 63];
        q[2] = i + 1 < n ? A[(v >> 6) & 63] : '=';
        q[3] = i + 2 < n ? A[v & 63] : '=';
        j_raw(b, q, 4);
    }
}

static int16_t sat16(float v)
{
    if (!(v == v)) return 0;   /* NaN */
    float r = v >= 0.0f ? v + 0.5f : v - 0.5f;
    if (r > 32767.0f) return 32767;
    if (r < -32768.0f) return -32768;
    return (int16_t)r;
}

static const char *const Q_NAMES[] = {"TRACKING", "HEAD_ONLY", "LOST"};
static const char *const MODE_NAMES[] = {"VALID", "HEAD", "LOOK_BACK", "NONE"};
static const char *const CAL_NAMES[] = {"NONE", "PROVISIONAL", "CALIBRATED", "LOW_CONFIDENCE"};
static const char *const SOUND_NAMES[] = {"none", "chime", "warning", "critical"};

size_t hil_format_result(char *buf, size_t cap, const hil_result_t *r)
{
    if (!buf || cap < 2 || !r || !r->out || !r->cfg) return 0;
    jb_t b = {buf, buf + cap - 2, 0};   /* room for '\n' and NUL */
    const dms_output_t *o = r->out;
    const dms_config_t *cfg = r->cfg;
    j_str(&b, "{\"hil\":\"r\",\"seq\":");
    j_uint(&b, r->seq);
    j_key(&b, "t"); j_num(&b, r->t, 3);
    j_key(&b, "face"); j_int(&b, r->face);
    j_key(&b, "pres"); j_num(&b, r->presence, 3);
    j_key(&b, "trk"); j_int(&b, r->tracked);
    j_key(&b, "det"); j_int(&b, r->ran_detector);
    j_key(&b, "q"); j_str(&b, "\""); j_str(&b, Q_NAMES[(o->quality >= 0 && o->quality < 3) ? o->quality : 2]); j_str(&b, "\"");
    j_key(&b, "mode"); j_str(&b, "\""); j_str(&b, MODE_NAMES[o->gaze_mode & 3]); j_str(&b, "\"");
    j_key(&b, "gaze_ran"); j_int(&b, r->gaze_ran);
    j_key(&b, "gv");
    if (r->gaze_ran && r->gaze) {
        j_str(&b, "["); j_num(&b, r->gaze[0], 4); j_str(&b, ","); j_num(&b, r->gaze[1], 4); j_str(&b, ","); j_num(&b, r->gaze[2], 4); j_str(&b, "]");
    } else {
        j_str(&b, "null");
    }
    j_key(&b, "g"); j_str(&b, "["); j_num(&b, o->gaze_yaw, 2); j_str(&b, ","); j_num(&b, o->gaze_pitch, 2); j_str(&b, "]");
    j_key(&b, "head"); j_str(&b, "["); j_num(&b, o->head_yaw, 2); j_str(&b, ","); j_num(&b, o->head_pitch, 2); j_str(&b, ",");
    j_num(&b, o->head_roll, 2); j_str(&b, "]");
    j_key(&b, "hrel"); j_str(&b, "["); j_num(&b, o->head_rel_yaw, 2); j_str(&b, ","); j_num(&b, o->head_rel_pitch, 2); j_str(&b, "]");
    j_key(&b, "rel"); j_str(&b, "["); j_num(&b, o->rel_yaw, 2); j_str(&b, ","); j_num(&b, o->rel_pitch, 2); j_str(&b, "]");
    j_key(&b, "zone"); j_str(&b, "\"");
    j_text(&b, o->zone < 0 ? "" : (o->zone < cfg->n_zones ? cfg->zones[o->zone].name : "OTHER"));
    j_str(&b, "\"");
    j_key(&b, "cat"); j_int(&b, o->zone_category);
    j_key(&b, "cal"); j_str(&b, "\""); j_str(&b, CAL_NAMES[o->calib_status & 3]); j_str(&b, "\"");
    j_key(&b, "calp"); j_num(&b, o->calib_progress, 3);
    j_key(&b, "cen"); j_str(&b, "["); j_num(&b, o->centre_yaw, 2); j_str(&b, ","); j_num(&b, o->centre_pitch, 2); j_str(&b, "]");
    j_key(&b, "r"); j_num(&b, o->radius, 2);
    j_key(&b, "warm"); j_int(&b, o->warmup);
    j_key(&b, "open"); j_num(&b, o->openness, 3);
    j_key(&b, "closed"); j_int(&b, o->eyes_closed);
    j_key(&b, "closure"); j_num(&b, o->closure_s, 2);
    j_key(&b, "perclos"); j_num(&b, o->perclos, 4);
    j_key(&b, "fat"); j_str(&b, "["); j_num(&b, o->fatigue_score, 1); j_str(&b, ","); j_int(&b, o->fatigue_level); j_str(&b, ",");
    j_int(&b, o->fatigue_active); j_str(&b, "]");
    j_key(&b, "glance"); j_num(&b, o->glance_s, 2);
    j_key(&b, "vats"); j_num(&b, o->vats_s, 2);
    j_key(&b, "buf"); j_num(&b, o->buffer_s, 2);
    j_key(&b, "sound"); j_str(&b, "\""); j_str(&b, SOUND_NAMES[o->sound & 3]); j_str(&b, "\"");
    j_key(&b, "chime"); j_int(&b, o->chime);
    j_key(&b, "crit"); j_int(&b, o->critical_level);
    j_key(&b, "ev"); j_str(&b, "[");
    for (int i = 0; i < o->n_events && i < DMS_MAX_EVENTS; ++i) {
        const int ty = o->events[i].type;
        j_str(&b, i ? ",\"" : "\"");
        j_text(&b, (ty >= 0 && ty < DMS_EVENT_COUNT) ? DMS_EVENT_NAMES[ty] : "?");
        j_str(&b, "\"");
    }
    j_str(&b, "]");
    j_key(&b, "evt"); j_str(&b, "[");
    for (int i = 0; i < o->n_events && i < DMS_MAX_EVENTS; ++i) {
        const dms_event_t *e = &o->events[i];
        j_str(&b, i ? ",[\"" : "[\"");
        j_text(&b, (e->type >= 0 && e->type < DMS_EVENT_COUNT) ? DMS_EVENT_NAMES[e->type] : "?");
        j_str(&b, "\",");
        j_num(&b, e->t, 3); j_str(&b, ","); j_num(&b, e->t_start, 3); j_str(&b, ",");
        j_int(&b, e->tier); j_str(&b, ","); j_int(&b, e->audible); j_str(&b, ",\"");
        j_text(&b, e->detail);
        j_str(&b, "\"]");
    }
    j_str(&b, "]");
    j_key(&b, "luma"); j_num(&b, r->luma, 1);
    j_key(&b, "sharp"); j_num(&b, r->sharp, 1);
    j_key(&b, "cp"); j_str(&b, "["); j_num(&b, r->closed_p[0], 4); j_str(&b, ","); j_num(&b, r->closed_p[1], 4); j_str(&b, "]");
    j_key(&b, "bhv"); j_str(&b, "["); j_int(&b, r->bhv_ran); j_str(&b, ",");
    if (r->bhv_ran) j_int(&b, r->bhv_margin); else j_str(&b, "null");
    j_str(&b, ","); j_int(&b, r->bhv_fired); j_str(&b, "]");
    j_key(&b, "ms"); j_str(&b, "{\"det\":"); j_num(&b, r->ms_detect, 1);
    j_str(&b, ",\"crop\":"); j_num(&b, r->ms_crop, 1);
    j_str(&b, ",\"face\":"); j_num(&b, r->ms_face, 1);
    j_str(&b, ",\"eye\":"); j_num(&b, r->ms_eye, 1);
    j_str(&b, ",\"gaze\":"); j_num(&b, r->ms_gaze, 1);
    j_str(&b, ",\"core\":"); j_num(&b, r->ms_core, 1);
    j_str(&b, ",\"rx\":"); j_num(&b, r->ms_rx, 1);
    j_str(&b, ",\"dec\":"); j_num(&b, r->ms_dec, 1);
    j_str(&b, "}");
    if (r->send_landmarks && r->face && r->landmarks) {
        /* 478 x 3 int16 little-endian, converted in blocks of 3 points (18 bytes = 24 base64 characters) */
        j_key(&b, "lm");
        j_str(&b, "\"");
        const float sx = (float)r->width * 32.0f, sy = (float)r->height * 32.0f;
        for (int i = 0; i < 478; i += 3) {
            uint8_t blk[18];
            int n = 0;
            for (int k = i; k < i + 3 && k < 478; ++k) {
                const int16_t v[3] = {sat16(r->landmarks[3 * k] * sx), sat16(r->landmarks[3 * k + 1] * sy), sat16(r->landmarks[3 * k + 2] * sx)};
                for (int c = 0; c < 3; ++c) {
                    blk[n++] = (uint8_t)((uint16_t)v[c] & 0xFF);
                    blk[n++] = (uint8_t)((uint16_t)v[c] >> 8);
                }
            }
            j_b64(&b, blk, (size_t)n);
        }
        j_str(&b, "\"");
    }
    j_str(&b, "}");
    if (b.overflow) return 0;
    *b.p++ = '\n';
    *b.p = 0;
    return (size_t)(b.p - buf);
}
