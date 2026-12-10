/* See sound_log.h. */
#include "sound_log.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

#include "buzzer_pattern.h"
#include "buzzer_tones.h"

static const char *const SOUND_NAMES[SOUND_COUNT] = {
    "NONE", "CHIME", "WARNING", "CRITICAL", "SYSTEM", "BOOT", "TAG_ACK", "TEST", "DISTRACTION", "DROWSY",
    "DROWSY_CRITICAL", "NO_FACE", "UNSAFE", "DISTRACTION_ONCE", "DROWSY_ONCE", "NO_FACE_ONCE", "UNSAFE_ONCE", "READY",
    "TEST_TYPES", "IDENTIFY", "PAIRED", "VIEW", "CONNECTED", "PAIR_OPEN", "POWER_ON", "POWER_OFF", "REFUSED", "FORGET",
    "PAIR_TICK", "PAIR_EXIT",
};
static const char *const TRIG_NAMES[SND_TRIG_COUNT] = {
    "unknown", "engine", "calib", "ble-fallback", "boot", "button", "console-beep", "console-ble-pair",
    "console-ble-unpair", "ble-identify", "ble-paired", "ble-view", "ble-test", "ble-connected", "power", "pairing",
    "console-sound",
};
static const char *const OUT_NAMES[SND_OUT_COUNT] = {"played", "muted", "gated-to-phone", "dev-silent", "no-buzzer"};
static const char *const PL_NAMES[SND_PL_COUNT] = {"cont", "once", "sys"};
static const char *const WHY_NAMES[SND_WHY_COUNT] = {
    "-", "done", "cut", "replaced", "stopped", "sleep", "held-for-phone", "critical-playing", "queue-full", "stale",
    "critical-started", "identify-under-critical",
};
static const char *const EV_NAMES[SND_EV_COUNT] = {"START", "STOP", "LEVEL", "OUTCOME", "DROP"};

#define NAME_OF(tab, n, i) (((unsigned)(i) < (unsigned)(n)) ? (tab)[(i)] : "?")

const char *sound_log_sound_name(int s) { return NAME_OF(SOUND_NAMES, SOUND_COUNT, s); }
const char *sound_log_trig_name(int t) { return NAME_OF(TRIG_NAMES, SND_TRIG_COUNT, t); }
const char *sound_log_outcome_name(int o) { return NAME_OF(OUT_NAMES, SND_OUT_COUNT, o); }
const char *sound_log_player_name(int p) { return NAME_OF(PL_NAMES, SND_PL_COUNT, p); }
const char *sound_log_why_name(int w) { return NAME_OF(WHY_NAMES, SND_WHY_COUNT, w); }

sound_outcome_t sound_log_outcome(int dev_silent, int have_buzzer, int muted, int exempt, int gated)
{
    if (dev_silent) return SND_OUT_DEV_SILENT;
    if (!have_buzzer) return SND_OUT_NO_BUZZER;
    if (muted && !exempt) return SND_OUT_MUTED;
    if (gated) return SND_OUT_GATED;
    return SND_OUT_PLAYED;
}

/* appends to buf[*len] (bounded); returns 0 once the text no longer fits */
static int put(char *buf, size_t cap, size_t *len, const char *text)
{
    const size_t n = strlen(text);
    if (*len + n + 1 > cap) return 0;
    memcpy(buf + *len, text, n + 1);
    *len += n;
    return 1;
}

#define MAX_NOTES 128
#define RESERVE 20   /* room kept for "...+<n>notes" */

size_t sound_log_tones(int s, uint32_t level, int tones, char *buf, size_t cap)
{
    if (!cap) return 0;
    buf[0] = 0;
    size_t len = 0;
    if ((unsigned)s >= SOUND_COUNT || s == SOUND_NONE) { put(buf, cap, &len, "-"); return len; }
    char item[40];
    const size_t lim = cap > RESERVE ? cap - RESERVE : cap;
    uint32_t n = 0, shown = 0;
    if (tones) {
        tone_note_t notes[MAX_NOTES];
        n = buzzer_tone_notes((sound_t)s, level, notes, MAX_NOTES);
        const uint32_t have = n < MAX_NOTES ? n : MAX_NOTES;
        for (uint32_t i = 0; i < have; ++i) {
            const tone_note_t *t = &notes[i];
            if (!t->f0_hz && !t->f1_hz) snprintf(item, sizeof item, "%srest:%ums", i ? "," : "", (unsigned)t->ms);
            else if (t->f0_hz == t->f1_hz) snprintf(item, sizeof item, "%s%uHz:%ums", i ? "," : "", (unsigned)t->f0_hz, (unsigned)t->ms);
            else snprintf(item, sizeof item, "%s%u-%uHz:%ums", i ? "," : "", (unsigned)t->f0_hz, (unsigned)t->f1_hz, (unsigned)t->ms);
            if (!put(buf, lim, &len, item)) break;
            shown++;
        }
    } else {
        /* the active buzzer: its player through one rhythm cycle at the level (one pass for a one-shot) */
        buzzer_player_t p;
        const int loop = alerts_sound_is_continuous((sound_t)s) ? 1 : 0;
        buzzer_player_start(&p, (sound_t)s, loop);
        p.level = level > 3 ? 3 : level;   /* only the escalating rhythms read it */
        int cur = -1;
        uint32_t run = 0, prev_step = 0;
        for (uint32_t guard = 0; guard < 6000; ++guard) {   /* 60 s at most */
            const int on = buzzer_player_tick(&p, 10);
            if (p.sound == SOUND_NONE) break;
            if (guard && p.step < prev_step) break;          /* the cycle wrapped */
            prev_step = p.step;
            if (on == cur) { run += 10; continue; }
            if (cur >= 0) {
                snprintf(item, sizeof item, "%s%s:%ums", n ? "," : "", cur ? "on" : "off", (unsigned)run);
                if (shown == n && put(buf, lim, &len, item)) shown++;
                n++;
            }
            cur = on;
            run = 10;
        }
        if (cur >= 0) {
            snprintf(item, sizeof item, "%s%s:%ums", n ? "," : "", cur ? "on" : "off", (unsigned)run);
            if (shown == n && put(buf, lim, &len, item)) shown++;
            n++;
        }
    }
    if (shown < n) {
        snprintf(item, sizeof item, "...+%unotes", (unsigned)(n - shown));
        put(buf, cap, &len, item);
    }
    if (!len) put(buf, cap, &len, "-");
    return len;
}

size_t sound_log_format(char *buf, size_t cap, const sound_log_rec_t *r)
{
    if (!cap) return 0;
    int k;
    const char *ev = NAME_OF(EV_NAMES, SND_EV_COUNT, r->ev), *name = sound_log_sound_name(r->sound);
    const char *pl = sound_log_player_name(r->player), *trig = sound_log_trig_name(r->trig);
    const char *out = sound_log_outcome_name(r->outcome);
    switch (r->ev) {
    case SND_EV_START:
    case SND_EV_LEVEL:
        k = snprintf(buf, cap, "%s %s player=%s trig=%s outcome=%s level=%u tones=", ev, name, pl, trig, out, (unsigned)r->level);
        if (k < 0) k = 0;
        if ((size_t)k < cap) {
            size_t n = (size_t)k + sound_log_tones(r->sound, r->level, r->tones, buf + k, cap - (size_t)k);
            return n;
        }
        break;
    case SND_EV_STOP:
        k = snprintf(buf, cap, "%s %s player=%s trig=%s outcome=%s after_ms=%u why=%s", ev, name, pl, trig, out,
                     (unsigned)r->dur_ms, sound_log_why_name(r->why));
        break;
    case SND_EV_OUTCOME:
        k = snprintf(buf, cap, "%s %s player=%s trig=%s outcome=%s", ev, name, pl, trig, out);
        break;
    default:
        k = snprintf(buf, cap, "%s %s player=%s trig=%s why=%s", ev, name, pl, trig, sound_log_why_name(r->why));
        break;
    }
    if (k < 0) k = 0;
    return (size_t)k < cap ? (size_t)k : cap - 1;
}

int sound_log_sound_find(const char *name)
{
    if (!name || !*name) return -1;
    for (int i = 0; i < SOUND_COUNT; ++i) {
        const char *a = SOUND_NAMES[i], *b = name;
        while (*a && *b && toupper((unsigned char)*b) == (unsigned char)*a) { ++a; ++b; }
        if (!*a && !*b) return i;
    }
    return -1;
}

size_t sound_log_describe(int s, int volume, char *buf, size_t cap)
{
    if (!cap) return 0;
    buf[0] = 0;
    if ((unsigned)s >= SOUND_COUNT) return 0;
    const uint32_t levels = buzzer_tone_levels((sound_t)s);
    int k = snprintf(buf, cap, "{\"name\":\"%s\",\"levels\":%u,\"ms\":%u,\"continuous\":%d,\"soft\":%d,\"db\":[",
                     SOUND_NAMES[s], (unsigned)levels, (unsigned)buzzer_tone_ms((sound_t)s),
                     alerts_sound_is_continuous((sound_t)s) ? 1 : 0, buzzer_tone_soft((sound_t)s, 0));
    for (uint32_t l = 0; l < levels && k >= 0 && (size_t)k < cap; ++l)
        k += snprintf(buf + k, cap - (size_t)k, "%s%d", l ? "," : "", buzzer_tone_db((sound_t)s, l, volume));
    if (k >= 0 && (size_t)k < cap) k += snprintf(buf + k, cap - (size_t)k, "]}");
    if (k < 0) k = 0;
    return (size_t)k < cap ? (size_t)k : cap - 1;
}
