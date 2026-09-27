/* KY-012 rhythms (buzzer_pattern.h).  Every rhythm alternates on / off, starting on; durations in
 * ms, multiples of the alerts task's 10-ms tick.  Euro NCAP asks sleep warnings to sound more
 * urgent than distraction warnings: tier 3 beeps faster than tier 2 and speeds up while it lasts. */
#include "buzzer_pattern.h"

#include <stddef.h>

static const uint16_t R_CHIME[] = {150};                          /* tier 1: one short beep */
static const uint16_t R_WARNING[] = {150, 100, 150, 600};         /* tier 2: double beep every 1 s */
static const uint16_t R_CRITICAL[4][2] = {{200, 200}, {150, 100}, {100, 60}, {70, 30}};   /* tier 3, per level */
static const uint16_t R_SYSTEM[] = {400};                         /* calibration done */
static const uint16_t R_BOOT[] = {60, 60, 60, 60, 60};            /* three blips */
static const uint16_t R_TAG_ACK[] = {40, 80, 40};                 /* two clicks: button registered */
static const uint16_t R_TEST[] = {                                /* "beep" console command: each tier once */
    150, 700,                                                     /* tier 1 */
    150, 100, 150, 600, 150, 100, 150, 600,                       /* tier 2, two periods */
    200, 200, 200, 200,                                           /* tier 3, first level ... */
    70, 30, 70, 30, 70, 30, 70, 30, 70, 30, 70, 30, 70, 30, 70, 30, 70, 30, 70,   /* ... and last */
};
#define N(a) ((uint32_t)(sizeof(a) / sizeof(a[0])))

static const uint16_t *rhythm(const buzzer_player_t *p, uint32_t *n)
{
    switch (p->sound) {
    case SOUND_CHIME: *n = N(R_CHIME); return R_CHIME;
    case SOUND_WARNING: *n = N(R_WARNING); return R_WARNING;
    case SOUND_CRITICAL: *n = 2; return R_CRITICAL[p->level];
    case SOUND_SYSTEM: *n = N(R_SYSTEM); return R_SYSTEM;
    case SOUND_BOOT: *n = N(R_BOOT); return R_BOOT;
    case SOUND_TAG_ACK: *n = N(R_TAG_ACK); return R_TAG_ACK;
    case SOUND_TEST: *n = N(R_TEST); return R_TEST;
    default: *n = 0; return NULL;
    }
}

void buzzer_player_start(buzzer_player_t *p, sound_t s, int loop)
{
    p->sound = s;
    p->loop = loop;
    p->step = p->step_ms = p->total_ms = p->level = 0;
}

int buzzer_player_tick(buzzer_player_t *p, uint32_t dt_ms)
{
    uint32_t n;
    const uint16_t *r = rhythm(p, &n);
    if (!r) { p->sound = SOUND_NONE; return 0; }
    if (p->step >= n) {
        if (!p->loop) { p->sound = SOUND_NONE; return 0; }
        p->step = 0;
        if (p->sound == SOUND_CRITICAL) {     /* the level is latched per on/off cycle */
            uint32_t level = p->total_ms / BUZZER_CRITICAL_STEP_MS;
            p->level = level > 3 ? 3 : level;
            r = rhythm(p, &n);
        }
    }
    int on = (p->step & 1u) == 0;
    p->step_ms += dt_ms;
    p->total_ms += dt_ms;
    while (p->step < n && p->step_ms >= r[p->step]) p->step_ms -= r[p->step++];
    return on;
}

uint32_t buzzer_pattern_ms(sound_t s)
{
    buzzer_player_t p;
    buzzer_player_start(&p, s, 0);
    uint32_t n, ms = 0;
    const uint16_t *r = rhythm(&p, &n);
    for (uint32_t i = 0; r && i < n; ++i) ms += r[i];
    return ms;
}

int buzzer_gpio_ok(int gpio)
{
    return (gpio >= 1 && gpio <= 9) || gpio == 44;
}
