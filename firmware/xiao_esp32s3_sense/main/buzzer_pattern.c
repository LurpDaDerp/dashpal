/* On/off rhythms (buzzer_pattern.h): an active buzzer plays them as they are, the passive buzzer with pitches.  Every rhythm alternates on / off, starting on; durations in
 * ms, multiples of the alerts task's 10-ms tick.  The pulse rate says how urgent a sound is (docs/SOUNDS.md): no
 * sound of a lower tier pulses faster than any level of a critical alert, an advisory spaces its pulses widely, and
 * tier 3 beeps faster than tier 2 and speeds up while it lasts (Euro NCAP asks sleep warnings to sound more urgent than
 * distraction warnings).
 *
 * Typed sounds (device.alert_sounds = 1): one rhythm per kind of alert, so the driver
 * hears what the alert is about (alert_sounds.h maps the engine's events to them):
 *   looking away      double pip    100 on / 100 off / 100 on, 1.5 s between sets   a tap on the shoulder
 *     advisory                      100 on / 250 off / 100 on, once
 *   drowsy            four pips     4 x (80 on / 100 off), 680 ms between sets (every 1.3 s)
 *     advisory                      4 x 90 on, 200 apart, once
 *   eyes closed /     staccato      4 x (70 on / 60 off), the pause shrinking 500 -> 300 -> 150 -> 60 ms every 2 s
 *     unresponsive
 *   camera aim        two beeps     200 on / 200 off / 200 on, once                  CAMERA_AIM: re-aim the camera
 *   unsafe behaviour  triple pip    3 x (100 on / 100 off), 1.5 s between sets       (phone use)
 *     advisory                      3 x 100 on, 250 apart, once
 *   detection ready   pip-pip-beeeep 80 / 80 / 80 / 80 / 400, once                  calibration done
 *   identify          4 x (4 x 60-ms pips 40 ms apart), 500 ms between sets, ~3 s    Bluetooth setup: "this is me"
 *   paired            150 / 80 / 150 / 80 / 300, once                                a phone has paired
 *   camera view       80 / 120 / 80, once                                            a paired phone opened the camera view
 *   boot              one 60-ms blip                                                 monitoring started
 *   connected         70 / 50 / 120, once                                            a paired phone connected
 *   pairing open      4 x 80 on, 60 apart, once                                      double press: the pairing window
 *   power on          100 / 30 / 100 / 30 / 200, once                                a press woke the dashcam
 *   power off         120 / 40 / 120 / 40 / 300, once                                turning off
 *   refused           3 x 60 on, 40 apart, once                                      not now (the car is moving)
 *   forget            3 x 60 on, 40 apart, 200, 500, once                            every phone forgotten
 *   pairing tick      20 on / 30 off / 20 on, once, every 3 s                        a pairing window opened on purpose is open
 *   pairing exit      160 on / 60 off / 60 on, once                                  a single press closed the pairing window
 * A one-shot pass of a rhythm (loop 0) ends at its last beep: a trailing pause is not waited out. */
#include "buzzer_pattern.h"

#include <stddef.h>

static const uint16_t R_CHIME[] = {150};                          /* tier 1: one short beep */
static const uint16_t R_WARNING[] = {150, 100, 150, 600};         /* tier 2: double beep every 1 s */
static const uint16_t R_CRITICAL[4][2] = {{200, 200}, {150, 100}, {100, 60}, {70, 30}};   /* tier 3, per level */
static const uint16_t R_SYSTEM[] = {400};                         /* calibration done */
static const uint16_t R_BOOT[] = {60};                            /* one short blip */
static const uint16_t R_TAG_ACK[] = {40, 80, 40};                 /* two clicks: button registered */
static const uint16_t R_TEST[] = {                                /* "beep" console command: each tier once */
    150, 700,                                                     /* tier 1 */
    150, 100, 150, 600, 150, 100, 150, 600,                       /* tier 2, two periods */
    200, 200, 200, 200,                                           /* tier 3, first level ... */
    70, 30, 70, 30, 70, 30, 70, 30, 70, 30, 70, 30, 70, 30, 70, 30, 70, 30, 70,   /* ... and last */
};
/* typed sounds */
static const uint16_t R_DISTRACTION[] = {100, 100, 100, 1500};
static const uint16_t R_DISTRACTION_ONCE[] = {100, 250, 100};
static const uint16_t R_DROWSY[] = {80, 100, 80, 100, 80, 100, 80, 680};
static const uint16_t R_DROWSY_ONCE[] = {90, 200, 90, 200, 90, 200, 90};
static const uint16_t R_DROWSY_CRITICAL[4][8] = {
    {70, 60, 70, 60, 70, 60, 70, 500},
    {70, 60, 70, 60, 70, 60, 70, 300},
    {70, 60, 70, 60, 70, 60, 70, 150},
    {70, 60, 70, 60, 70, 60, 70, 60},
};
static const uint16_t R_CAMERA_AIM[] = {200, 200, 200};           /* the camera needs re-aiming (CAMERA_AIM) */
static const uint16_t R_UNSAFE[] = {100, 100, 100, 100, 100, 1500};
static const uint16_t R_UNSAFE_ONCE[] = {100, 250, 100, 250, 100};
static const uint16_t R_READY[] = {80, 80, 80, 80, 400};
/* Bluetooth */
static const uint16_t R_IDENTIFY[] = {                           /* "this is me": 4 sets of 4 quick pips, ~3 s */
    60, 40, 60, 40, 60, 40, 60, 500, 60, 40, 60, 40, 60, 40, 60, 500,
    60, 40, 60, 40, 60, 40, 60, 500, 60, 40, 60, 40, 60, 40, 60,
};
static const uint16_t R_PAIRED[] = {150, 80, 150, 80, 300};       /* a phone has paired */
static const uint16_t R_VIEW[] = {80, 120, 80};                   /* a paired phone opened the camera view */
static const uint16_t R_CONNECTED[] = {70, 50, 120};              /* a paired phone connected */
/* the button */
static const uint16_t R_PAIR_OPEN[] = {80, 60, 80, 60, 80, 60, 80};
static const uint16_t R_POWER_ON[] = {100, 30, 100, 30, 200};
static const uint16_t R_POWER_OFF[] = {120, 40, 120, 40, 300};
static const uint16_t R_REFUSED[] = {60, 40, 60, 40, 60};
static const uint16_t R_FORGET[] = {60, 40, 60, 40, 60, 200, 500};
static const uint16_t R_PAIR_TICK[] = {20, 30, 20};
static const uint16_t R_PAIR_EXIT[] = {160, 60, 60};
static const uint16_t R_TEST_MODE[] = {60, 60, 60, 60, 60, 60, 60, 60, 60};   /* test mode on: five pips */
static const uint16_t R_TEST_CALIB[] = {500};                                /* test mode: calibration done */
static const uint16_t R_TEST_TYPES[] = {                          /* "beep" with typed sounds: each type in turn */
    100, 100, 100, 1500, 100, 100, 100, 1500,                     /* looking away, two sets */
    80, 100, 80, 100, 80, 100, 80, 680, 80, 100, 80, 100, 80, 100, 80, 1000,   /* drowsy, two sets */
    200, 200, 200, 1000,                                          /* camera aim */
    100, 100, 100, 100, 100, 1500, 100, 100, 100, 100, 100, 1000, /* unsafe behaviour, two sets */
    80, 80, 80, 80, 400,                                          /* detection ready */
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
    case SOUND_DISTRACTION: *n = N(R_DISTRACTION); return R_DISTRACTION;
    case SOUND_DISTRACTION_ONCE: *n = N(R_DISTRACTION_ONCE); return R_DISTRACTION_ONCE;
    case SOUND_DROWSY: *n = N(R_DROWSY); return R_DROWSY;
    case SOUND_DROWSY_ONCE: *n = N(R_DROWSY_ONCE); return R_DROWSY_ONCE;
    case SOUND_DROWSY_CRITICAL: *n = 8; return R_DROWSY_CRITICAL[p->level];
    case SOUND_CAMERA_AIM: *n = N(R_CAMERA_AIM); return R_CAMERA_AIM;
    case SOUND_UNSAFE: *n = N(R_UNSAFE); return R_UNSAFE;
    case SOUND_UNSAFE_ONCE: *n = N(R_UNSAFE_ONCE); return R_UNSAFE_ONCE;
    case SOUND_READY: *n = N(R_READY); return R_READY;
    case SOUND_IDENTIFY: *n = N(R_IDENTIFY); return R_IDENTIFY;
    case SOUND_PAIRED: *n = N(R_PAIRED); return R_PAIRED;
    case SOUND_VIEW: *n = N(R_VIEW); return R_VIEW;
    case SOUND_CONNECTED: *n = N(R_CONNECTED); return R_CONNECTED;
    case SOUND_PAIR_OPEN: *n = N(R_PAIR_OPEN); return R_PAIR_OPEN;
    case SOUND_POWER_ON: *n = N(R_POWER_ON); return R_POWER_ON;
    case SOUND_POWER_OFF: *n = N(R_POWER_OFF); return R_POWER_OFF;
    case SOUND_REFUSED: *n = N(R_REFUSED); return R_REFUSED;
    case SOUND_FORGET: *n = N(R_FORGET); return R_FORGET;
    case SOUND_PAIR_TICK: *n = N(R_PAIR_TICK); return R_PAIR_TICK;
    case SOUND_PAIR_EXIT: *n = N(R_PAIR_EXIT); return R_PAIR_EXIT;
    case SOUND_TEST_MODE: *n = N(R_TEST_MODE); return R_TEST_MODE;
    case SOUND_TEST_CALIB: *n = N(R_TEST_CALIB); return R_TEST_CALIB;
    case SOUND_TEST_TYPES: *n = N(R_TEST_TYPES); return R_TEST_TYPES;
    default: *n = 0; return NULL;
    }
}

/* the steps one pass plays: a one-shot stops at its last beep */
static uint32_t steps(const buzzer_player_t *p, uint32_t n)
{
    return (!p->loop && n > 1 && (n & 1u) == 0) ? n - 1 : n;
}

static int escalates(int sound) { return sound == SOUND_CRITICAL || sound == SOUND_DROWSY_CRITICAL; }

static volatile uint32_t s_crit_step_ms = BUZZER_CRITICAL_STEP_MS;

void buzzer_critical_step_set(uint32_t ms) { s_crit_step_ms = ms ? ms : BUZZER_CRITICAL_STEP_MS; }
uint32_t buzzer_critical_step_ms(void) { return s_crit_step_ms; }

void buzzer_player_start(buzzer_player_t *p, sound_t s, int loop)
{
    p->sound = s;
    p->loop = loop;
    p->step = p->step_ms = p->total_ms = p->level = 0;
    p->level_ms = escalates(s) ? s_crit_step_ms : 0u;
}

int buzzer_player_tick(buzzer_player_t *p, uint32_t dt_ms)
{
    uint32_t n;
    const uint16_t *r = rhythm(p, &n);
    if (!r) { p->sound = SOUND_NONE; return 0; }
    n = steps(p, n);
    if (p->step >= n) {
        if (!p->loop) { p->sound = SOUND_NONE; return 0; }
        p->step = 0;
        if (escalates(p->sound)) {     /* the level is latched per rhythm cycle */
            uint32_t level = p->total_ms / (p->level_ms ? p->level_ms : BUZZER_CRITICAL_STEP_MS);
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

bool alerts_sound_is_continuous(sound_t s)
{
    return s == SOUND_WARNING || s == SOUND_CRITICAL || s == SOUND_DISTRACTION || s == SOUND_DROWSY || s == SOUND_DROWSY_CRITICAL ||
           s == SOUND_UNSAFE;
}

bool alerts_sound_is_critical(sound_t s) { return s == SOUND_CRITICAL || s == SOUND_DROWSY_CRITICAL; }

int buzzer_gpio_ok(int gpio)
{
    /* D0 only: D1 (GPIO2) is the button, D2 (GPIO3) the status LED; GPIO43 / 44 are the WE2 link (UART), 5 / 6 I2C, 4 the
     * WE2 reset, 7 / 8 / 9 SPI */
    return gpio == 1;
}
