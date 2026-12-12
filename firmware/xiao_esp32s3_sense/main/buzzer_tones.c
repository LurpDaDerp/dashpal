/* Passive-buzzer tones (buzzer_tones.h): every sound uses at least two pitches.  The design, its sources and the full
 * table are in docs/SOUNDS.md; in short:
 *
 * Pitch.  A small passive buzzer is loudest near its resonance (2-4 kHz for piezo elements, ~2.3-2.7 kHz for 12 mm
 * magnetic ones) and the ear is most sensitive at 2-5 kHz, while cabin noise sits mostly below 1 kHz.  Every tone is
 * inside 2.0-4.0 kHz (the hardware spec, docs/rewrite/ARCHITECTURE.md section 9); the dominant components stay below
 * 4 kHz, where age- and noise-related hearing loss starts (Patterson 1982).  Urgent sounds sit higher than calm ones.
 *
 * Urgency.  Pulse spacing and pulse rate carry urgency most (Patterson 1982; Edworthy, Loxley & Dennis 1991; Hellier,
 * Edworthy & Dennis 1993), then pitch, pitch movement and level (NHTSA 1996 crash-warning guidelines).  So:
 *   - each kind of alert has its own temporal pattern and contour (warnings with the same pulse rate get confused even
 *     when their spectra differ, Patterson): looking away two rising pips, drowsy four alternating high-low pips, phone
 *     use three falling pips ("no-no-no"), no face a slow falling pair, the critical alert the drowsy figure getting
 *     faster and higher;
 *   - an advisory (tier 1, once) is its kind's figure at the warning's first pitches with wide gaps (200-250 ms: rounded
 *     pulses more than ~300 ms apart do not sound urgent, Patterson), quiet and faded in and out;
 *   - a warning (tier 2, continuous) has 100-ms gaps and rises in pitch and level every 4 s;
 *   - a critical alert (tier 3) is the fastest and highest, plays at full drive from its third level whatever the
 *     volume, and gets faster every 2 s (the pause shrinking 500 -> 300 -> 150 -> 60 ms), its pips turning into rising
 *     chirps.  No sound of a lower tier has a faster pulse rate than any critical level.
 * Loudness classes (dB re the full drive at volume 100; floor; fade): pairing tick -14; system sounds -8; identify,
 * paired, refused, forget, the test mode's two sounds -4; advisories and no face -6; warnings -4 / -2 / 0 by level (floors -12 / -9 / -6); critical
 * alerts 0 (floors -6, -6, 0, 0); soft fades on every class but the critical alerts.
 *
 *   sound                  level 0 (Hz, ms)                               escalation
 *   looking away           2100 100, rest 100, 2432 100, rest 1500        2321/2708, then 2542/2984 (every 4 s)
 *     advisory             2100 100, rest 250, 2432 100
 *   drowsy                 (2800 80, rest 100, 2500 80, rest 100) x 2,    2950/2650, then 3100/2800 (every 4 s)
 *                          the last rest 680 (one set every 1.3 s)
 *     advisory             2800, 2500, 2800, 2500 / 90 each, rests 200
 *   eyes closed /          2800 / 3300 alternating staccato 4 x (70 on /  2900/3400 pause 300; chirps 2700->3700
 *     unresponsive         60 off), pause 500                             pause 150; chirps 2800->3900 pause 60 (every 2 s)
 *   no face                2378 200, rest 200, 2000 200, rest 4400        none (both sound modes)
 *   unsafe (phone)         2900 100, 2500 100, 2100 100 (rests 100),      3100/2700/2300, then 3300/2900/2500
 *                          rest 1500                                      (every 4 s)
 *     advisory             2900, 2500, 2100 / 100 each, rests 250
 *   detection ready        2093 80, rest 80, 2637 80, rest 80, 3136 400   (C7 E7 G7)
 *   boot                   2093 30, 3136 30                               (C7 G7: one short rising blip)
 *   identify               (2093 60, 2637 60, 3136 60, 3951 60, rests 40) (C7 E7 G7 B7, 4 sets 500 ms apart, ~3 s)
 *                          x 4, rest 500
 *   paired                 2349 150, 2960 150, 3520 300 (rests 80)        (D7 F#7 A7)
 *   camera view            2637 80, rest 120, 3136 80                     (E7 G7)
 *   button                 2000 40, rest 80, 2571 40
 *   test mode on           2093, 2349, 2637, 3136, 3520 / 60 each,        (C7 D7 E7 G7 A7: one pip per press)
 *                          rests 60
 *   test mode calibrated   glide 2000 -> 4000 500                         (one sweep, low to high)
 *   tier 1 chime           2637 70, 2093 80                               (E7 C7: "ding-dong")
 *   tier 2 warning         2400 150, rest 100, 2900 150, rest 600         louder every 4 s
 *   tier 3 critical        two-tone 2800/3300 (200 / 200)                 2900/3400 (150/100), 3000/3500 (100/60),
 *                                                                         3100/3600 (70/30) (every 2 s)
 *   calibrated (tiers)     2093 200, 3136 200
 *   "beep", typed sounds   every sound above in turn, the warnings also at their top level and the
 *                          eyes-closed sound through all four levels (~22 s), each part at its own loudness
 *   "beep", tier sounds    tier 1, 2 and 3 (~4.7 s, the active buzzer's test rhythm)
 */
#include "buzzer_tones.h"

#include <stddef.h>

/* ---- loudness classes ---- */
typedef enum {
    LV_TICK = 0, LV_SYSTEM, LV_NOTICE, LV_ADVISORY, LV_STATUS, LV_WARN0, LV_WARN1, LV_WARN2,
    LV_CRIT0, LV_CRIT1, LV_CRIT2, LV_CRIT3, LV_COUNT
} loudness_t;

typedef struct { int8_t gain_db, floor_db; uint8_t soft; } loudness_def_t;

static const loudness_def_t LOUDNESS[LV_COUNT] = {
    [LV_TICK] = {-14, BUZZER_NO_FLOOR, 1},      /* the pairing window's tick: every 3 s for minutes */
    [LV_SYSTEM] = {-8, BUZZER_NO_FLOOR, 1},     /* boot, ready, connected, view, the button's acknowledgements */
    [LV_NOTICE] = {-4, BUZZER_NO_FLOOR, 1},     /* identify, paired, refused, forget, test mode: must be noticed */
    [LV_ADVISORY] = {-6, BUZZER_NO_FLOOR, 1},   /* tier-1 advisories, played once */
    [LV_STATUS] = {-6, BUZZER_NO_FLOOR, 1},     /* no face: continuous, can last minutes */
    [LV_WARN0] = {-4, -12, 1},                  /* tier-2 warnings, rising every 4 s */
    [LV_WARN1] = {-2, -9, 1},
    [LV_WARN2] = {0, -6, 1},
    [LV_CRIT0] = {0, -6, 0},                    /* tier 3: full drive from the third level at any volume */
    [LV_CRIT1] = {0, -6, 0},
    [LV_CRIT2] = {0, 0, 0},
    [LV_CRIT3] = {0, 0, 0},
};

typedef struct {
    const tone_note_t *notes;
    uint8_t n, reps, lv;   /* lv: loudness_t */
} phrase_t;

typedef struct {   /* one pass of a sound */
    const phrase_t *phrases;
    uint8_t n;
} pass_t;

typedef struct {
    const pass_t *levels;   /* NULL: no sound */
    uint8_t n_levels;
    uint16_t level_ms;
} tone_sound_t;

#define N(a) ((uint8_t)(sizeof(a) / sizeof(a[0])))
#define T(f, ms) {(f), (f), (ms)}          /* a steady tone */
#define G(a, b, ms) {(a), (b), (ms)}       /* a glide */
#define R(ms) {0, 0, (ms)}                 /* a rest */
#define PH(notes, reps, lv) {(notes), N(notes), (reps), (lv)}
/* a pass that is one note table played once */
#define PASS1(notes, lv) {(const phrase_t[]){PH(notes, 1, lv)}, 1}

/* --- tier sounds (device.alert_sounds 0) --- */
static const tone_note_t N_CHIME[] = {T(2637, 70), T(2093, 80)};
static const tone_note_t N_WARNING[] = {T(2400, 150), R(100), T(2900, 150), R(600)};
static const tone_note_t N_CRIT0[] = {T(2800, 200), R(200), T(3300, 200), R(200)};
static const tone_note_t N_CRIT1[] = {T(2900, 150), R(100), T(3400, 150), R(100)};
static const tone_note_t N_CRIT2[] = {T(3000, 100), R(60), T(3500, 100), R(60)};
static const tone_note_t N_CRIT3[] = {T(3100, 70), R(30), T(3600, 70), R(30)};
static const tone_note_t N_SYSTEM[] = {T(2093, 200), T(3136, 200)};
static const tone_note_t N_BOOT[] = {T(2093, 30), T(3136, 30)};
static const tone_note_t N_TAG_ACK[] = {T(2000, 40), R(80), T(2571, 40)};

/* --- typed sounds (device.alert_sounds 1) --- */
static const tone_note_t N_DIST0[] = {T(2100, 100), R(100), T(2432, 100), R(1500)};
static const tone_note_t N_DIST1[] = {T(2321, 100), R(100), T(2708, 100), R(1500)};
static const tone_note_t N_DIST2[] = {T(2542, 100), R(100), T(2984, 100), R(1500)};
static const tone_note_t N_DIST_ONCE[] = {T(2100, 100), R(250), T(2432, 100)};
#define DROWSY_SET(hi, lo, pause) {T(hi, 80), R(100), T(lo, 80), R(100), T(hi, 80), R(100), T(lo, 80), R(pause)}
static const tone_note_t N_DROWSY0[] = DROWSY_SET(2800, 2500, 680);
static const tone_note_t N_DROWSY1[] = DROWSY_SET(2950, 2650, 680);
static const tone_note_t N_DROWSY2[] = DROWSY_SET(3100, 2800, 680);
static const tone_note_t N_DROWSY_ONCE[] = {T(2800, 90), R(200), T(2500, 90), R(200), T(2800, 90), R(200), T(2500, 90)};
#define STACCATO(hi, lo, pause) {T(hi, 70), R(60), T(lo, 70), R(60), T(hi, 70), R(60), T(lo, 70), R(pause)}
#define CHIRPS(a, b, pause) {G(a, b, 70), R(60), G(a, b, 70), R(60), G(a, b, 70), R(60), G(a, b, 70), R(pause)}
static const tone_note_t N_DCRIT0[] = STACCATO(2800, 3300, 500);
static const tone_note_t N_DCRIT1[] = STACCATO(2900, 3400, 300);
static const tone_note_t N_DCRIT2[] = CHIRPS(2700, 3700, 150);
static const tone_note_t N_DCRIT3[] = CHIRPS(2800, 3900, 60);
static const tone_note_t N_NOFACE[] = {T(2378, 200), R(200), T(2000, 200), R(4400)};
static const tone_note_t N_NOFACE_TEST[] = {T(2378, 200), R(200), T(2000, 200)};   /* one burst for the "beep" test */
static const tone_note_t N_UNSAFE0[] = {T(2900, 100), R(100), T(2500, 100), R(100), T(2100, 100), R(1500)};
static const tone_note_t N_UNSAFE1[] = {T(3100, 100), R(100), T(2700, 100), R(100), T(2300, 100), R(1500)};
static const tone_note_t N_UNSAFE2[] = {T(3300, 100), R(100), T(2900, 100), R(100), T(2500, 100), R(1500)};
static const tone_note_t N_UNSAFE_ONCE[] = {T(2900, 100), R(250), T(2500, 100), R(250), T(2100, 100)};
static const tone_note_t N_READY[] = {T(2093, 80), R(80), T(2637, 80), R(80), T(3136, 400)};
/* --- Bluetooth --- */
static const tone_note_t N_IDENTIFY[] = {T(2093, 60), R(40), T(2637, 60), R(40), T(3136, 60), R(40), T(3951, 60), R(500)};
static const tone_note_t N_IDENTIFY_LAST[] = {T(2093, 60), R(40), T(2637, 60), R(40), T(3136, 60), R(40), T(3951, 60)};
static const tone_note_t N_PAIRED[] = {T(2349, 150), R(80), T(2960, 150), R(80), T(3520, 300)};
static const tone_note_t N_VIEW[] = {T(2637, 80), R(120), T(3136, 80)};
static const tone_note_t N_CONNECTED[] = {T(2637, 70), R(50), T(3520, 120)};
/* --- the button --- */
static const tone_note_t N_PAIR_OPEN[] = {T(2637, 80), R(60), T(3136, 80), R(60), T(2637, 80), R(60), T(3136, 80)};
static const tone_note_t N_POWER_ON[] = {T(2093, 100), R(30), T(2637, 100), R(30), T(3136, 200)};
static const tone_note_t N_POWER_OFF[] = {T(3136, 120), R(40), T(2637, 120), R(40), T(2093, 300)};
static const tone_note_t N_REFUSED[] = {T(2245, 60), R(40), T(2122, 60), R(40), T(2000, 60)};
static const tone_note_t N_FORGET[] = {T(3520, 60), R(40), T(3520, 60), R(40), T(3520, 60), R(200), G(3000, 2000, 500)};
/* --- the pairing window --- */
static const tone_note_t N_PAIR_TICK[] = {T(3520, 20), R(30), T(3951, 20)};          /* soft: two 20-ms pips, the highest pair */
static const tone_note_t N_PAIR_EXIT[] = {G(3136, 2794, 160), R(60), T(2349, 60)};   /* a short falling pair */
/* --- test mode --- */
static const tone_note_t N_TEST_MODE[] = {T(2093, 60), R(60), T(2349, 60), R(60), T(2637, 60), R(60), T(3136, 60), R(60),
                                          T(3520, 60)};                              /* five pips climbing: one per press */
static const tone_note_t N_TEST_CALIB[] = {G(2000, 4000, 500)};                      /* one sweep, low to high */

static const tone_note_t N_REST500[] = {R(500)};
static const tone_note_t N_REST600[] = {R(600)};
static const tone_note_t N_REST700[] = {R(700)};
static const tone_note_t N_REST1000[] = {R(1000)};

/* "beep" (tier sounds): tier 1, tier 2 twice, tier 3 at its first level and its last (10 beeps);
 * the active buzzer's R_TEST rhythm with the tier tones */
static const phrase_t P_TEST[] = {
    PH(N_CHIME, 1, LV_ADVISORY), PH(N_REST700, 1, LV_ADVISORY), PH(N_WARNING, 2, LV_WARN0), PH(N_CRIT0, 1, LV_CRIT0),
    PH(N_CRIT3, 5, LV_CRIT3),
};
/* "beep" (typed sounds): every sound, the warnings also at their top level, each part at its own loudness */
static const phrase_t P_TEST_TYPES[] = {
    PH(N_BOOT, 1, LV_SYSTEM), PH(N_REST600, 1, LV_SYSTEM),
    PH(N_DIST0, 1, LV_WARN0), PH(N_DIST2, 1, LV_WARN2),
    PH(N_DROWSY0, 1, LV_WARN0), PH(N_DROWSY2, 1, LV_WARN2), PH(N_REST500, 1, LV_WARN2),
    PH(N_DCRIT0, 1, LV_CRIT0), PH(N_DCRIT1, 1, LV_CRIT1), PH(N_DCRIT2, 1, LV_CRIT2), PH(N_DCRIT3, 1, LV_CRIT3),
    PH(N_REST1000, 1, LV_CRIT3),
    PH(N_NOFACE_TEST, 1, LV_STATUS), PH(N_REST1000, 1, LV_STATUS),
    PH(N_UNSAFE0, 1, LV_WARN0), PH(N_UNSAFE2, 1, LV_WARN2),
    PH(N_READY, 1, LV_SYSTEM), PH(N_REST1000, 1, LV_SYSTEM),
    PH(N_TAG_ACK, 1, LV_SYSTEM), PH(N_REST600, 1, LV_SYSTEM),
};

static const pass_t L_CHIME[] = {PASS1(N_CHIME, LV_ADVISORY)};
static const pass_t L_WARNING[] = {PASS1(N_WARNING, LV_WARN0), PASS1(N_WARNING, LV_WARN1), PASS1(N_WARNING, LV_WARN2)};
static const pass_t L_CRITICAL[] = {PASS1(N_CRIT0, LV_CRIT0), PASS1(N_CRIT1, LV_CRIT1), PASS1(N_CRIT2, LV_CRIT2),
                                    PASS1(N_CRIT3, LV_CRIT3)};
static const pass_t L_SYSTEM[] = {PASS1(N_SYSTEM, LV_SYSTEM)};
static const pass_t L_BOOT[] = {PASS1(N_BOOT, LV_SYSTEM)};
static const pass_t L_TAG_ACK[] = {PASS1(N_TAG_ACK, LV_SYSTEM)};
static const pass_t L_TEST[] = {{P_TEST, N(P_TEST)}};
static const pass_t L_DIST[] = {PASS1(N_DIST0, LV_WARN0), PASS1(N_DIST1, LV_WARN1), PASS1(N_DIST2, LV_WARN2)};
static const pass_t L_DROWSY[] = {PASS1(N_DROWSY0, LV_WARN0), PASS1(N_DROWSY1, LV_WARN1), PASS1(N_DROWSY2, LV_WARN2)};
static const pass_t L_DCRIT[] = {PASS1(N_DCRIT0, LV_CRIT0), PASS1(N_DCRIT1, LV_CRIT1), PASS1(N_DCRIT2, LV_CRIT2),
                                 PASS1(N_DCRIT3, LV_CRIT3)};
static const pass_t L_NOFACE[] = {PASS1(N_NOFACE, LV_STATUS)};
static const pass_t L_NOFACE_ONCE[] = {PASS1(N_NOFACE, LV_ADVISORY)};
static const pass_t L_UNSAFE[] = {PASS1(N_UNSAFE0, LV_WARN0), PASS1(N_UNSAFE1, LV_WARN1), PASS1(N_UNSAFE2, LV_WARN2)};
static const pass_t L_DIST_ONCE[] = {PASS1(N_DIST_ONCE, LV_ADVISORY)};
static const pass_t L_DROWSY_ONCE[] = {PASS1(N_DROWSY_ONCE, LV_ADVISORY)};
static const pass_t L_UNSAFE_ONCE[] = {PASS1(N_UNSAFE_ONCE, LV_ADVISORY)};
static const pass_t L_READY[] = {PASS1(N_READY, LV_SYSTEM)};
static const pass_t L_IDENTIFY[] = {{(const phrase_t[]){PH(N_IDENTIFY, 3, LV_NOTICE), PH(N_IDENTIFY_LAST, 1, LV_NOTICE)}, 2}};
static const pass_t L_PAIRED[] = {PASS1(N_PAIRED, LV_NOTICE)};
static const pass_t L_VIEW[] = {PASS1(N_VIEW, LV_SYSTEM)};
static const pass_t L_CONNECTED[] = {PASS1(N_CONNECTED, LV_SYSTEM)};
static const pass_t L_PAIR_OPEN[] = {PASS1(N_PAIR_OPEN, LV_SYSTEM)};
static const pass_t L_POWER_ON[] = {PASS1(N_POWER_ON, LV_SYSTEM)};
static const pass_t L_POWER_OFF[] = {PASS1(N_POWER_OFF, LV_SYSTEM)};
static const pass_t L_REFUSED[] = {PASS1(N_REFUSED, LV_NOTICE)};
static const pass_t L_FORGET[] = {PASS1(N_FORGET, LV_NOTICE)};
static const pass_t L_PAIR_TICK[] = {PASS1(N_PAIR_TICK, LV_TICK)};
static const pass_t L_PAIR_EXIT[] = {PASS1(N_PAIR_EXIT, LV_SYSTEM)};
static const pass_t L_TEST_MODE[] = {PASS1(N_TEST_MODE, LV_NOTICE)};
static const pass_t L_TEST_CALIB[] = {PASS1(N_TEST_CALIB, LV_NOTICE)};
static const pass_t L_TEST_TYPES[] = {{P_TEST_TYPES, N(P_TEST_TYPES)}};

#define ONE(levels) {(levels), 1, 0}
#define ESC(levels, ms) {(levels), N(levels), (ms)}
static const tone_sound_t SOUNDS[SOUND_COUNT] = {
    [SOUND_CHIME] = ONE(L_CHIME),
    [SOUND_WARNING] = ESC(L_WARNING, BUZZER_WARNING_STEP_MS),
    [SOUND_CRITICAL] = ESC(L_CRITICAL, BUZZER_CRITICAL_STEP_MS),
    [SOUND_SYSTEM] = ONE(L_SYSTEM),
    [SOUND_BOOT] = ONE(L_BOOT),
    [SOUND_TAG_ACK] = ONE(L_TAG_ACK),
    [SOUND_TEST] = ONE(L_TEST),
    [SOUND_DISTRACTION] = ESC(L_DIST, BUZZER_WARNING_STEP_MS),
    [SOUND_DROWSY] = ESC(L_DROWSY, BUZZER_WARNING_STEP_MS),
    [SOUND_DROWSY_CRITICAL] = ESC(L_DCRIT, BUZZER_CRITICAL_STEP_MS),
    [SOUND_NO_FACE] = ONE(L_NOFACE),
    [SOUND_UNSAFE] = ESC(L_UNSAFE, BUZZER_WARNING_STEP_MS),
    /* an advisory: its kind's figure at the first level's pitches, wide gaps, once */
    [SOUND_DISTRACTION_ONCE] = ONE(L_DIST_ONCE),
    [SOUND_DROWSY_ONCE] = ONE(L_DROWSY_ONCE),
    [SOUND_NO_FACE_ONCE] = ONE(L_NOFACE_ONCE),
    [SOUND_UNSAFE_ONCE] = ONE(L_UNSAFE_ONCE),
    [SOUND_READY] = ONE(L_READY),
    [SOUND_TEST_TYPES] = ONE(L_TEST_TYPES),
    [SOUND_IDENTIFY] = ONE(L_IDENTIFY),
    [SOUND_PAIRED] = ONE(L_PAIRED),
    [SOUND_VIEW] = ONE(L_VIEW),
    [SOUND_CONNECTED] = ONE(L_CONNECTED),
    [SOUND_PAIR_OPEN] = ONE(L_PAIR_OPEN),
    [SOUND_POWER_ON] = ONE(L_POWER_ON),
    [SOUND_POWER_OFF] = ONE(L_POWER_OFF),
    [SOUND_REFUSED] = ONE(L_REFUSED),
    [SOUND_FORGET] = ONE(L_FORGET),
    [SOUND_PAIR_TICK] = ONE(L_PAIR_TICK),
    [SOUND_PAIR_EXIT] = ONE(L_PAIR_EXIT),
    [SOUND_TEST_MODE] = ONE(L_TEST_MODE),
    [SOUND_TEST_CALIB] = ONE(L_TEST_CALIB),
};

static const tone_sound_t *sound_of(int s)
{
    return ((unsigned)s < SOUND_COUNT && SOUNDS[s].levels) ? &SOUNDS[s] : NULL;
}

static const pass_t *pass_of(int s, uint32_t level)
{
    const tone_sound_t *d = sound_of(s);
    if (!d) return NULL;
    return &d->levels[level < d->n_levels ? level : d->n_levels - 1u];
}

static uint32_t pass_steps(const pass_t *ps)
{
    uint32_t n = 0;
    for (uint32_t i = 0; i < ps->n; ++i) n += (uint32_t)ps->phrases[i].n * ps->phrases[i].reps;
    return n;
}

/* the note at a step of a pass, and the phrase it belongs to */
static const tone_note_t *note_in(const pass_t *ps, uint32_t step, const phrase_t **phrase)
{
    for (uint32_t i = 0; i < ps->n; ++i) {
        const phrase_t *ph = &ps->phrases[i];
        uint32_t count = (uint32_t)ph->n * ph->reps;
        if (step < count) {
            if (phrase) *phrase = ph;
            return &ph->notes[step % ph->n];
        }
        step -= count;
    }
    return NULL;
}

static const tone_note_t *note_at(const pass_t *ps, uint32_t step) { return note_in(ps, step, NULL); }

static int sounding(const tone_note_t *t) { return t && (t->f0_hz || t->f1_hz); }

/* the steps a one-shot plays: up to its last sounding note (a trailing rest is not waited out) */
static uint32_t one_shot_steps(const pass_t *ps)
{
    uint32_t n = pass_steps(ps);
    while (n > 0 && !sounding(note_at(ps, n - 1))) --n;
    return n;
}

static uint32_t freq_at(const tone_note_t *t, uint32_t ms)
{
    if (!t->ms || ms >= t->ms) return t->f1_hz;
    return (uint32_t)((int32_t)t->f0_hz + ((int32_t)t->f1_hz - (int32_t)t->f0_hz) * (int32_t)ms / (int32_t)t->ms);
}

/* ---- loudness ---- */

int buzzer_volume_db(int volume)
{
    if (volume < BUZZER_VOLUME_MIN) volume = BUZZER_VOLUME_MIN;
    if (volume > BUZZER_VOLUME_MAX) volume = BUZZER_VOLUME_MAX;
    return -(BUZZER_VOLUME_MAX - volume) / 5;
}

/* asin(10^(-k/20)) / pi x 65536 for k = 0 .. 40 dB: the duty whose fundamental is k dB below the 50 % wave's */
static const uint16_t DUTY_Q16[41] = {
    32768, 22949, 19148, 16409, 14243, 12458, 10951, 9660, 8541, 7566, 6712, 5960, 5297, 4710, 4190, 3729, 3320,
    2957, 2633, 2346, 2090, 1862, 1659, 1478, 1317, 1174, 1046, 932, 831, 740, 660, 588, 524, 467, 416, 371, 331,
    295, 263, 234, 209,
};

/* a level the hardware plays as stated: 0 dB, or -6 dB and below (BUZZER_DB_GAP) */
static int usable_db(int db)
{
    if (db > -3) return 0;
    if (db > BUZZER_DB_GAP) return BUZZER_DB_GAP;
    return db;
}

uint32_t buzzer_duty_q16(int db)
{
    db = usable_db(db);
    if (db == 0) return 32768u;
    if (db < -40) db = -40;
    return DUTY_Q16[-db];
}

static int steady_db(uint8_t lv, int volume)
{
    const loudness_def_t *l = &LOUDNESS[lv < LV_COUNT ? lv : LV_SYSTEM];
    int db = l->gain_db + buzzer_volume_db(volume);
    if (db < l->floor_db) db = l->floor_db;
    if (db < BUZZER_DB_MIN) db = BUZZER_DB_MIN;
    return usable_db(db);
}

static const phrase_t *first_phrase(sound_t s, uint32_t level)
{
    const pass_t *ps = pass_of(s, level);
    return ps && ps->n ? &ps->phrases[0] : NULL;
}

int buzzer_tone_db(sound_t s, uint32_t level, int volume)
{
    const phrase_t *ph = first_phrase(s, level);
    return ph ? steady_db(ph->lv, volume) : 0;
}

int buzzer_tone_gain_db(sound_t s, uint32_t level)
{
    const phrase_t *ph = first_phrase(s, level);
    return ph ? LOUDNESS[ph->lv].gain_db : 0;
}

int buzzer_tone_floor_db(sound_t s, uint32_t level)
{
    const phrase_t *ph = first_phrase(s, level);
    return ph ? LOUDNESS[ph->lv].floor_db : BUZZER_NO_FLOOR;
}

int buzzer_tone_soft(sound_t s, uint32_t level)
{
    const phrase_t *ph = first_phrase(s, level);
    return ph ? LOUDNESS[ph->lv].soft : 0;
}

/* The fade of a soft note, in the alerts task's 10-ms ticks: a note of 40 ms or more after silence starts one tick
 * 8 dB lower (80 ms or more: two ticks, 12 then 5 dB lower); one of 40 ms or more before silence ends one tick 8 dB
 * lower (150 ms or more: two ticks, 5 then 12 dB lower).  Only below the full drive: under BUZZER_DB_GAP every duty
 * step down is quieter on any buzzer, while a step down from the 50 % wave may not be (BUZZER_DB_GAP). */
#define FADE_TICK_MS 10u
static int fade_db(const tone_note_t *t, uint32_t at_ms, int after_silence, int before_silence)
{
    if (after_silence) {
        const uint32_t k = at_ms / FADE_TICK_MS;
        if (t->ms >= 80 && k < 2) return k == 0 ? -12 : -5;
        if (t->ms >= 40 && k < 1) return -8;
    }
    if (before_silence && at_ms < t->ms) {
        const uint32_t left = (t->ms - at_ms + FADE_TICK_MS - 1) / FADE_TICK_MS;   /* ticks left, this one included */
        if (t->ms >= 150 && left <= 2) return left == 2 ? -5 : -12;
        if (t->ms >= 40 && left <= 1) return -8;
    }
    return 0;
}

static uint32_t tick(buzzer_player_t *p, uint32_t dt_ms, int volume, int *db)
{
    if (db) *db = 0;
    const tone_sound_t *d = sound_of(p->sound);
    if (!d) { p->sound = SOUND_NONE; return 0; }
    const pass_t *ps = pass_of(p->sound, p->level);
    uint32_t n = p->loop ? pass_steps(ps) : one_shot_steps(ps);
    if (p->step >= n) {
        if (!p->loop) { p->sound = SOUND_NONE; return 0; }
        p->step = 0;
        if (d->n_levels > 1 && d->level_ms) {   /* the level is latched per pass */
            uint32_t level = p->total_ms / d->level_ms;
            p->level = level < d->n_levels ? level : d->n_levels - 1u;
            ps = pass_of(p->sound, p->level);
            n = pass_steps(ps);
        }
    }
    uint32_t hz = 0;
    if (n) {
        const phrase_t *ph = NULL;
        const tone_note_t *t = note_in(ps, p->step, &ph);
        hz = freq_at(t, p->step_ms);
        if (hz && db) {
            int v = steady_db(ph->lv, volume);
            if (LOUDNESS[ph->lv].soft && v <= BUZZER_DB_GAP) {
                const int after = p->step == 0 || !sounding(note_at(ps, p->step - 1));
                const int before = p->step + 1 >= n || !sounding(note_at(ps, p->step + 1));
                v += fade_db(t, p->step_ms, after, before);
            }
            *db = v;
        }
    }
    p->step_ms += dt_ms;
    p->total_ms += dt_ms;
    while (p->step < n) {
        const tone_note_t *t = note_at(ps, p->step);
        if (p->step_ms < t->ms) break;
        p->step_ms -= t->ms;
        p->step++;
    }
    return hz;
}

uint32_t buzzer_tone_tick(buzzer_player_t *p, uint32_t dt_ms) { return tick(p, dt_ms, BUZZER_VOLUME_MAX, NULL); }

uint32_t buzzer_tone_tick_vol(buzzer_player_t *p, uint32_t dt_ms, int volume, int *db) { return tick(p, dt_ms, volume, db); }

uint32_t buzzer_tone_ms(sound_t s)
{
    const pass_t *ps = pass_of(s, 0);
    uint32_t ms = 0;
    if (!ps) return 0;
    for (uint32_t i = 0, n = pass_steps(ps); i < n; ++i) ms += note_at(ps, i)->ms;
    return ms;
}

uint32_t buzzer_tone_levels(sound_t s)
{
    const tone_sound_t *d = sound_of(s);
    return d ? d->n_levels : 0;
}

uint32_t buzzer_tone_level_ms(sound_t s)
{
    const tone_sound_t *d = sound_of(s);
    return d ? d->level_ms : 0;
}

uint32_t buzzer_tone_notes(sound_t s, uint32_t level, tone_note_t *out, uint32_t max)
{
    const pass_t *ps = pass_of(s, level);
    if (!ps) return 0;
    uint32_t n = pass_steps(ps);
    for (uint32_t i = 0; i < n && i < max; ++i) out[i] = *note_at(ps, i);
    return n;
}
