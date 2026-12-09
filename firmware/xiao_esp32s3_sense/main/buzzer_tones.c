/* Passive-buzzer tones (buzzer_tones.h): every sound uses at least two pitches.
 *
 * Why these pitches.  A small passive buzzer is loudest near its resonance: 2-4 kHz for piezo
 * elements, ~2.3-2.7 kHz for the common 12 mm magnetic ones; the ear is also most sensitive at
 * 2-5 kHz (ISO 226 equal-loudness contours) while cabin noise (engine, tyres, wind) sits mostly
 * below 1 kHz, so alerts at 2-3.6 kHz cut through it.  Nothing goes above ~3.9 kHz: age-related
 * hearing loss starts there.  The warning-design studies (Edworthy, Loxley & Dennis 1991; Hellier,
 * Edworthy & Dennis 1993) rank perceived urgency by higher pitch, faster pulse rate / shorter gaps,
 * wider and irregular pitch movement and more repetitions; IEC 60601-1-8 alarm melodies use the
 * same cues.  So:
 *   - every tone is inside 2.0-4.0 kHz (the hardware spec, docs/rewrite/ARCHITECTURE.md section 9);
 *   - the urgent sounds sit highest (drowsy 2.7-3.3 kHz, eyes closed 2.6-3.9 kHz) and the calm
 *     ones lowest (no face 2.0-2.4 kHz: at the bottom of the band, it can last minutes);
 *   - every typed tier-2 warning except no face steps up in pitch the longer it lasts
 *     (BUZZER_WARNING_STEP_MS) with its rhythm unchanged, and the tier-3 sound gets faster AND higher,
 *     its pips turning into rising chirps (the "whoop" of a siren);
 *   - each kind of alert has its own contour, so it is recognisable without looking: looking away
 *     a rising pair ("hey, up"), drowsy a jittery hi-lo staccato, eyes closed a wide two-tone siren,
 *     no face a soft falling two-note figure, phone use three descending pips ("no-no-no"), detection ready a
 *     major chord upwards, boot a short rising two-note blip, identify a rising four-note figure repeated,
 *     paired a rising triad, the camera view two rising pips, a button press two short ticks, the
 *     tier-1 chime a falling "ding-dong".
 * Firmware 4.0 moved the three families that sat below 2 kHz into the band, each scaled by one factor so its rhythm and
 * the ratios between its pitches (its intervals and escalation steps) stay as they were: looking away x 2100/1900, no
 * face x 2000/1480, the button ticks x 2000/1400; the order between the sounds (no face lowest, then looking away, phone
 * use, drowsy, eyes closed) is kept.
 * The rhythms (on / off timing) are the ones an active buzzer plays (buzzer_pattern.c, device.buzzer_type 0)
 * wherever the owner specified one; two pitches back to back sound as one beep there: looking away 100 on / 100 off / 100 on, 1.5 s between sets; drowsy 4 x (70 on /
 * 60 off), 500 ms between sets; eyes closed the drowsy staccato with the pause shrinking 500 -> 300
 * -> 150 -> 60 ms every 2 s; no face 200 on / 200 off / 200 on every 5 s (both sound modes); phone
 * 3 x (100 / 100), 1.5 s between sets;
 * detection ready 80 / 80 / 80 / 80 / 400; the tier sounds and the tier "beep" test too.
 *
 *   sound                  level 0 (Hz, ms)                               escalation
 *   looking away           2100 100, rest 100, 2432 100, rest 1500        2321/2708, then 2542/2984 (every 4 s)
 *   drowsy                 (3000 70, rest 60, 2700 70, rest 60) x 2,      3150/2800, then 3300/2900 (every 4 s)
 *                          the last rest 500
 *   eyes closed /          2800 / 3300 alternating staccato, pause 500    2900/3400 pause 300; chirps 2600->3600
 *     unresponsive                                                        pause 150; chirps 2800->3900 pause 60 (every 2 s)
 *   no face                2378 200, rest 200, 2000 200, rest 4400        none (both sound modes)
 *   unsafe (phone)         2900 100, 2500 100, 2100 100 (rests 100),      3100/2700/2300, then 3300/2900/2500
 *                          rest 1500                                      (every 4 s)
 *   detection ready        2093 80, rest 80, 2637 80, rest 80, 3136 400   (C7 E7 G7)
 *   boot                   2093 30, 3136 30                               (C7 G7: one short rising blip)
 *   identify               (2093 60, 2637 60, 3136 60, 3951 60, rests 40) (C7 E7 G7 B7, 4 sets 500 ms apart, ~3 s)
 *                          x 4, rest 500
 *   paired                 2349 150, 2960 150, 3520 300 (rests 80)        (D7 F#7 A7)
 *   camera view            2637 80, rest 120, 3136 80                     (E7 G7)
 *   button                 2000 40, rest 80, 2571 40
 *   tier 1 chime           2637 70, 2093 80                               (E7 C7: "ding-dong")
 *   tier 2 warning         2400 150, rest 100, 2900 150, rest 600
 *   tier 3 critical        two-tone 2800/3300 (200 / 200)                 2900/3400 (150/100), 3000/3500 (100/60),
 *                                                                         3100/3600 (70/30) (every 2 s)
 *   calibrated (tiers)     2093 200, 3136 200
 *   "beep", typed sounds   every sound above in turn, the warnings also at their top level and the
 *                          eyes-closed sound through all four levels (~21 s)
 *   "beep", tier sounds    tier 1, 2 and 3 (~4.7 s, the active buzzer's test rhythm)
 */
#include "buzzer_tones.h"

#include <stddef.h>

typedef struct {
    const tone_note_t *notes;
    uint8_t n, reps;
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
#define PH(notes, reps) {(notes), N(notes), (reps)}
/* a pass that is one note table played once */
#define PASS1(notes) {(const phrase_t[]){PH(notes, 1)}, 1}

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
#define STACCATO(hi, lo, pause) {T(hi, 70), R(60), T(lo, 70), R(60), T(hi, 70), R(60), T(lo, 70), R(pause)}
#define CHIRPS(a, b, pause) {G(a, b, 70), R(60), G(a, b, 70), R(60), G(a, b, 70), R(60), G(a, b, 70), R(pause)}
static const tone_note_t N_DROWSY0[] = STACCATO(3000, 2700, 500);
static const tone_note_t N_DROWSY1[] = STACCATO(3150, 2800, 500);
static const tone_note_t N_DROWSY2[] = STACCATO(3300, 2900, 500);
static const tone_note_t N_DCRIT0[] = STACCATO(2800, 3300, 500);
static const tone_note_t N_DCRIT1[] = STACCATO(2900, 3400, 300);
static const tone_note_t N_DCRIT2[] = CHIRPS(2600, 3600, 150);
static const tone_note_t N_DCRIT3[] = CHIRPS(2800, 3900, 60);
static const tone_note_t N_NOFACE[] = {T(2378, 200), R(200), T(2000, 200), R(4400)};
static const tone_note_t N_NOFACE_TEST[] = {T(2378, 200), R(200), T(2000, 200)};   /* one burst for the "beep" test */
static const tone_note_t N_UNSAFE0[] = {T(2900, 100), R(100), T(2500, 100), R(100), T(2100, 100), R(1500)};
static const tone_note_t N_UNSAFE1[] = {T(3100, 100), R(100), T(2700, 100), R(100), T(2300, 100), R(1500)};
static const tone_note_t N_UNSAFE2[] = {T(3300, 100), R(100), T(2900, 100), R(100), T(2500, 100), R(1500)};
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

static const tone_note_t N_REST500[] = {R(500)};
static const tone_note_t N_REST600[] = {R(600)};
static const tone_note_t N_REST700[] = {R(700)};
static const tone_note_t N_REST1000[] = {R(1000)};

/* "beep" (tier sounds): tier 1, tier 2 twice, tier 3 at its first level and its last (10 beeps);
 * the active buzzer's R_TEST rhythm with the tier tones */
static const phrase_t P_TEST[] = {
    PH(N_CHIME, 1), PH(N_REST700, 1), PH(N_WARNING, 2), PH(N_CRIT0, 1), PH(N_CRIT3, 5),
};
/* "beep" (typed sounds): every sound, the warnings also at their top level */
static const phrase_t P_TEST_TYPES[] = {
    PH(N_BOOT, 1), PH(N_REST600, 1),
    PH(N_DIST0, 1), PH(N_DIST2, 1),
    PH(N_DROWSY0, 1), PH(N_DROWSY2, 1), PH(N_REST500, 1),
    PH(N_DCRIT0, 1), PH(N_DCRIT1, 1), PH(N_DCRIT2, 1), PH(N_DCRIT3, 1), PH(N_REST1000, 1),
    PH(N_NOFACE_TEST, 1), PH(N_REST1000, 1),
    PH(N_UNSAFE0, 1), PH(N_UNSAFE2, 1),
    PH(N_READY, 1), PH(N_REST1000, 1),
    PH(N_TAG_ACK, 1), PH(N_REST600, 1),
};

static const pass_t L_CHIME[] = {PASS1(N_CHIME)};
static const pass_t L_WARNING[] = {PASS1(N_WARNING)};
static const pass_t L_CRITICAL[] = {PASS1(N_CRIT0), PASS1(N_CRIT1), PASS1(N_CRIT2), PASS1(N_CRIT3)};
static const pass_t L_SYSTEM[] = {PASS1(N_SYSTEM)};
static const pass_t L_BOOT[] = {PASS1(N_BOOT)};
static const pass_t L_TAG_ACK[] = {PASS1(N_TAG_ACK)};
static const pass_t L_TEST[] = {{P_TEST, N(P_TEST)}};
static const pass_t L_DIST[] = {PASS1(N_DIST0), PASS1(N_DIST1), PASS1(N_DIST2)};
static const pass_t L_DROWSY[] = {PASS1(N_DROWSY0), PASS1(N_DROWSY1), PASS1(N_DROWSY2)};
static const pass_t L_DCRIT[] = {PASS1(N_DCRIT0), PASS1(N_DCRIT1), PASS1(N_DCRIT2), PASS1(N_DCRIT3)};
static const pass_t L_NOFACE[] = {PASS1(N_NOFACE)};
static const pass_t L_UNSAFE[] = {PASS1(N_UNSAFE0), PASS1(N_UNSAFE1), PASS1(N_UNSAFE2)};
static const pass_t L_READY[] = {PASS1(N_READY)};
static const pass_t L_IDENTIFY[] = {{(const phrase_t[]){PH(N_IDENTIFY, 3), PH(N_IDENTIFY_LAST, 1)}, 2}};
static const pass_t L_PAIRED[] = {PASS1(N_PAIRED)};
static const pass_t L_VIEW[] = {PASS1(N_VIEW)};
static const pass_t L_CONNECTED[] = {PASS1(N_CONNECTED)};
static const pass_t L_PAIR_OPEN[] = {PASS1(N_PAIR_OPEN)};
static const pass_t L_POWER_ON[] = {PASS1(N_POWER_ON)};
static const pass_t L_POWER_OFF[] = {PASS1(N_POWER_OFF)};
static const pass_t L_REFUSED[] = {PASS1(N_REFUSED)};
static const pass_t L_FORGET[] = {PASS1(N_FORGET)};
static const pass_t L_PAIR_TICK[] = {PASS1(N_PAIR_TICK)};
static const pass_t L_PAIR_EXIT[] = {PASS1(N_PAIR_EXIT)};
static const pass_t L_TEST_TYPES[] = {{P_TEST_TYPES, N(P_TEST_TYPES)}};

#define ONE(levels) {(levels), 1, 0}
#define ESC(levels, ms) {(levels), N(levels), (ms)}
static const tone_sound_t SOUNDS[SOUND_COUNT] = {
    [SOUND_CHIME] = ONE(L_CHIME),
    [SOUND_WARNING] = ONE(L_WARNING),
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
    /* an advisory: one set at the first level */
    [SOUND_DISTRACTION_ONCE] = ONE(L_DIST),
    [SOUND_DROWSY_ONCE] = ONE(L_DROWSY),
    [SOUND_NO_FACE_ONCE] = ONE(L_NOFACE),
    [SOUND_UNSAFE_ONCE] = ONE(L_UNSAFE),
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

static const tone_note_t *note_at(const pass_t *ps, uint32_t step)
{
    for (uint32_t i = 0; i < ps->n; ++i) {
        const phrase_t *ph = &ps->phrases[i];
        uint32_t count = (uint32_t)ph->n * ph->reps;
        if (step < count) return &ph->notes[step % ph->n];
        step -= count;
    }
    return NULL;
}

/* the steps a one-shot plays: up to its last sounding note (a trailing rest is not waited out) */
static uint32_t one_shot_steps(const pass_t *ps)
{
    uint32_t n = pass_steps(ps);
    while (n > 0) {
        const tone_note_t *t = note_at(ps, n - 1);
        if (t->f0_hz || t->f1_hz) break;
        --n;
    }
    return n;
}

static uint32_t freq_at(const tone_note_t *t, uint32_t ms)
{
    if (!t->ms || ms >= t->ms) return t->f1_hz;
    return (uint32_t)((int32_t)t->f0_hz + ((int32_t)t->f1_hz - (int32_t)t->f0_hz) * (int32_t)ms / (int32_t)t->ms);
}

uint32_t buzzer_tone_tick(buzzer_player_t *p, uint32_t dt_ms)
{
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
    uint32_t hz = n ? freq_at(note_at(ps, p->step), p->step_ms) : 0;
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
