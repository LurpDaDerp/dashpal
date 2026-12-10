/* The sound log: one line when a sound starts and one when it stops, for every sound the buzzer is asked to play
 * (continuous engine sounds, one-shots, system sounds), with its name, its tones (Hz and ms), what asked for it and
 * what became of it.  Pure C (no ESP-IDF): alerts.c fills the records in its 100 Hz task and the engine task formats
 * them (alerts_log_drain); the host simulator (firmware/host/xiao_sim) prints the same lines; the host tests
 * (tests/test_fw_sounds_log.py) check the names, the tone lists and the line format.
 *
 * Line format (the device prints it as "I (<ms>) sound: <line>", the simulator as "SND <line>"):
 *   START <NAME> player=<cont|once|sys> trig=<trigger> outcome=<outcome> level=<n> tones=<list>
 *   STOP <NAME> player=<..> trig=<..> outcome=<..> after_ms=<n> why=<done|cut|replaced|stopped|sleep|held-for-phone>
 *   LEVEL <NAME> player=cont trig=<..> outcome=<..> level=<n> tones=<list>     (an escalating sound stepped up)
 *   OUTCOME <NAME> player=<..> trig=<..> outcome=<..>                          (muted / gated changed mid-sound)
 *   DROP <NAME> player=once trig=<..> why=<critical-playing|queue-full|stale|critical-started|identify-under-critical>
 * Tone list: one pass at that level, notes joined by ',': "2100Hz:100ms" a steady tone, "2600-3600Hz:70ms" a glide,
 * "rest:100ms" silence; an active buzzer (on/off) as "on:100ms" / "off:100ms".  Long lists end with "...+<n>notes".
 * Outcome: played (the pin sounds it), muted (console mute / shadow mode), gated-to-phone (the Bluetooth link routes it
 * to the phone; the buzzer stays silent), dev-silent (a DASHPAL_DEV_SILENT build: the pin is never driven), no-buzzer
 * (device.buzzer_gpio -1). */
#ifndef SOUND_LOG_H
#define SOUND_LOG_H
#include <stddef.h>
#include <stdint.h>

#include "alerts.h"

#ifdef __cplusplus
extern "C" {
#endif

/* sound_trig_t (what asked for a sound) is in alerts.h. */

typedef enum {
    SND_OUT_PLAYED = 0,
    SND_OUT_MUTED,
    SND_OUT_GATED,       /* "gated-to-phone" */
    SND_OUT_DEV_SILENT,
    SND_OUT_NO_BUZZER,
    SND_OUT_COUNT
} sound_outcome_t;

typedef enum { SND_EV_START = 0, SND_EV_STOP, SND_EV_LEVEL, SND_EV_OUTCOME, SND_EV_DROP, SND_EV_COUNT } sound_ev_t;
typedef enum { SND_PL_CONT = 0, SND_PL_ONCE, SND_PL_SYS, SND_PL_COUNT } sound_player_t;
typedef enum {
    SND_WHY_NONE = 0,
    SND_WHY_DONE,               /* the pass ended */
    SND_WHY_CUT,                /* a one-shot cut short by an audible continuous sound (or any critical one) */
    SND_WHY_REPLACED,           /* a newer sound took the player */
    SND_WHY_STOPPED,            /* the continuous sound was cleared */
    SND_WHY_SLEEP,              /* deep sleep */
    SND_WHY_HELD,               /* "held-for-phone": a one-shot the link holds for the phone (it plays on fallback) */
    SND_WHY_CRITICAL_PLAYING,   /* a one-shot asked for during a critical sound: dropped */
    SND_WHY_QUEUE_FULL,         /* the one-shot queue (4) was full: dropped */
    SND_WHY_STALE,              /* a one-shot waited behind a continuous sound longer than 5 s: dropped */
    SND_WHY_CRITICAL_STARTED,   /* a critical sound started: the waiting one-shots were dropped */
    SND_WHY_IDENTIFY_CRITICAL,  /* the identify sound is never played over a critical sound */
    SND_WHY_COUNT
} sound_why_t;

typedef struct {
    uint8_t ev, player, sound, trig, outcome, level, why, tones;   /* tones: 1 passive (PWM tones), 0 active (on/off) */
    uint32_t dur_ms;                                              /* STOP: how long it ran */
} sound_log_rec_t;

const char *sound_log_sound_name(int s);         /* "DISTRACTION", ...; "?" out of range */
const char *sound_log_trig_name(int t);          /* "engine", "console-beep", ... */
const char *sound_log_outcome_name(int o);       /* "played", "muted", "gated-to-phone", "dev-silent", "no-buzzer" */
const char *sound_log_player_name(int p);        /* "cont", "once", "sys" */
const char *sound_log_why_name(int w);

/* The outcome of a sound now: dev_silent (the build), have_buzzer (device.buzzer_gpio set), muted, exempt (a test or
 * system sound: plays also when muted), gated (the continuous sound is on the phone). */
sound_outcome_t sound_log_outcome(int dev_silent, int have_buzzer, int muted, int exempt, int gated);

/* The tone list of one pass of sound s at level (tones 1: the passive buzzer's notes; 0: the active buzzer's on/off
 * rhythm) into buf (always NUL-terminated when cap > 0); returns the length written. */
size_t sound_log_tones(int s, uint32_t level, int tones, char *buf, size_t cap);

/* One log line (no newline, no prefix) for a record; returns its length. SOUND_LOG_LINE_MAX holds every line. */
#define SOUND_LOG_LINE_MAX 640
size_t sound_log_format(char *buf, size_t cap, const sound_log_rec_t *r);

/* The sound named name (its log name, any case: "drowsy_critical"), or -1. */
int sound_log_sound_find(const char *name);
/* One JSON object describing sound s for the console's "sound list" (alerts.c): its name, escalation levels, one pass in
 * ms, whether it is continuous and whether its notes fade, and its steady drive level at each escalation level at the
 * volume (dB re the full drive, buzzer_tone_db), e.g.
 *   {"name":"DROWSY_CRITICAL","levels":4,"ms":960,"continuous":1,"soft":0,"db":[-6,-6,0,0]}
 * into buf (always NUL-terminated when cap > 0); returns the length written.  SOUND_LOG_DESCRIBE_MAX holds every one. */
#define SOUND_LOG_DESCRIBE_MAX 160
size_t sound_log_describe(int s, int volume, char *buf, size_t cap);

#ifdef __cplusplus
}
#endif
#endif
