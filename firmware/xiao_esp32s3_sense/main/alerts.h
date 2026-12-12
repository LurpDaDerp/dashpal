/* Driver-facing outputs: the buzzer (a passive one playing PWM tones, or an active one such as the
 * KY-012 playing on/off rhythms: alert tiers or one sound per kind of alert, + system sounds), the status
 * LED patterns (D2 and the built-in LED) and the buttons (D1 and BOOT), all run by one 100 Hz task on core 0.  Every call here is
 * non-blocking and safe from any task. */
#ifndef ALERTS_H
#define ALERTS_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* The passive buzzer plays each sound with its own pitches (buzzer_tones.c); an active buzzer (one
 * fixed tone) plays the same timing as on/off rhythms (buzzer_pattern.c). */
typedef enum {
    SOUND_NONE = 0,
    SOUND_CHIME,      /* tier 1 advisory: one 150-ms beep */
    SOUND_WARNING,    /* tier 2, continuous: double beep every 1 s, louder every 4 s */
    SOUND_CRITICAL,   /* tier 3, continuous: fast beeping, faster every 2 s (2.5 -> 10 beeps/s) */
    SOUND_SYSTEM,     /* one 400-ms beep: calibration done */
    SOUND_BOOT,       /* one short blip: monitoring started */
    SOUND_TAG_ACK,    /* two clicks (in the typed "beep" test) */
    SOUND_TEST,       /* "beep" console command: tiers 1, 2 and 3 in turn (~4.7 s); plays even when muted */
    /* Per-alert-type sounds (device.alert_sounds = 1, development; alert_sounds.h maps events to them).
     * Continuous ones (alerts_set_continuous): */
    SOUND_DISTRACTION,       /* looking away: double pip 100 on / 100 off / 100 on, 1.5 s between sets */
    SOUND_DROWSY,            /* drowsy (tier 2): four pips 4 x (80 on / 100 off), 680 ms between sets */
    SOUND_DROWSY_CRITICAL,   /* eyes closed / unresponsive (tier 3): the staccato, the pause shrinking
                                500 -> 300 -> 150 -> 60 ms every BUZZER_CRITICAL_STEP_MS */
    SOUND_NO_FACE,           /* no face (the engine's no_face sound, both sound modes): two beeps 200 on / 200 off /
                                200 on, 4.4 s between sets (every 5 s), continuous */
    SOUND_UNSAFE,            /* unsafe behaviour (phone use): triple pip 3 x (100 on / 100 off), 1.5 s between sets */
    /* ... and each kind's figure once with wide gaps (tier-1 advisories of that type; no face: one set): */
    SOUND_DISTRACTION_ONCE,
    SOUND_DROWSY_ONCE,
    SOUND_NO_FACE_ONCE,
    SOUND_UNSAFE_ONCE,
    SOUND_READY,             /* calibration done, detection ready: pip-pip-beeeep (80/80/80/80/400) */
    SOUND_TEST_TYPES,        /* "beep" with typed sounds: each type in turn (~9 s); plays even when muted */
    /* Bluetooth (alerts_play_system: over everything, also when muted): */
    SOUND_IDENTIFY,          /* "this is me": 4 sets of 4 quick pips, ~3 s (COMMAND 1 from a paired phone) */
    SOUND_PAIRED,            /* a phone has paired (every new pairing; the owner hears any new pairing) */
    SOUND_VIEW,              /* a paired phone opened the camera view (a re-aim): two short pips, also when muted */
    SOUND_CONNECTED,         /* a paired phone connected while none had been for 30 s: a quick rising pair */
    /* The button and the pairing window (alerts_play_system: also when muted) */
    SOUND_PAIR_OPEN,         /* double press: the pairing window opened (up-down-up-down call) */
    SOUND_POWER_ON,          /* a press woke the dashcam: rising three notes */
    SOUND_POWER_OFF,         /* turning off (the 3-s hold reached, or the "sleep" command): falling three notes */
    SOUND_REFUSED,           /* refused (turning off while a phone reports the car moving; pairing with Bluetooth off): low buzz */
    SOUND_FORGET,            /* 10-s hold: every phone forgotten (three high pips and a falling sweep) */
    SOUND_PAIR_TICK,         /* the pairing window opened on purpose is open: two very short high rising pips, every 3 s */
    SOUND_PAIR_EXIT,         /* a single press closed the pairing window: a short falling pair */
    /* Test mode (five presses; main.cpp): */
    SOUND_TEST_MODE,         /* test mode on: five short pips climbing (alerts_play_system: also when muted) */
    SOUND_TEST_CALIB,        /* test mode: calibration done, one 500-ms sweep from low to high (an engine one-shot) */
    SOUND_COUNT
} sound_t;

/* The status LED's patterns (led_pattern.h gives each one's brightness over time; dim / medium / bright). */
typedef enum {
    LED_BOOT = 0,     /* slow blink, medium: starting up (no word from the vision board yet) */
    LED_NO_FACE,      /* solid dim, as monitoring: nothing blinks while driving */
    LED_CALIBRATING,  /* solid dim, as monitoring */
    LED_MONITORING,   /* solid dim: on and monitoring well */
    LED_LIMITED,      /* monitoring limited: solid dim, as monitoring */
    LED_OVERHEAT,     /* three medium flashes every 3 s */
    LED_ALERT,        /* bright fast blink, 5 Hz: an alert is active */
    LED_SLEEP,        /* off */
    LED_ERROR,        /* two bright flashes every 2 s: halted at boot, or the camera is failing */
    LED_IDENTIFY,     /* bright flicker, 10 Hz: identify (Bluetooth setup) */
    LED_PAIRING,      /* fading between dim and bright, every 2 s: the Bluetooth pairing window is open */
    LED_AIMING,       /* dash-dot every 1 s, medium: the aiming picture is going to the phone */
    LED_PAIRED,       /* four fast bright blinks (an override of LED_PAIRED_MS): a phone paired or connected */
    LED_OFF_ARMED,    /* dark: the button has been held 3 s, releasing it turns the dashcam off (and while turning off) */
    LED_POWER_OFF,    /* fading out from bright (an override of LED_POWER_OFF_MS): turning off */
    LED_MODE_COUNT
} led_mode_t;

/* What the button asked for (button_seq.h), queued by the alerts task for the engine task (alerts_button_poll). */
typedef enum { BUTTON_NONE = 0, BUTTON_PAIR, BUTTON_OFF_ARMED, BUTTON_OFF, BUTTON_WIPE, BUTTON_SINGLE, BUTTON_TEST } button_event_t;

/* The on-board LED (GPIO21) and the external status LED (D2, GPIO3, PWM brightness; status_led.h), the buttons (BOOT,
 * GPIO0, and the external one on D1, GPIO2: either acts) and the buzzer signal pin (buzzer_gpio, -1 = no
 * buzzer, otherwise a pin buzzer_gpio_ok() accepts; active_low for a module that sounds when its
 * pin is LOW; buzzer_type: device.buzzer_type, 1 passive = PWM tones, 0 active = on/off).  Returns
 * 0, or -1 when the task could not start. */
int alerts_init(int buzzer_gpio, bool buzzer_active_low, int buzzer_type);
int alerts_buzzer_gpio(void);   /* -1 = none */
/* How the pin is driven: "none", "tones" (passive buzzer, PWM), "on-off" (active buzzer). */
const char *alerts_buzzer_drive(void);

/* The sounds alerts_set_continuous takes (WARNING / CRITICAL and the continuous typed sounds), and
 * the tier-3 ones among them (nothing else is heard while they play). */
bool alerts_sound_is_continuous(sound_t s);
bool alerts_sound_is_critical(sound_t s);
/* The volume (device.buzzer_volume, 0-100; BUZZER_VOLUME_DEFAULT until set): moves every passive-buzzer sound by
 * -(100 - volume) / 5 dB, never below a critical alert's floor (buzzer_tones.h).  Mute silences; the volume does not.
 * An active buzzer has one loudness. */
void alerts_set_volume(int volume);
int alerts_volume(void);
/* One pass of sound s at escalation level `level` through the system player, at the volume, also when muted (the
 * console's "sound" command).  0 queued, -1 refused (alerts_sound_busy: an alert or another sound is playing), -2 not a
 * sound it plays (none, a "beep" test) or the task is not running. */
int alerts_audition(sound_t s, uint32_t level);
/* The console's "sound [list | <name> [level] | volume [0-100]]" (serial_io.c): its JSON reply on stdout. */
void alerts_sound_command(const char *arg);
/* Typed sounds on (device.alert_sounds): the "beep" test plays SOUND_TEST_TYPES instead of SOUND_TEST. */
void alerts_set_typed(bool typed);
bool alerts_typed(void);
/* Continuous sounds (SOUND_WARNING / SOUND_CRITICAL or a continuous typed sound; SOUND_NONE stops).  Idempotent: calling
 * it every frame with the same sound keeps the rhythm running without restarting it.  While
 * either plays the LED is solid (unless muted). */
void alerts_set_continuous(sound_t s);
/* One-shot sounds (CHIME / SYSTEM / BOOT / TAG_ACK / TEST / the *_ONCE / READY / TEST_TYPES): queued (up to 4) behind the current
 * one-shot, held while a continuous sound plays (dropped if still waiting after 5 s), never played
 * during a critical one.  Also holds the LED on for APP_ALERT_LED_HOLD_MS. */
void alerts_play_once(sound_t s);
/* Dispatch: WARNING / CRITICAL / NONE -> alerts_set_continuous, the rest -> alerts_play_once. */
void alerts_play(sound_t s);
sound_t alerts_continuous(void);
/* Shadow mode: the engine keeps running (and the caller keeps logging) but the buzzer stays
 * silent and the LED shows no alert override. */
void alerts_set_muted(bool muted);
bool alerts_muted(void);

/* The Bluetooth gate (ble_link.h BLE_DO_GATE): while set, the continuous sound (the no-face alert while no phone is
 * live) is held silent - its player keeps running in phase but the buzzer stays silent.  One-shots may play over a
 * gated sound, never over a critical sound.  Set it BEFORE alerts_set_continuous when a sound starts; when one ends,
 * alerts_set_continuous(SOUND_NONE) goes first, then the gate may open. */
void alerts_set_cont_gate(bool gated);
bool alerts_cont_gated(void);
/* One pass of any sound over everything else (the continuous rhythm keeps running underneath, one-shots
 * wait), also when muted: SOUND_IDENTIFY, SOUND_PAIRED and the Bluetooth test sounds.  SOUND_IDENTIFY is
 * not played over a tier-3 sound.  A newer request replaces a playing one. */
void alerts_play_system(sound_t s);

void alerts_set_led(led_mode_t mode);
/* An LED pattern that wins over alerts_set_led and the alert's blink until until_us (esp_timer);
 * LED_MODE_COUNT clears it (the Bluetooth link's: aiming, identify, paired / connected, the pairing window). */
void alerts_set_led_override(led_mode_t mode, int64_t until_us);
/* The button's own feedback (LED_OFF_ARMED, LED_POWER_OFF): wins over everything, also over alerts_set_led_override,
 * until until_us; LED_MODE_COUNT clears it. */
void alerts_set_led_button(led_mode_t mode, int64_t until_us);

/* Next button event (button_seq.h; the BOOT button and the D1 button, debounced 30 ms, sampled at 100 Hz by the task,
 * queued up to 4): SINGLE = exactly one press (reported 500 ms after its release), PAIR = a double press (reported 500 ms
 * after its last release; 2-4 presses), TEST = five or more presses (test mode, reported 500 ms after the last release),
 * OFF_ARMED = held 3 s (reported at the mark, while still held), OFF = released after OFF_ARMED
 * and before 10 s, WIPE = held 10 s (reported at the mark).  A press already down when the dashcam starts counts for
 * nothing until it is released (the press that woke it).  Poll from the engine task. */
button_event_t alerts_button_poll(void);
/* Each button's level now (1 = pressed, raw): the BOOT button, the D1 button (the "stats" command, wiring checks). */
void alerts_button_levels(int *boot, int *ext);

/* Silence the buzzer (a passive buzzer's PWM stopped, the pin back to a plain GPIO), turn both LEDs
 * off, and hold those pins in that state through deep sleep. */
void alerts_prepare_sleep(void);
/* True while a system sound (alerts_play_system) is playing: the power-off waits for its sound. */
bool alerts_system_sound_playing(void);
/* True while anything is asked of the buzzer: a continuous sound (an alert, also one the gate holds silent), a one-shot
 * playing or waiting, or a system sound (the pairing tick is skipped then). */
bool alerts_sound_busy(void);

/* ---- the sound log (sound_log.h) and the development build ----------------------------------------------------------
 * What asked for a sound (the "trig=" of a log line). The engine's one-shots go through alerts_play_engine_once; the trigger
 * of a plain alerts_play_once / alerts_play_system above follows from the sound. */
typedef enum {
    SND_TRIG_UNKNOWN = 0,
    SND_TRIG_ENGINE,             /* the engine's alert sound (continuous, or a tier-1 one-shot) */
    SND_TRIG_CALIB,              /* the engine's calibration-done beep (alerts.calib_done_beep) */
    SND_TRIG_BOOT,               /* monitoring started */
    SND_TRIG_BUTTON,             /* the button's gestures (held, pairing open, refused, forget) */
    SND_TRIG_CONSOLE_BEEP,       /* console "beep" */
    SND_TRIG_CONSOLE_BLE_PAIR,   /* console "ble pair" */
    SND_TRIG_CONSOLE_BLE_UNPAIR, /* console "ble unpair" */
    SND_TRIG_BLE_IDENTIFY,       /* a paired phone's IDENTIFY command */
    SND_TRIG_BLE_PAIRED,         /* a phone has paired */
    SND_TRIG_BLE_VIEW,           /* a paired phone opened the camera view (re-aim) */
    SND_TRIG_BLE_TEST,           /* a phone's TEST_SOUND command */
    SND_TRIG_BLE_CONNECTED,      /* a paired phone connected (none had been for 30 s) */
    SND_TRIG_POWER,              /* the dashcam turning on (a button wake) or off */
    SND_TRIG_PAIRING,            /* the pairing window's tick (main.cpp pairing_tick) */
    SND_TRIG_CONSOLE_SOUND,      /* console "sound <name> [level]" (alerts_audition) */
    SND_TRIG_COUNT
} sound_trig_t;
void alerts_play_once_t(sound_t s, sound_trig_t trig);
void alerts_play_system_t(sound_t s, sound_trig_t trig);
/* The trigger the sound log gives the next SOUND_SYSTEM played through alerts_play_system (the console's ble pair / unpair). */
void alerts_next_system_trig(sound_trig_t trig);
/* An engine one-shot (an alert's, or the calibration-done beep): played as alerts_play_once, logged with the engine's
 * trigger (main.cpp app_sound_set). */
void alerts_play_engine_once(sound_t s);
/* Prints the queued sound log lines ("sound: START ...", at most 16 per call); the engine task calls it every loop. */
void alerts_log_drain(void);
/* A DASHPAL_DEV_SILENT build (dev_silent.h): the buzzer pin is never configured or driven. */
bool alerts_dev_silent(void);

#ifdef __cplusplus
}
#endif
#endif
