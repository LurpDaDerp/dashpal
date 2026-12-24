# Buzzer sounds

This document explains how the dashcam's sounds are designed and why. For the full table of rhythms, notes, and levels, see
[Sounds](../firmware/xiao_esp32s3_sense/PERIPHERALS.md#sounds) in the peripherals guide.

| Path | Contents |
|---|---|
| `firmware/xiao_esp32s3_sense/main/buzzer_tones.c` | The notes and levels for a passive buzzer |
| `firmware/xiao_esp32s3_sense/main/buzzer_pattern.c` | The rhythms for an active buzzer |
| `tests/test_fw_sound_design.py`, `tests/test_fw_pure.py`, `tests/test_fw_sounds_log.py` | The tests that pin both tables |

## Goal

The driver must hear, understand, and act on each sound, and must not find the sounds so annoying that they turn the dashcam
off. Studies of in-car warnings find that audible alerts are the ones drivers switch off. About half of the 938 vehicles
that IIHS checked had lane-departure warning turned on, and drivers rated the audible alerts more annoying than the haptic
ones. An annoying sound also raises workload (Wiese & Lee 2004). So each sound is only as urgent and as loud as its severity
calls for, and everyday sounds are quiet.

## Rules

1. **Urgency comes from the pulse rate, not the level.** The pulse rate is the strongest and most
   efficient cue to urgency (Edworthy, Loxley & Dennis 1991; Hellier, Edworthy & Dennis 1993). NHTSA's
   crash-warning guidelines say intensity should not be used to tell warning levels apart (2.4.5.1.1).
   Every sound is ranked by the number of pulses heard in its first 5 s:
   advisory < warning < critical, and within a warning and a critical alert every level ≥ the one
   before. No lower-severity sound pulses faster than a critical alert of the same sound set. Patterson (1982) warns that a
   low-priority sound must never have a higher pulse rate than a high-priority one.
2. **Advisories are spaced widely.** Rounded pulses more than about 300 ms apart at a moderate level do
   not sound urgent; closer spacing sounds more and more urgent (Patterson 1982). An advisory plays its
   kind's figure once with 200-250 ms gaps; its warning repeats the figure with 100 ms gaps.
3. **Three steps per kind.** A cautionary stage before the imminent warning is strongly preferred for
   drowsiness alerts (NHTSA 1996, section 5), drivers trust graded alerts more (Lee, Hoffman & Hayes 2004), and
   multistage alerts did better than single-stage ones for drowsy lane departures (Gaspar et al. 2017).
   Each kind of alert has an advisory (once), a warning (repeating, rising in pitch and level every
   4 s), and the shared critical alert, which gets faster every 2 s. When the driver didn't look back after a
   distraction warning, the critical alert steps every 1.5 s (`adapter.critical_step_no_return_s` in
   `dms/config_default.json`).
4. **Pitch rises with severity, within 2-4 kHz.** NHTSA puts fundamentals at 500-3000 Hz with the most
   urgent highest (2.4.5.2). Patterson keeps the main components below 4 kHz, because hearing loss with
   age starts above about 5 kHz and noise-induced loss at 4-6 kHz. A small piezo is loudest at 2-4 kHz,
   so every note is 2.0-4.0 kHz. Drowsiness sits above looking away (Euro NCAP asks sleep warnings to
   sound more urgent than distraction warnings); the camera-aim advisory sits lowest.
5. **Each kind has its own figure.** Sounds with the same pulse rate are confused even when their
   spectra differ (Patterson 1982). Looking away is a rising pair, drowsiness is four high-low pips, phone
   use is a falling triple, and the camera-aim advisory is a slow falling pair. The critical alert is a two-tone
   staccato that turns into chirps.
6. **Soft edges, except for the critical alert.** Onsets and offsets of 20-30 ms keep a sound from
   startling (Patterson 1982); NHTSA gives 1-10 dB/ms (2.4.5.5). Patterson also notes that a fast burst
   at a lower level with longer rise times carries the same urgency in a more acceptable form.
   Non-critical notes fade in and out in 10 ms steps. Notes at full drive don't fade, and the critical alert keeps
   hard edges.
7. **Volume the driver can set, with a floor.** NHTSA asks for a driver-adjustable volume whose minimum
   is still readily perceptible (2.4.7.3, 2.4.7.3.1). `device.buzzer_volume` moves every sound; warnings
   and the critical alert have floors that it can't go below, and the critical alert reaches full drive by
   its third level whatever the volume.

## Where the sounds play

Every alert plays on the dashcam's buzzer, with or without a connected phone. The dashcam sends no alert sound to the phone,
which shows the alerts from their events ([Alert sounds](BLE_PROTOCOL.md#alert-sounds) in the Bluetooth protocol).

A face out of view has no sound of its own. The engine's aim watch plays the camera-aim advisory (`CAMERA_AIM`) when the face
stays out of view while the car moves, or when the camera placement stays bad ([Aim watch](AIM_LIMITS.md#aim-watch)).

## Severity ladder

These are the sounds by kind, which is the default (`device.alert_sounds` is `1`):

| Kind | Advisory (plays once) | Warning (repeats, one level up every 4 s) |
|---|---|---|
| Looking away | Rising pair, 250 ms gap | Rising pair, 100 ms gap, every 1.8 s. The pitches rise from 2.1/2.4 to 2.5/3.0 kHz. |
| Drowsy | Four high-low pips, 200 ms gaps | Four high-low pips, 100 ms gaps, every 1.3 s. The pitches rise from 2.8/2.5 to 3.1/2.8 kHz. |
| Phone use | Falling triple, 250 ms gaps | Falling triple, 100 ms gaps, every 2 s. The pitches rise by 0.4 kHz. |
| Camera aim | Slow falling pair, 2.4 to 2.0 kHz, 200 ms gap | None |

Every kind shares one critical alert, for closed eyes or no response. It starts as a 2.8/3.3 kHz staccato. The pause between
bursts shortens from 500 ms to 300, 150, and 60 ms, and the pips become rising chirps from the third level.

The engine reports looking away only as a warning and drowsiness only as an advisory, and it doesn't report phone use. You
hear the other forms only when you play them as a test.

The tests measure urgency as the number of pulses heard in the first 5 s of a sound held at one level:

| Sound | Pulses in 5 s |
|---|---|
| Advisories: looking away, camera aim | 2 |
| Advisory: phone use | 3 |
| Advisory: drowsy | 4 |
| Warning: looking away | 6 |
| Warning: phone use | 9 |
| Warning: drowsy | 16 |
| Critical, by level | 22, 28, 33, 39 |

With the sounds by tier (`device.alert_sounds` is `0`), the chime has 1 pulse, the warning has 10, and the critical alert has
13, 20, 32, and 50 by level.

## Loudness

A square wave drives the passive buzzer. The PWM duty sets its loudness:

- The fundamental of a square wave of duty D is proportional to sin(πD): 50% is the loudest fundamental.
- A piezo rated at 4 kHz and played at 2 kHz can be about 10 dB louder at 25% duty than at 50%, because the
  2nd harmonic then lands on its resonance (Murata's buzzer FAQ). A duty between 1/6 and 50% may
  therefore be louder than 50%.
- At D ≤ 1/6 the 1st, 2nd and 3rd harmonics all fall as D falls, so a lower duty is quieter on any part.
  Halving the duty there takes about 6 dB off every harmonic.

So a note plays at full drive (50%, 0 dB) or at a duty of 1/6 (−6 dB) and below, down to −30 dB; a level
between 0 and −6 dB is rounded to the nearer of the two. `buzzer_duty_q16()` returns the duties.

A note's level is the gain of its class minus (100 − volume) / 5 dB, and never less than the floor of its class:

| Class | Gain at volume 100 (dB) | Floor (dB) | Sounds |
|---|---|---|---|
| Tick | −14 | None | Pairing tick |
| System | −8 | None | Boot, button, detection ready, calibrated, connected, camera view, pairing open / exit, power on / off |
| Notice | −4 | None | Identify, paired, refused, forget, test mode, test calibrated |
| Advisory | −6 | None | Chime, the advisories by kind, camera aim |
| Warning, levels 1 / 2 / 3 | −4 / −2 / 0 | −12 / −9 / −6 | The warnings by kind and by tier |
| Critical, levels 1 / 2 / 3 / 4 | 0 | −6 / −6 / 0 / 0 | Eyes closed or no response, and the critical alert by tier |

The default volume is 70 (−6 dB). At the default, everyday sounds are 10-20 dB below full drive: pairing
tick −20, boot and the button −14, advisories −12, identify and paired −10. The loudest
non-critical sound is a warning at its third level (after 8 s), at −6 dB. The critical alert plays at
−6 dB for its first two levels and at full drive from its third (about 4.4 s after it starts). Volume 100 plays the
warnings' top levels and the critical alert at full drive, like a plain 50% square wave.

## Limits

- The levels are computed from the drive waveform, not measured. How loud a −6 dB note is next to full
  drive depends on the part: where the 2nd or 3rd harmonic of a note sits on the piezo's resonance,
  a reduced level may sound up to about 10 dB louder than its nominal value. The steps below −6 dB are
  reliable relative to each other.
- At a low duty the tone sounds brighter and buzzier than at 50%.
- The sound pressure at the driver's ear has not been measured against cabin noise. The guidance is
  15-25 dB above the masked threshold (Patterson 1982) or 20-30 dB (NHTSA 2.4.5.4).
- The fades move in 10 ms steps, the alert task's tick.
- An active buzzer (`device.buzzer_type` is `active`) plays every rhythm at its one loudness.

## Sources

- R. D. Patterson, *Guidelines for auditory warning systems on civil aircraft*, CAA Paper 82017, Civil
  Aviation Authority, 1982.
- NHTSA / COMSIS, *Preliminary Human Factors Guidelines for Crash Avoidance Warning Devices*,
  1996 (contract DTNH22-91-C-07004): sections 2.4.5.1-2.4.5.6, 2.4.7.3, 5.
  https://rosap.ntl.bts.gov/view/dot/3183/dot_3183_DS1.pdf
- J. Edworthy, S. Loxley, I. Dennis, "Improving auditory warning design: relationship between warning
  sound parameters and perceived urgency", *Human Factors* 33(2):205-231, 1991.
- E. Hellier, J. Edworthy, I. Dennis, "Improving auditory warning design: quantifying and predicting the
  effects of different warning parameters on perceived urgency", *Human Factors* 35(4):693-706, 1993.
- D. V. Marshall, J. D. Lee, P. A. Austria, "Alerts for in-vehicle information systems: annoyance,
  urgency, and appropriateness", *Human Factors* 49(1):145-157, 2007.
- E. E. Wiese, J. D. Lee, "Auditory alerts for in-vehicle information systems: the effects of temporal
  conflict and sound parameters on driver attitudes and performance", *Ergonomics* 47(9):965-986, 2004.
- J. D. Lee, J. D. Hoffman, E. Hayes, "Collision warning design to mitigate driver distraction", CHI 2004.
- J. G. Gaspar, T. L. Brown, C. W. Schwarz et al., "Evaluating driver drowsiness countermeasures",
  *Traffic Injury Prevention* 18(sup1):S58-S63, 2017.
- IIHS, observations of crash-avoidance system use (lane-departure warning on in about half of 938
  vehicles; audible alerts switched off more than haptic ones).
- IEC 60601-1-8, alarm signals in medical equipment (pulse counts by priority; rise and fall 7.5-100 ms).
- Murata Manufacturing, piezoelectric sounder FAQ (duty versus sound pressure off resonance).
