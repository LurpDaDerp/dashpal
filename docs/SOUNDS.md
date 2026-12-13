# Buzzer sounds

How the dashcam's sounds are designed and why. The full table of rhythms, notes and levels is in
[firmware/xiao_esp32s3_sense/PERIPHERALS.md](../firmware/xiao_esp32s3_sense/PERIPHERALS.md#sounds). The tables are
in `main/buzzer_tones.c` (passive buzzer) and `main/buzzer_pattern.c` (active buzzer). The host tests
`tests/test_fw_sound_design.py`, `tests/test_fw_pure.py` and `tests/test_fw_sounds_log.py` pin them.

## Goal

The sounds must be heard, understood and acted on, and must not be so annoying that the driver turns the
dashcam off. Studies of in-car warnings find that audible alerts are the ones drivers switch off: about
half of 938 vehicles checked by IIHS had lane-departure warning turned on, and drivers rated the audible
alerts more annoying than the haptic ones. An annoying sound also raises workload (Wiese & Lee 2004).
So each sound is only as urgent and as loud as its severity calls for, and everyday sounds are quiet.

## Rules

1. **Urgency comes from the pulse rate, not the level.** The pulse rate is the strongest and most
   efficient cue to urgency (Edworthy, Loxley & Dennis 1991; Hellier, Edworthy & Dennis 1993). NHTSA's
   crash-warning guidelines say intensity should not be used to tell warning levels apart (2.4.5.1.1).
   Every sound is ranked by the number of pulses heard in its first 5 s:
   advisory < warning < critical, and within a warning and a critical alert every level ≥ the one
   before. No lower-severity sound pulses faster than a critical alert. Patterson (1982) warns that a
   low-priority sound must never have a higher pulse rate than a high-priority one.
2. **Advisories are spaced widely.** Rounded pulses more than about 300 ms apart at a moderate level do
   not sound urgent; closer spacing sounds more and more urgent (Patterson 1982). An advisory plays its
   kind's figure once with 200-250 ms gaps; its warning repeats the figure with 100 ms gaps.
3. **Three steps per kind.** A cautionary stage before the imminent warning is strongly preferred for
   drowsiness alerts (NHTSA 1996, section 5), drivers trust graded alerts more (Lee & Hoffman 2004), and
   multistage alerts did better than single-stage ones for drowsy lane departures (Gaspar et al. 2017).
   Each kind of alert has an advisory (once), a warning (repeating, rising in pitch and level every
   4 s) and the shared critical alert (faster every 2 s; every 1.5 s when it starts from a driver who did not look
   back after a distraction warning, the engine's `adapter.critical_step_no_return_s`).
4. **Pitch rises with severity, within 2-4 kHz.** NHTSA puts fundamentals at 500-3000 Hz with the most
   urgent highest (2.4.5.2). Patterson keeps the main components below 4 kHz, because hearing loss with
   age starts above about 5 kHz and noise-induced loss at 4-6 kHz. A small piezo is loudest at 2-4 kHz,
   so every note is 2.0-3.95 kHz. Drowsiness sits above looking away (Euro NCAP asks sleep warnings to
   sound more urgent than distraction warnings); the camera-aim advisory sits lowest.
5. **Each kind has its own figure.** Sounds with the same pulse rate are confused even when their
   spectra differ (Patterson 1982). Looking away is a rising pair, drowsiness four high-low pips, phone
   use a falling triple, the camera-aim advisory a slow falling pair, the critical alert a two-tone staccato that turns
   into chirps.
6. **Soft edges, except for the critical alert.** Onsets and offsets of 20-30 ms keep a sound from
   startling (Patterson 1982); NHTSA gives 1-10 dB/ms (2.4.5.5). Patterson also notes that a fast burst
   at a lower level with longer rise times carries the same urgency in a more acceptable form.
   Non-critical notes fade in and out in 10-ms steps; the critical alert keeps hard edges.
7. **Volume the driver can set, with a floor.** NHTSA asks for a driver-adjustable volume whose minimum
   is still readily perceptible (2.4.7.3, 2.4.7.3.1). `device.buzzer_volume` moves every sound; warnings
   and the critical alert have floors it cannot go below, and the critical alert reaches full drive by
   its third level whatever the volume.

## Where the sounds play

Every engine alert sound and chime plays on the dashcam's buzzer, with or without a connected phone and whatever the
phone's STATE says; no alert sound goes to the phone (docs/BLE_PROTOCOL.md section 5, "Alert sounds"). The phone
shows the alerts from their events. The dashcam has no alert for a face out of view; the engine's aim watch raises the
camera-aim advisory (CAMERA_AIM) when the face stays out of view at speed or the placement stays bad.

## Severity ladder (typed sounds)

| kind | advisory (once) | warning (repeats; level up every 4 s) | critical (level up every 2 s; 1.5 s after a no-return escalation) |
|---|---|---|---|
| looking away | rising pair, 250 ms gap | rising pair, 100 ms gap, every 1.8 s; pitch 2.1 → 2.5 kHz | eyes closed / no response |
| drowsy | four high-low pips, 200 ms gaps | four high-low pips, 100 ms gaps, every 1.3 s; pitch 2.5-2.8 → 2.8-3.1 kHz | two-tone staccato 2.8/3.3 kHz, pause 500 → 300 → 150 → 60 ms, chirps from the third level |
| phone use | falling triple, 250 ms gaps | falling triple, 100 ms gaps, every 2 s; pitch up 400 Hz | |
| camera aim | slow falling pair, 2.4 → 2.0 kHz, 200 ms gap | — | |

Pulses heard in the first 5 s, a sound held at one level (the urgency measure the tests use): advisories 2-4
(looking away 2, phone use 3, drowsy 4); warnings 6 (looking away), 9 (phone use), 16 (drowsy);
the critical alert 22 / 28 / 33 / 39 by level. With tier sounds (`device.alert_sounds 0`): chime 1, warning 10,
critical 13 / 20 / 32 / 50.

## Loudness

The only sounder is a piezo on a GPIO, driven by a square wave. Its loudness is set by the PWM duty:

* The fundamental of a square wave of duty D is proportional to sin(πD): 50 % is the loudest fundamental.
* A piezo rated at 4 kHz played at 2 kHz can be about 10 dB louder at 25 % duty than at 50 %, because the
  2nd harmonic then lands on its resonance (Murata's buzzer FAQ). A duty between 1/6 and 50 % may
  therefore be louder than 50 %.
* At D ≤ 1/6 the 1st, 2nd and 3rd harmonics all fall as D falls, so a lower duty is quieter on any part.
  Halving the duty there takes about 6 dB off every harmonic.

So a note plays at full drive (50 %, 0 dB) or at a duty of 1/6 (−6 dB) and below, down to −30 dB; a level
between 0 and −6 dB is rounded to the nearer of the two. `buzzer_duty_q16` holds the duties.

A note's level is its sound's class gain + −(100 − volume) / 5 dB, raised to its floor:

| class | gain at volume 100 | floor | sounds |
|---|---|---|---|
| tick | −14 | none | pairing tick |
| system | −8 | none | boot, button, detection ready, calibrated, connected, camera view, pairing open / exit, power on / off |
| notice | −4 | none | identify, paired, refused, forget, test mode, test calibrated |
| advisory | −6 | none | chime, the typed advisories, camera aim |
| warning, levels 1 / 2 / 3 | −4 / −2 / 0 | −12 / −9 / −6 | the warnings of each kind and tier 2 |
| critical, levels 1 / 2 / 3 / 4 | 0 | −6 / −6 / 0 / 0 | eyes closed / no response, tier 3 |

The default volume is 70 (−6 dB). At the default, everyday sounds are 10-20 dB below full drive: pairing
tick −20, boot and the button −14, advisories −12, identify and paired −10. The loudest
non-critical sound is a warning at its third level (after 8 s), at −6 dB. The critical alert plays at
−6 dB for its first two levels and at full drive from its third (about 4.4 s in). Volume 100 plays the
warnings' top levels and the critical alert at full drive, like a plain 50 % square wave.

## Limits

* The levels are computed from the drive waveform, not measured. How loud a −6 dB note is next to full
  drive depends on the part: where the 2nd or 3rd harmonic of a note sits on the piezo's resonance,
  a reduced level may sound up to about 10 dB louder than its nominal value. The steps below −6 dB are
  reliable relative to each other.
* At a low duty the tone sounds brighter and buzzier than at 50 %.
* The sound pressure at the driver's ear has not been measured against cabin noise. The guidance is
  15-25 dB above the masked threshold (Patterson 1982) or 20-30 dB (NHTSA 2.4.5.4).
* The fades are a 10-ms staircase (the alerts task's tick), not a smooth ramp.
* An active buzzer (`device.buzzer_type active`) plays every rhythm at its one loudness.

## Sources

* R. D. Patterson, *Guidelines for auditory warning systems on civil aircraft*, CAA Paper 82017, Civil
  Aviation Authority, 1982.
* NHTSA / COMSIS, *Preliminary Human Factors Guidelines for Crash Avoidance Warning Devices*,
  1996 (contract DTNH22-91-C-07004): sections 2.4.5.1-2.4.5.6, 2.4.7.3, 5.
  https://rosap.ntl.bts.gov/view/dot/3183/dot_3183_DS1.pdf
* J. Edworthy, S. Loxley, I. Dennis, "Improving auditory warning design: relationship between warning
  sound parameters and perceived urgency", *Human Factors* 33(2):205-231, 1991.
* E. Hellier, J. Edworthy, I. Dennis, "Improving auditory warning design: quantifying and predicting the
  effects of different warning parameters on perceived urgency", *Human Factors* 35(4):693-706, 1993.
* D. V. Marshall, J. D. Lee, P. A. Austria, "Alerts for in-vehicle information systems: annoyance,
  urgency, and appropriateness", *Human Factors* 49(1):145-157, 2007.
* E. E. Wiese, J. D. Lee, "Auditory alerts for in-vehicle information systems: the effects of temporal
  conflict and sound parameters on driver attitudes and performance", *Ergonomics* 47(9):965-986, 2004.
* J. D. Lee, J. D. Hoffman, E. Hayes, "Collision warning design to mitigate driver distraction", CHI 2004.
* J. G. Gaspar, T. L. Brown, C. W. Schwarz et al., "Evaluating driver drowsiness countermeasures",
  *Traffic Injury Prevention* 18(sup1):S58-S63, 2017.
* IIHS, observations of crash-avoidance system use (lane-departure warning on in about half of 938
  vehicles; audible alerts switched off more than haptic ones).
* IEC 60601-1-8, alarm signals in medical equipment (pulse counts by priority; rise and fall 7.5-100 ms).
* Murata Manufacturing, piezoelectric sounder FAQ (duty versus sound pressure off resonance).
