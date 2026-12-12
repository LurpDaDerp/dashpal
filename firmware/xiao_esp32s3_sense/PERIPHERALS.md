# Hardware — XIAO ESP32-S3 + passive buzzer (DashPal 4.0)

In DashPal 4.0 the XIAO ESP32-S3 has no camera: the camera and the vision models are on the Grove Vision AI V2, linked over UART1 (`docs/rewrite/ARCHITECTURE.md` sections 1, 6 and 10). The XIAO drives one passive buzzer on header pin D0 (a piezo element, or a magnetic buzzer behind a transistor: [wiring](#passive-buzzer-wiring)); a KY-012 active buzzer module works too ([below](#ky-012-active-buzzer)). Every tone lies in 2.0-4.0 kHz (ARCHITECTURE section 9); the sound design and its sources are in [docs/SOUNDS.md](../../docs/SOUNDS.md). Build and flash: [README](README.md#build-release-and-flash).

| Resource | Use |
|---|---|
| UART1 (D6 / D7) and D3 | The link to the Grove Vision AI V2 (dp_link v1, 921600 baud) and its reset line (an input except for a reset pulse; never held low) |
| ESP32-S3 + 8 MB PSRAM | The driver-monitoring engine (its state in PSRAM) and the Bluetooth link |
| 8 MB flash | Firmware, settings and trip logs (no models partition in 4.0) |
| **Passive buzzer, D0 / GPIO1** | Audible alerts: one sound per kind of alert (or per tier), each with its own rhythm, pitch and contour, plus boot / detection-ready / button / power / Bluetooth (identify, paired, connected, camera view) sounds. A KY-012 active buzzer instead: `device.buzzer_type active`, the same rhythms at its one fixed tone |
| **Status LED, D2 / GPIO3** | An LED and its series resistor (about 330 Ω-1 kΩ) to GND, dimmed by PWM (LEDC low-speed timer 2 / channel 2, 5 kHz, 10-bit): slow medium blink while starting, solid dim while monitoring, bright fast blink during an alert, a dim-bright fade while pairing is open, four bright blinks when a phone pairs or connects (PROD_SPEC section 7). The vision board's PB8 shares the net |
| GPIO21 user LED, active low | Mirrors the status LED on / off |
| **Button, D1 / GPIO2** (and the GPIO0 BOOT button, the same) | A push button to GND (internal pull-up): double press (2-4 presses) opens the Bluetooth pairing window; five or more presses turn on test mode until the dashcam is turned off (monitoring whatever the drive, the phone and the pairing window say, a sweep at every calibration); a single press while the window is open closes it (the exit sound), otherwise it does nothing; hold 3 s darkens the LED and plays the power-off sound, and letting go then turns off (refused while a phone reports the car moving); hold 10 s forgets every phone and opens the window; any press while off turns it on (deep-sleep ext1 wake). The vision board's PB11 shares the net and stays an input |
| Native USB-C | Power, flashing, settings, live JSON and file downloads |
| Chip temperature sensor | Thermal protection only, not behavior inference |

## Buzzer

The firmware built from source (README "Build, release and flash") is one firmware for both buzzer types. The
setting `device.buzzer_type` (`passive` / `active`, or 1 / 0) says which buzzer is wired:

* `passive` (the default): a passive buzzer has no oscillator of its own, so a steady level on its
  pin only clicks. The firmware drives the pin with a square wave from the LEDC peripheral at each
  note's frequency, 2.0–4.0 kHz (low-speed timer 1 / channel 1, 10-bit). The duty sets the loudness
  ([volume](#volume)). Every sound gets its own pitch and contour on top of its rhythm ([tones](#tones)).
* `active`: an active buzzer such as the KY-012 sounds its own fixed tone (~2.3 kHz) while its pin
  is high, so the firmware switches the pin on and off with the [rhythms](#sounds) (the tones'
  timing). An active buzzer has one loudness: `device.buzzer_volume` does not change it.

Telling the two apart: an active buzzer beeps on its own when connected straight to 3V3 and GND; a
passive one only clicks. Many passive buzzers have no sealed sticker and their coil measures
16–42 Ω.

| buzzer wired | `device.buzzer_type` | `buzzer_drive` | result |
|---|---|---|---|
| passive | `passive` (default) | `tones` | the tones below |
| KY-012 active | `active` | `on-off` | the rhythms below, one fixed tone |
| KY-012 active | left at the default | `tones` | still audible: the square wave switches the active buzzer's own oscillator on and off, so it beeps with a rougher sound |
| passive | `active` | `on-off` | silent apart from a click at each edge |

Switch with `python tools/dms_device.py set device.buzzer_type active`, then `reboot`.
`python tools/dms_device.py stats` reports `"buzzer_drive"` (`tones`, `on-off`, or `none` with no
buzzer pin) and `"buzzer_fw":"passive"`. Either way the pin runs at the ESP32-S3's strongest drive
(~40 mA). Run `beep` after changing the buzzer or the setting: the reply names `buzzer_drive`.

**The release image** (`firmware/release/`, written by `tools/release_firmware.py`; `flash.sh` / `flash.bat` and the browser installer) is one image for both buzzer types; `device.buzzer_type` picks the type at run time.

### Passive buzzer wiring

The ESP32-S3's GPIOs are 3.3 V only. Each pin can source about 40 mA at its strongest drive setting
(IOH at VOH ≥ 2.64 V) and sink 28 mA (IOL at 0.495 V). The firmware uses the strongest drive for
both buzzer types; the series and base resistors below keep the pin's current far below it. The
XIAO's `3V3` pin comes from the on-board regulator and `5V` is the USB supply (VBUS).

**Piezo element** (a bare disc, or a "passive piezo buzzer" with two leads; capacitive, no coil):
drive it directly.

```
D0 (GPIO1) ──[ 100–220 Ω ]──┬── piezo (+)
                            │
GND ────────────────────────┴── piezo (−)
```

The series resistor limits the current spikes that charge and discharge the piezo's capacitance
(about 10–30 nF). Average current is under 1 mA. Piezo elements are loudest at 2–4 kHz, where the
alert tones sit.

**Magnetic passive buzzer** (a small round buzzer with a coil, 16–42 Ω, typically "3–5 V passive",
resonance about 2.3–2.7 kHz) or a **KY-006**-style module: it draws 30–100 mA, more than a GPIO
should source. Switch it with a small NPN transistor:

```
                 3V3 (or 5V: louder) ──┬──────────┐
                                       │          │
                               buzzer (+)    1N4148 (cathode to +)
                               buzzer (−)         │
                                       ├──────────┘
                                       │
D0 (GPIO1) ──[ 1 kΩ ]──┬──── base   collector
                       │      NPN: 2N2222 / S8050 / BC337 / MMBT3904
                  [ 10 kΩ ]   emitter
                       │          │
GND ───────────────────┴──────────┘
```

* 1 kΩ base resistor: (3.3 − 0.7) V / 1 kΩ ≈ 2.6 mA from the pin, enough to saturate the transistor
  for up to about 100 mA.
* 10 kΩ base pull-down keeps the transistor off while the pin floats during reset and boot. A
  passive buzzer cannot sound from a steady level anyway, so it never chirps at power-up.
* Flyback diode across the coil (1N4148 or 1N5819, cathode to `+`) absorbs the coil's turn-off spike.
* From `5V`, a 16 Ω coil can draw about 280 mA. Add 22–47 Ω in series with the buzzer, or stay on `3V3`.
* With this NPN wiring the pin is active high: leave `device.buzzer_active_low` false. A module with
  a PNP transistor that sounds while its pin is LOW needs `device.buzzer_active_low true` (the PWM
  output is then inverted, and silence holds the pin HIGH).

For sleep, the PWM is stopped and the pin
is held at its "off" level.

### KY-012 active buzzer

| KY-012 pin | XIAO ESP32S3 pin |
|---|---|
| `S` (signal) | **D0** (GPIO1) |
| middle (`+`) | not connected (unused on a standard KY-012; if yours needs it, **3V3**) |
| `-` | **GND** |

Then `python tools/dms_device.py set device.buzzer_type active` and `reboot`. The KY-012's buzzer is
fed from its `S` pin, so the firmware switches that pin fully on or off at the strongest drive
(~40 mA; the buzzer draws ~20–30 mA at 3.3 V). No transistor or resistor is needed. Never connect
`S` or the middle pin to 5 V: the XIAO's GPIOs are 3.3 V only.

**Buzzer on all the time, quiet during alerts?** That is a low-trigger buzzer board (sold under the
same name, usually with a transistor): `set device.buzzer_active_low true`, reboot. Such a board may
sound for the ~1 s between reset and firmware start, before the pin is configured.

### Pin and wiring check

**Check the wiring** after flashing: `python tools/dms_device.py beep` (or type `beep` in a serial
terminal) plays the sounds in turn, even in shadow mode or muted: with typed sounds the passive
tones boot, looking away, drowsy, eyes closed (4 levels), no face, unsafe behaviour, detection
ready and button (~19 s), or on an active buzzer looking away, drowsy, no face, unsafe behaviour
and detection ready (~12 s); with tier sounds tier 1, 2 and 3 (~5 s). The reply names the pin in
use and `buzzer_drive`. To hear one sound at a time, use [`sound`](#volume).

**Buzzer pin:** D0 (GPIO1) only. D1 is the button, D2 the status LED, and every other header pin
carries the link to the vision board, its reset line, I2C or SPI, so the firmware refuses them.
`python tools/dms_device.py set device.buzzer_gpio -1` disables the buzzer.

## Sounds

Every sound has an on/off rhythm, the same for both buzzer types: an active buzzer plays it at its
one fixed tone, so alerts differ by rhythm alone; the passive buzzer adds pitch ([tones](#tones)) and
a loudness per sound ([volume](#volume)). Why each sound is what it is: [docs/SOUNDS.md](../../docs/SOUNDS.md).
Every engine alert sound and chime plays on the buzzer, with or without a connected phone; no alert sound goes to the
phone.

The pulse rate carries the urgency. An advisory plays its figure once with wide gaps; a warning repeats it
and rises in pitch and level every 4 s; a critical alert pulses fastest and speeds up every 2 s. No sound of
a lower severity pulses faster than a critical alert.

**One rhythm per kind of alert** (`device.alert_sounds` 1, the default for development;
`main/alert_sounds.c` maps the engine's events to them, `main/buzzer_pattern.c` holds the rhythms).
The engine still decides when an alert sounds and how urgent it is; the rhythm says what it is about:

| alert | rhythm (on / off) | events |
|---|---|---|
| looking away (distraction) | warning: double pip 100 / 100 / 100 ms, 1.5 s between sets; advisory: 100 / 250 / 100 ms, once | LONG_GLANCE, VATS warning until the eyes are back on the road (at most 10 s) |
| drowsy | warning: four pips 4 × (80 on / 100 off), 680 ms between sets (every 1.3 s); advisory: 4 × 90 ms, 200 ms apart, once | FATIGUE_DROWSY / FATIGUE_SEVERE |
| eyes closed / no response (most urgent) | staccato 4 × (70 on / 60 off), the pause shrinking 500 → 300 → 150 → 60 ms every 2 s | MICROSLEEP, SLEEP, UNRESPONSIVE (no response to a warning), until the eyes are open and on the road |
| no face (driver not visible) | two beeps: 200 / 200 / 200 ms, 4.4 s between sets (one set every 5 s), the same in both sound modes | FACE_LOST: while the face has been out of view for 4 s and a live phone reports the car moving, for as long as both last (no time cap); on the buzzer while that phone is live, never with no live phone |
| unsafe behaviour (phone use) | warning: triple pip 3 × (100 / 100 ms), 1.5 s between sets; advisory: 3 × 100 ms, 250 ms apart, once | PHONE_PATTERN, PHONE_HANDHELD |
| detection ready | pip-pip-beeeep: 80 / 80 / 80 / 80 / 400 ms, once | CALIBRATED: the initial calibration is done and detection starts; only with `alerts.calib_done_beep` (off by default) |
| boot | one short blip (60 ms) | monitoring started |
| button | two clicks | a button press registered |
| identify (Bluetooth) | 4 sets of 4 quick pips (60 on / 40 off), 500 ms between sets, ~3 s | a paired phone asks the board to show itself (the app's test; also when muted) |
| paired (Bluetooth) | 150 / 80 / 150 / 80 / 300 ms, once | a phone has just paired: every new pairing is heard (also when muted) |
| connected (Bluetooth) | 70 / 50 / 120 ms, once | a paired phone connected |
| camera view (Bluetooth) | 80 / 120 / 80 ms, once | a paired phone opened the camera view to re-aim it (also when muted) |
| pairing open | 4 × 80 ms, 60 ms apart, once | a double press opened the pairing window |
| pairing tick | 20 / 30 / 20 ms, every 3 s | the pairing window is open (button, console or the app's "Add another phone"; not the power-on window with no phone; skipped while anything else plays) |
| pairing exit | 160 / 60 / 60 ms, once | a single press closed the pairing window |
| power on / power off | 100 / 30 / 100 / 30 / 200 ms; 120 / 40 / 120 / 40 / 300 ms, once | a press woke the dashcam / the dashcam turns off |
| refused | 3 × 60 ms, 40 ms apart, once | not now (the car is moving) |
| forget | 3 × 60 ms, 40 ms apart, then a 500 ms falling glide | every phone forgotten |
| test mode | 5 × 60 ms, 60 ms apart, once | five presses turned test mode on (also when muted) |
| test calibrated | one 500 ms rising sweep, once | test mode: a calibration finished (every CALIBRATED, whatever `alerts.calib_done_beep` says) |

**One rhythm per tier** (`device.alert_sounds` 0: `python tools/dms_device.py set device.alert_sounds 0`, then `reboot`):

| sound | rhythm | when |
|---|---|---|
| tier 1 advisory | one 150 ms beep | advisory events (once) |
| tier 2 warning | double beep every 1 s, louder every 4 s | distraction / fatigue warning, until it clears |
| tier 3 critical | fast beeping: 2.5 → 4 → 6 → 10 beeps/s, one step every 2 s | microsleep, sleep, unresponsive driver, until eyes open and on the road |
| calibrated | one 400 ms beep | road-centre calibration done; only with `alerts.calib_done_beep` (off by default) |
| boot, button, no face, Bluetooth, button-sequence sounds | as above | as above |

### Tones

Defined in `main/buzzer_tones.c` and tested on the host by `tests/test_fw_pure.py` and
`tests/test_fw_sound_design.py`. Where the active buzzer has a rhythm, the tones keep its on/off timing
exactly and add pitch; every sound uses at least two pitches:

| sound | notes (Hz / ms) | escalation |
|---|---|---|
| looking away | 2100 / 100, rest 100, 2432 / 100, rest 1500 (a rising pair); advisory: the same pair, rest 250 | 2321/2708 after 4 s, 2542/2984 after 8 s |
| drowsy | (2800 / 80, rest 100, 2500 / 80, rest 100) × 2, the last rest 680 (high-low pips); advisory: 2800, 2500, 2800, 2500 / 90 each, rests 200 | 2950/2650 after 4 s, 3100/2800 after 8 s |
| eyes closed / no response | 2800/3300 two-tone staccato, 70 / 60, pause 500 | every 2 s: 2900/3400 with pause 300; chirps 2700→3700 with pause 150; chirps 2800→3900 with pause 60 |
| no face | 2378 / 200, rest 200, 2000 / 200, rest 4400 (a soft falling pair every 5 s) | none |
| unsafe behaviour (phone) | 2900, 2500, 2100 / 100 each, rests 100, rest 1500 ("no-no-no"); advisory: the same notes, rests 250 | 3100/2700/2300 after 4 s, 3300/2900/2500 after 8 s |
| detection ready | 2093 / 80, rest 80, 2637 / 80, rest 80, 3136 / 400 (a rising major chord) | |
| boot | 2093 / 30, 3136 / 30 (one short rising blip) | |
| button | 2000 / 40, rest 80, 2571 / 40 | |
| identify | (2093, 2637, 3136, 3951 / 60 each, rests 40) four times, 500 ms between sets | |
| paired | 2349 / 150, rest 80, 2960 / 150, rest 80, 3520 / 300 (a rising triad) | |
| connected | 2637 / 70, rest 50, 3520 / 120 | |
| camera view | 2637 / 80, rest 120, 3136 / 80 | |
| pairing open | 2637, 3136, 2637, 3136 / 80 each, rests 60 | |
| pairing tick | 3520 / 20, rest 30, 3951 / 20 | |
| pairing exit | 3136→2794 / 160, rest 60, 2349 / 60 | |
| power on | 2093 / 100, rest 30, 2637 / 100, rest 30, 3136 / 200 | |
| power off | 3136 / 120, rest 40, 2637 / 120, rest 40, 2093 / 300 (620 ms) | |
| refused | 2245, 2122, 2000 / 60 each, rests 40 | |
| forget | 3520 / 60 three times, rests 40, rest 200, 3000→2000 / 500 | |
| test mode | 2093, 2349, 2637, 3136, 3520 / 60 each, rests 60 (climbing) | |
| test calibrated | 2000→4000 / 500 (one sweep, low to high) | |
| tier 1 / 2 / 3 (`alert_sounds 0`) | chime 2637 / 70, 2093 / 80 (a falling "ding-dong"); warning 2400 / 150, rest 100, 2900 / 150, rest 600; critical 2800/3300 / 200, rests 200 | critical every 2 s: 2900/3400 (150 / 100), 3000/3500 (100 / 60), 3100/3600 (70 / 30) |
| calibrated (tiers) | 2093 / 200, 3136 / 200 | |
| `beep` | typed: boot, looking away, drowsy, eyes closed through all four levels, no face, unsafe behaviour, detection ready, button, each warning also at its top level (~19 s); tiers: tier 1, 2 and 3 (~4.7 s) | |

A warning's level is read at the start of each set, so a set is never cut off part-way.

### Volume

The passive buzzer's loudness is set by the PWM duty. A 50 % square wave is the full drive. Duties of 1/6
and below are quieter (the fundamental is sin(π·duty) of the 50 % wave's); duties between 1/6 and 50 % are
never used, because on a piezo whose resonance sits at a note's 2nd harmonic they can be louder than 50 %.
So a note is at 0 dB (full drive) or at −6 dB and below, down to −30 dB.

Each note's level is set by:

* its sound's class (dB at volume 100): pairing tick −14; boot, button, detection ready, calibrated, connected,
  camera view, pairing open / exit, power on / off −8; identify, paired, refused, forget, test mode, test calibrated −4; advisories and no
  face −6; warnings −4 / −2 / 0 by level (4 / 8 s); critical alerts 0;
* the volume `device.buzzer_volume` (0–100, default 70): −(100 − volume) / 5 dB, so 70 is −6 dB and 0 is −20 dB;
* a floor for alerts: warnings never below −12 / −9 / −6 dB by level; critical alerts never below −6 dB
  (levels 1–2) and always at full drive from the third level (after about 4.4 s).

| sound | volume 0 | default (70) | volume 100 |
|---|---|---|---|
| pairing tick | −30 | −20 | −14 |
| boot, button, system sounds | −28 | −14 | −8 |
| advisories, no face | −26 | −12 | −6 |
| identify, paired, refused, forget, test mode, test calibrated | −24 | −10 | −6 |
| warning (level 1 / 2 / 3) | −12 / −9 / −6 | −10 / −8 / −6 | −6 / 0 / 0 |
| critical (level 1 / 2 / 3–4) | −6 / −6 / 0 | −6 / −6 / 0 | 0 / 0 / 0 |

A non-critical note at −6 dB or below starts and ends a step quieter (−12 then −5 dB over 20 ms when it is 80 ms
or longer, −8 dB for 10 ms when shorter), so it does not click on; critical alerts keep hard edges. Mute silences
the buzzer; the volume never does.

The console command `sound` (typed in a serial terminal; one JSON reply) auditions the sounds:

| command | reply |
|---|---|
| `sound` or `sound list` | every sound: its name, levels, length, whether it repeats, and its level in dB at the volume |
| `sound <name> [level]` | plays one pass of a sound (for example `sound drowsy_critical 3`) at the volume, also when muted; refused while an alert or another sound plays |
| `sound volume [0-100]` | shows or sets the volume for this session; `device.buzzer_volume` sets it at boot |

## Not used

No GPS, IMU, external LED, IR light, microSD card or other addon is supported. The built-in
microphone is unused. The camera uses its own control bus and clock; no header pin other than the
buzzer's is configured.

The camera cannot measure vehicle speed or determine whether the car is parked. Monitoring
stays active while powered and, without a phone speed, uses the conservative 3.5-second default
look-away budget. No automatic parked sleep, motion wake or turn-based adjustment is applied, and
the night multiplier needs the local time from a linked phone. Use `sleep` over USB explicitly;
press the button, BOOT or RESET to resume. Use the button while parked. During sleep the buzzer pin is held off
(a passive buzzer's PWM stopped first).

## Power and heat

The board draws USB power at full load the whole time it is powered, parked included: both cores
at 240 MHz with no power management, the camera capturing continuously, the face detector on every
frame while no face is in view, and (unless `device.ble` is 0) Bluetooth advertising every 152.5 ms with no phone connected
(every 20 ms for 30 s after boot or a disconnect and while the pairing window is open). A 12 V socket
that stays live with the ignition off therefore drains the car battery until the board is unplugged
or sent `sleep`; the current draw has not been measured yet.

The on-chip temperature sensor is the only thermal input. Seeed rates the XIAO ESP32S3 Sense to
65 °C; the firmware pauses inference at 80 °C chip temperature and resumes below 70 °C
(`device.overheat_c` / `overheat_clear_c`). The chip runs above the cabin temperature, and a board
in direct sun takes on more heat. During the pause the camera, Bluetooth and the flash writer keep
running, so the chip keeps heating itself. Mount the board out of direct sun.

Alerts sound on the buzzer, show on the built-in LED and are recorded in USB event lines and flash
logs. `mute` / `shadow_mode` silence the buzzer and the LED alert indication while every alert is
still computed and logged. Adequate visible light is required; dark or occluded faces are reported
as limited/lost monitoring. Model and frame-rate limitations are unchanged.
