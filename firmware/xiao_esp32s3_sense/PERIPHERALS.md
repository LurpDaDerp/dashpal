# Hardware — XIAO ESP32-S3 + passive buzzer (DashPal 4.0)

In DashPal 4.0 the XIAO ESP32-S3 has no camera: the camera and the vision models are on the Grove Vision AI V2, linked over UART1 (`docs/rewrite/ARCHITECTURE.md` sections 1, 6 and 10). The XIAO drives one passive buzzer on header pin D0 (a piezo element, or a magnetic buzzer behind a transistor: [wiring](#passive-buzzer-wiring)); a KY-012 active buzzer module works too ([below](#ky-012-active-buzzer)). Every tone in firmware 4.0 lies in 2.0-4.0 kHz (ARCHITECTURE section 9); where a figure below names another frequency it describes firmware 3.6. Build and flash: [README](README.md#build-release-and-flash).

| Resource | Use |
|---|---|
| UART1 (D6 / D7) and D3 | The link to the Grove Vision AI V2 (dp_link v1, 921600 baud) and its reset line (an input except for a reset pulse; never held low) |
| ESP32-S3 + 8 MB PSRAM | The driver-monitoring engine (its state in PSRAM) and the Bluetooth link |
| 8 MB flash | Firmware, settings and trip logs (no models partition in 4.0) |
| **Passive buzzer, D0 / GPIO1** | Audible alerts: one sound per kind of alert (or per tier), each with its own rhythm, pitch and contour, plus boot / detection-ready / button / power / Bluetooth (identify, paired, connected, camera view) sounds. A KY-012 active buzzer instead: `device.buzzer_type active`, the same rhythms at its one fixed tone |
| **Status LED, D2 / GPIO3** | An LED and its series resistor (about 330 Ω-1 kΩ) to GND, dimmed by PWM (LEDC low-speed timer 2 / channel 2, 5 kHz, 10-bit): slow medium blink while starting, solid dim while monitoring, bright fast blink during an alert, a dim-bright fade while pairing is open, four bright blinks when a phone pairs or connects (PROD_SPEC section 7). The vision board's PB8 shares the net |
| GPIO21 user LED, active low | Mirrors the status LED on / off |
| **Button, D1 / GPIO2** (and the GPIO0 BOOT button, the same) | A push button to GND (internal pull-up): double press opens the Bluetooth pairing window; a single press while the window is open closes it (the exit sound), otherwise it does nothing; hold 3 s darkens the LED and plays the power-off sound, and letting go then turns off (refused while a phone reports the car moving); hold 10 s forgets every phone and opens the window; any press while off turns it on (deep-sleep ext1 wake). The vision board's PB11 shares the net and stays an input |
| Native USB-C | Power, flashing, settings, live JSON and file downloads |
| Chip temperature sensor | Thermal protection only, not behavior inference |

## Buzzer

The firmware built from source (README "Build, release and flash") is one firmware for both buzzer types. The
setting `device.buzzer_type` (`passive` / `active`, or 1 / 0) says which buzzer is wired:

* `passive` (the default): a passive buzzer has no oscillator of its own, so a steady level on its
  pin only clicks. The firmware drives the pin with a 50 % square wave from the LEDC peripheral at
  each note's frequency, 800–4200 Hz (low-speed timer 1 / channel 1, 10-bit; the camera's XCLK
  config names timer 0 / channel 0). Every sound gets its own pitch and contour on top of its
  rhythm ([tones](#tones)).
* `active`: an active buzzer such as the KY-012 sounds its own fixed tone (~2.3 kHz) while its pin
  is high, so the firmware switches the pin on and off with the [rhythms](#sounds) (the tones'
  timing).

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
ready and button (~21 s), or on an active buzzer looking away, drowsy, no face, unsafe behaviour
and detection ready (~13 s); with tier sounds tier 1, 2 and 3 (~5 s). The reply names the pin in
use and `buzzer_drive`.

**Buzzer pin:** D0 (GPIO1) only. D1 is the button, D2 the status LED, and every other header pin
carries the link to the vision board, its reset line, I2C or SPI, so the firmware refuses them.
`python tools/dms_device.py set device.buzzer_gpio -1` disables the buzzer.

## Sounds

Every sound has an on/off rhythm, the same for both buzzer types: an active buzzer plays it at its
one fixed tone, so alerts differ by rhythm alone; the passive buzzer adds pitch ([tones](#tones)).

**One rhythm per kind of alert** (`device.alert_sounds` 1, the default for development;
`main/alert_sounds.c` maps the engine's events to them, `main/buzzer_pattern.c` holds the rhythms).
The engine still decides when an alert sounds and how urgent it is; the rhythm says what it is about:

| alert | rhythm (on / off) | events | why |
|---|---|---|---|
| looking away (distraction) | double pip: 100 / 100 / 100 ms, 1.5 s between sets | LONG_GLANCE, VATS warning until the eyes are back on the road (at most 10 s) | short and crisp, a tap on the shoulder, not an alarm |
| drowsy | staccato: 4 × (70 on / 60 off), 500 ms between sets | FATIGUE_DROWSY / FATIGUE_SEVERE warning | rapid and jarring, cuts through drowsiness |
| eyes closed / no response (most urgent) | the drowsy staccato, its pause shrinking 500 → 300 → 150 → 60 ms every 2 s | MICROSLEEP, SLEEP, UNRESPONSIVE (no response to a warning), until the eyes are open and on the road | the same family as drowsy, escalating |
| no face (driver not visible) | two beeps: 200 / 200 / 200 ms, 4.4 s between sets (one set every 5 s), the same in both sound modes | FACE_LOST: while the face has been out of view for 4 s and a live phone reports the car moving, for as long as both last (no time cap); here only when that phone cannot play it, never with no live phone | soft and spaced out, because it can last minutes |
| unsafe behaviour (phone use) | triple pip: 3 × (100 / 100 ms), 1.5 s between sets | PHONE_PATTERN, PHONE_HANDHELD advisory (one set) | added: a prompt like distraction, told apart by its third pip |
| detection ready | pip-pip-beeeep: 80 / 80 / 80 / 80 / 400 ms, once | CALIBRATED: the initial calibration is done and detection starts; only with `alerts.calib_done_beep` (off by default) | added (development) |
| boot | one short blip (60 ms) | monitoring started | |
| button | two clicks | BOOT press registered (tag / recalibrate) | |
| identify (Bluetooth) | 4 sets of 4 quick pips (60 on / 40 off), 500 ms between sets, ~3 s | a paired phone asks the board to show itself (the app's test; also when muted) | |
| paired (Bluetooth) | 150 / 80 / 150 / 80 / 300 ms, once | a phone has just paired: every new pairing is heard (also when muted) | |
| camera view (Bluetooth) | 80 / 120 / 80 ms, once | a paired phone opened the camera view to re-aim it (also when muted) | |
| pairing tick | 20 / 30 / 20 ms (3520 then 3951 Hz), every 3 s | the pairing window is open (button, console or the app's "Add another phone"; not the power-on window with no phone; skipped while anything else plays) | |
| pairing exit | a falling 160 ms glide, 60 ms rest, 60 ms low tone | a single press closed the pairing window | |

**One rhythm per tier** (`device.alert_sounds` 0: `python tools/dms_device.py set device.alert_sounds 0`, then `reboot`):

| sound | rhythm | when |
|---|---|---|
| tier 1 advisory | one 150 ms beep | advisory events (once) |
| tier 2 warning | double beep every 1 s | distraction / fatigue warning, until it clears |
| tier 3 critical | fast beeping: 2.5 → 4 → 6 → 10 beeps/s, one step every 2 s | microsleep, sleep, unresponsive driver, until eyes open and on the road |
| calibrated | one 400 ms beep | road-centre calibration done; only with `alerts.calib_done_beep` (off by default) |
| boot | one short blip | monitoring started |
| button | two clicks | BOOT press registered (tag / recalibrate) |
| no face | as above: two beeps every 5 s | the no-face alert, as in the typed sounds |
| identify, paired, camera view, pairing tick and exit | as above | Bluetooth setup, every new pairing, a re-aim, the pairing window |

### Tones

Defined in `main/buzzer_tones.c` and tested on the host by `tests/test_fw_pure.py`. Where the
active buzzer has a rhythm, the tones keep its on/off timing exactly and add pitch; every sound
uses at least two pitches (two back to back sound as one beep on an active buzzer):

| sound | notes (Hz, ms) | escalation |
|---|---|---|
| looking away | 1900 / 100, rest 100, 2200 / 100, rest 1500 (rising pair) | 2100/2450 after 4 s, 2300/2700 after 8 s |
| drowsy | (3000 / 70, rest 60, 2700 / 70, rest 60) × 2, the last rest 500: a jittery hi-lo staccato | 3150/2800 after 4 s, 3300/2900 after 8 s |
| eyes closed / no response | the staccato as a wide two-tone siren 2800/3300, pause 500 | every 2 s: 2900/3400 with pause 300; rising chirps 2600→3600 with pause 150; chirps 2800→3900 with pause 60 |
| no face | A6 1760 / 200, rest 200, F#6 1480 / 200, rest 4400 (a soft falling pair every 5 s, below the urgent band; the same in both sound modes) | none |
| unsafe behaviour (phone) | 2900, 2500, 2100 / 100 each, rests 100, rest 1500 ("no-no-no") | 3100/2700/2300 after 4 s, 3300/2900/2500 after 8 s |
| detection ready | C7 2093 / 80, rest 80, E7 2637 / 80, rest 80, G7 3136 / 400 (major chord upwards) | |
| boot | C7 2093 / 30, G7 3136 / 30 (one short rising blip) | |
| identify | (C7 2093, E7 2637, G7 3136, B7 3951 / 60 each, rests 40) four times, 500 ms between sets | |
| paired | D7 2349 / 150, rest 80, F#7 2960 / 150, rest 80, A7 3520 / 300 (a rising triad) | |
| camera view | E7 2637 / 80, rest 120, G7 3136 / 80 (two rising pips) | |
| button | 1400 / 40, rest 80, 1800 / 40 (soft: below the loud band) | |
| tier 1 / 2 / 3 (`alert_sounds 0`) | chime E7 2637 / 70, C7 2093 / 80 (a falling "ding-dong", one 150-ms beep); warning 2400 / 150, rest 100, 2900 / 150, rest 600; critical two-tone 2800/3300 | critical every 2 s: 2900/3400, 3000/3500, 3100/3600, with the active buzzer's faster rhythm |
| calibrated (tiers) | C7 2093 / 200, G7 3136 / 200 | |
| `beep` | typed: boot, looking away, drowsy, eyes closed through all four levels, no face, unsafe behaviour, detection ready, button, each warning also at its top level (~21 s); tiers: tier 1, 2 and 3 (~4.7 s) | |

The tier-2 warnings other than no face escalate only in pitch, so their timing stays as specified; no face keeps one pitch. The level is read
at the start of each set, so a set is never cut off part-way.

**Why these pitches.**

* Loudness: small passive buzzers are loudest near resonance (2–4 kHz for piezos, about 2.3–2.7 kHz
  for magnetic ones). The ear is also most sensitive at 2–5 kHz (ISO 226), and cabin noise sits
  mostly below 1 kHz, so the alerts use 2–3.6 kHz.
* Upper limit: nothing goes above about 3.9 kHz, where age-related hearing loss begins.
* Urgency: warning-design studies (Edworthy, Loxley & Dennis 1991; Hellier, Edworthy & Dennis 1993;
  IEC 60601-1-8 alarm melodies) find that perceived urgency rises with pitch, pulse rate and wide or
  irregular pitch movement. So drowsiness sits above distraction, and eyes-closed climbs and speeds
  up into chirps. No face is lower (1.5–1.8 kHz) and calm, because it can last minutes while the
  driver is out of view.
* Recognition: each alert has its own contour (rising, alternating, falling, descending, chord), so
  the driver can tell them apart without looking.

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
