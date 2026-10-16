# Hardware — XIAO ESP32S3 Sense + KY-012 active buzzer

The supported system is the XIAO ESP32S3 Sense with its supplied camera, one KY-012 active buzzer
module soldered to the header, and USB power (a 12 V-to-USB-C adapter in the car). Install the
camera expansion board, leave the microSD slot empty, and connect a USB-C data cable for flashing.
Follow [the installation guide](README.md#3-flash-the-firmware).

| Resource | Use |
|---|---|
| Camera | Face detection, 478 landmarks, gaze direction, head pose, eye/mouth features, image quality and event clips |
| ESP32-S3 + 8 MB PSRAM | All inference and decision rules locally |
| 8 MB flash | Firmware, models, settings, logs and clips; same partition layout |
| **KY-012 active buzzer, D0 / GPIO1** | Audible alerts: one rhythm per kind of alert (or per tier), plus boot / detection-ready / button / Bluetooth (identify, paired) sounds. A passive buzzer instead needs the passive firmware variant ([below](#passive-buzzer-optional-firmware-variant)): the same rhythms with a pitch per alert |
| GPIO21 user LED, active low | Status patterns; solid while an alert sounds |
| GPIO0 BOOT button | Short press tags an alert; 5 presses within 3 s open the Bluetooth pairing window; 10 presses within 6 s forget every phone and open it; 3-s press recalibrates; wake after explicit sleep |
| Native USB-C | Power, flashing, settings, live JSON and file downloads |
| Chip temperature sensor | Thermal protection only, not behavior inference |

## KY-012 wiring

| KY-012 pin | XIAO ESP32S3 pin |
|---|---|
| `S` (signal) | **D0** (GPIO1) |
| middle (`+`) | not connected (unused on a standard KY-012; if yours needs it, **3V3**) |
| `-` | **GND** |

The KY-012's buzzer is fed from its `S` pin, so the firmware switches that pin fully on or off at
the ESP32-S3's strongest drive (~40 mA; the buzzer draws ~20–30 mA at 3.3 V). No transistor or
resistor is needed. Never connect `S` or the middle pin to 5 V: the XIAO's GPIOs are 3.3 V only.

An active buzzer sounds one fixed tone (~2.3 kHz) while powered, so alerts differ by rhythm.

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
| identify, paired | as above | Bluetooth setup and every new pairing |

**Check the wiring** after flashing: `python tools/dms_device.py beep` (or type `beep` in a serial
terminal) plays every rhythm in turn, even in shadow mode: with typed sounds looking away, drowsy,
no face, unsafe behaviour and detection ready (~12 s); with tier sounds tier 1, 2 and 3 (~5 s). The
reply names the pin in use.

**Soldered to another pin?** Any of D0–D5 or D7–D10 works; set its GPIO number and reboot:
`python tools/dms_device.py set device.buzzer_gpio 2` (D0 = 1, D1 = 2, D2 = 3, D3 = 4, D4 = 5,
D5 = 6, D7 = 44, D8 = 7, D9 = 8, D10 = 9). D6 (GPIO43) is refused: the chip's boot ROM prints on
it at every reset, which would chirp the buzzer. `device.buzzer_gpio -1` disables the buzzer.

**Buzzer on all the time, quiet during alerts?** That is a low-trigger buzzer board (sold under the
same name, usually with a transistor): `set device.buzzer_active_low true`, reboot. Such a board may
sound for the ~1 s between reset and firmware start, before the pin is configured.

## Passive buzzer (optional firmware variant)

A **passive** buzzer has no oscillator of its own: a steady level on its pin only clicks. The
firmware has to put the tone on the pin itself, so a passive buzzer needs the **passive firmware
variant** (`CONFIG_DMS_BUZZER_PASSIVE`, image `dms_xiao_esp32s3_sense_passive.bin`). That variant
drives the pin with a 50 % square wave from the LEDC peripheral at the note's frequency (low-speed
timer 1 / channel 1; the camera's XCLK config names timer 0 / channel 0). Every alert then gets its
own pitch and contour on top of the rhythm. Telling the two apart: an active buzzer beeps on its own
when connected straight to 3V3 and GND; a passive one only clicks. Many passive buzzers have no
sealed sticker and their coil measures 16–42 Ω.

**Which firmware for which buzzer.** The variant is chosen when the firmware is built (README
section 11) or flashed (`flash.sh <port> passive`, `flash.bat COMx passive`, or the second button of
the browser installer). `python tools/dms_device.py stats` reports `"buzzer_fw":"active"|"passive"`
(the variant) and `"buzzer_drive"` (how the pin is driven right now). The setting
`device.buzzer_type` (`active` / `passive`, or 0 / 1) says which buzzer is wired; its default is the
variant's own type, so it normally stays unset.

| firmware | buzzer wired | `buzzer_drive` | result |
|---|---|---|---|
| active (default) | KY-012 active | `on-off` | the rhythms below, one fixed tone |
| active | passive, `device.buzzer_type passive` | `click` | **only a quiet 50 Hz buzz** (the pin toggles every 10 ms while a beep is on), and the boot log says to flash the passive variant. Without the setting a passive buzzer stays **silent** apart from a click at each edge |
| passive | passive (default) | `tones` | the tones below |
| passive | KY-012 active, `device.buzzer_type active` | `on-off` | exactly the active firmware's rhythms |
| passive | KY-012 active, setting left at its default | `tones` | still audible: the square wave switches the active buzzer's own tone on and off, so it beeps with a rougher sound |

The only silent combination is a passive buzzer on the active firmware with the setting unset.
Run `beep` after changing the buzzer or the firmware: the reply names `buzzer_drive`.

### Passive buzzer wiring

The ESP32-S3's GPIOs are 3.3 V only. Each pin can source about 40 mA at its strongest drive setting
(IOH at VOH ≥ 2.64 V) and sink 28 mA (IOL at 0.495 V). Plan for **≤ 20 mA per pin** (the default
drive, which the passive variant uses). The XIAO's `3V3` pin comes from the on-board regulator and
`5V` is the USB supply (VBUS).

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

**Pins.** The same header pins as the KY-012 (`device.buzzer_gpio`, D0 by default). D6 stays
refused: the boot ROM's serial output on it would chirp a passive buzzer too. Avoid D2 (GPIO3, a
strapping pin) for a transistor stage. For sleep, the PWM is stopped and the pin is held at its
"off" level.

### Passive tones

Defined in `main/buzzer_tones.c` and tested on the host by `tests/test_fw_pure.py`. Where the
active buzzer has a rhythm, the tones keep its on/off timing exactly and add pitch:

| sound | notes (Hz, ms) | escalation |
|---|---|---|
| looking away | 1900 / 100, rest 100, 2200 / 100, rest 1500 (rising pair) | 2100/2450 after 4 s, 2300/2700 after 8 s |
| drowsy | (3000 / 70, rest 60, 2700 / 70, rest 60) × 2, the last rest 500: a jittery hi-lo staccato | 3150/2800 after 4 s, 3300/2900 after 8 s |
| eyes closed / no response | the staccato as a wide two-tone siren 2800/3300, pause 500 | every 2 s: 2900/3400 with pause 300; rising chirps 2600→3600 with pause 150; chirps 2800→3900 with pause 60 |
| no face | A6 1760 / 200, rest 200, F#6 1480 / 200, rest 4400 (a soft falling pair every 5 s, below the urgent band; the same in both sound modes) | none |
| unsafe behaviour (phone) | 2900, 2500, 2100 / 100 each, rests 100, rest 1500 ("no-no-no") | 3100/2700/2300 after 4 s, 3300/2900/2500 after 8 s |
| detection ready | C7 2093 / 80, rest 80, E7 2637 / 80, rest 80, G7 3136 / 400 (major chord upwards) | |
| boot | C7 2093 / 60 (one short blip) | |
| identify | (C7 2093, E7 2637, G7 3136, B7 3951 / 60 each, rests 40) four times, 500 ms between sets | |
| paired | D7 2349 / 150, rest 80, F#7 2960 / 150, rest 80, A7 3520 / 300 (a rising triad) | |
| button | 1400 / 40, rest 80, 1800 / 40 (soft: below the loud band) | |
| tier 1 / 2 / 3 (`alert_sounds 0`) | chime 2600→2350 / 150; warning 2400 / 150, rest 100, 2900 / 150, rest 600; critical two-tone 2800/3300 | critical every 2 s: 2900/3400, 3000/3500, 3100/3600, with the active buzzer's faster rhythm |
| `beep` | typed: every sound above, each warning also at its top level, eyes closed through all four levels (~19 s); tiers: tier 1, 2 and 3 (~4.7 s) | |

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
press BOOT or RESET to resume. Use the button while parked. During sleep the buzzer pin is held off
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
