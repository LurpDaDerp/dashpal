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
| **KY-012 active buzzer, D0 / GPIO1** | Audible alerts: one rhythm per kind of alert (or per tier), plus boot / detection-ready / button sounds |
| GPIO21 user LED, active low | Status patterns; solid while an alert sounds |
| GPIO0 BOOT button | Short press tags an alert; 3-s press recalibrates; wake after explicit sleep |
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
| looking away (distraction) | double pip: 100 / 100 / 100 ms, 1.5 s between sets | LONG_GLANCE, VATS warning until the eyes are back on the road; one set for a REPEATED_DISTRACTION advisory | short and crisp, a tap on the shoulder, not an alarm |
| drowsy | staccato: 4 × (70 on / 60 off), 500 ms between sets | FATIGUE_DROWSY / FATIGUE_SEVERE warning; one set for a FATIGUE_EARLY advisory | rapid and jarring, cuts through drowsiness |
| eyes closed / no response (most urgent) | the drowsy staccato, its pause shrinking 500 → 300 → 150 → 60 ms every 2 s | MICROSLEEP, SLEEP, UNRESPONSIVE (no response to a warning), until the eyes are open and on the road | the same family as drowsy, escalating |
| no face (tracking lost) | long slow pulse: 450 / 350 ms, continuous | FACE_LOST warning; one pulse for a MONITORING_LIMITED advisory | a flat "searching" device state, apart from driving interventions |
| unsafe behaviour (phone use) | triple pip: 3 × (100 / 100 ms), 1.5 s between sets | PHONE_PATTERN advisory (one set) | added: a prompt like distraction, told apart by its third pip |
| detection ready | pip-pip-beeeep: 80 / 80 / 80 / 80 / 400 ms, once | CALIBRATED: the initial calibration is done and detection starts | added (development) |
| boot | three short blips | monitoring started | |
| button | two clicks | BOOT press registered (tag / recalibrate) | |

**One rhythm per tier** (`device.alert_sounds` 0: `python tools/dms_device.py set device.alert_sounds 0`, then `reboot`):

| sound | rhythm | when |
|---|---|---|
| tier 1 advisory | one 150 ms beep | advisory events (once) |
| tier 2 warning | double beep every 1 s | distraction / fatigue warning, until it clears |
| tier 3 critical | fast beeping: 2.5 → 4 → 6 → 10 beeps/s, one step every 2 s | microsleep, sleep, unresponsive driver, until eyes open and on the road |
| calibrated | one 400 ms beep | road-centre calibration done |
| boot | three short blips | monitoring started |
| button | two clicks | BOOT press registered (tag / recalibrate) |

**Check the wiring** after flashing: `python tools/dms_device.py beep` (or type `beep` in a serial
terminal) plays every rhythm in turn, even in shadow mode: with typed sounds looking away, drowsy,
no face, unsafe behaviour and detection ready (~13 s); with tier sounds tier 1, 2 and 3 (~5 s). The
reply names the pin in use.

**Soldered to another pin?** Any of D0–D5 or D7–D10 works; set its GPIO number and reboot:
`python tools/dms_device.py set device.buzzer_gpio 2` (D0 = 1, D1 = 2, D2 = 3, D3 = 4, D4 = 5,
D5 = 6, D7 = 44, D8 = 7, D9 = 8, D10 = 9). D6 (GPIO43) is refused: the chip's boot ROM prints on
it at every reset, which would chirp the buzzer. `device.buzzer_gpio -1` disables the buzzer.

**Buzzer on all the time, quiet during alerts?** That is a low-trigger buzzer board (sold under the
same name, usually with a transistor): `set device.buzzer_active_low true`, reboot. Such a board may
sound for the ~1 s between reset and firmware start, before the pin is configured.

## Not used

No GPS, IMU, external LED, IR light, microSD card or other addon is supported. The built-in
microphone is unused. The camera uses its own control bus and clock; no header pin other than the
buzzer's is configured.

The camera cannot measure vehicle speed or determine whether the car is parked. Monitoring
stays active while powered and uses the conservative 3-second default look-away budget.
No automatic parked sleep, motion wake, turn-based adjustment or wall-clock night multiplier is
applied. Use `sleep` over USB explicitly; press BOOT or RESET to resume. Use the button while parked.
During sleep the buzzer pin is held off.

Alerts sound on the buzzer, show on the built-in LED and are recorded in USB event lines and flash
logs. `mute` / `shadow_mode` silence the buzzer and the LED alert indication while every alert is
still computed and logged. Adequate visible light is required; dark or occluded faces are reported
as limited/lost monitoring. Model and frame-rate limitations are unchanged.
