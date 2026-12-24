# Control board peripherals

This guide covers the hardware connected to the XIAO ESP32-S3 control board: its pins, the buzzer wiring, the sounds, the status LED, and the button. To build and flash the firmware, see the [README](README.md#build-release-and-flash).

## Pins

| Resource | Use |
|---|---|
| D6 (GPIO43), D7 (GPIO44) | UART1 link to the vision board: D6 transmits, D7 receives |
| D3 (GPIO4) | Resets the vision board. The pin is an input except during a reset pulse. |
| D0 (GPIO1) | Buzzer. The vision board's PA0 shares the net. |
| D1 (GPIO2) | Push button to GND. The vision board's PB11 shares the net and stays an input. |
| D2 (GPIO3) | Status LED. The vision board's PB8 shares the net. |
| GPIO21 | Built-in user LED, active low. It mirrors the status LED on or off. |
| GPIO0 | BOOT button. It works like the button on D1. |
| USB-C | Flashing, settings, console, and file downloads |

The `3V3` pin is the regulated 3.3 V supply. The `5V` pin is the USB supply.

## Wire the buzzer

**Caution:** The XIAO's GPIO pins accept 3.3 V only. Never connect them to 5 V.

The firmware supports passive and active buzzers. To tell them apart, connect the buzzer straight to 3V3 and GND. An active buzzer beeps, and a passive buzzer only clicks.

The buzzer pin is D0. The firmware refuses every other pin, because D1 is the button, D2 is the status LED, and the other header pins carry the vision board's signals.

### Passive piezo buzzer

A piezo buzzer has no coil, so you can drive it directly:

```
D0 (GPIO1) --[ 100-220 ohm ]-- piezo (+)
GND -------------------------- piezo (-)
```

The resistor limits the current spikes that charge and discharge the piezo.

### Passive magnetic buzzer

A magnetic buzzer has a coil of about 16-42 ohms and draws more current than a pin can supply. Switch it with an NPN transistor, such as a 2N2222, S8050, BC337, or MMBT3904:

```
3V3 ----------------------+-------------+
                          |             |
                     buzzer (+)    1N4148 cathode
                     buzzer (-)    1N4148 anode
                          |             |
                          +-------------+
                          |
                      collector
D0 --[ 1 kohm ]--+------ base
                 |      emitter
            [ 10 kohm ]   |
                 |        |
GND -------------+--------+
```

- The 1 kohm resistor limits the pin's current to about 2.6 mA.
- The 10 kohm resistor keeps the transistor off while the pin floats during a reset.
- The diode absorbs the voltage spike when the coil turns off.
- For a louder buzzer, use `5V` in place of `3V3`, and add 22-47 ohms in series with the buzzer.

### Active buzzer (KY-012)

| KY-012 pin | XIAO pin |
|---|---|
| `S` | D0 (GPIO1) |
| Middle (`+`) | Not connected. If your module needs it, use 3V3. |
| `-` | GND |

### Set the buzzer type

The default is a passive buzzer. For an active buzzer, run the following commands:

```
python tools/dms_device.py set device.buzzer_type active
python tools/dms_device.py reboot
```

| Buzzer wired | `device.buzzer_type` | Result |
|---|---|---|
| Passive | `passive` | Each sound has its own pitches |
| Active | `active` | Each sound has its own rhythm, at the buzzer's one fixed pitch |
| Active | `passive` | You hear the rhythms with a rougher sound |
| Passive | `active` | You hear only clicks |

Other buzzer settings:

| Setting | Use |
|---|---|
| `device.buzzer_active_low` | Set to `true` if the module sounds while its pin is low. A sign of this is a buzzer that sounds all the time and goes quiet during alerts. |
| `device.buzzer_gpio` | `1` for D0, the default. Set to `-1` for no buzzer. |
| `device.buzzer_volume` | The loudness of a passive buzzer, from `0` to `100`. The default is `70`. See [Volume](#volume). |

### Check the wiring

Play the alert sounds in turn:

```
python tools/dms_device.py beep
```

The sounds play even when the device is muted. They last about 19 seconds on a passive buzzer and 12 seconds on an active one, or about 5 seconds with [sounds by tier](#alert-sounds-by-tier). The reply shows the pin in `buzzer_gpio`, and `tones` (passive) or `on-off` (active) in `buzzer_drive`.

## Wire the status LED and the button

- **Status LED:** connect an LED in series with a resistor of about 330 ohms to 1 kohm from D2 (GPIO3) to GND. The firmware dims it with PWM.
- **Button:** connect a push button from D1 (GPIO2) to GND. The firmware turns on the internal pull-up, so you don't need a resistor.

## Sounds

A passive buzzer plays each sound with its own rhythm and pitch, between 2.0 kHz and 4.0 kHz. An active buzzer plays the same rhythms at its one fixed pitch. The source is `main/buzzer_tones.c` and `main/buzzer_pattern.c`. For the reasons behind each sound, see [`docs/SOUNDS.md`](../../docs/SOUNDS.md).

Every alert plays on the buzzer, with or without a connected phone. The device sends no alert sound to the phone.

The setting `device.alert_sounds` picks the alert sounds. The value `1`, the default, gives each kind of alert its own sound. The value `0` gives each alert tier its own sound.

### Alert sounds by kind

In this table, a sound with two rhythms has an advisory form that plays once and a warning form that repeats.

| Sound | Meaning | Rhythm (ms) | Pitches (Hz) | While it lasts |
|---|---|---|---|---|
| Looking away | Eyes off the road (`LONG_GLANCE`, `VATS`) | Warning: 100 on, 100 off, 100 on; repeats after 1,500 for at most 10 s. Advisory: 100 on, 250 off, 100 on. | 2100, 2432 | Rises to 2321/2708 after 4 s and 2542/2984 after 8 s |
| Drowsy | Signs of drowsiness (`FATIGUE_DROWSY`) | Advisory: 4 pips of 90 on, 200 off. Warning: 4 pips of 80 on, 100 off; repeats after 680. | 2800, 2500 | The warning rises to 2950/2650 after 4 s and 3100/2800 after 8 s |
| Eyes closed | Eyes closed, or no response to a warning (`MICROSLEEP`, `SLEEP`, `UNRESPONSIVE`) | 4 pips of 70 on, 60 off; repeats after 500 until the eyes are open and on the road | 2800, 3300 | Every 2 s, the pause shortens to 300, 150, then 60, and the pitch climbs to 3900 |
| Camera aim | The camera needs re-aiming (`CAMERA_AIM`) | 200 on, 200 off, 200 on; plays once | 2378, 2000 | Doesn't change |
| Unsafe behavior | Phone use (`PHONE_PATTERN`, `PHONE_HANDHELD`) | Warning: 3 pips of 100 on, 100 off; repeats after 1,500. Advisory: 3 pips of 100 on, 250 off. | 2900, 2500, 2100 | The warning rises to 3100/2700/2300 after 4 s and 3300/2900/2500 after 8 s |
| Detection ready | Calibration finished. Off by default (`alerts.calib_done_beep`). | 80 on, 80 off, 80 on, 80 off, 400 on | 2093, 2637, 3136 | Plays once |

The engine reports looking away only as a warning and drowsiness only as an advisory. It doesn't report phone use. You hear the other forms only when you play them as a test.

When a no-response alert follows a warning that the driver ignored, the eyes closed sound steps up every 1.5 s instead of every 2 s. At its last two levels, each pip is a rising chirp: 2700 to 3700 Hz, then 2800 to 3900 Hz.

A warning changes its pitch only at the start of a repeat.

### Alert sounds by tier

| Tier | Rhythm | Pitches (Hz) |
|---|---|---|
| Advisory | One 150 ms sound | 2637, 2093 |
| Warning | Double beep every second | 2400, 2900 |
| Critical | 2.5, 4, 6, then 10 beeps per second, one step every 2 s | 2800/3300, climbing to 3100/3600 |
| Detection ready | One 400 ms sound. Off by default (`alerts.calib_done_beep`). | 2093, 3136 |

### System sounds

These sounds are the same with either value of `device.alert_sounds`:

| Sound | Meaning | Rhythm (ms) | Pitches (Hz) |
|---|---|---|---|
| Boot | Monitoring started | One 60 ms blip | 2093, 3136 |
| Button | The board registered a button press | 40 on, 80 off, 40 on | 2000, 2571 |
| Identify | A phone asked the device to show itself | 4 sets of 4 pips, about 3 s | 2093, 2637, 3136, 3951 |
| Paired | A phone paired | 150 on, 80 off, 150 on, 80 off, 300 on | 2349, 2960, 3520 |
| Connected | A paired phone connected | 70 on, 50 off, 120 on | 2637, 3520 |
| Camera view | A paired phone opened the aiming picture to re-aim the camera | 80 on, 120 off, 80 on | 2637, 3136 |
| Pairing open | A double press opened the pairing window | 4 pips of 80 on, 60 off | 2637, 3136, 2637, 3136 |
| Pairing tick | Somebody opened the pairing window, and it's still open. Plays every 3 s when no other sound plays. | 20 on, 30 off, 20 on | 3520, 3951 |
| Pairing exit | A single press closed the pairing window | 160 on, 60 off, 60 on | 3136 falling to 2794, then 2349 |
| Power on | A press turned the device on | 100 on, 30 off, 100 on, 30 off, 200 on | 2093, 2637, 3136 |
| Power off | The device turns off | 120 on, 40 off, 120 on, 40 off, 300 on | 3136, 2637, 2093 |
| Refused | The device can't do this now, for example because the car is moving | 3 pips of 60 on, 40 off | 2245, 2122, 2000 |
| Forget | The device forgot every phone | 3 pips of 60 on, 40 off, then a 500 ms falling glide | 3520, then 3000 falling to 2000 |
| Test mode | Five presses turned on test mode | 5 pips of 60 on, 60 off | 2093, 2349, 2637, 3136, 3520 |
| Test calibrated | A calibration finished in test mode | One 500 ms sweep | 2000 rising to 4000 |

The system sounds play even when the device is muted, except for the boot sound.

### Volume

The width of the drive pulse sets the loudness of a passive buzzer. An active buzzer has one loudness. The level of each note has three parts:

- **The kind of sound,** at volume 100: pairing tick −14 dB; boot, button, detection ready, connected, camera view, pairing open and exit, power on and off −8 dB; advisories and camera aim −6 dB; identify, paired, refused, forget, test mode, test calibrated −4 dB; warnings −4, −2, then 0 dB as they rise; critical alerts 0 dB.
- **`device.buzzer_volume`:** (100 − volume) / 5 dB quieter. The default of 70 is −6 dB.
- **A floor for alerts:** a warning never drops below −12, −9, then −6 dB as it rises. A critical alert never drops below −6 dB, and plays at full drive from its third level.

The levels between 0 dB and −6 dB aren't used, because some buzzers are louder there than at full drive. This table shows the results in dB:

| Sound | Volume 0 | Volume 70 (default) | Volume 100 |
|---|---|---|---|
| Pairing tick | −30 | −20 | −14 |
| Boot, button, and other −8 dB sounds | −28 | −14 | −8 |
| Advisories, camera aim | −26 | −12 | −6 |
| Identify, paired, refused, forget, test mode, test calibrated | −24 | −10 | −6 |
| Warning, levels 1 / 2 / 3 | −12 / −9 / −6 | −10 / −8 / −6 | −6 / 0 / 0 |
| Critical, levels 1 / 2 / 3-4 | −6 / −6 / 0 | −6 / −6 / 0 | 0 / 0 / 0 |

A quiet note fades in and out in short steps so that it doesn't click. Critical alerts keep hard edges. The volume never silences the buzzer. To silence it, use `mute`.

### Listen to one sound

Type these commands in a serial terminal:

| Command | What it does |
|---|---|
| `sound` or `sound list` | Lists every sound with its name, levels, length, and loudness |
| `sound <name> [level]` | Plays a sound once, for example `sound drowsy_critical 3`. It plays when the device is muted, and is refused while another sound plays. |
| `sound volume [0-100]` | Shows or sets the volume until the next restart. To keep a volume, set `device.buzzer_volume`. |

## LED patterns

| Pattern | Meaning |
|---|---|
| Slow blink, 0.6 s on, 0.6 s off | Starting |
| Solid, dim | Running: monitoring, calibrating, no face in view, or standing by |
| Bright fast blink, 5 times a second | An alert is active |
| Three flashes every 3 s | Too hot, monitoring paused |
| Two bright flashes every 2 s | Error: startup failed, or the vision board has a fault or is silent |
| Slow fade between dim and bright, every 2 s | Ready to pair with a phone |
| Four bright blinks | A phone paired or connected |
| Bright flicker, 10 times a second | Identify |
| Long blink, then short blink, every second | The aiming picture is going to a phone |
| Dark | Off, or you held the button for 3 s |

## Button

The button on D1 and the BOOT button do the same things:

| Press | Action |
|---|---|
| One press | Closes the pairing window if it's open |
| 2-4 presses | Opens the pairing window for 120 s |
| 5 or more presses | Turns on test mode until the device turns off. The device monitors whatever the phone, the pairing window, or the scene's motion say, and each calibration plays a sweep. |
| Hold for 3 s, then release | Turns the device off. The LED goes dark and the power-off sound plays at 3 s. Refused while a phone reports that the car is moving. |
| Hold for 10 s | Forgets every phone, then opens the pairing window |
| Any press while off | Turns the device on |

Keep each press under 0.8 s, and leave at most 0.5 s between presses. The device acts 0.5 s after the last press.

## Power and heat

- The device never turns itself off. When the car is parked, it stands by, but it still draws power. If your car's 12 V socket stays live with the ignition off, unplug the device or turn it off so that it doesn't drain the battery. The current draw hasn't been measured.
- Monitoring pauses when the vision board's chip reaches 80 °C, and resumes below 70 °C. To change these limits, set `device.overheat_c` and `device.overheat_clear_c`. Mount the device out of direct sun.
- `stats` shows the control board's own chip temperature in `temp_xiao` and the vision board's in `temp_we2`. The control board's temperature doesn't pause anything.
