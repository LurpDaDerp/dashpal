# Control board peripherals

This guide covers the hardware connected to the XIAO ESP32-S3 control board: its pins, the buzzer wiring, the sounds, the LED patterns, and the button. To build and flash the firmware, see the [README](README.md#build-release-and-flash).

## Pins

| Resource | Use |
|---|---|
| D6 (GPIO43), D7 (GPIO44) | UART1 link to the vision board: D6 transmits, D7 receives |
| D3 (GPIO4) | Resets the vision board. The pin is an input except during a reset pulse. |
| D0 (GPIO1) | Buzzer |
| GPIO21 | Built-in user LED, active low |
| GPIO0 | BOOT button |
| USB-C | Flashing, settings, console, and file downloads |

The `3V3` pin is the regulated 3.3 V supply. The `5V` pin is the USB supply.

## Wire the buzzer

**Caution:** The XIAO's GPIO pins accept 3.3 V only. Never connect them to 5 V.

The firmware supports passive and active buzzers. To tell them apart, connect the buzzer straight to 3V3 and GND. An active buzzer beeps, and a passive buzzer only clicks.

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

Other buzzer settings:

| Setting | Use |
|---|---|
| `device.buzzer_active_low` | Set to `true` if the module sounds while its pin is low. A sign of this is a buzzer that sounds all the time and goes quiet during alerts. |
| `device.buzzer_gpio` | Set to `1`, `2`, or `3` to use D0, D1, or D2. Set to `-1` for no buzzer. Avoid D2 (GPIO3) with a transistor, because it's a strapping pin. |

### Check the wiring

Play every sound:

```
python tools/dms_device.py beep
```

The sounds play even when the device is muted. They last about 21 seconds on a passive buzzer and 13 seconds on an active one. The reply shows the pin in `buzzer_gpio`, and `tones` (passive) or `on-off` (active) in `buzzer_drive`.

## Sounds

A passive buzzer plays each sound with its own rhythm and pitch, between 2.0 kHz and 4.0 kHz. An active buzzer plays the same rhythms at its one fixed pitch. The source is `main/buzzer_tones.c` and `main/buzzer_pattern.c`.

The setting `device.alert_sounds` picks the alert sounds. The value `1`, the default, gives each kind of alert its own sound. The value `0` gives each alert tier its own sound.

### Alert sounds by kind

| Sound | Meaning | Rhythm (ms) | Pitches (Hz) | While it lasts |
|---|---|---|---|---|
| Looking away | Eyes off the road | 100 on, 100 off, 100 on; repeats after 1,500 | 2100, 2432 | Rises to 2321/2708 after 4 s and 2542/2984 after 8 s |
| Drowsy | Signs of drowsiness | 4 pips of 70 on, 60 off; plays once | 3000, 2700 | Doesn't change |
| Eyes closed | Eyes closed, or no response to a warning | 4 pips of 70 on, 60 off; repeats after 500 | 2800, 3300 | Every 2 s, the pause shortens to 300, 150, then 60, and the pitch climbs to 3900 |
| No face | Driver's face out of view while the car moves | 200 on, 200 off, 200 on; repeats every 5 s | 2378, 2000 | Doesn't change |
| Detection ready | Calibration finished. Off by default (`alerts.calib_done_beep`). | 80 on, 80 off, 80 on, 80 off, 400 on | 2093, 2637, 3136 | Plays once |

The no-face sound also plays once when the camera needs re-aiming.

### Alert sounds by tier

| Tier | Rhythm | Pitches (Hz) |
|---|---|---|
| Advisory | One 150 ms sound | 2637, 2093 |
| Warning | Double beep every second | 2400, 2900 |
| Critical | 2.5, 4, 6, then 10 beeps per second, one step every 2 s | 2800/3300, climbing to 3100/3600 |

### System sounds

These sounds are the same with either value of `device.alert_sounds`:

| Sound | Meaning | Rhythm (ms) | Pitches (Hz) |
|---|---|---|---|
| Boot | Monitoring started | One 60 ms blip | 2093, 3136 |
| Button | The board registered a button press | 40 on, 80 off, 40 on | 2000, 2571 |
| Identify | A phone asked the device to show itself | 4 sets of 4 pips, about 3 s | 2093, 2637, 3136, 3951 |
| Paired | A phone paired | 150 on, 80 off, 150 on, 80 off, 300 on | 2349, 2960, 3520 |
| Camera view | A phone opened the aiming picture to re-aim the camera | 80 on, 120 off, 80 on | 2637, 3136 |

The identify, paired, and camera view sounds play even when the device is muted.

## LED patterns

| Pattern | Meaning |
|---|---|
| Solid | Starting, or an alert is active |
| Two blinks every second | Calibrating |
| Short blink every 2 s | Monitoring |
| Fast blink, 4 times a second | No face in view |
| 0.8 s on, 0.2 s off | The camera needs re-aiming |
| Three blinks every 2 s | Too hot, monitoring paused |
| 1 s on, 1 s off | Error: startup failed, or the vision board has a fault or is silent |
| 50 ms flash every 250 ms | Ready to pair with a phone |
| Flicker, 10 times a second | Identify, or a phone paired |
| Long blink, then short blink, every second | The aiming picture is going to a phone |

## BOOT button

| Press | Action |
|---|---|
| One short press | Marks the last alert as wrong in the log |
| 5 presses within 3 s | Opens the pairing window for 120 s |
| 10 presses within 6 s | Forgets every phone, then opens the pairing window |
| Hold for 3 s | Recalibrates |
| Any press during sleep | Wakes the board |

## Power and heat

- The device runs at full load whenever it has power, including when the car is parked. It has no automatic sleep. If your car's 12 V socket stays live with the ignition off, unplug the device or run the `sleep` console command so it doesn't drain the battery.
- Monitoring pauses when the vision board's chip reaches 80 °C, and resumes below 70 °C. To change these limits, set `device.overheat_c` and `device.overheat_clear_c`. Mount the device out of direct sun.
