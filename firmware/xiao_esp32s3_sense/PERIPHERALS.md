# Peripherals — XIAO ESP32S3 Sense dashcam

The hardware layer around the vision pipeline: GPS, IMU, on-board flash storage (logs, config,
event clips — no microSD card), the USB settings / file console, piezo, status LED, button, IR
illuminator, power and temperature.  Every module fails soft: a missing GPS / IMU is logged once at
boot and then reads as "not present"; nothing blocks or crashes.  All peripheral tasks run on
**core 0**; the pipeline owns core 1 and never touches the flash file system.

## Wiring

| function | XIAO pin | GPIO | notes |
|---|---|---|---|
| GPS TX → ESP RX | D7 | 44 | UART1, 9600 baud 8N1 (u-blox default); internal pull-up so an unwired pin is quiet |
| ESP TX → GPS RX | D6 | 43 | optional (nothing is sent to the receiver today) |
| IMU SDA | D4 | 5 | I2C0 at 400 kHz; the breakout's own 4.7–10 kΩ pull-ups (internal ones are weak) |
| IMU SCL | D5 | 6 | |
| IMU INT / INT1 | D0 | 1 | RTC GPIO: motion interrupt, deep-sleep wake (ext1, active high) |
| piezo buzzer | D1 | 2 | LEDC PWM, passive piezo; see "Loudness" |
| status LED | D2 | 3 | LED + 330 Ω to GND, active high |
| IR illuminator gate | D3 | 4 | logic-level N-MOSFET gate (100 kΩ gate pull-down recommended), active high |
| button | BOOT | 0 | on-board, active low, internal pull-up; RTC GPIO (deep-sleep wake, ext0) |
| on-board LED | — | 21 | active low; mirrors the status LED |

The microSD slot is not used: D8–D10 (GPIO7–9) are unused by the firmware but stay wired to the
empty slot (cut J3 on the Sense board before giving them another job).

Reserved, never touch: camera GPIO10–18, 38–40, 47, 48; USB GPIO19 / 20; PDM mic GPIO41 / 42.
The camera's SCCB uses I2C1 with the new I2C driver, so the IMU is on I2C0 with the same new
driver (`driver/i2c_master.h`; mixing in the legacy driver aborts at boot).  At power-on the ROM
prints boot messages on GPIO43 (UART0 TX): harmless to the GPS.

Supply: an automotive 12 V → 5 V USB adapter into the XIAO's USB-C (or 5V pin).  The GPS and IMU
breakouts run from the XIAO's 3V3 pin (both draw < 50 mA); power the IR LEDs from 5 V through the
MOSFET with a series resistor sized for the LEDs (e.g. 4 × 850 nm at 50–100 mA).

### Loudness

A passive piezo straight on a GPIO sees 3.3 V peak-to-peak — audible in a quiet cabin, not over
road noise.  For in-car use drive it from 5 V: GPIO2 → 1 kΩ → base of an NPN (2N2222 / S8050), or
the gate of a logic-level MOSFET (AO3400), piezo between 5 V and the collector / drain, with a
1N4148 across the piezo if it is a magnetic buzzer.  The firmware sets loudness by PWM duty
(chime ≤ 12 %, warning 40 %, critical 25 → 50 %), which works the same through the driver.

## Supported parts

| module | parts | detection |
|---|---|---|
| GPS | u-blox NEO-6M, NEO-7M, NEO-M8N, and any NMEA 0183 receiver (GP / GN / GL / GA / GB / BD talkers) | any checksum-valid sentence in the last 5 s |
| IMU | InvenSense MPU-6050 (WHO_AM_I 0x68), MPU-6500 (0x70), MPU-9250 (0x71), MPU-9255 (0x73) at 0x68 / 0x69; ST LSM6DS3 (0x69), LSM6DS3TR-C / LSM6DSL (0x6A), LSM6DSO / DSOX (0x6C) at 0x6A / 0x6B | WHO_AM_I at boot |

## Modules

| file | role |
|---|---|
| `nmea.c/.h` | pure C99 NMEA line assembler + parser: RMC (validity, UTC date/time, speed, course), GGA (fix quality, satellites, HDOP), VTG (km/h, course, both NMEA 2.0 and 2.3 forms); checksums required; UTC → local minutes and Unix seconds.  Host-tested. |
| `gps.c/.h` | UART1 reader task feeding the parser; `gps_get()` snapshot: `present`, `fix`, `fix_age_s`, `speed_kmh` (**-1** without a fix in the last 3 s), course, `cog_rate_dps` (course-over-ground rate above 15 km/h, sign = IMU yaw rate: + = turning left; NaN otherwise), UTC; `gps_unix_time_now()`, `gps_local_minutes_now(tz)`. |
| `imu_math.c/.h` | pure C99: gravity by a 2-s low-pass of the accelerometer, yaw rate = gyro · unit "up" (**mount-independent**, + = counter-clockwise seen from above = turning left), gyro-bias learning after ≥ 2 s at rest (frozen while the GPS speed is ≥ 3 km/h or the gyro sits > 2 °/s from the bias, so a steady curve is never learned as bias), a motion flag (2-s hold).  Host-tested. |
| `imu.c/.h` | chip probe / configuration (±4 g, ±500 °/s, ~100 Hz, ~41 Hz low-pass), 100 Hz reader task, `imu_get()` snapshot (`yaw_rate_dps` NaN when absent), `imu_arm_wake_on_motion(g)` (MPU: cycle mode + MOT / WOM interrupt; LSM6: 26 Hz low-power accelerometer + slope-filtered wake-up on INT1; push-pull, active high, latched). |
| `storage.c/.h` | LittleFS on the on-board `storage` partition (1.44 MB) mounted at `/data`, the per-boot trip directory, `config.json` loader, append-only logs (per-log flush interval, bounded segment rings with a header per segment), atomic small-file writes, free-space management; **one writer task performs every file access**. |
| `retention.c/.h` | pure C99 + POSIX: the order in which space is freed (below).  Host-tested. |
| `clips.c/.h` | PSRAM ring (384 KB) of recent 320×240 JPEG frames (quality 60, ≤ 1 fps by default); on request makes room, then writes t−10 s … t+5 s as MJPEG + JSON sidecar (≤ 256 KB per clip); overlapping requests merge (≤ 60 s per clip), one new clip per 20 s. |
| `console_fs.c/.h`, `config_edit.c/.h`, `fs_proto.c/.h` | the USB console's settings and file commands (`config`, `set`, `unset`, `defaults`, `ls`, `get`, `put`, `rm`), one JSON reply line each; file work runs on the storage writer task; `set` validates through `app_settings_check` and rewrites `config.json` atomically, replacing every spelling of the key.  Portable C: host-tested end to end with `tools/dms_device.py`. |
| `power.c/.h` | reset / wake reason (brownouts logged), internal temperature sensor, overheat hysteresis (`power_overheated(80, 70)`), `power_deep_sleep()`. |
| `image_quality.c/.h` | pure C99 mean luma and variance of the 3×3 Laplacian (blur) over a box of the RGB565 frame (esp32-camera byte order).  Host-tested. |
| `ir_led.c/.h` | IR gate with hysteresis on the face / frame luma (on < 45, off > 80), ≥ 5 s per state, and a doubling on-time (up to 10 min) when switching off makes it dark again at once (the LEDs were the light). |
| `alerts.c/.h` | 100 Hz task: piezo sound engine, status-LED patterns, debounced button (below). |

### Sounds and LED

| sound | use | pattern |
|---|---|---|
| `SOUND_CHIME` | tier 1 advisory | 880 → 1320 Hz, ~0.45 s, decaying ≤ 12 % duty |
| `SOUND_WARNING` | tier 2, continuous | 1760 / 1320 Hz × 150 ms, repeats every 1 s |
| `SOUND_CRITICAL` | tier 3, continuous | 1500 → 3000 Hz sweeps (0.5 s), duty 25 → 33 → 42 → 50 % every 2 s |
| `SOUND_SYSTEM` | notices | 660 Hz, 0.3 s |
| `SOUND_BOOT` | ready | ascending triad C6–E6–G6 |
| `SOUND_TAG_ACK` | button feedback | two 25-ms clicks at 2.8 kHz |

`alerts_set_continuous(WARNING | CRITICAL | NONE)` is idempotent (call it every frame); CRITICAL
outranks WARNING, both cut a one-shot short; one-shots (`alerts_play_once`) queue (4) behind each
other, wait while a WARNING plays (dropped after 5 s) and are never played during CRITICAL.
`alerts_set_muted(true)` = shadow mode (silent buzzer, no LED alert override).

LED modes: BOOT solid, NO_FACE 4 Hz blink, CALIBRATING double blink / 1 s, MONITORING heartbeat
blink / 2 s, LIMITED on 0.8 s / off 0.2 s, OVERHEAT triple blink / 2 s, ALERT solid, SLEEP off;
solid whenever a tier sound is audible.  Button: `BUTTON_SHORT` (released < 1 s), `BUTTON_LONG`
(reported once at the 3-s mark while still held); 1–3 s presses are ignored.

## config.json

No peripheral module reads keys on its own.  `storage_load_config(num_cb, str_cb, user)` parses
`/data/config.json` (≤ 32 KB; written over USB) and reports every leaf flattened with dots — numbers and booleans
(0 / 1) to `num_cb`, strings to `str_cb`, arrays indexed (`zones.0.yaw`) — so the application
owns the key names.  The module parameters it can feed: `gps_init(baud)`, `ir_led_set_thresholds`
/ `ir_led_set_mode`, `clips_init(capacity, pre_s, post_s)`, `clips_set_quality`,
`clips_set_max_fps`, `storage_config_t` (flush interval / bytes, rotation size, minimum free
space), `power_overheated(trip, clear)`, `imu_arm_wake_on_motion(threshold_g)`,
`alerts_set_muted`.

## Flash storage layout

```
/data/                         LittleFS, partition "storage" (0x690000, 1.44 MB), formatted on the first boot
  config.json                  settings (optional, read at boot; edited over USB)
  dms/
    profile_0.bin ...          driver profiles (storage_write_atomic)
    trip_0001/                 one directory per boot (number = highest existing + 1)
    trip_0002/
      <log>                    storage_log_open("<log>"): append-only, synced every 10 s / 8 KB (events.jsonl: 1 s)
      <log>.1, <log>.2, ...    the next 64-KB segments of the same log (chronological); a bounded log
                               (features.csv) keeps its newest 4 and repeats its header in each
      clip_0001_warning.mjpg   concatenated 320x240 JPEGs (ffplay -f mjpeg ..., VLC)
      clip_0001_warning.json   per-frame times (seconds since boot) and sizes, merged event tags
```

LittleFS is copy-on-write: a power cut never corrupts it, and an interrupted append loses only
what was written since the last sync.  Relative paths of `storage_read_file` /
`storage_write_atomic` are relative to `/data`; an atomic write goes through `<path>.tmp` + rename
(atomic on LittleFS), and a reader falls back to the `.tmp` if power was lost between the two.
Every flash erase / program pauses both cores' caches for ~10–50 ms per 4 KB block, hence the
10-s log flushes (a few stalls per minute against seconds-long frames).

Free space is managed every minute and before every clip: while less than 192 KB (clips: 192 KB
+ 256 KB) is free, `retention.c` deletes, oldest first, the feature logs of older trips, then
their clips, then whole older trips, then the current trip's oldest finished clips — never
`config.json` or the profiles.  Below 96 KB with nothing left to delete, the feature log and clips
pause; events keep being written.

## Power, heat and sleep

* **Brownout** detection stays on (level 7, ~2.44 V): engine cranking resets the board cleanly;
  the next boot logs `reset reason: BROWNOUT`.  Logs reach the flash with a sync at least every
  10 s (events every 1 s), so a brownout or a pulled plug loses at most that much of the logs (and
  the last second of an open clip).  A 1–5 F / 5.5 V supercapacitor behind a diode on the 5 V input is optional
  hardware that bridges short sags.
* **Overheat**: `power_overheated(80, 70)` reads the chip sensor (≤ 1 Hz) and latches between the
  two thresholds; the application pauses processing and shows `LED_OVERHEAT`.
* **Deep sleep** (the design's "5 min at zero GPS speed and no face"): the application calls
  `imu_arm_wake_on_motion(0)` then `power_deep_sleep(APP_IMU_INT_GPIO, APP_BUTTON_GPIO)`, which
  flushes the logs (≤ 2 s, finishing an open clip), silences the buzzer, parks the LED / buzzer /
  IR pins low with pad holds (a floating MOSFET gate could light the IR LEDs), arms ext1 (IMU INT
  high) and ext0 (BOOT pressed) and sleeps.  Wake = a normal boot with reset reason
  `deep-sleep wake (motion | button)` and a new trip directory.  The USB console disappears
  while asleep; the OV2640 keeps some standby current (its PWDN pin is not wired on the Sense).
