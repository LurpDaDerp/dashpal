# Control board firmware (XIAO ESP32-S3)

This folder holds the ESP-IDF app for the DashPal control board. The app receives per-frame measurements from the vision board, runs the driver-monitoring engine on them, and drives every output: the buzzer, the LED, the Bluetooth link to the RoadWise app, and the trip logs. The camera and the models run on the vision board (`firmware/we2/`).

## Folder contents

| Path | Contents |
|---|---|
| `main/` | The app source |
| `models/` | Quantized face models and a test image. The app doesn't include them. |
| `partitions.csv` | The flash layout |
| `sdkconfig.defaults` | The ESP-IDF build options |
| `sdkconfig.dev_silent`, `sdkconfig.dev_scan` | Extra options for two [development builds](#development-build-without-the-buzzer) |
| `config.example.json` | An example settings file |
| `flash.sh`, `flash.bat` | Scripts that flash the merged image |
| [`PERIPHERALS.md`](PERIPHERALS.md) | Wiring, pins, sounds, LED patterns, and the button |

## Main parts of the app

| Part | Files in `main/` | What it does |
|---|---|---|
| Startup and engine task | `main.cpp` | Starts each part, runs the engine task (16 KB stack), and sends its output to the other parts |
| Vision board link | `app_link.c`, `we2_link.c`, `link_clock.c`, `uart_drain.c` | Receives frames over UART1 at 921,600 baud ([`docs/LINK_PROTOCOL.md`](../../docs/LINK_PROTOCOL.md)), sends commands, and converts capture times to the control board's clock |
| Engine | `app_engine.c`, `app_engine_dms.c`, `engine_clock.c` | Connects [`firmware/components/dms_engine/`](../components/dms_engine/README.md) to the app. The engine state, about 1.5 MB, is in PSRAM. |
| Tracking gate | `track_gate.c` | Decides whether the device monitors the driver or stands by |
| Sounds, LED, and button | `alerts.c`, `alert_sounds.c`, `buzzer_tones.c`, `buzzer_pattern.c`, `sound_log.c`, `pair_tick.c`, `status_led.c`, `led_pattern.c`, `button_seq.c` | Picks, plays, and logs sounds, shows LED patterns, and reads the button |
| Bluetooth | `ble_gatt.c`, `ble_link.c`, `ble_auth.c`, `ble_proto.c`, `ble_view.c`, `ble_crypto_mbedtls.c`, `ble_selftest.c` | Implements [`docs/BLE_PROTOCOL.md`](../../docs/BLE_PROTOCOL.md) |
| Camera aiming | `view_relay.c`, `aim_flag.c` | Relays the aiming picture, scores the aim, and stores the flag and level that say the camera needs re-aiming |
| Settings | `app_settings.c`, `config_edit.c` | Reads and edits `config.json` |
| Storage and logs | `storage.c`, `trip_log.c`, `retention.c`, `status_log.c` | Writes trip logs to flash and deletes the oldest trips when space runs low |
| USB console | `serial_io.c`, `console_fs.c`, `fs_proto.c` | Handles console commands and file transfers |
| Power | `power.c` | Handles deep sleep, reset reasons, and the chip temperature |

If no frame arrives for 1 second, the app reports a camera error. After 5 seconds, it resets the vision board with a 20 ms low pulse on D3. It waits longer between further pulses: 10, 20, 40, then 60 seconds. It sends no pulse while the vision board reports a camera, model, or memory error, or a different link version. To turn the pulses off, set `device.we2_reset_pulse` to `0`.

## When the device monitors the driver

The tracking gate uses the first rule that applies:

| Condition | Result | `why` in `status` |
|---|---|---|
| Test mode is on | Monitors | `test` |
| Somebody opened the pairing window, or a phone is setting up | Stands by | `pairing` |
| A connected phone reports a drive | Monitors | `drive` |
| A connected phone reports no drive | Stands by | `no_drive` |
| No phone reports, and the camera sees the scene move | Monitors | `moving` |
| No phone reports, and the scene is still | Stands by | `still` |
| No phone reports, and the vision board doesn't measure motion | Monitors | `always` |

The scene counts as moving when half of the last 3 seconds of frames moved. This state lasts for 30 seconds after the last such window. The pairing window that opens by itself while no phone is paired doesn't stop monitoring.

While the device stands by, it plays no alerts, sends no events, and doesn't calibrate. It starts a new trip when a phone's drive starts, or when the standby lasted 5 minutes or more. It calibrates again after a pairing pause. To change the motion rule, use the `track.*` settings in [`docs/BLE_PROTOCOL.md`](../../docs/BLE_PROTOCOL.md), section 5.

## Build, release, and flash

Before you begin, install ESP-IDF v5.5 in `~/esp/esp-idf`, and install `esptool`.

1. Build the app:

   ```
   . ~/esp/esp-idf/export.sh
   cd firmware/xiao_esp32s3_sense
   idf.py -B build set-target esp32s3 build
   ```

1. Package the image. The script writes the separate images, `flash_args.txt`, and one merged image to `firmware/release/`:

   ```
   python ../../tools/release_firmware.py
   ```

1. Flash the merged image. On Linux, run `./flash.sh /dev/ttyACM0`. On Windows, run `flash.bat COM7`. Replace the port with your board's port. To flash from a browser instead, use `firmware/webflash/`.

1. Check that the board starts:

   ```
   python ../../tools/dms_device.py monitor
   ```

   The command prints the startup log and then the live output.

One image serves both buzzer types. To pick the type, see [Set the buzzer type](PERIPHERALS.md#set-the-buzzer-type).

The merged image keeps the settings and trip logs. It erases the paired phones, the re-aim flag, and the stored camera orientation. To keep those too, flash the three separate images with the arguments in `firmware/release/flash_args.txt`.

To flash and check both boards, follow [`docs/BRINGUP.md`](../../docs/BRINGUP.md).

## Flash layout

| Partition | Offset | Size | Contents |
|---|---|---|---|
| `nvs` | `0x9000` | 24 KB | Paired phones, the re-aim flag and level, and the camera orientation |
| `phy_init` | `0xf000` | 4 KB | Radio calibration |
| `factory` | `0x10000` | 1.5 MB | The app |
| `storage` | `0x690000` | 1.44 MB | Settings and trip logs (LittleFS) |

The range from `0x190000` to `0x690000` is unused.

## Settings

Settings are in `config.json` on the `storage` partition. Changes apply after `reboot`. These groups act on the control board:

| Settings | Use |
|---|---|
| `device.*` | Buzzer, sounds, Bluetooth, temperature limits, and the camera lens |
| `aim.*` | The camera-aim score ([`docs/AIM_LIMITS.md`](../../docs/AIM_LIMITS.md)). The aim watch is part of the engine and uses its built-in values. |
| `track.*` | The motion rule of the tracking gate |
| `alerts.shadow_mode`, `alerts.warning_beeps_s`, `alerts.calib_done_beep` | Start muted, how long a drowsy warning sounds (the engine raises only a drowsy advisory), and the detection-ready sound |
| `vehicle.camera_mirrored` | Set for a mirrored camera picture |

- `device.lens_fx`, `lens_fy`, `lens_cx`, `lens_cy`, `lens_k1`, and `lens_k2` describe the camera lens. The app sends them to the vision board. If `lens_fx` is `0`, the vision board uses its built-in lens values.
- `device.overheat_c` and `device.overheat_clear_c` apply to the vision board's chip temperature.
- The engine runs its built-in defaults (`dms/config_default.json`). The device accepts other engine settings, but they have no effect.

## Use the USB console

`tools/dms_device.py` finds the board and sends the commands for settings, files, logs, `beep`, `ble`, and `reboot`. Run it with `--help` for the full list. Type the other commands in a serial terminal at 115,200 baud.

| Command | What it does |
|---|---|
| `status`, `stats`, `log`, `help` | Show the current state, the memory and storage counters, the startup log, or the commands |
| `calib`, `reset` | Learn the driver's road center again, or start a new trip |
| `tag` | Mark the last alert as wrong |
| `test` | Turn on test mode until the device turns off |
| `mute`, `unmute` | Silence alerts, or restore them |
| `beep`, `sound [list\|<name> [level]\|volume [0-100]]` | Play the alert sounds in turn, play one sound, or set the volume |
| `ble [pair\|unpair\|on\|off\|selftest]` | Show or control the Bluetooth link |
| `we2 [health\|reset\|orient <0-3\|auto>\|view test [on\|off]]` | Show or control the vision board |
| `dbg [frames on\|off\|every <N>\|rx [reset]]` | Print received frames, or show the link's receive counters |
| `config`, `set`, `unset`, `defaults` | Show or change settings. Changes apply after `reboot`. |
| `ls`, `get`, `put`, `rm` | List, download, upload, or delete files |
| `sleep [seconds]`, `reboot` | Turn off, or restart. With 1-3600 seconds, `sleep` wakes the device after that time. |

`stats` also reports the engine's frame count, dropped frames, and lost events. The app writes a status line to the log every 10 seconds, and rewrites the trip's `summary.json` every minute and at sleep.

## Development build without the buzzer

This build never drives the buzzer pin. It logs each sound as a `sound:` line with `outcome=dev-silent`, and `stats` reports `dev_silent`. Use it for bench work, and don't install it in a car.

Build it in a separate folder with its own `sdkconfig`:

```
. ~/esp/esp-idf/export.sh
cd firmware/xiao_esp32s3_sense
idf.py -B build_silent -D SDKCONFIG=build_silent/sdkconfig \
  -D SDKCONFIG_DEFAULTS="sdkconfig.defaults;sdkconfig.dev_silent" set-target esp32s3 build
```

To add the diagnostic `ble scan` command, append `;sdkconfig.dev_scan` to `SDKCONFIG_DEFAULTS`.

## Test on a PC

The tests compile the app's C code for the PC, so you don't need a board. From the repository root:

```
.venv/bin/python -m pytest -q tests
```

[`firmware/host/xiao_sim/`](../host/xiao_sim/README.md) runs the whole app as a simulation. For checks with a board and a phone, see [`docs/HARDWARE_VALIDATION.md`](../../docs/HARDWARE_VALIDATION.md).
