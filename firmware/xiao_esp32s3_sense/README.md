# Control board firmware (XIAO ESP32-S3)

This folder holds the ESP-IDF app for the DashPal control board. The app receives per-frame measurements from the vision board, runs the driver-monitoring engine on them, and drives every output: the buzzer, the LED, the Bluetooth link to the RoadWise app, and the trip logs. The camera and the models run on the vision board (`firmware/we2/`).

## Folder contents

| Path | Contents |
|---|---|
| `main/` | The app source |
| `models/` | Quantized face models and a test image that the PC tests and model tools use. The app doesn't include them. |
| `partitions.csv` | The flash layout |
| `sdkconfig.defaults` | The ESP-IDF build options |
| `config.example.json` | An example settings file |
| `flash.sh`, `flash.bat` | Scripts that flash the merged image |
| [`PERIPHERALS.md`](PERIPHERALS.md) | Wiring, pins, sounds, and LED patterns |

## Main parts of the app

| Part | Files in `main/` | What it does |
|---|---|---|
| Startup and engine task | `main.cpp` | Starts each part, runs the engine task, and sends its output to the other parts |
| Vision board link | `app_link.c`, `we2_link.c`, `link_clock.c`, `uart_drain.c` | Receives frames over UART1 at 921,600 baud, sends commands, and converts capture times to the control board's clock |
| Engine | `app_engine.c`, `app_engine_dms.c`, `engine_clock.c` | Connects `firmware/components/dms_engine/` to the app. The engine state, about 1.5 MB, is in PSRAM. |
| Sounds, LED, and button | `alerts.c`, `alert_sounds.c`, `buzzer_tones.c`, `buzzer_pattern.c`, `button_seq.c` | Picks and plays sounds, shows LED patterns, and reads the BOOT button |
| Bluetooth | `ble_gatt.c`, `ble_link.c`, `ble_auth.c`, `ble_proto.c`, `ble_view.c`, `ble_crypto_mbedtls.c`, `ble_selftest.c` | Implements [`docs/BLE_PROTOCOL.md`](../../docs/BLE_PROTOCOL.md) |
| Camera aiming | `view_relay.c`, `aim_flag.c` | Relays the aiming picture, scores the aim, and stores the flag that says the camera needs re-aiming |
| Settings | `app_settings.c`, `config_edit.c` | Reads and edits `config.json` |
| Storage and logs | `storage.c`, `trip_log.c`, `retention.c`, `status_log.c` | Writes trip logs to flash and deletes the oldest trips when space runs low |
| USB console | `serial_io.c`, `console_fs.c`, `fs_proto.c` | Handles console commands and file transfers |
| Power | `power.c` | Handles deep sleep, reset reasons, and the chip temperature |

If no frame arrives for 1 second, the app reports a camera error. After 5 seconds, it resets the vision board with a 20 ms low pulse on D3. It waits longer between further pulses, up to 60 seconds. It sends no pulse while the vision board reports a camera, model, or memory error.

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

The merged image keeps the settings and trip logs. It erases the paired phones, the re-aim flag, and the stored camera orientation. To keep those too, flash the three separate images with the arguments in `firmware/release/flash_args.txt`.

## Flash layout

| Partition | Offset | Size | Contents |
|---|---|---|---|
| `nvs` | `0x9000` | 24 KB | Paired phones, the re-aim flag, and the camera orientation |
| `phy_init` | `0xf000` | 4 KB | Radio calibration |
| `factory` | `0x10000` | 1.5 MB | The app |
| `storage` | `0x690000` | 1.44 MB | Settings and trip logs (LittleFS) |

The range from `0x190000` to `0x690000` is unused.

## Use the USB console

`tools/dms_device.py` finds the board and sends console commands. Run it with `--help` for the full list. You can also type commands in a serial terminal at 115,200 baud.

| Command | What it does |
|---|---|
| `status`, `stats`, `log` | Show the current state, the memory and storage counters, or the startup log |
| `calib`, `reset` | Learn the driver's road center again, or start a new trip |
| `tag` | Mark the last alert as wrong |
| `mute`, `unmute`, `beep` | Silence alerts, restore them, or play every sound |
| `ble [pair\|unpair\|on\|off\|selftest]` | Show or control the Bluetooth link |
| `we2 [health\|reset\|orient <0-3\|auto>\|view test [on\|off]]` | Show or control the vision board |
| `config`, `set`, `unset`, `defaults` | Show or change settings. Changes apply after `reboot`. |
| `ls`, `get`, `put`, `rm` | List, download, upload, or delete files |
| `sleep`, `reboot` | Enter deep sleep, or restart |

## Test on a PC

The tests compile the app's C code for the PC, so you don't need a board. From the repository root:

```
.venv/bin/python -m pytest -q tests
```

`firmware/host/xiao_sim/` runs the whole app as a simulation.
