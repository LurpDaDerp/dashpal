# DashPal 4.0 — Seeed XIAO ESP32-S3 firmware

## DashPal 4.0 source (this folder): the XIAO platform layer

The source in `main/` is now the DashPal 4.0 XIAO firmware (`docs/rewrite/ARCHITECTURE.md`). The camera and every vision model run on the Grove Vision AI V2 (called WE2); the XIAO runs the engine, the Bluetooth link to the RoadWise app, the buzzer, the LED, the button, settings and trip logs. Nothing in it has run on the assembled device.

- Link to the vision board: UART1 at 921600 baud, TX GPIO43 (D6), RX GPIO44 (D7), dp_link v1 (`docs/LINK_PROTOCOL.md`). Code: `main/app_link.c` (ESP-IDF glue), `main/we2_link.c` (receiver, CONTROL sender with ACK and retry, liveness, view relay), `main/link_clock.c` (capture time to XIAO uptime).
- WE2 reset: D3 (GPIO4) is an input except for a 20 ms low pulse after 5 s without a FRAME. While no FRAME comes back, each next pulse waits twice as long (10, 20, 40 s, then every 60 s). No pulse while the vision board's HEALTH reports a camera error: it retries its camera itself. One second without a FRAME is a camera stall (STATUS 6).
- Engine: `firmware/components/dms_engine/` (the C twin of `dms/`, `docs/ENGINE.md`) behind `main/app_engine.h`. `main/app_engine.c` turns its output into the record the sound selection, the Bluetooth events, STATUS and the trip log read; `main/app_engine_dms.c` is the only file that includes `dms_engine.h`. The engine state (about 1.5 MB) is allocated in PSRAM at boot; the engine task has a 16 KB stack. `stats` reports the engine's frames, dropped frames, ring overflows and lost events; `summary.json` (event counts, audible counts, nuisance tags, time to calibrate, longest glance) is rewritten every minute and at sleep.
- Tracking gate: `main/track_gate.c`, decided every loop of the engine task (`main/main.cpp`). Test mode (five presses, below) tracks whatever else says. A pairing window opened on purpose or a phone's setup hold: stand by. Else a connected phone decides: a drive (`drive_active` in a STATE under 10 s old) tracks, no drive stands by. With no phone answer, the vision board's scene-motion level (FRAME bits 13-15, HELLO capability bit 5): tracking while half of the last 3 s of frames moved, for 30 s after; without the capability, always. Standing by: no FRAMEs to the engine (its clock ticks, paused), no sound, no event to the phone, no calibration, STATUS 5, the LED dim solid. Resuming starts a new trip after an idle phone's drive starts or a standby of 5 minutes, and recalibrates after a pairing pause. `status` and `stats` carry `"track"`; the log has one `tracking:` line per change. Settings `track.motion_min_level`, `motion_on_frac`, `motion_window_s`, `motion_hold_s`, `new_trip_idle_s` (`docs/BLE_PROTOCOL.md` section 5, "Tracking").
- Buzzer: every tone is in 2.0-4.0 kHz; the buzzer pin is D0 only (D1 is the button, D2 the status LED). Every engine alert sound and chime plays on the buzzer, with or without a connected phone and whatever the phone's STATE says; no alert goes to the phone (`docs/BLE_PROTOCOL.md` section 5, "Alert sounds"). There is no alert for a face out of view.
- Button: a push button from D1 (GPIO2) to GND, or BOOT (`main/button_seq.c`, `main/main.cpp` handle_buttons): double press (2-4 presses) = the pairing window (a two-pip tick every 3 s while a window opened on purpose is open); single press while the window is open = close it (the exit sound); hold 3 s = the LED dark and the power-off sound, let go = off (refused while a phone reports the car moving); hold 10 s = forget every phone (the pairing window then stays open: 120 s with the tick, then silently until 10 minutes after); five or more presses = test mode until turned off (five climbing pips; the dashcam tracks whatever the pairing window, the phone or the scene's motion say, the engine gets no phone speed, and every calibration plays a 500 ms low-to-high sweep; `track` `why` `test`); any press while off = on. `sleep [seconds]` on the console turns off and, with seconds (1-3600), wakes by itself after them. Off is deep sleep with the vision board paused, not held in reset: in reset it pulls the D1 line low, so D1 is also ignored while RESETN is low (`main/power.c`, `button_shared_update` in `main/button_seq.c`).
- Status LED: an LED and its resistor from D2 (GPIO3) to GND, PWM-dimmed (`main/status_led.c`; patterns in `main/led_pattern.c`); the on-board LED (GPIO21) mirrors it.
- Console: `status`, `stats`, `log`, `ble ...`, the settings commands, and `we2 health`, `we2 reset`, `we2 orient <0-3|auto>`, `we2 view test [on|off]`.
- Settings added: `device.lens_fx`, `lens_fy`, `lens_cx`, `lens_cy`, `lens_k1`, `lens_k2` (sent to the vision board as SET_LENS; `lens_fx` 0 keeps the vision board's default lens). `device.overheat_c` / `overheat_clear_c` now apply to the HX6538 temperature.
- Partitions: no models partition. LittleFS storage stays at 0x690000 (1.44 MB) as in firmware 3.x, so an update keeps settings and trip logs (NVS also keeps its offset; flashing the merged image erases it, see below); 0x190000 to 0x690000 is unused.
- Build: `. ~/esp/esp-idf/export.sh`, then `idf.py -B build set-target esp32s3 build` in this folder (the tracks used separate build folders such as `build_t13` with `-D SDKCONFIG=build_t13/sdkconfig`). Bring-up of the assembled device: `docs/BRINGUP.md`.
- Host simulation of this app (main.cpp, the engine, the link cores and the Bluetooth cores on a PC, driven by a FRAME stream and a scripted phone): `firmware/host/xiao_sim/README.md`, tested by `tests/test_xiao_sim.py`.

## Build, release and flash

In WSL (`cd ~/dev/dashpal`):

```
. ~/esp/esp-idf/export.sh                       # ESP-IDF v5.5
cd firmware/xiao_esp32s3_sense
idf.py -B build set-target esp32s3 build        # app + bootloader + partition table (no models partition in 4.0)
python ../../tools/release_firmware.py          # -> firmware/release/: images, flash_args.txt, one merged image (needs esptool)
./flash.sh /dev/ttyACM0                         # or flash.bat COM7, or the browser installer firmware/webflash/
```

One build serves both buzzer types: `device.buzzer_type` picks the passive buzzer's tones (the default) or an active buzzer's on/off rhythms at run time. The merged image ends before the storage partition, so flashing keeps settings and trip logs; esptool pads the gaps between its parts with 0xFF, so it also erases NVS (the paired phones, the re-aim flag with its level and the stored mount orientation). Flashing the three parts with `firmware/release/flash_args.txt` keeps NVS. `firmware/release/` holds no image until `release_firmware.py` has run: firmware 4.0 has not yet run on an assembled device.

Settings and files over USB: `python tools/dms_device.py --help` (config, set / unset, push-config, ls / pull / get / rm, beep, ble, stats, summary, log, monitor). The Bluetooth link and pairing are specified in `docs/BLE_PROTOCOL.md`; the board-and-phone checks are in `docs/HARDWARE_VALIDATION.md`; buzzer, LED and button wiring in `PERIPHERALS.md`. The partition layout is `partitions.csv`.

Host tests: `.venv/bin/python -m pytest tests -q` from the repository root (the engine and its C twin, the link codec and the XIAO link layer, the Bluetooth link cores, the USB console, the buzzer and button code, and the end-to-end simulation of this app, `firmware/host/xiao_sim`).

The firmware 3.x guide (camera and models on the XIAO) went with the old pipeline; it is in the git history of this file.
