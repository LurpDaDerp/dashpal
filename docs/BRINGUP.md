# DashPal 4.0 hardware bring-up and audit plan

This is the plan for the first power-up of the assembled device and for the audit that turns every estimate in `PROD_SPEC.md` into a measurement. Nothing in it has been done yet: the device is not assembled. Run the steps in order, because each one relies on the ones before it. A check that fails is a result: write it down with its log and go on where the next check does not depend on it. Do not change a threshold to make a check pass.

The design is `docs/rewrite/ARCHITECTURE.md`; the link between the boards is `docs/LINK_PROTOCOL.md`; the Bluetooth protocol is `docs/BLE_PROTOCOL.md`; the phone checks are in `docs/HARDWARE_VALIDATION.md` (its Bluetooth and phone parts apply to 4.0; its notes say which parts describe 3.x).

## 0. Equipment and tools

Equipment:

- the assembled device: Grove Vision AI V2 with the OV5647 camera and its IR LED boards, the XIAO ESP32-S3 on the vision board's header, the passive buzzer on D0, the IR LED step-down (buck) converter;
- a PC with Windows (USB access) and WSL (the repository, the builds); `usbipd` if the vision board is flashed from WSL;
- a digital multimeter; an oscilloscope (for the 3.3 V rail and the UART lines); a USB-C power meter that sits between the car adapter and the vision board; a DC clamp meter or an inline ammeter for the 12 V side and the IR converter;
- a 3.3 V USB-UART adapter (CP2102, FT232 or similar) for listening to the link between the boards (optional, needed for sections 6.11 and 6.13);
- a thermometer with a probe (cabin air and board surface);
- a phone with the RoadWise app, a second phone for the primary-link checks;
- a tape measure, a stopwatch, and a helper to drive for the in-car checks.

Tools in this repository:

| tool | what it does |
|---|---|
| `tools/dms_device.py` | the XIAO's USB console from Windows: `ports`, `monitor` (boot log, then the live lines), `log`, `stats`, `ble`, `beep`, `config` / `set` / `unset`, `pull` (trip logs) |
| `tools/bringup_log.py capture` | writes a serial console (the XIAO's, or the vision board's at 921600 baud) to a file with the host time on every line; `--send "we2 health" --every 60` sends a console command at a fixed interval |
| `tools/bringup_log.py sniff` | decodes the vision board's transmit line (from a listen-only USB-UART adapter, or a raw byte file) with the project's codec and writes one JSON line per HELLO, FRAME, HEALTH, LOG and ACK; aiming-picture chunks are counted by size only, their bytes are never written |
| `tools/bringup_log.py report` | summarises captured files: the timing line's stages against the Vela estimates, frame rate, detector runs per frame, link packets, CRC errors and reset pulses, temperatures, free RAM, STATUS states, events, the vision board's boot and fault lines, and from a sniffed link the face size (IOD), the infrared share, the mount quarter-turn and the processing time; it lists flags but does not decide a pass |
| `firmware/we2/tools/build.sh`, `firmware/we2/tools/flash.sh` | build and flash the vision board (`firmware/we2/README.md`) |
| `tools/release_firmware.py`, `firmware/xiao_esp32s3_sense/flash.sh` / `flash.bat` | make and flash the XIAO image |
| `tools/we2/frame_time_estimate.py` | prints the estimate table the measured stage times are compared with (`tools/we2/results/frame_time_estimate.json`) |

The XIAO console commands used below: `status`, `stats`, `log`, `we2 health`, `we2 reset`, `we2 orient <0-3|auto>`, `we2 view test on|off`, `ble`, `beep`, `calib`, `reset`, `mute`, `unmute`, `test` (test mode on, as five button presses), `sleep`.

How to read the logs:

- XIAO console: ESP-IDF lines `I (<ms since boot>) <tag>: <text>` (`E` and `W` for errors and warnings), JSON lines for events (`{"event":"LONG_GLANCE","id":3,...}`) and command replies. Every 10 s a status line: `status: up <s> s | <state> | <n> frames in <s> s | vision board up, <fps> fps, <temp> C, <frames> frames, <resets> resets | link rx <packets> packets, <crc> CRC errors | Bluetooth <state> | free RAM <kB> KB internal, <kB> KB PSRAM`. Every LOG text from the vision board appears as `we2: vision board: <text>`.
- Vision board console (its USB-C, 921600 baud): plain text. At boot `dashpal_vision 4.0.0`, a `reset cause:` line after a reset while running, `landmark variant a16w8; SRAM plan ...`, one `<model>: arena used <B> B, <n> ops (...)` line per model, `landmark crop: direct|staging buffer; ...`, and any failure (`... load failed`, `Ethos-U55 init failed`, `camera init failed`, `... exceeds ...`, `gaze stage off ...`). Every 10 s the timing line `tim n=<frames> fps=<fps> wait= det= crop= lmk= meas= gA= mm= gB= tx= jpg= per= pmax= gz=<frames with gaze> dw=<full>/<face window>/<acquisition>`: the mean time in ms of each stage over the frames in which it ran (`wait` capture wait, `det` detector Invokes with decode and NMS, `crop` letterbox and landmark crop, `lmk` landmark model, `meas` measurements and the gaze C side, `gA` / `gB` the gaze graphs on the NPU, `mm` the gaze attention products on the CPU, `tx` transmit, `jpg` the aiming-picture encode, `per` the frame period, `pmax` the longest period), and `dw` the detector Invokes by kind.
- HEALTH error bits (`we2 health` shows `err`): 0 camera init, 1 camera stall, 2 camera DMA, 3 NPU init, 4 Invoke failed, 5 model missing or wrong I/O, 6 model hash differs, 7 arena too small, 8 JPEG failed, 9 transmit queue full, 10 receive overflow, 11 camera restarted, 12 temperature unreadable, 13 gaze stage off, 14 link receive errors, 15 boot after the stall watchdog, 16 receive path re-armed, 17 boot after a reset while running.

Keep every capture under `runs/bringup/<date>/` with a short note of the conditions (place, light, mount, seat distance). Fill the results table (section 8) as you go.

## 0.1 Restore paths (written before the first flash of either board)

Both restores need only the PC and the board's own USB-C cable. Run them from Windows with a venv that has esptool 5.x, pyserial 3.5 and xmodem 0.4.7. Choose each port by its USB VID:PID and serial number, never by its COM number. The restore files are kept outside git, in `build_orch/restore/` of the working tree that made them; their sizes and SHA-256 are below so a copy from anywhere can be checked.

### Grove Vision AI V2 (WCH CH343 bridge, USB 1A86:55D3)

| file | size | SHA-256 | source |
|---|---|---|---|
| `grove_vision_ai_v2_20250102.img` | 630,784 B | `bf96bc0a9af3adb826521f10284301f3a83df95c37c9efbe59f48c7af00f8345` | Seeed's SSCMA firmware release 20250102, https://github.com/Seeed-Studio/sscma-example-we2/releases/tag/20250102 (the release lists the asset at 630,784 B; the file's MD5 matches the MD5 GitHub stores for it) |

This is the firmware the board shipped with: before the first flash it answered `AT+VER?` with `software 2025.01.02`, `at_api v0`, `hardware 1`, and `AT+INFO?` with an empty model tag. The stock face-detection model at 0x400000 is not kept on disk; SenseCraft AI (https://sensecraft.seeed.cc/ai, Chrome or Edge with Web Serial) writes it and its name tag back.

1. Close every program that holds the Grove's port.
2. Send the stock image with the SDK's xmodem tool at 921600 baud: `python <SDK>\xmodem\xmodem_send.py --port=COMn --baudrate=921600 --protocol=xmodem --file=grove_vision_ai_v2_20250102.img`, with `<SDK>` the Himax SDK clone (`firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2`). If the tool prints "Please press reset button!!", press RESET on the Grove.
3. Check: open the port at 921600 with DTR and RTS false (`tools/hw/grove_probe.py`) and read `AT+VER?`.
4. Optional: deploy the Face Detection model from SenseCraft AI to restore the factory model and its tag.

If the board stops answering, retry at most once: hold BOOT, press RESET, release BOOT, and repeat step 2. If the bootloader itself is damaged, the recovery is Seeed's `we2_iic_bootloader_recover` example from Seeed_Arduino_SSCMA, run from the XIAO over I2C. Both need hands on the board.

### XIAO ESP32-S3 (built-in USB-Serial/JTAG, USB 303A:1001)

| file | size | SHA-256 | source |
|---|---|---|---|
| `xiao_full_8MB_20261205.bin` | 8,388,608 B | `c366ad70882941db1a69c83a809c3dbf7318ca97cebc7ebdaa2f764a14d86b8a` | `esptool read-flash 0 0x800000` of this board (MAC 68:EE:8F:4F:4D:5C) before its first DashPal flash; Seeed's XIAO ESP32-S3 Sense camera demo, identical to the earlier backup made on the Mac |

1. Check the chip: `python -m esptool --chip esp32s3 --port COMn chip-id` must report an ESP32-S3.
2. `python -m esptool --chip esp32s3 --port COMn -b 921600 write-flash 0x0 xiao_full_8MB_20261205.bin`.
3. Check: `read-flash 0 0x10000` and compare with the first 64 KB of the backup.

If the port disappears or the write fails: hold B (BOOT), tap R (RESET), release B, and retry once. Never run `espefuse` burn commands and never enable secure boot or flash encryption: those are the only permanent changes.

## 1. Wiring check (power off)

Check with the multimeter before any power is applied; the board pairs below come from ARCHITECTURE sections 6 and 10, track T6 (vision board pins) and T8a (XIAO pins).

| net | from | to | check |
|---|---|---|---|
| link, XIAO to vision board | XIAO D6 (GPIO43, UART TX) | vision board PB6 (UART1 RX) | continuity; no short to GND or 3V3 |
| link, vision board to XIAO | vision board PB7 (UART1 TX) | XIAO D7 (GPIO44, UART RX) | continuity; no short to GND or 3V3 |
| reset | XIAO D3 (GPIO4) | vision board RESETN | continuity; not shorted to GND (the vision board would stay in reset) |
| buzzer | XIAO D0 (GPIO1) | buzzer +, and vision board PA0 (same net) | continuity; buzzer − to GND; with a magnetic buzzer, its transistor and flyback diode as in `firmware/xiao_esp32s3_sense/PERIPHERALS.md` |
| ground | XIAO GND | vision board GND, buzzer −, IR converter output − | continuity |
| 3.3 V | XIAO 3V3 | vision board VCC_3V3 (tied through a 0 Ω resistor, schematic note H 1.6) | continuity; resistance to GND not near 0 Ω |
| 5 V in | car adapter | vision board USB-C | adapter rated at least 2 A at 5 V; adapter output 5.0-5.25 V with no load |
| IR LEDs | 12 V (or the supply chosen) | IR buck converter in, its output to the IR LED boards | set and measure the converter's output voltage with the LEDs disconnected first; the LEDs do not take power from the vision board |

Do not plug a PC into the XIAO's USB-C while the car adapter feeds the vision board until the schematic check in note H 1.6 is done: the XIAO's USB 5 V may reach the vision board's regulator input, and two 3.3 V regulators may meet at the 3V3 pin. For the first power-ups use one supply: the PC on the vision board's USB-C (bench), or the PC on the XIAO alone (XIAO flashing, vision board unpowered). Record what the schematic allows.

## 2. Flash the vision board

1. Build the shipped variant: `firmware/we2/tools/build.sh --no-image` (a16w8). Check `firmware/we2/build/warnings_ours.txt` is empty and the script ends with "SDK tree unchanged".
2. Make the flash image with the SDK's image tool, a manual step (`firmware/we2/README.md`, "Flash image"): copy `firmware/we2/build/dashpal_vision.elf` into `we2_image_gen_local/input_case1_secboot/` as `EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf`, run `./we2_local_image_gen project_case1_blp_wlcsp.json`, copy `output_case1_sec_wlcsp/output.img` to `firmware/we2/build/output.img`, then remove the tool's output folder and the copied ELF. Check the tool accepts the ELF's NOLOAD SRAM segment (T10 open issue): record its messages.
3. Attach the vision board's USB-C (WSL: attach the CH343 bridge, USB ID `1a86:55d3`, with usbipd). Make a venv with `pyserial 3.5` and `xmodem 0.4.7` and set `FLASH_PY` to its python.
3a. **With the XIAO stacked, park it before every vision-board flash.** The XIAO application's stall rule (`we2_link.c`) pulses the vision board's RESETN 5 s after the last FRAME, then after 10, 20, 40 and 60 s. A vision board in its bootloader sends no FRAME, so the first pulse lands about 5 s into the xmodem transfer: the transfer dies near 45 % and the board boots its old image. This was observed three times on the bench, at blocks 1333, 1404 and 1413 of 3168; the XIAO's `status` counted the pulses. Park the XIAO with the `tools/hw/xiao_flash.py` dry run (its `chip-id --after no-reset` leaves the chip in the ROM bootloader), or unstack it. `tools/hw/grove_flash.py --go` refuses while the XIAO answers its console. Afterwards, any XIAO reset (button, power cycle, or an `--reset` write) starts the application again. Setting `device.we2_reset_pulse 0` in the XIAO's config also stops the pulses, but the tool cannot check it, so parking is the rule.
4. `firmware/we2/tools/flash.sh --port /dev/ttyACM0` sends `output.img` and the four models at their offsets (detector 0x200000, landmark model 0x280000, gaze A 0x400000, gaze B 0x500000). Press the reset button when asked. `--dry-run` prints the command first.
5. Open the vision board's console at 921600 baud (`tools/bringup_log.py capture --port <port> --baud 921600 --out runs/bringup/<date>/we2_boot.log`) and press reset.

Pass: `dashpal_vision 4.0.0`; `landmark variant a16w8; SRAM plan <bytes> of 1970176 B` (the linker's figure for a16w8 is 1,889,088 B); four `arena used` lines and no failure line; `landmark crop: direct` (T1's model puts the input tensor below the frame) or `staging buffer` (both work; record which). The XIAO is not connected yet, so the board sends HELLO every second into the empty line.

## 3. Flash the XIAO

1. In WSL: `. ~/esp/esp-idf/export.sh`, then `idf.py -B build set-target esp32s3 build` in `firmware/xiao_esp32s3_sense`; 0 warnings expected.
2. `.venv/bin/python tools/release_firmware.py` writes the images, `flash_args.txt` and the merged image to `firmware/release/`.
3. On Windows: `firmware\xiao_esp32s3_sense\flash.bat COM<n>` (or `flash.sh` on Linux). The merged image erases NVS (paired phones, re-aim flag, stored orientation); settings and trip logs stay. To keep NVS on later updates, flash the three parts with `flash_args.txt`.
4. `python tools\dms_device.py monitor` and keep it open.

## 4. First power-up of both boards together

Power the vision board (bench supply on its USB-C) with the XIAO on its header, and watch the XIAO console (USB-C to the PC only if section 1 allows both connections; otherwise power the XIAO from the PC and the vision board through the header, as the schematic allows, and record the arrangement). Capture: `tools/bringup_log.py capture --port COM<n> --out runs/bringup/<date>/xiao_first.log`.

Pass:

- `DashPal XIAO ESP32-S3, dms-core 4.0.0` with the reset reason; `link on UART1 at 921600 baud (TX GPIO43 D6, RX GPIO44 D7), RESETN GPIO4 D3`; Bluetooth started; the engine state allocated (no `APP_ENGINE_ERR_NOMEM`).
- `vision board hello: firmware 4.0.0, link v1, frame 640x480, caps ..., models det a464d57f9a6c05aa lm 182823842d26f6d1 gaze 523a29fe6c6b7eae` (the first 8 bytes of each Vela model's SHA-256; gaze is graph A). Measure the time from power to HELLO and from HELLO to the first frame (the state leaves `booting`); the XIAO allows 5 s from HELLO before its first reset pulse.
- State `booting -> no face` (or `calibrating` with a face in view), LED fast blink with no face; boot blip on the buzzer.
- `we2 health`: `link_ver` 1, no error bit other than none, `resets` 0.
- XIAO `stats`: free internal RAM after Bluetooth started at least 40 KB (record the figure; the build leaves 195,781 B (about 196 KB) of DIRAM free, build_prod), PSRAM holds the 1,496,392-byte engine state.

## 5. Link integrity and recovery

1. Idle soak, 30 minutes, a face in view part of the time: capture the XIAO console with `--send "we2 health" --every 60`. Then `tools/bringup_log.py report <file>`.
   - Pass: 0 CRC errors on the XIAO (`link rx ... 0 CRC errors`, `we2 health` `crc` 0), 0 reset pulses, `engine_queue_dropped` 0, no ver or length errors, HEALTH bit 14 (link receive errors) and bit 10 (receive overflow) never set, no `E` lines.
2. The same soak with the aiming stream on (`we2 view test on`, pictures counted only, or a phone streaming, section 6.8) for 10 minutes: VIEW bursts must not cause CRC errors or drops (T8a open issue 7: the UART receive path at 921600 is unmeasured).
3. A flash write on the XIAO during traffic: `set alerts.calib_done_beep 1` then `unset alerts.calib_done_beep` a few times; a flash write stops the XIAO's caches; check no CRC error or dropped FRAME follows.
4. Vision board reset: `we2 reset`. Pass: one RESETN pulse logged; a new HELLO within the time measured in section 4; the XIAO resends the orientation and RUN; STATUS shows camera error for at most the reboot time and then recovers; HEALTH bit 17 (reset while running) set on the new boot.
5. XIAO reset while the vision board runs (press the XIAO's RESET): the XIAO's ROM prints boot text on the link line; the vision board must resynchronise (no lasting error) and answer the XIAO's HELLO_REQ with a HELLO.
6. Silent vision board: hold the vision board's reset button for 10 s. Pass: STATUS camera error after 1 s, the slow-blink LED, a RESETN pulse at 5 s and then at 10, 20 s (back-off), recovery after release.
7. RESETN pulse width: measure the 20 ms low pulse on the scope at the vision board's RESETN pin and check the board resets with it.
8. UART events under load: during step 2 run `set alerts.calib_done_beep 1` / `unset alerts.calib_done_beep` in a loop for 1 minute (NVS and LittleFS writes stop the caches while VIEW bursts arrive). The XIAO reads every buffered byte on each UART event and every 20 ms (`uart_drain.h`), so a dropped driver event loses no byte. Pass: no lasting run of failed packets (CRC or timeout errors stop when the writes stop), every FRAME reaches the engine (`engine_queue_dropped` 0, frame counts within 2 % of the vision board's).
9. Task watchdog: the reset reason after any spontaneous XIAO reboot is in `trip.json`; "task watchdog" means the engine or the link task stopped for 10 s, a finding to report with the console log before it.

## 6. Ordered tests on the bench and in the car

Each test gives how to run it, what passes and which logs to read. Record every number.

### 6.1 Memory and arenas on the target

- Read the vision board's `arena used` lines. Pass: the detector and the gaze graphs fit below the frame (no `exceeds` line); the persistent use of each model is under its reserve in `dpv_config.h` (detector 4 KiB, landmarks 4 KiB, gaze A 28 KiB, gaze B 40 KiB; host upper bounds 1,039, 1,039, 23,290 and 35,175 B).
- XIAO: `stats` and the status line's free RAM over a 30-minute session with Bluetooth connected. Pass: internal RAM never under 24 KB (the Bluetooth shutdown rule), no engine ring overflows or lost events.

### 6.2 Per-stage timing against the Vela estimates

- Face in view at the bench, steady light, 5 minutes; capture the XIAO console (the timing lines arrive as `vision board: tim ...`) or the vision board's console. Run `tools/bringup_log.py report <file> --variant a16w8`.
- The report lists each stage's median and maximum against its estimated range (detector 16.5-17.6 ms per run, crop 14.9-27.8 ms, landmarks 93.3 ms, measurements 3.4-6.4 ms, gaze A 6.3 ms, matrix products 1.5-3.8 ms, gaze B 8.0 ms, transmit under 0.1 ms; period 158-205 ms; the detector and letterbox parts scaled by the measured detector runs per frame).
- Pass: no failure, and each stage either inside its range or explained (a stage above its estimate is a finding to report, not a failure to hide). The frame period must stay under 225 ms on average (above it the gaze model never skips; the engine holds a gaze for at most 0.25 s), `pmax` under 1 s (the engine's stall limit), and `gz` equal to `n` on the a16w8 build (the no-gain guard keeps the gaze on every frame when the frame is capture-bound).
- Repeat with no face in view (expect `dw` about 3 acquisition-window runs per frame) and after 3 s with no face (the orientation search adds a fourth run).
- HEALTH carries the mean detector, landmark and gaze times each second: `we2 health` (`det`, `lm`, `gaze` in 0.1 ms) must agree with the timing line.

### 6.3 Sensor frame rate

- The timing line has no sensor-period field. On the a16w8 build the next capture starts after the landmark model, so `wait` is one to two sensor frame times. Read `wait` with a face in view: about 33-67 ms means a 30 fps sensor, as the estimates assume; much longer means a slower sensor mode, which lowers every frame-rate estimate. Confirm the mode from the sensor set-up in `firmware/we2/app/dashpal_vision/cis_sensor/` and, if needed, by filming a phone stopwatch through the aiming picture.
- Pass: record the sensor rate; the estimate tables must be redone with it if it is not 30 fps.

### 6.4 End-to-end frame rate

- From the same capture: the XIAO status line's `<n> frames in <s> s` (frames that reached the engine) against the vision board's `fps` in the same line and the timing line's `fps`, and the phone's STATUS frame rate. With a sniffed link (section 6.11) the FRAME capture times give the same figure.
- Pass: the engine receives every FRAME the vision board sends (rates within 2 %); record the frame rate with a face (estimate 4.8-6.3 fps), with no face (estimate 6.3-10.9 fps) and with a phone connected and streaming.

### 6.5 Aiming picture sizes

- `we2 view test on` for 2 minutes in daylight, then in a dark cabin with the IR LEDs on, then with the camera turned a quarter-turn (portrait picture). Read `we2 health` `view_test` (`pictures`, `max_bytes`) and the HEALTH bit 8 (JPEG failed). A sniffed link gives each picture's size without its content, and shows pictures the vision board skipped as gaps in the rate (it skips a picture that stays over 6144 bytes with both tables).
- Pass: every picture at most 6144 bytes, no skipped pictures or each explained, about 4 pictures a second, no JPEG error, and no extra CRC errors. Then with the RoadWise app (section 6.9): the picture shows upright, as a 128 x 128 square at every mount quarter-turn, with the aim score and hint.

### 6.6 Temperature and HEALTH over 30 minutes in a hot car

- Park in the sun, the device mounted as in use, the IR LEDs covered so they switch on if the cabin is dark enough (or test once by day and once by night). Capture 30 minutes: `tools/bringup_log.py capture --port COM<n> --send "we2 health" --every 60 --out heat.log`. Measure the cabin air and the board surfaces (HX6538, XIAO, IR converter) every 5 minutes.
- Pass: the HX6538 temperature (status line and `we2 health`) settles and stays under 80 °C (no overheat pause); record the steady value and the cabin temperature. If it reaches 80 °C, check the pause (STATUS paused, triple-blink LED, phone shows paused) and the resume below 70 °C; that is then a finding for the enclosure. The frame rate must not drop during the soak (record it every 5 minutes).

### 6.7 Current draw

Measure with the USB-C meter at the vision board's input and the clamp or inline meter on the 12 V side; record each case for 60 s (minimum, mean, maximum):

| case | how |
|---|---|
| booting | from power-on to the first frame |
| no face, Bluetooth advertising | camera covered |
| face tracked, Bluetooth advertising | a person at the seat |
| face tracked, phone connected, aiming stream on | RoadWise setup or re-aim |
| face tracked, critical alert on the buzzer | `beep`, or a staged eye closure |
| paused (`sleep` on the XIAO pauses the vision board first) | after `sleep` |
| IR LEDs on, at night | the IR converter's input and output current separately |

- Pass: no brownout reset on either board during every case (XIAO `trip.json` reset reason; the vision board's `reset cause` line; HEALTH bit 17). On the scope, the 3.3 V rail stays at or above 3.0 V during Bluetooth connection events with the NPU running and the buzzer on.
- Cold crank: with the device on the car's 12 V socket, crank the engine (a cold start if possible) five times with the scope on the XIAO's 3.3 V pin, triggered on a fall below 3.1 V. The XIAO's brownout reset is set at about 2.98 V (level 3, sdkconfig) because its flash and octal PSRAM need 3.0 V. Pass: either the rail stays above 3.0 V, or it falls below about 2.98 V and the XIAO resets (`trip.json` reset reason "brownout") and recovers. A sag that stays between about 2.98 and 3.0 V for more than a few microseconds without a reset is a finding for the supply (the chip then runs just under its flash and PSRAM rating). The 600 mA rating of the vision board's 3.3 V regulator is checked against the measured 5 V input current (record the margin). Compute how long the parked draw would take to drain a 60 Ah battery to half, for the "live 12 V socket" limit in PROD_SPEC.

### 6.8 Bluetooth pairing and the RoadWise app

- Follow `docs/HARDWARE_VALIDATION.md` sections 1 to 5 (pairing and the 10 s target, the setup hold and security, the aiming picture, re-aim and the camera's flag, the recovery gesture, reconnect, alert confirm latency, the aim watch at speed, tone distinctiveness, Bluetooth internal RAM). Its pass criteria apply unchanged.
- 4.0 checks on top: INFO and the Device Information Service report firmware 4.0 (`dms-core 4.0.0`); STATUS shows `paused` while the aiming picture runs and the dashcam recalibrates when it stops; every aiming start sets the orientation back to automatic (`we2 health` orient auto, then locked again within about 5 s of seeing the face); STATUS `temp_c` and `fps_x10` follow the vision board's HEALTH; the RoadWise e2e flows (setup, recalibrate, "Adjust DashPal's camera") work as in the app's spec.
- Aiming picture orientation (LINK_PROTOCOL.md "Aiming frames"): with the camera normal, upside down and sideways both ways, start the picture with a face in view (a printed face photo, or `tools/hw/inject_face.py` stills on the console twin). Pass: the picture is upright within about 0.3 s of the first frame with the face (host device-path estimate: by the 2nd frame in half the cases, by the 6th in 90 %), it never turns again while the face stays, a face photo tilted 30 to 45 degrees does not turn it, and turning the camera a quarter-turn while the picture runs turns it upright within about 1.5 s. The picture rate drops by about one frame in 8 (frames that check another quarter-turn send no picture).

### 6.9 Mount orientations

For each mount: normal, upside down, sideways with the camera's top to the driver's left, and to the right. Power on with the driver in view, then reboot once.

- Pass: within about 5 s of the face being in view (3 s search plus 2 s lock; with roll correction, a sideways face may lock sooner) `we2 health` shows the right quarter-turn with `locked` 1, and the XIAO logs storing it; after a reboot the stored quarter-turn is sent at HELLO and the face is found at once. The aiming picture is upright in the app. A scripted look left, right, up and down (2 s each, then back) gives `GLANCE` events (or, with a sniffed link, gaze deviations) in the right directions for every mount.
- Turning the camera to another quarter-turn while it runs, without re-aiming: the locked quarter-turn is not searched again; a face found turned sideways moves it only after 30 s (roll correction while locked). Record whether the face is lost or the quarter-turn moves, and the time to `CAMERA_AIM`. A move must give `CALIBRATION_RESET` and then `CALIBRATED` again after 30 s of face time at 20 km/h or more (or without a speed); no warning may appear while the driver looks ahead. A re-aim from the app restores the face.
- Sideways slump (bench, a person playing it): roll the head about 70 degrees for 10 s while the device is locked. Pass: the quarter-turn does not move (`we2 health` orient unchanged).

### 6.10 Day and night (infrared)

- Daylight, dusk and night with the IR LEDs on; with and without glasses and sunglasses. Use a sniffed link (section 6.11) or the aiming picture to see the scene.
- Pass: by night the infrared flag is set on most frames (`infrared_share` in the report), the face is found and tracked at the seat, the eyes are readable (no `MONITORING_LIMITED`) without sunglasses, and STATUS stays `monitoring` (head-only included). Record when the IR LEDs switch on (light level) and whether the status LED lights the driver's face in the camera (note A: check it does not).

### 6.11 Face acquisition at the real seat distance

- Fit the listen-only adapter: its RX to the vision board's TX net (PB7 / XIAO D7), its GND to the device's GND, its TX left unconnected. `tools/bringup_log.py sniff --port <adapter port> --out seat.jsonl` while a driver sits in the normal seat position, then leans back, forward and to each side, 2 minutes each; repeat by night.
- Read `tools/bringup_log.py report seat.jsonl`: the IOD percentiles (`iod_px_p5_p50_p95`), the face share and the detector runs per frame. Measure the eye-to-camera distance with the tape.
- Pass: the face is found on at least 95 % of frames with the driver seated and facing the road (T11 host result: 95-96 % at IOD 40-90 px); record the IOD at the seat. This also fixes the real lens: the IOD at a measured distance gives the focal length (IOD = f x 0.063 m / distance, for a frontal face). Write the measured focal length into `device.lens_fx` / `lens_fy` if it differs from the default estimate, and report whether the face size is inside the aim watch's "size" limits (0.072-0.090 frame widths: 46-58 px).
- A passenger in the back seat while the driver looks away: no wrong-face frames for the first 60 s (the driver-size rule).

### 6.12 Scripted attention test

On a quiet road with a driver and a co-driver, the phone recording a drive (speed known), the device calibrated (wait for `CALIBRATED`, 30 s of face time). The co-driver gives the cues and keeps the time; the driver looks away only when it is safe, to a target the co-driver names (the passenger footwell, the centre console, out of the side window).

| run | speed | look away for | expected |
|---|---|---|---|
| 1 | 50 km/h or more | 2 s, five times | `GLANCE` events (2 s or more), no warning |
| 2 | 50 km/h or more | 3.5 s, three times | `LONG_GLANCE` at 2.5 s each time (the second within 15 s of the first logs silent) |
| 3 | 20-50 km/h | 3 s, three times | no warning (the 3.5 s tier), `GLANCE` logged |
| 4 | 20-50 km/h | 5 s, three times | `LONG_GLANCE` at 3.5 s |
| 5 | phone not recording (speed unknown) | 3.5 s and 5 s | `LONG_GLANCE` at 2.5 s |
| 6 | below 20 km/h (known) | 5 s | no warning, `GLANCE` logged |
| 6a | stopped (known 0 km/h), then 50 km/h or more | read a phone on the lap for 90 s while stopped, then drive looking ahead | no warning after driving off: the centre does not learn below 20 km/h |
| 6b | 50 km/h or more | an eyes-only look at the passenger side for 5 s with normal blinking | `LONG_GLANCE` at 3.0 s (a blink does not end the glance) |
| 7 | 50 km/h or more | many 2 s glances adding to 10 s within 30 s | `VATS` |
| 8 | 50 km/h or more | stay away after the warning (the co-driver watches the road) | `UNRESPONSIVE` (no return) 3 s after the warning, only on a closed road or parked with a simulated speed |

- Pass: every expected event appears with its timing within one frame period (about 0.2 s) plus the 0.3 s blip tolerance, the sound plays on the buzzer (with or without a phone), and no warning appears without a look away. Write down the onset times from `events.jsonl` (`t_start`, `t`) and the co-driver's stopwatch.

### 6.13 Scripted drowsiness test (parked)

Parked, engine off, the phone not recording a drive (speed unknown: the closure alerts sound at any speed). Note the 30 s arming: the closure alerts stay silent until the open-eye level rests on 30 s of eye data in the trip (about 31-48 s of face time at the estimated frame rates).

1. Right after power-on, before 30 s of face time: close the eyes for 4 s. Expected: no `MICROSLEEP` or `SLEEP` (not armed yet); the "live" flag and blinks still work.
2. After 60 s of normal eyes-open sitting: close the eyes for 2 s, then 4 s, then 7 s. Expected: `MICROSLEEP` at 1.5 s, `SLEEP` at 3.0 s, `UNRESPONSIVE` (eyes closed) at 6.0 s, the critical sound stepping up every 2 s, cleared after 1 s of open eyes looking at the road.
3. Look down at the lap with lowered lids for 4 s. Expected: no `MICROSLEEP` or `SLEEP` (look-down suspension); the glance counts as off-road.
3a. A nod: close the eyes with the head upright, then let the head drop forward about 1 s later and keep it down for 5 s. Expected: `MICROSLEEP` at 1.5 s and `SLEEP` at 3.0 s from the closure (the head drop after the onset holds nothing back).
3b. Close the eyes for 5 s while a hand passes in front of the face twice (one or two lost frames each time). Expected: `MICROSLEEP`, `SLEEP` as in step 2 (a gap of up to 1 s inside a closure keeps it open).
4. Leave the seat for 15 s and come back, then close the eyes for 4 s at once. Expected: no closure alert (the open level is re-learned after a 10 s absence); after 30 s more of eye data a 2 s closure alerts again.
5. A forced recalibration (3 s button hold), then a 4 s closure at once: no closure alert until re-armed.
6. Yawn for 4 s three times: `YAWN` events.
7. With a sniffed link, record the EAR (`lid`) values with eyes open, half closed and closed: they set the closure levels' real margins on this camera.

Pass: each expected event appears or stays away as written; record the times. A missing or extra alert is a finding.

### 6.14 One-hour awake-drive false-alarm log

- An alert driver drives for 1 hour on mixed roads (city and highway), by day; then once by night with the IR LEDs. The phone records the drive. The driver behaves normally (mirrors, instruments, normal glances) and the co-driver notes every real long look away.
- Afterwards pull the trip (`python tools\dms_device.py pull`) and list the events from `events.jsonl`.
- Pass against the design budget (ARCHITECTURE section 7): distraction warnings without a real off-road glance behind them under 1 per hour; drowsiness advisories (`FATIGUE_DROWSY`) on the alert driver under 1 per hour; `MICROSLEEP` / `SLEEP` on the alert driver under 0.1 per hour (none in the hour). Count `CAMERA_AIM`, `MONITORING_LIMITED` and `CAMERA_BUMP` too. Every alert that the co-driver did not see a reason for is a false alarm in this count.

### 6.15 Gaze noise at the device frame rate

- The engine's `decision.noise_deg` (the on-road gaze noise that sets the minimum zone size) was measured with the outlier guard at 15 fps; the guard is now a 3-frame median at any frame rate. With a sniffed link (section 6.11) record 5 minutes of a driver looking ahead at the bench and by day in the car, and compute the on-road spread of the gaze deviation after the guard (the engine's `dev_yaw` / `dev_pitch`, from the sniffed FRAMEs fed to `dms.engine.Engine`; that script is not written yet, section 7). Pass: record the measured noise per axis; if 3 times the noise exceeds the zone size from the gain, the configuration's `noise_deg` must be updated (architecture section 7).

## 7. Known gaps in the bring-up tooling

- The gaze graphs' NPU outputs against `firmware/we2/models/gaze_golden.json` (T10 open issue 1) need a debug build that feeds the golden frames to the gaze stage on the board; it does not exist yet. Until then the end-to-end checks (sections 6.9 and 6.12) are the only check of the NPU's gaze outputs.
- The XIAO console has no per-frame output; per-frame values (IOD, eye openness, the infrared flag, gaze) come only from the listen-only link adapter (`tools/bringup_log.py sniff`).
- The sensor's frame period is not logged directly (section 6.3).
- No script yet feeds sniffed FRAMEs (`tools/bringup_log.py sniff` output) to the Python engine for the gaze-noise measurement of section 6.15.

## 8. Results table

Copy this table into the bring-up report and fill it in. Every row says measured or not done.

| check | section | result | log file |
|---|---|---|---|
| wiring and supply arrangement | 1 | | |
| vision board boot lines, image tool messages | 2 | | |
| power to HELLO, HELLO to first frame (s) | 4 | | |
| model hashes in HELLO | 4 | | |
| XIAO free internal RAM after Bluetooth (KB) | 4, 6.1 | | |
| CRC errors / reset pulses in 30 min (idle, aiming) | 5 | | |
| recovery after `we2 reset`, XIAO reset, held vision board reset | 5 | | |
| arenas used on the target | 6.1 | | |
| stage medians against estimates (ms) | 6.2 | | |
| sensor frame rate | 6.3 | | |
| end-to-end fps: face / no face / phone streaming | 6.4 | | |
| aiming picture max bytes, skipped, rate | 6.5 | | |
| HX6538 steady temperature in a hot car, cabin temperature | 6.6 | | |
| current: 5 V input per case, 12 V side, IR converter, 3.3 V rail minimum | 6.7 | | |
| HARDWARE_VALIDATION sections 1-5 | 6.8 | | |
| orientation lock time per mount, glance directions | 6.9 | | |
| night: infrared share, eyes readable | 6.10 | | |
| IOD at the seat, measured focal length, face share | 6.11 | | |
| scripted attention runs 1-8 | 6.12 | | |
| scripted drowsiness steps 1-7 | 6.13 | | |
| one-hour awake drive: false warnings, advisories, closure alerts per hour | 6.14 | | |
