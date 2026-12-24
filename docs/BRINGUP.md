# Bring-up and hardware checks

Use this plan to flash and check a DashPal device: the vision board, the control board, the link between them, and the detection of an inattentive or drowsy driver. It covers the frame rate, temperature, and current. The Bluetooth and phone checks are in [`HARDWARE_VALIDATION.md`](HARDWARE_VALIDATION.md).

Do the sections in order, because each one relies on the ones before it. If a check fails, save its log and continue with the checks that don't depend on it. Don't change a threshold to make a check pass. Copy the table in [section 8](#8-record-the-results) into your report to record the results.

## 1. Prepare

### Equipment

- The device: the vision board with its OV5647 camera, the control board on its header, a passive buzzer, and the infrared LEDs with their step-down converter
- A PC with this repository. The builds need Linux or WSL.
- A multimeter, and an oscilloscope for the 3.3 V rail and the serial lines
- A USB-C power meter, and a DC clamp meter or an inline ammeter for the 12 V side
- A thermometer with a probe
- A 3.3 V USB-UART adapter to listen to the link. Sections 5.11, 5.13, and 5.15 need it.
- A phone with the RoadWise app
- A tape measure, a stopwatch, and a second person for the checks in the car

### Tools

| Tool | Use |
|---|---|
| `tools/dms_device.py` | Control board commands and file downloads over USB |
| `tools/bringup_log.py capture` | Writes the console of either board to a file, with the PC's time on each line. `--send "we2 health" --every 60` also sends a command at an interval. |
| `tools/bringup_log.py sniff` | Decodes the vision board's transmit line and writes one JSON line per message. It counts the size of aiming pictures but never writes their data. |
| `tools/bringup_log.py report` | Summarizes the captured files: stage times, frame rate, link errors, resets, temperatures, free memory, and face size. It lists problems but doesn't decide whether a check passes. |
| `firmware/we2/tools/`, `tools/we2/build_f4_candidate.sh` | Build and flash the vision board ([README](../firmware/we2/README.md)) |
| `tools/release_firmware.py`, `firmware/xiao_esp32s3_sense/flash.sh` and `flash.bat` | Package and flash the control board ([README](../firmware/xiao_esp32s3_sense/README.md)) |

Save each capture in `runs/bringup/<date>/`, with a note of the place, light, mount, and seat distance.

### Logs

| Source | What it prints |
|---|---|
| Control board console | Log lines with a time in milliseconds, one JSON line for each event, and a `status:` line every 10 seconds |
| Vision board console, 921,600 baud | Startup lines, then a `tim` line every 10 seconds. [Read the log](../firmware/we2/README.md#read-the-log) explains the fields. |
| Control board console, `vision board:` lines | The vision board's log, received over the link |
| `we2 health` | The vision board's last health report. [`LINK_PROTOCOL.md`](LINK_PROTOCOL.md#error-bits) lists the error bits in `err`. |

### Back up and restore the boards

Before you flash a control board that has other firmware, make a backup:

```
python -m esptool --chip esp32s3 --port COM<n> read-flash 0 0x800000 control_board_backup.bin
```

To restore it:

```
python -m esptool --chip esp32s3 --port COM<n> -b 921600 write-flash 0x0 control_board_backup.bin
```

If the port disappears or the write fails, hold **B**, tap **R**, release **B**, and try again. Don't burn eFuses, and don't turn on secure boot or flash encryption. Those changes are permanent.

You can't read the vision board's flash. To restore it, use the stock image from [Seeed's SSCMA firmware release 20250102](https://github.com/Seeed-Studio/sscma-example-we2/releases/tag/20250102):

| File | Size | SHA-256 |
|---|---|---|
| `grove_vision_ai_v2_20250102.img` | 630,784 B | `bf96bc0a9af3adb826521f10284301f3a83df95c37c9efbe59f48c7af00f8345` |

1. Close every program that uses the vision board's port, and [park the control board](#park-the-control-board).
2. Send the image. When the tool asks, press reset.

   ```
   python firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2/xmodem/xmodem_send.py --port=COM<n> --baudrate=921600 --protocol=xmodem --file=grove_vision_ai_v2_20250102.img
   ```

3. Read the version with `AT+VER?`. The reply contains `2025.01.02`. `tools/hw/grove_probe.py` sends this command.
4. To restore the stock face detection model too, deploy it from [SenseCraft AI](https://sensecraft.seeed.cc/ai).

If the board doesn't answer, hold BOOT, press RESET, release BOOT, and send the image again. If the bootloader is damaged, use Seeed's `we2_iic_bootloader_recover` example from the Seeed_Arduino_SSCMA library, which runs on the control board.

## 2. Check the wiring

Check these connections with the multimeter while the power is off:

| Net | From | To | Check |
|---|---|---|---|
| Commands | Control board D6 (GPIO43) | Vision board PB6 | Connected. No short to GND or 3V3. |
| Measurements | Vision board PB7 | Control board D7 (GPIO44) | Connected. No short to GND or 3V3. |
| Reset | Control board D3 (GPIO4) | Vision board RESETN | Connected. No short to GND, which would keep the vision board in reset. |
| Buzzer | Control board D0 (GPIO1) | Buzzer signal, and vision board PA0 | Connected, and the buzzer is wired as in [`PERIPHERALS.md`](../firmware/xiao_esp32s3_sense/PERIPHERALS.md) |
| Button | Control board D1 (GPIO2) | Button, and vision board PB11 | Connected to GND only while you press the button |
| Status LED | Control board D2 (GPIO3) | LED, and vision board PB8 | Connected. No short to GND or 3V3. |
| Ground | Control board GND | Vision board GND, buzzer, infrared converter output | Connected |
| 3.3 V | Control board 3V3 | Vision board 3.3 V | Connected. The resistance to GND isn't near 0 ohms. |
| 5 V input | Car adapter | Vision board USB-C | The adapter is rated for at least 2 A, and gives 5.0 to 5.25 V without a load |
| Infrared LEDs | 12 V supply | Step-down converter, then the LEDs | The output voltage is set before you connect the LEDs. The LEDs take no power from the vision board. |

> **Caution:** Don't connect a PC to the control board's USB-C port while the car adapter powers the vision board. The two 5 V supplies and the two 3.3 V regulators can meet on the header. Use one supply at a time.

## 3. Flash both boards

### Park the control board

When the control board gets no frame for 5 seconds, it resets the vision board, and repeats this after 10, 20, 40, and then every 60 seconds. A vision board that is being flashed sends no frames, so the reset stops the transfer at about 45%, and the board starts its old image.

Before you flash the vision board, start the control board in its ROM bootloader: hold **B**, tap **R**, and release **B**. You can also unstack it. After the transfer, press **R** to start its app again.

### Flash the vision board

1. Build the production image and flash it with all eight models. Follow [Build the production image](../firmware/we2/README.md#build-the-production-image) and [Flash the board](../firmware/we2/README.md#flash-the-board).
2. Capture the console, and press the vision board's reset button:

   ```
   python tools/bringup_log.py capture --port <port> --baud 921600 --out runs/bringup/<date>/vision_boot.log
   ```

Pass:

- The build script finishes without an error.
- The log has `dashpal_vision 4.0.0`, and `landmark variant a16w8; SRAM plan 1885504 of 1970176 B`.
- The log has four `arena used` lines for the base models, four `f4 part=` lines with `load=0`, `f4 ready=1 hash=1111`, and `f4 boot lm=192`.
- The log has no `failed`, `exceeds`, or `gaze stage off` line.

### Flash the control board

Follow [Build, release, and flash](../firmware/xiao_esp32s3_sense/README.md#build-release-and-flash). The merged image erases the paired phones, the re-aim flag, and the stored orientation. It keeps the settings and trip logs.

## 4. Check the boards together

### Start both boards

Power the device from the vision board's USB-C port, and capture the control board's console:

```
python tools/bringup_log.py capture --port <port> --out runs/bringup/<date>/control_first.log
```

Pass:

- The console prints `DashPal XIAO ESP32-S3` with the version and reset reason, and `link on UART1 at 921600 baud (TX GPIO43 D6, RX GPIO44 D7), RESETN GPIO4 D3`.
- The console prints `vision board hello: firmware 4.0.0, link v1, frame 640x480`, with the model hashes `det a464d57f9a6c05aa lm 182823842d26f6d1 gaze 523a29fe6c6b7eae`. These are the hashes of the base models.
- The state changes from `booting` to `no face`, or to `calibrating` with a face in view. The LED changes from a slow blink to a dim light.
- `we2 health` shows `link_ver` 1, no error bits, and `resets` 0.
- `stats` shows at least 40 KB of free internal memory after Bluetooth starts.

Record the time from power-on to the HELLO line, and from there to the first frame. The control board waits 5 seconds after HELLO before its first reset pulse.

### Check the link

1. **Run for 30 minutes** with a face in view part of the time. Capture the control board's console with `--send "we2 health" --every 60`, and then run `python tools/bringup_log.py report <file>`. Pass: no CRC, version, or length errors, no reset pulses, `engine_queue_dropped` 0, HEALTH bits 10 and 14 never set, and no error lines.
2. **Run for 10 minutes with the aiming picture.** Send `we2 view test on`, or start the picture on a phone. Pass: the same as step 1.
3. **Write to flash during step 2.** Repeat `set alerts.calib_done_beep 1` and `unset alerts.calib_done_beep` for one minute. A flash write stops the control board's caches. Pass: link errors stop when the writes stop, `engine_queue_dropped` is 0, and both boards count the same number of frames within 2%.
4. **Reset the vision board** with `we2 reset`. Pass: the log has one reset pulse and a new HELLO, and the camera error clears after the restart. HEALTH bit 17 is set.
5. **Reset the control board** with its button while the vision board runs. Pass: the vision board skips the control board's boot text and answers with a HELLO.
6. **Silence the vision board.** Hold its reset button for 40 seconds. Pass: the control board reports a camera error after 1 second, and the LED shows two bright flashes every 2 seconds. Reset pulses come after 5 seconds, then 10 and 20 seconds later. The device recovers when you release the button.
7. **Measure the reset pulse** at the vision board's RESETN pin. Pass: it is low for 20 ms, and the board resets.

If the control board restarts by itself, read the reset reason in `trip.json`. `task watchdog` means that a task stopped for 10 seconds.

## 5. Check the device on the bench and in the car

Record every number that you measure.

The device stands by when it isn't in a drive. For the checks without a drive, send `test` on the console or press the button five times to turn on test mode. The device then monitors all the time and ignores the phone's speed. Test mode ends when the device turns off.

### 5.1 Memory

- Pass: the vision board prints no `exceeds` line at startup.
- Watch the free memory in the control board's status line for 30 minutes with a phone connected. Pass: the free internal memory stays above 24 KB, where Bluetooth turns off, and `stats` shows no lost events.

### 5.2 Stage times

1. Capture the vision board's log for 5 minutes with a face in view and steady light.
2. Run `python tools/bringup_log.py report <file>`.
3. Compare the stages with [Frame time](../firmware/we2/README.md#frame-time). Ignore the estimates in the report, because they are for the plain build.
4. Repeat with no face in view. The board then makes about three detector runs per frame (`dw`).

Pass: each stage is close to the table, or you can explain the difference. The longest frame (`pmax`) is under 1 second, because the control board reports a camera error at 1 second. The gaze runs on every frame with a face.

### 5.3 Sensor frame rate

The production image sets the sensor to 1312 lines per frame, which is calculated as 24 frames per second. The boot log shows `sensor vts=1312 aec=1308` with `ok=1`. No tool reports the sensor's real frame time at these settings. Check that `wait` in the timing line stays at a few milliseconds with a face in view. A slower sensor makes it longer.

### 5.4 Frame rate

Compare the vision board's `fps` with the `frames in` count of the control board's status line, and with the rate on the phone.

Pass: the control board receives every frame, within 2%. Record the rate with a face, without a face, and with the aiming picture on. On the bench, with a still face, the vision board ran at 13.6 frames per second.

### 5.5 Aiming picture

1. Send `we2 view test on` for 2 minutes in daylight, and then in a dark car with the infrared LEDs on.
2. Read `view_test` in `we2 health` for the number of pictures and the largest size. Read `vision board: pic` lines for the size of the last picture.

Pass: every picture is under 6,144 bytes, HEALTH bit 8 (picture failed) stays clear, and the link has no new CRC errors. Record the picture rate. The control board asks for 30 per second, and the vision board sends at most one per camera frame.

Then check the orientation with a face in view, or a printed photo of a face:

- Start the picture with the camera normal, upside down, and on each side. Pass: the picture turns upright within about 0.3 seconds of the first frame with the face, and doesn't turn again while the face stays.
- Turn the camera by a quarter turn while the picture runs. Pass: the picture turns upright within about 1.5 seconds.
- Tilt the photo by 30 to 45 degrees. Pass: the picture doesn't turn.

### 5.6 Temperature

1. Park in the sun with the device mounted as in use.
2. Capture the control board's console for 30 minutes with `--send "we2 health" --every 60`.
3. Every 5 minutes, measure the air in the car and the surface of the vision board's chip, the control board, and the infrared converter.
4. Repeat at night with the infrared LEDs on.

Pass: the vision board's temperature settles below 80 °C, and the frame rate doesn't drop. At 80 °C (`device.overheat_c`), the device pauses, the LED flashes three times every 3 seconds, and the phone shows the pause. It continues below 70 °C (`device.overheat_clear_c`). If the device reaches 80 °C, record the result as a finding for the enclosure.

### 5.7 Current

Measure the current at the vision board's USB-C port and on the 12 V side. Record the lowest, mean, and highest value over 60 seconds for each case:

| Case | How |
|---|---|
| Starting | From power-on to the first frame |
| No face | Cover the camera |
| Face tracked | A person sits in the seat |
| Face tracked, phone connected, aiming picture on | Start a re-aim in the app |
| Alert sounding | Send `beep` |
| Off | Send `sleep` |
| Infrared LEDs on, at night | Measure the converter's input and output |

Pass: neither board restarts in any case, and the 3.3 V rail stays at 3.0 V or more. Check the reset reason in `trip.json`, and the vision board's `reset cause` line. The vision board's 3.3 V regulator is rated for 600 mA. Record the margin.

If the socket stays on while the car is parked, use the current in the Off case to calculate how long the battery lasts.

**Cold start:** connect the device to the car's 12 V socket and start the engine five times. Trigger the oscilloscope on the control board's 3.3 V pin below 3.1 V. The control board resets below about 2.98 V, but its flash and PSRAM need 3.0 V. Pass: the rail stays above 3.0 V, or the control board resets with the reason `brownout` and recovers. A drop that stays between 2.98 V and 3.0 V without a reset is a finding for the supply.

### 5.8 Bluetooth and the phone

Do the checks in [`HARDWARE_VALIDATION.md`](HARDWARE_VALIDATION.md). Also check these points:

- The phone shows firmware version 4.0.
- While the aiming picture runs, the state is `paused`. When it stops, the device calibrates again.
- Each aiming picture starts with the orientation on automatic. When the picture stops, `we2 health` shows the orientation as locked, if the camera saw the face for at least 1 second.
- The temperature and frame rate on the phone match `we2 health`.

### 5.9 Mount orientation

Do these checks with the camera normal, upside down, and on each side:

1. Turn the device on with the driver in view. Pass: within about 5 seconds, `we2 health` shows the correct quarter turn and `locked` 1.
2. Restart the device. Pass: it uses the stored quarter turn and finds the face at once.
3. Look left, right, up, and down for 2 seconds each. Pass: each `GLANCE` event has the correct direction.

Then check a locked orientation:

- Turn the camera by a quarter turn without a re-aim. The device keeps the old quarter turn, or moves it after 30 seconds if it still finds the face. After a move, it logs `CALIBRATION_RESET`, and `CALIBRATED` after 30 seconds of face time. Pass: no alert sounds while the driver looks ahead, and a re-aim in the app fixes the picture.
- Tilt your head by about 70 degrees for 10 seconds. Pass: the quarter turn doesn't change.

### 5.10 Day and night

Test in daylight, at dusk, and at night with the infrared LEDs on. Test with no glasses, with glasses, and with sunglasses. Use a captured link (section 5.11) to read the flags.

Pass: at night, most frames have the infrared flag (`infrared_share` in the report), the device tracks the face, and `MONITORING_LIMITED` doesn't appear without sunglasses. Record the light level at which the infrared LEDs turn on. Check that the status LED doesn't light the driver's face in the picture.

### 5.11 Face size at the seat

1. Connect the USB-UART adapter: its RX to control board D7, and its GND to the device's GND. Leave its TX open.
2. Run `python tools/bringup_log.py sniff --port <port> --out seat.jsonl`. The driver sits normally, and then leans back, forward, and to each side, for 2 minutes each. Repeat at night.
3. Run `python tools/bringup_log.py report seat.jsonl`, and measure the distance from the eyes to the camera.

Pass: the device finds the face on at least 95% of frames while the driver faces the road. Record the eye distance (`iod_px`). The aim score's size part is 0 at 46 px and full at 58 px.

For a face that looks straight at the camera, the focal length in pixels is about `iod_px` x distance / 0.063 m. If it differs from the lens setting, set `device.lens_fx` and `device.lens_fy`.

With a passenger in the back seat, the driver looks away for 60 seconds. Pass: the device doesn't switch to the passenger.

### 5.12 Attention

> **Warning:** Do these checks on a quiet or closed road. The second person gives the cues, watches the road, and keeps the time. The driver looks away only when it is safe.

Start a drive on the phone, so that the device knows the speed. Wait for `CALIBRATED`, which takes 30 seconds of face time at 20 km/h or more.

The time before a `LONG_GLANCE` alert depends on how far the driver looks away. [`THRESHOLDS.md`](THRESHOLDS.md) has the full rules.

| Direction | Limit at 50 km/h or more, or without a speed |
|---|---|
| Left or right, up to 20 degrees | 3.5 s |
| Left or right, 30 degrees | 3.1 s |
| Left or right, 45 degrees | 2.6 s |
| Left or right, 60 degrees | 2.0 s |
| Left or right, 73 degrees or more | 1.5 s |
| Up | 3.5 s |
| Down, up to 25 degrees | 2.0 s |
| Down, 35 degrees or more | 1.5 s |

At a known speed below 50 km/h, each limit is 1 second longer.

Except in run 9, leave at least 30 seconds between two looks away. Otherwise their total can cause a `VATS` alert.

| Run | Speed | Action | Expected |
|---|---|---|---|
| 1 | 50 km/h or more | Look about 30 degrees to the side for 2.3 s, five times | `GLANCE`, no alert |
| 2 | 50 km/h or more | Look about 60 degrees to the side for 3 s, three times | `LONG_GLANCE` at about 2.0 s |
| 3 | 20 to 50 km/h | Look about 60 degrees to the side for 2.5 s, three times | `GLANCE`, no alert |
| 4 | 20 to 50 km/h | Look about 60 degrees to the side for 4 s, three times | `LONG_GLANCE` at about 3.0 s |
| 5 | 50 km/h or more | Look down at the lap for 3 s | `LONG_GLANCE` at 1.5 to 2.0 s |
| 6 | Test mode, speed unknown | Repeat run 2 | The same as run 2 |
| 7 | Below 15 km/h, known | Look away for 5 s | `GLANCE`, no alert |
| 8 | Stopped, then 50 km/h or more | Look at a phone on the lap for 90 s while stopped, and then drive and look ahead | No alert after you drive off |
| 9 | 50 km/h or more | Look about 45 degrees to the side for 2 s at a time, until the total is 10 s within 30 s | `VATS` |
| 10 | Closed road, or parked in test mode | Keep looking away after the alert | `UNRESPONSIVE` 2 to 3 s after the alert |

Pass: every expected event appears, and no alert sounds while the driver looks ahead. Each time is correct within about 0.5 seconds. A blink during a glance doesn't restart the time. Read the times from `events.jsonl` (`t_start` and `t`).

### 5.13 Drowsiness

Do these checks while parked with the engine off, in test mode. The closure alerts start after 30 seconds of eye data.

| Step | Action | Expected |
|---|---|---|
| 1 | Right after power-on, close your eyes for 4 s | No `MICROSLEEP` or `SLEEP` |
| 2 | Keep your eyes open for 60 s, and then close them for 2 s, 4 s, and 7 s | `MICROSLEEP` at 1.5 s, `SLEEP` at 3.0 s, and `UNRESPONSIVE` at 6.0 s. The critical sound rises every 2 s, and stops after 1 s with your eyes open and on the road. |
| 3 | Look down at your lap for 4 s with lowered lids | No `MICROSLEEP` or `SLEEP`. `LONG_GLANCE` at 1.5 to 2.0 s, if the device is calibrated. |
| 4 | Close your eyes, let your head drop forward 1 s later, and keep it down for 5 s | `MICROSLEEP` at 1.5 s and `SLEEP` at 3.0 s |
| 5 | Close your eyes for 5 s while a hand passes in front of your face twice | The same as step 4 |
| 6 | Leave the seat for 15 s, come back, and close your eyes for 4 s | No alert. After 30 s of eye data, a 2 s closure alerts again. |
| 7 | Send `calib`, and close your eyes for 4 s | No alert until 30 s of eye data |
| 8 | Yawn for 4 s, three times | `YAWN` each time |
| 9 | With a captured link, open, half close, and close your eyes | Record the `lid` values |

Pass: each expected event appears, and no other alert sounds.

### 5.14 False alarms

An alert driver drives for 1 hour on city and highway roads by day, and again at night, with a drive on the phone. The second person notes every long look away. Download the trip with `python tools/dms_device.py pull`, and list the events in `events.jsonl`.

| Event | Pass |
|---|---|
| Distraction alerts without a real look away | Under 1 per hour |
| `FATIGUE_DROWSY` | Under 1 per hour |
| `MICROSLEEP` and `SLEEP` | None |

Also count `CAMERA_AIM`, `MONITORING_LIMITED`, and `CAMERA_BUMP`.

### 5.15 Gaze noise

Capture the link (section 5.11) for 5 minutes while the driver looks ahead, on the bench and in the car. Calculate the spread of the gaze deviation in each direction, after the engine's outlier filter. Compare it with `decision.noise_deg`. If 3 times the noise is larger than the attentive zone, report it.

## 6. Known gaps in the tools

- No tool compares the board's gaze results with `firmware/we2/models/gaze_golden.json`. `tools/hw/inject_face.py` compares the console twin with the PC build on still faces.
- The report tool has estimates only for the plain build.
- No script passes the frames from `tools/bringup_log.py sniff` to the Python engine, which section 5.15 needs.

## 7. Limits of the checks

A pass on the bench doesn't show that a check passes in a car. Record the two separately. Sections 5.6, 5.7, 5.10 to 5.12, and 5.14 need the car.

## 8. Record the results

Copy this table into your report. For each row, enter the measured value or "not done".

| Check | Section | Result | Log file |
|---|---|---|---|
| Wiring and supply | 2 | | |
| Vision board startup lines | 3 | | |
| Time from power-on to HELLO, and to the first frame | 4 | | |
| Model hashes | 4 | | |
| Free internal memory after Bluetooth starts | 4, 5.1 | | |
| CRC errors and reset pulses in 30 minutes, and with the aiming picture | 4 | | |
| Recovery after each reset | 4 | | |
| Stage times | 5.2 | | |
| Sensor frame rate | 5.3 | | |
| Frame rate with a face, without a face, and with the aiming picture | 5.4 | | |
| Aiming picture size, rate, and orientation | 5.5 | | |
| Steady temperature, and the temperature in the car | 5.6 | | |
| Current in each case, and the lowest 3.3 V value | 5.7 | | |
| Bluetooth and phone checks | 5.8 | | |
| Orientation lock time, and glance directions | 5.9 | | |
| Night: infrared share, readable eyes | 5.10 | | |
| Face size at the seat, focal length, and share of frames with a face | 5.11 | | |
| Attention runs 1 to 10 | 5.12 | | |
| Drowsiness steps 1 to 9 | 5.13 | | |
| False alarms per hour | 5.14 | | |
| Gaze noise | 5.15 | | |
