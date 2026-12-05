# A. DashPal parts that must stay the same

Notes for the firmware 3.0 rewrite (branch `firmware-3.0`). They map the Bluetooth (BLE), pairing, crypto, protocol, aiming-picture and buzzer code of today's XIAO firmware, the interface that code takes from the rest of the system, and what the other product features need from hardware that the new design no longer has. Every claim below comes from this repository or from the RoadWise checkout at `/mnt/c/Users/lurpd/Documents/dev/RoadWise-V2` (both read-only). No outside source was needed; where a fact depends on the new hardware it is marked "check on the board".

Paths are relative to `firmware/xiao_esp32s3_sense/main/` unless they start with `firmware/`, `docs/`, `tests/` or `tools/`.

## 0. How this was checked

I read `PROD_SPEC.md` (untracked in git, 1020 lines), `docs/BLE_PROTOCOL.md` (957 lines, the authoritative protocol), the relevant parts of `README.md` and `docs/DESIGN.md` (sections 7 and 9), every BLE and buzzer source file and header, `main.cpp` (the glue), `app_config.h`, `CMakeLists.txt`, `partitions.csv`, `sdkconfig.defaults`, `idf_component.yml`, `firmware/host/*` and the BLE tests.

I ran the BLE host tests and the firmware pure and source tests with `/home/lurpd/dev/dashpal/.venv/bin/python` (Python 3.12.3, pytest 9.2.0, cryptography 50.0.2), with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`. Every host build output was newer than its sources, so nothing was rebuilt and nothing in the repository changed.

Result: BLE set (`tests/test_ble_proto.py test_ble_link.py test_ble_view.py test_ble_crypto.py test_ble_auth.py test_ble_gatt_auth.py test_ble_sim.py`) gave 337 passed, 1246 subtests passed, 1 failed. Firmware set (`tests/test_fw_pure.py test_fw_sound_order.py test_fw_trip_log.py test_fw_console.py test_fw_always_on.py test_fw_aim.py test_fw_reaim.py test_fw_boot_order.py`) gave 101 passed, 218 subtests passed.

The one failure was there before this work: `tests/test_ble_gatt_auth.py:87` (`NoBluetoothBonding.test_no_pairing_code_left`) reads `main/Kconfig.projbuild`, which commit `1b97ef5` deleted. The test needs a fix (skip the file when it is missing); the firmware is not at fault.

The shared golden vectors match byte for byte: `cmp` of `tests/ble_vectors.json` and RoadWise `src/dashcam/__fixtures__/ble_vectors.json` found no difference.

## 1. Code map

### 1.1 BLE link: pure C cores (copy byte for byte)

These files are pure C99 with no ESP-IDF include. Time comes in as a `uint32_t` ms argument. They hold the whole protocol, pairing, auth, crypto and aiming-stream logic. The host tests and the RoadWise end-to-end test run them as they are. Copy them unchanged.

| file | role | copy as is? |
|---|---|---|
| `ble_proto.c/.h` | Frame codec. Table-driven little-endian frames, INFO pack and unpack, GATT UUID bytes, AUTH record and result-code constants (`ble_proto.h:18-115`). | yes |
| `ble_link.c/.h` | Link logic: up to 2 links, pairing window and where it was opened from, setup claim and setup hold, advertised UUID, primary link and routing target, alert routing (gate, held one-shots, quiet guard, episodes, `buzzer_too`), ACK deadlines, 256-event replay ring, TX queues, STATUS timing, engine context (speed, local time, phone live), clock offset, the "live" blink detector (`ble_link.h:365-377`) and `ble_link_make_event` (`ble_link.c:1507-1535`). | yes |
| `ble_view.c/.h` | Aiming-stream core: gates, credits, timing, VIEW records, AIM timing, the 10-minute aiming budget, buffer wipe, quality steps (`ble_view_quality`), RGB565-to-grey box-mean downscale (`ble_view.c:315-334`), score byte. | yes |
| `ble_auth.c/.h` | Pairing records (4 phones plus 1 provisional), AUTH handshakes (PAIR_OPEN/RESP/FIN, SESSION_REQ/RESP/FIN), commit and undo of a setup hold, sealed frames (AES-128-GCM, counter per direction, 64-frame replay window, VIEW direction 3), the record blob for NVS. | yes |
| `ble_crypto.h`, `ble_crypto_mbedtls.c` | X25519, SHA-256, HMAC, HKDF, AES-GCM, constant-time compare, CRC-32 over mbedTLS. The only file that includes mbedTLS. | yes (needs the ESP-IDF mbedTLS component) |
| `ble_selftest.c/.h` | `ble selftest`: RFC known answers and the shared vectors. | yes |

### 1.2 BLE link: device glue (copy with small changes)

| file | role | copy as is? |
|---|---|---|
| `ble_gatt.c/.h` | NimBLE peripheral. GATT table (`ble_gatt.c:460-500`: service 0001 with INFO, IDENTIFY, TX, RX, AUTH, VIEW in that order, then the empty pairing services 00f0, 00f1, 00f2, plus DIS), advertising (`ble_gatt.c:~285-330`), name `DashPal-XXXX` from the public address (`ble_gatt.c:498`), connection parameters 15-30 ms, latency 0, 6 s timeout (`ble_gatt.c:680`), data length 251 for VIEW, the `ble_link` task (core 0, at least every 50 ms), the `ble_auth` worker (X25519 on a PSRAM stack), NVS records, LED override, console JSON. | Nearly as is. It depends only on `alerts.h`, `alert_sounds.h` (`alert_sounds_test_sound`), `serial_io.h` (`serial_io_inject(CMD_CALIB)`), `view_jpeg.h` and `app_config.h` (task priorities, `APP_PERIPH_CORE`). Keep those names or add thin shims. Change only the version (`BLE_FW_MAJOR/MINOR`, `ble_gatt.h:29-30`) and whatever the new system's thread layout needs. |
| `view_jpeg.c/.h` | Aiming-picture encoder: a low-priority task on core 0 runs esp32-camera's `fmt2jpg_cb` on a 160x120 grey buffer in PSRAM and hands the JPEG to `ble_gatt_view_put`. | Encoder and wipe logic: yes. Input: no. `view_jpeg_offer` takes a 640x480 or 320x240 big-endian RGB565 frame, and the XIAO no longer has one (section 2.6). It also needs `img_converters.h` from esp32-camera; the board camera driver is not needed for that. `esp_new_jpeg` 1.0.2, already a dependency, also encodes `JPEG_PIXEL_FORMAT_GRAY` (`managed_components/espressif__esp_new_jpeg/include/esp_jpeg_common.h:46`). |
| `aim_flag.c/.h` | Re-aim flag state machine (STATUS bit 7). Pure C99. | yes |
| `firmware/components/dms_core/src/dms_aim.c`, `include/dms_aim.h` | Aim score and hint for the AIM frame, and the placement score the aim watch uses. Pure C, twin of `dms/aim.py`. | yes, if the AIM frame must keep its meaning |

### 1.3 Buzzer, LED and button path

| file | role | copy as is? |
|---|---|---|
| `buzzer_pattern.c/.h` | On/off rhythm of every `sound_t` (active buzzer, and the timing for the passive one). Pure. | Yes, except `buzzer_gpio_ok` (`buzzer_pattern.c:150-153` allows GPIO1-9 and 44). On the new stack GPIO44 (D7) is UART RX and GPIO43 (D6) UART TX; GPIO5/6 (D4/D5) are I2C if used. Shrink the allowed set. |
| `buzzer_tones.c/.h` | Passive-buzzer tone tables (pitch per note, glides, rising pitch over time). Pure. LEDC range `BUZZER_TONE_MIN_HZ 800` to `MAX_HZ 4200` (`buzzer_tones.h:282-283`). | Yes, unless the "2-4 kHz" brief is strict. Today these notes are below 2 kHz: looking away 1900 Hz (first note), no face 1760/1480 Hz, button 1400/1800 Hz (`buzzer_tones.c:28-48`). That is a decision for the user (section 6). |
| `alert_sounds.c/.h` | Maps engine output (`dms_output_t.sound/chime/critical_level/events`) to a buzzer `sound_t` and to the phone's ALERT sound code 1-6. Pure. Depends on `dms_core.h`. | Yes, if the new engine gives the same output fields and event ids. Otherwise keep the mapping rules and change the input type. |
| `alerts.c/.h` | 100 Hz task on core 0: LEDC PWM on the buzzer pin, user LED patterns (GPIO21, active low), BOOT button (GPIO0) debounce and sequences, BLE gate (`alerts_set_cont_gate`), system sounds over everything (`alerts_play_system`), LED override, pair and wipe hooks (`alerts.c:220-226, 339-340`). | Yes. The pins are on the XIAO, which stays. Check on the board that the LED and BOOT button can still be seen and reached once it is stacked. |
| `button_seq.c/.h` | Press sequences: 1 = tag, 5 in 3 s = pairing window, 10 in 6 s = forget all and open, hold 3 s = recalibrate. Pure. | yes |

### 1.4 Glue in `main.cpp` to port (logic to keep, code to rewrite)

| function | lines | what it does |
|---|---|---|
| `app_sound_set` / `app_sound_off` | `main.cpp:119-145` | The fixed order. A new sound: `ble_gatt_on_sound` first (it may close the gate), then `alerts_set_continuous`. An ending sound: clear the buzzer first, then the gate may open. No-face is dropped when the frame is not routed. With `device.ble 0` (gate < 0) the buzzer plays and no-face stays silent. `tests/test_fw_sound_order.py` checks this order in the source. |
| `ble_state_paused` | `main.cpp:149-152` | STATUS while not monitoring (booting, paused, camera error), still sending the stored re-aim flag. |
| `event_unix`, `ble_event` | `main.cpp:155-165` | Event wall time from the phone's clock offset; engine event to ring record. |
| `aim_frame` | `main.cpp:622-656` | Per frame while a stream is on: builds `dms_aim_input_t` (landmark box, IOD, head yaw/pitch/roll, face luma, mirrored), scores it, sends AIM, offers the frame to the encoder. |
| BLE block in `finish_frame` | `main.cpp:700-749`, `800-812` | Sound selection, re-aim flag and recalibrate after a view ends, STATUS per frame, face time for the boot window, view gates, events to the phone only for live monitored frames. |
| BLE boot | `main.cpp:1122` (boot id), `1230-1252` | `ble_gatt_prepare` before the back end starts, button hooks, `ble_gatt_start(48 KB budget, 24 KB floor)` at the end of boot, then STATUS booting. |

### 1.5 Build and config files

| file | keep? |
|---|---|
| `sdkconfig.defaults`, Bluetooth part (NimBLE peripheral and broadcaster only, 2 connections, host pools in PSRAM, host and controller on core 0, security manager off, preferred MTU 247, DIS on, controller not in flash-only mode) | Keep exactly. Drop the camera, ESP-NN and LCD_CAM lines. PSRAM, brownout and LittleFS mmap stay. |
| `partitions.csv` (nvs 0x9000, phy 0xf000, factory 0x10000 1.5 MB, models 0x190000 5 MB, storage 0x690000 1.44 MB) | NVS must stay (pairings `dp_pair/phones`, re-aim flag `dms_aim/need`). The XIAO no longer needs the models partition, so storage can grow. It is a new board, so nothing has to stay where it was. |
| `idf_component.yml` (esp-tflite-micro ~1.4.0, esp32-camera ~2.1.7, littlefs ~1.22.3, esp_new_jpeg ~1.0.2) | Drop TFLM. Keep littlefs. Keep esp32-camera only for `fmt2jpg_cb`, or move the aiming encoder to esp_new_jpeg. |
| `main/CMakeLists.txt` `REQUIRES` | Keep bt, nvs_flash, mbedtls, esp_driver_ledc, esp_driver_gpio, esp_driver_tsens, esp_driver_usb_serial_jtag, json, littlefs. Drop esp_mm, esp-nn, the camera and TFLM. |

## 2. What the BLE and buzzer modules take from the rest of the system

### 2.1 Sound request (every frame)

`ble_gatt_on_sound(cont_sound, cont_tier, level, once[], n_once)` (`ble_gatt.h:53`, core `ble_link_on_sound` `ble_link.c:470`). It returns the gate (1 = the buzzer stays silent because the phone has the alert), or -1 when BLE is not prepared.

`cont_sound` is the phone sound code: 0 none, 1 glance, 2 drowsy, 3 wake, 4 phone, 6 no face (`ble_link.h:65-66`). `cont_tier` is 2 or 3. `level` is the critical step 0-3 (`dms_output_t.critical_level`).

`once[]` holds at most 4 `ble_once_t {buzzer_sound, phone_sound}`. `phone_sound` is 4 (phone), 5 (chime) or 0 (a system sound: never routed, played at once).

The engine fields read for this (`main.cpp:700-711`, `alert_sounds.c:107-170`):
- `out.sound`: `DMS_SOUND_NONE/WARNING/CRITICAL/NO_FACE`;
- `out.chime`;
- `out.critical_level`;
- the events of the step, with `type`, `tier` and `audible`;
- `alerts.warning_beeps_s`, which sets how long the drowsy warning lasts.

The tier is 3 for CRITICAL, 2 for WARNING or NO_FACE, else 0.

What the BLE core asks of the device (`BLE_DO_*`, `ble_link.h:114-127`, handled in `ble_gatt.c:151-190`):

| request | device action |
|---|---|
| `GATE` | `alerts_set_cont_gate` |
| `PLAY_ONCE` | `alerts_play_once(sound_t)` |
| `PAIRED_CHIME` | `SOUND_PAIRED` plus the identify LED for 1.5 s |
| `IDENTIFY` | `SOUND_IDENTIFY` plus the LED for 3 s |
| `TEST_SOUND` | `alert_sounds_test_sound` |
| `RECALIBRATE` | `serial_io_inject(CMD_CALIB)`, which reaches `dms_core_force_recalibration` |
| `FORGET`, `TERMINATE` | handled inside the glue |
| `WINDOW` | advertising and the pairing LED |
| `UNDO` | the setup hold was undone |
| `VIEW` | 1 = setup stream, 2 = re-aim stream (also plays `SOUND_VIEW`), 0 = stopped (wipe the encoder, set the view-ended flag) |

### 2.2 Events

`ble_gatt_on_event(&ble_link_make_event(type, tier, audible, detail, t, t_start, value))` (`main.cpp:161-165`). It is called for every engine event, but only on live monitored frames: not HIL, replay or camcheck (`main.cpp:810`). Trip-end events go out too, before sleep (`main.cpp:179-184`).

Ring record (`ble_link.h:141-147`):
- `ev` is the frozen `dms/alerts.py` EventType order, ids 0-32 (table in section 3.3);
- `tier_aud` is the tier in bits 0-1 plus bit 7 for `audible` (the engine would sound it, whatever mute, shadow mode or routing do);
- `detail` codes (`ble_link.c:1507-1518`) are taken from the engine's detail text: UNRESPONSIVE `no_return`=1, `eyes_closed`=2, `no_return_critical`=3; MICROSLEEP `nod`=4; CRITICAL_STAND_DOWN `face_gone`=5; anything else is 0;
- `t_ms` is uptime ms (u32);
- `dur_ds = (t - t_start)` in 0.1 s, capped at 65535;
- `value_x10 = round(value*10)`, clamped to the i16 range.

The engine clock must be uptime seconds from boot, because the phone turns `t_ms` into wall time with the TIME_PING offset. `seq` is given out per boot by the link core.

### 2.3 STATUS (every frame, and when paused)

`ble_gatt_set_device(state, dev_flags, fps_x10, temp_c)` (`main.cpp:731-740`, `ble_link.c:1325`).

`state` (`ble_link.h:69-70`):
- 0 booting;
- 1 no_face (`out.quality == LOST`);
- 2 calibrating (`!out.calibrated`);
- 3 monitoring;
- 4 limited (`quality == HEAD_ONLY`);
- 5 paused (overheat, USB preview, bench, HIL, camcheck, replay);
- 6 camera_error (3 failed captures in a row).

`dev_flags` that the device sets: `BLE_SF_CALIBRATED 0x08` (`out.calibrated`), `BLE_SF_LIVE 0x40` (a blink of 0.1-0.5 s in the last 60 s, from `ble_live_update(t, out.eyes_closed or -1 with no face)`) and `BLE_SF_REAIM 0x80` (the stored re-aim flag). The link fills in the other bits: muted, pairing, time synced, primary, buzzer.

`fps_x10 = round(out.fps*10)`, capped at 255. `temp_c` comes from `power_temperature_c()`, which today is the ESP32-S3 die (section 4).

### 2.4 Context back to the engine (every frame)

`ble_gatt_context(&speed_kmh, &local_min, &phone_live)` (`ble_gatt.c:937-948`):
- `speed_kmh` is the primary phone's fresh STATE speed (`speed_cms*0.036`) while `speed_valid` is set and the STATE is at most 10 s old. Otherwise it is NaN, except 0 while a setup hold lasts.
- `local_min` is the last value received, moved on by uptime. NaN if never received.
- `phone_live` is 1 while the primary's last STATE is within its TTL.

The engine needs all three as inputs (no-face rules, speed gates, night factor). `ble_gatt_epoch_ms(uptime_ms)` gives the `unix` of each `events.jsonl` line (-1 before a TIME_PING).

### 2.5 Other per-frame and control inputs

- `ble_gatt_note_face(ms)`: tracked-face time on monitored frames with face and quality not LOST (`main.cpp:741-746`). The boot pairing window closes after 5 minutes of it.
- `ble_gatt_set_muted(bool)`: `mute`/`unmute` and shadow mode.
- `ble_gatt_open_window()` (5 presses), `ble_gatt_wipe_and_open()` (10 presses), `ble_gatt_console_pair()`, `ble_gatt_unpair_all()`, `ble_gatt_status_json`, `ble_gatt_stats_json`, `ble_gatt_selftest_json` (console `ble ...`, `serial_io.c:113-135`).
- `ble_gatt_take_view_ended()`: once after any aiming stream stops. The back end then calls `dms_core_force_recalibration` and clears the re-aim flag (`main.cpp:723-729`).
- `aim_flag_update(&s_aim, out.aim_state or -1, view_ended)`: the engine output `aim_state` (0 undecided, 1 placed well, 2 needs re-aiming) drives STATUS bit 7. A change is stored in NVS `dms_aim/need` (`main.cpp:75-102`).

### 2.6 The aiming picture (camera view over BLE)

The device feeds three calls on every monitored frame while `ble_gatt_view_on()` is true:
- `ble_gatt_view_device(camera_ok, usb_busy)`;
- `ble_gatt_aim_put(&aim)`;
- `ble_gatt_view_offer(rgb565_be, w, h)` (`main.cpp:748-749`, `ble_gatt.c:993-1037`).

Frame input: a big-endian RGB565 frame of exactly 640x480 or 320x240 (`ble_view.c:317`). It is box-meaned to 160x120 grey with luma `(77r+150g+29b)>>8`.

JPEG: quality 40 at each stream start, adjusted within 15-60 toward 3072 bytes (`ble_view.h:129-133`, `ble_view.c:295-301`). An image over 6144 bytes is dropped.

Rate and flow: at most one picture every 250 ms (4 a second), at most 2 unacknowledged, lost after 1.5 s without COMMAND 11.

Records: an 8-byte header plus `min(total-offset, MTU-31)` bytes, so 216 bytes at MTU 247. They are sent only after every queued TX frame, while NimBLE keeps 10 or more mbufs free, at most 6 per round. The minimum MTU is 100.

The app shows the picture in a 4:3 box (`RoadWise-V2/src/dashcam/ui/wizard/AimView.tsx:185`, `aspectRatio: 4 / 3`), so the picture must stay 4:3.

AIM frame fields (`main.cpp:641-654`, BLE_PROTOCOL 3.1):
- `seq` = camera frame index & 0xff;
- `score` = `ble_view_score_byte(res.score, aim.good_score)`;
- `hint` 0-13;
- `flags`: face, fully in frame, good;
- `iod = round(500*IOD)`;
- `yaw` and `pitch` in degrees.

AIM inputs: the 478-landmark box in frame pixels, IOD (outer eye corners, in frame widths), head yaw/pitch/roll, face mean luma, `vehicle.camera_mirrored` and the `aim.*` settings. The hint's left, right, top and bottom refer to the picture as sent, so the landmarks must come from the very frame that is sent, with the same flip.

Gates the device supplies:
- `camera_ok` means frames reach the engine and are monitored;
- `usb_busy` means the USB viewer is on;
- the encoder must be ready.

Privacy rules to keep:
- the picture and score are never stored or logged;
- both buffers are zeroed at every stop (`view_jpeg_wipe`, `ble_view_stop`);
- the LED shows dash-dot while it streams (`led_update`, `ble_gatt.c:720-731`).

### 2.7 Settings keys the BLE and buzzer path reads

| key | default | used by |
|---|---|---|
| `device.ble` | 1 | `ble_gatt_prepare/start` at boot |
| `device.ble_ack_ms` | 750, range 300-1500 | ACK deadline |
| `device.alert_sounds` | 1 | typed or tier sounds; COMMAND 6 test sounds |
| `device.buzzer_gpio` | 1 (D0) | buzzer pin |
| `device.buzzer_active_low` | false | low-trigger buzzer boards |
| `device.buzzer_type` | passive | PWM tones or on/off |
| `alerts.calib_done_beep` | false | ready beep |
| `alerts.warning_beeps_s` | 3 | drowsy warning length |
| `aim.*` | (see the spec) | aim score limits |
| `aim.good_score` | 0.90 | the good flag |
| `vehicle.camera_mirrored` | - | aim hint left/right |

Source: `app_settings.h:18-37`, `PROD_SPEC.md` section 11.

### 2.8 Stored state

- NVS `dp_pair/phones`: the pairing records blob, at most 186 bytes (`BLE_AUTH_BLOB_MAX`). It is written by the auth core's save callback (`ble_gatt.c:199-210`).
- NVS `nimble_bond`: erased on forget-all; left over from old firmware.
- NVS `dms_aim/need`: u8, the re-aim flag.
- The boot id is a random non-zero u32 drawn at every boot (`main.cpp:1122`).
- Link and auth state live in PSRAM (`ble_gatt.c:767-774`), including the 4 KB event ring and the 6 KB view buffer.

### 2.9 Trip log records tied to the link

`events.jsonl` lines are `{"type","t","t_start","value","detail","tier","audible"[,"clip":true],"unix"}`, where `unix` comes from the phone's clock or is -1 (`trip_log.c:83-86`). `trip.json` records `ble` and `boot_id` (`main.cpp:1210-1217`). `summary.json` has counts and audible counts per event name.

## 3. Protocol messages and which ones carry detection results

### 3.1 GATT, advertising and auth (unchanged)

Base UUID `d5a1xxxx-7b3e-4c8a-9f21-0c6e5a7d2b10`. Service `0001` holds:
- `INFO 0002`: read, 30 bytes: ver 1, proto 3..3, fw major/minor, mac, 0, phone count, flags, Nc;
- `IDENTIFY 0003`: always ATT 0x80;
- `TX 0004`: notify, sealed;
- `RX 0005`: write and write-without-response, sealed;
- `AUTH 0006`: write and read;
- `VIEW 0007`: notify, sealed in direction 3.

The pairing services `00f0` (open, none paired), `00f1` (being set up) and `00f2` (open, phones paired) have no characteristics. DIS reports manufacturer "DashPal", model "DP-1" and firmware "dms-core x.y".

AUTH writes: PAIR_OPEN `0x12` (82 bytes), PAIR_FIN `0x11` (18), SESSION_REQ `0x20` (26), SESSION_FIN `0x21` (18). AUTH read records: `0x00` pending, `0x90` PAIR_RESP (66), `0xA0` SESSION_RESP (34), `0xE0` RESULT (3).

Result codes: 0 OK, 1 NOT_NOW, 2 UNKNOWN_PHONE, 3 BUSY, 4 WRONG_PROOF, 7 ID_IN_USE, 8 STORE_FAILED, 9 MTU, 0x0a BAD_KEY, 0x0b EXPIRED.

The RoadWise app reads `fwMajor/fwMinor` only to show "dms-core x.y" (`RoadWise-V2/src/dashcam/link.ts:1035`). It gates on `proto` alone, so the firmware version may change but `proto_min = proto_max = 3` must not.

### 3.2 Frames (inside the seal, 20 bytes at most)

Dashcam to phone (TX):

| type | name | fields | carries detection results? |
|---|---|---|---|
| 0x01 | HELLO | boot_id, next_seq, oldest_seq, uptime_ms | no |
| 0x02 | STATUS | uptime_ms, state, flags, fps_x10, temp_c, bond_count | Yes: monitoring state, calibrated, live blink, re-aim (aim watch), fps, temp. |
| 0x03 | EVENT | seq, t_ms, dur_ds, ev, tier_aud, detail, value_x10 | Yes: every engine event. The app stores and scores these. |
| 0x04 | ALERT | alert_id, sound 1-6, tier 1-3, level 0-3, mode (0 one-shot, 1 continuous), route, uptime_ms | Yes: the engine's sound decision. |
| 0x05 | ALERT_STOP | alert_id, reason (0 cleared, 1 superseded, 2 muted) | yes (sound ended) |
| 0x06 | ALERT_FALLBACK | alert_id, cause (1 no ACK, 2 cannot, 3 lost) | no (link) |
| 0x07 | TIME_ECHO | req_id, uptime_ms | no |
| 0x08 | PAIRED | bond_count | no |
| 0x0a | AIM | seq, score, hint, flags, iod, yaw, pitch | Yes: aim score from landmarks and head pose, only while streaming. |
| 0x0b | VIEW_STATE | on, reason, left_s | no |
| 0x0c | SETUP_RESULT | op, code, bond_count | no |

Phone to dashcam (RX):

| type | name | fields |
|---|---|---|
| 0x81 | STATE | flags (can_play, buzzer_too, drive_active, speed_valid), ttl_ds, speed_cms, local_min, boot_id, ack_seq |
| 0x82 | ACK | boot_id, ack_seq |
| 0x83 | ALERT_ACK | alert_id, outcome |
| 0x84 | TIME_PING | req_id, epoch_ms |
| 0x85 | RESUME | boot_id, next_seq |
| 0x86 | COMMAND | op, arg |

COMMAND ops:

| op | name |
|---|---|
| 1 | identify |
| 2 | recalibrate (reaches the engine) |
| 3 | open pairing window |
| 4 | forget me |
| 5 | pair confirm |
| 6 | test sound 1-5 |
| 7 | hello |
| 8 | setup done |
| 9 | setup cancel |
| 10 | aim (start, stop, query) |
| 11 | view ack |

### 3.3 Event ids the new engine must produce (frozen, append-only)

| id | event | id | event | id | event |
|---|---|---|---|---|---|
| 0 | MICROSLEEP | 11 | MONITORING_LIMITED | 22 | CALIBRATION_RESET |
| 1 | SLEEP | 12 | GLANCE | 23 | CAMERA_BUMP |
| 2 | UNRESPONSIVE | 13 | LOOK_BACK | 24 | DRIVER_CHANGE |
| 3 | LONG_GLANCE | 14 | YAWN | 25 | RECENTRED |
| 4 | VATS | 15 | HEAD_NOD | 26 | POSTURE_CHANGE |
| 5 | FACE_LOST | 16 | REPEAT_MICROSLEEP | 27 | ZONE_LEARNED |
| 6 | FATIGUE_DROWSY | 17 | GAZE_CONCENTRATION | 28 | NUISANCE_TAG |
| 7 | FATIGUE_SEVERE | 18 | NO_SCANNING | 29 | MONITORING_RESTORED |
| 8 | FATIGUE_EARLY | 19 | FATIGUE_LEVEL | 30 | PHONE_HANDHELD |
| 9 | PHONE_PATTERN | 20 | CALIBRATED | 31 | CRITICAL_STAND_DOWN |
| 10 | REPEATED_DISTRACTION | 21 | CALIBRATION_LOW_CONFIDENCE | 32 | CAMERA_AIM |

The phone stores an unknown id as `UNKNOWN_<n>` and never scores it. A new engine that adds kinds must take ids from 33 up. It must never reuse or reorder 0-32.

What the phone depends on (`PROD_SPEC.md` section 14, BLE_PROTOCOL 3.1):
- UNRESPONSIVE (any detail) and the eye-closure criticals (MICROSLEEP, SLEEP) with the `audible` bit set at 10 mph (16.09 km/h) or more become scored events, even when mute or shadow mode kept them silent;
- an event the speed gates kept silent (`audible` 0) is never scored;
- CAMERA_AIM is tier 1, stored, never scored;
- CRITICAL_STAND_DOWN is tier 0;
- details 1-5 must keep their texts.

Sound codes the phone plays: 1 glance (LONG_GLANCE, VATS), 2 drowsy (FATIGUE_DROWSY/SEVERE), 3 wake (critical tier 3), 4 phone (PHONE_PATTERN, PHONE_HANDHELD), 5 chime (other audible advisories, CAMERA_AIM included), 6 no face. Sound 6 is continuous and tier 2. It plays only while a phone is live, and it is silent on both outputs otherwise (`ble_link.h:218-219`). These rules sit in `ble_link.c` and `alert_sounds.c`.

The engine side only has to supply `out.sound` (including the NO_FACE kind), `out.chime`, `out.critical_level`, events with tier, audible and detail, and the `phone_live` input.

If the new engine drops a kind (for example PHONE_HANDHELD, which came from the old phone-at-ear model), the id stays reserved. Nothing else in the link changes.

Three advisories are logged and never sound: FATIGUE_EARLY, REPEATED_DISTRACTION and MONITORING_LIMITED (`alert_sounds.c:63-74`).

## 4. Other product features (not AI) and the hardware they need

| feature (PROD_SPEC section) | today on | needs on the new hardware |
|---|---|---|
| BOOT button sequences (7): tag, 5 and 10 presses, hold to recalibrate, wake from sleep | XIAO GPIO0, RTC wake (`power.c:113-118`) | Same pin. Check on the board that the button can be reached once stacked. |
| Status LED patterns (7) | XIAO GPIO21, active low | Same pin. Check on the board that it can be seen. With IR LEDs now in view of the camera, check that it does not light the driver's face. |
| Passive buzzer (7) | D0 = GPIO1, LEDC timer 1 / channel 1, 10-bit, 50 % duty (`app_config.h:105-114`, `alerts.c:74-105`) | Same. Change `buzzer_gpio_ok` (section 1.3). |
| USB console: settings, `ls/get/put/rm`, `log`, `stats`, `ble ...`, engine commands (10) | XIAO USB-Serial-JTAG; `serial_io.c`, `console_fs.c`, `fs_proto.c`, `config_edit.c`, `status_log.c` | Works on the XIAO's own USB-C, but in the car the 12 V adapter feeds the Vision AI V2, so the XIAO port is for the bench only. `serial_io.h` includes `pipeline.h`, and `hil`, `camcheck`, `bench`, `replay` and `stream` are tied to the old pipeline. Strip or redirect those. `console_fs.c`, `fs_proto.c` and `config_edit.c` are pure and portable (host-tested). |
| Settings `config.json` (11) | LittleFS on XIAO flash; `app_settings.c` | Keep the device part. The engine part follows `dms_config_gen.h`, which changes with the new engine. Drop dead keys: `gaze_every_n`, `redetect_every_n`, `behavior*`, `focal_scale`. |
| Trip logs: `trip.json`, `events.jsonl`, `features.csv`, `summary.json` (9) | `trip_log.c` over `storage.c` (LittleFS writer task, `retention.c` deletes oldest first) | Storage is portable and stays on the XIAO's 8 MB flash. The `features.csv` columns are `dms_input_t` (`trip_log.c:19-23`), so they change with the new engine inputs. |
| Event clips, 10 s before and 5 s after, 320x240 JPEG at 1 fps, about 150 KB (9) | `clips.c`, fed camera frames on the XIAO | The XIAO has no frames now. Either the Vision AI V2 sends a downscaled JPEG about once a second (and keeps the ring itself), or clips are dropped, which changes the product spec. Decision needed. |
| USB live viewer `stream on/preview` (10) | `stream.c` (camera frames plus landmark overlay) | Same problem as clips. It also gates the aiming picture (`usb_busy`). It could move to the Vision board's USB, or be dropped. |
| Test equipment: `replay`, `bench`, `camcheck`, HIL (10) | old pipeline (`hil.c`, `hil_proto.c`, `camcheck.c`, `models_store.c` test frame) | Not on the XIAO. Replace with tests aimed at the Vision board. |
| Overheat pause 80/70 °C, `temp_c` in STATUS and `stats` (12) | ESP32-S3 die sensor (`power.c:75-88`) | The hot chip is now the HX6538 on the Vision AI V2. Decide which temperature STATUS `temp_c` reports and which one pauses inference (section 6). |
| Brownout and reset reason in `trip.json` (12) | ESP-IDF on the XIAO | Same on the XIAO. The Vision board's resets need their own report over the link. |
| `sleep` (deep sleep, BOOT to wake) (12) | XIAO only | The Vision AI V2 keeps running and drawing power unless it is told to stop. No automatic sleep exists today. |
| Models partition (9) | XIAO flash 0x190000, 5 MB | Not needed on the XIAO. The models live on the Vision AI V2's flash. |
| Flashing: release images, `flash.sh`/`flash.bat`, browser installer (13) | `firmware/release/*`, `firmware/webflash/manifest.json` (ESP Web Tools, "3.3.0-bluetooth", merged image at offset 0) | Still valid for the XIAO image. The Vision AI V2 needs its own flashing path. |
| OTA | none (only a factory partition, no OTA in the code) | none |
| Wi-Fi, SD card, microphone, IMU, GPS | not used today | not used |

Pin conflicts on the stack:
- D6 (GPIO43) is refused for the buzzer today because the ROM prints its boot log there at reset (`buzzer_pattern.h:245-248`). In the new design it is the UART TX to the Vision AI V2. The Vision board's receiver must therefore expect boot-log noise every time the XIAO resets, and resync on the frame header.
- D7 (GPIO44) is UART RX, so it can no longer be a buzzer pin.
- D4/D5 (GPIO5/6) are I2C if that bus is used.

## 5. Host tests for the BLE stack and how to run them

Interpreter: `/home/lurpd/dev/dashpal/.venv/bin/python` (never bare `python`). From the repo root:

`PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_ble_proto.py tests/test_ble_link.py tests/test_ble_view.py tests/test_ble_crypto.py tests/test_ble_auth.py tests/test_ble_gatt_auth.py tests/test_ble_sim.py`

The tests build their own C. `test_ble_proto`, `test_ble_link` and `test_ble_view` compile `firmware/host/build/libble_host.so` (`ble_proto.c` + `ble_link.c` + `ble_view.c`) with plain `cc` when it is out of date. `tests/ble_host_build.py` runs `firmware/host/build_ble.sh`, which builds mbedTLS from `${IDF_PATH:-$HOME/esp/esp-idf}/components/mbedtls/mbedtls` once (about 30 s), then `libble_crypto.so`, `libble_auth.so` and `ble_sim`, with `-std=c99 -Wall -Wextra -Werror -Wshadow -Wconversion`. Exit 3 (no mbedTLS tree or compiler) skips the tests; exit 4 is a compile error. `IDF_PATH` is unset here and `~/esp/esp-idf` exists. CMake alternative: `cmake -S firmware/host -B firmware/host/build && cmake --build firmware/host/build` (targets `ble_host`, `ble_crypto`, `ble_auth`, `ble_sim`, `fw_pure`, `trip_log_host`).

What each test covers:

| test | covers | count today |
|---|---|---|
| `test_ble_proto.py` | Codec against `ble_vectors.json` (top level and `v3`). | 17 tests |
| `test_ble_link.py` | Routing, ACK deadlines, fallbacks, ring and RESUME, window, claim and hold, STATUS timing, context. | 137 tests |
| `test_ble_view.py` | Aiming-stream gates, credits, records, AIM timing, budget, downscale, quality. | 38 tests |
| `test_ble_crypto.py` | Primitives against RFC vectors. | 12 tests |
| `test_ble_auth.py` | Auth core through ctypes, driven by `tests/dp_phone.py`. That file is an independent Python phone over the `cryptography` package: pairing, sessions, seals, VIEW reassembly. | 78 tests |
| `test_ble_sim.py` | The line-protocol simulator. | 33 tests |
| `test_ble_gatt_auth.py` | Reads the source of `ble_gatt.c`, `serial_io.c`, `main.cpp`, `sdkconfig.defaults`, the release binary and READMEs, because NimBLE cannot run on a host. | 23 tests, 1 pre-existing failure |

Buzzer and glue tests:

| test | covers |
|---|---|
| `test_fw_pure.py` | Builds `libfw_pure.so`: rhythms, tones (the on/off shape of the passive player must match the active one), `alert_sounds`, `button_seq`. |
| `test_fw_sound_order.py` | Gate-then-sound order in `main.cpp`. |
| `test_fw_aim.py`, `test_fw_reaim.py` | Aiming picture and re-aim flag, read from the source and run through `libaim_flag_host.so`. |
| `test_fw_always_on.py`, `test_fw_boot_order.py` | Rules read from `main.cpp`. |
| `test_fw_console.py`, `test_fw_trip_log.py` | Console and trip-log writers on the host. |

Cross-repository test: RoadWise `npm run e2e:dashpal` (`jest -c jest.e2e.config.js`, suites in `src/dashcam/__e2e__/{pairing,routing,events,context,reaim}.e2e.ts`). Its default `FW_REPO` is `/home/lurpd/dev/dashpal`. It runs `bash firmware/host/build_ble.sh` and starts `firmware/host/build/ble_sim` (`RoadWise-V2/src/dashcam/__e2e__/sim.ts:40-75`). It honours `DASHPAL_FW_REPO` and `DASHPAL_BLE_SIM`.

Paths that must not move without updating their users:
- `firmware/host/build_ble.sh` and its output `firmware/host/build/ble_sim`, used by RoadWise;
- `MAIN=$ROOT/firmware/xiao_esp32s3_sense/main` inside `build_ble.sh`;
- `firmware/host/CMakeLists.txt` `FW_MAIN`;
- the tests' hard-coded `firmware/xiao_esp32s3_sense/main` (`test_ble_proto.py:21`, `test_fw_always_on.py:23`, `test_fw_aim.py:14`, `test_fw_reaim.py:19`, `test_fw_trip_log.py:28`, `test_fw_sound_order.py:14`, `test_ble_gatt_auth.py:53,234,240`).

Either keep the XIAO app in `firmware/xiao_esp32s3_sense/` or update all of these together.

The source-reading tests check `main.cpp`, `serial_io.c`, `stream.c` and `alerts.c` by name and by text. They will fail when the glue is rewritten. Port them so they check the same rules in the new files: sound order, events only from monitored frames, no picture in any log, LED dash-dot first, recalibrate after a view ends.

## 6. Decisions and risks for the architect

1. Copy byte for byte: `ble_proto`, `ble_link`, `ble_view`, `ble_auth`, `ble_crypto(_mbedtls)`, `ble_selftest`, `aim_flag`, `button_seq`, `buzzer_pattern` (except the pin list), `buzzer_tones`, `dms_aim`. Copy with small edits: `ble_gatt` (version, threads), `alerts`, `alert_sounds` (if the engine's output type changes), `view_jpeg` (frame source). Keep `sdkconfig.defaults` Bluetooth lines exactly. With TFLM gone, the 48 KB internal-RAM start guard for BLE gets far more headroom.

2. Aiming picture source. The XIAO no longer sees the camera, so the Vision AI V2 must provide a 4:3 grey picture on request, plus the AIM inputs from the same frame and with the same flip. There are two options:
   - Option A: send a 160x120 grey raw frame. That is 19,200 bytes per picture, so 76,800 B/s at 4 a second, which is 768 kbit/s at 8N1 before framing. It needs a UART well above 1 Mbaud, shared with the inference results. The XIAO's `view_jpeg` then encodes and adapts quality as today; only `view_jpeg_offer` changes so it takes grey 160x120 directly.
   - Option B: the Vision board sends a ready JPEG of at most 6144 bytes, about 3 KB typical, so about 12 KB/s. That moves the quality loop (`ble_view_quality`: start at 40, range 15-60, aim at 3072) to the Vision board or needs a feedback message.

   In both options, send pictures only while `ble_gatt_view_on()` is true and the stream asks (`ble_view_wants_frame`), and never store them on either board.

3. AIM and aim-watch inputs need the 478 landmarks (or at least their box), IOD, head yaw/pitch/roll and face luma, per frame and in the sent picture's coordinates. The `aim.*` limits (IOD 0.072/0.090 of the frame width and so on) were set for the old 66° lens (`app_config.h:53-58`). An OV5647 with a different field of view changes IOD at the same distance. Re-derive the limits; do not change the AIM frame layout.

4. Buzzer pitch. The brief says 2-4 kHz, but the current tables use 1400-1900 Hz for looking away (first note), no face and the button tick (`buzzer_tones.c:28-48`). The BLE protocol does not carry tones (the phone has its own), so retuning does not break the link. It does change the sounds that `PROD_SPEC.md` section 7 lists, and `docs/HARDWARE_VALIDATION.md` section 4 checks how distinct they are. The user must decide: keep the tables or raise those notes into 2-4 kHz.

5. Temperature. STATUS `temp_c` and the 80/70 °C pause read the XIAO's ESP32-S3 die today. Decide whether to report the HX6538 (sent over the link), the hotter of the two, or both, with "paused" in STATUS (state 5) when either board pauses. If the Vision link stops delivering, map that to state 6 (camera_error) and `camera_ok = 0` for the view gate.

6. Timing. Critical ACK deadlines are counted from the alert start and from NimBLE accepting it (400 ms for a critical). Wherever the engine runs, its sound decision feeds `ble_link_on_sound` straight away on the XIAO. Only the camera-to-decision delay grows by the UART hop, not the protocol deadlines. `ble_link_tick` must still run at least every 50 ms.

7. Event semantics. Keep ids 0-32, tiers, `audible` meaning and detail texts. The app's scoring and the no-face phone-only rule depend on them. Event times must be uptime seconds of the XIAO's clock, because the phone maps `t_ms` with TIME_PING offsets taken against XIAO uptime.

8. Features that need a decision: event clips and the USB viewer need camera frames on the XIAO (or move to the Vision board), and so do HIL, replay, bench and camcheck. `sleep` must also stop the Vision board.

9. Fix the pre-existing test failure (`test_ble_gatt_auth.py:87`, missing `Kconfig.projbuild`) when the tests are ported.
