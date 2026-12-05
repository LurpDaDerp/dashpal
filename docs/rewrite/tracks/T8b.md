# Track T8b: the engine in the XIAO app, and an end-to-end host simulation

Date: 2026-11-29. Nothing ran on hardware: the device is not assembled. Every figure below is a host measurement with its command, or is marked as an estimate.

## Summary

The XIAO app now runs the real engine. `main/app_engine.c` (the T8a stub) is replaced by a wrapper around `firmware/components/dms_engine/` (the C twin of `dms4/`, track T7). `main.cpp` keeps the firmware 3.6 order for every output, as T8a ported it. The ESP-IDF build succeeds with no warnings. A new host simulation, `firmware/host/xiao_sim`, runs `main.cpp` itself with the engine, the vision-board link core and the Bluetooth link cores. It is fed by dp_link FRAME streams made from the T4 recorded drives, with the Python phone of `tests/dp_phone.py` on the other end. On all 47 LBW tune drives and one synthetic drive, the phone received exactly the EVENT, ALERT, ALERT_STOP and STATUS frames that dms4 gives for the same engine calls.

## What was built

| Part | Files | What it does |
|---|---|---|
| Engine bridge | `main/app_engine_dms.c/.h` (new) | The only file that includes `dms_engine.h`. `dms_engine.h` and the old `dms_core.h` both define `dms_config_t`, `dms_event_t` and the `DMS_EV_*` ids, so no file can include both. It allocates the engine state once at boot (1,494,880 bytes, `heap_caps_calloc` in PSRAM only: it can never fit internal RAM) and the output (about 1 KB). It copies `dp_frame_t` into `dms_frame_t` field by field, and the output into plain types. Build-time checks: the FRAME flag bits match on both sides, and the bridge's event list holds `DMS_CAP_EVENTS`. |
| Wrapper | `main/app_engine.c` (replaces the stub), `main/app_engine.h` | Fills the `dms_output_t` that the frozen paths read: sound, chime, critical level, events (id, tier, audible, detail text, t, t_start, value; past 16 per output they go out first in the next output), eyes_closed, aim state, calibrated, quality. It also returns STATUS state, camera_ok, dropped, head-only mode and off-road. Recalibrate and tag go to `dms_engine_recalibrate` and `dms_engine_tag_last_alert`; a new trip resets the engine. New: `app_engine_get_stats` (frames, drops, ring overflows, lost events, state size) and `app_engine_summary` (for `summary.json`). |
| Glue | `main/main.cpp`, `main/app_config.h`, `main/CMakeLists.txt`, `CMakeLists.txt` | Per FRAME: mapped time, the context (`ble_gatt_context`: speed, phone live), `app_engine_frame`, then T8a's `finish_output` unchanged in order. The order is: `app_sound_set` (the gate before the buzzer), LED, `take_view_ended` -> recalibrate, `aim_flag_update`, LIVE through `ble_live_update(eyes_closed)`, `ble_gatt_set_device`, `note_face`, the view gate, events to the console, `events.jsonl` and the phone (monitored output only, t = XIAO uptime), then the button. With no FRAME for 250 ms, `app_engine_tick`. Added: the engine's overflows and lost events are logged when they change and shown by `stats`. `summary.json` is rewritten every 60 s and at sleep. The engine task stack is now 16 KB (T7 asks for at least 12 KB). `dms_engine` is in `REQUIRES`. |
| Host simulation | `firmware/host/xiao_sim/` (new: `xiao_sim_ble.c`, `xiao_sim_app.c`, `xiao_sim.h`, `shim/`, `build.sh`, `README.md`; after the review `engine_carry_test.c`); `firmware/host/ble_sim.c` (an `#ifdef BLE_SIM_EXT` hook; the default build is unchanged) | Runs `main.cpp`, `app_engine.c`, `app_engine_dms.c`, dms_engine, `we2_link.c`, `link_clock.c`, `alert_sounds.c`, `app_settings.c`, `trip_log.c` and the Bluetooth cores as they are. The engine task runs on a host thread in lockstep with one simulation clock. `ble_gatt.h` is implemented over the same `ble_link` state as on the board. Two programs: `xiao_sim` (parity arithmetic) and `xiao_sim_fast` (the device's float32 centre loops). |
| Tests | `tests/test_xiao_sim.py`, `tests/xiao_sim_harness.py`, `tests/test_fw_engine_glue.py` (new); `tests/test_fw_always_on.py` (its deep-sleep source scan skips the simulation's stand-in `power_deep_sleep`) | See below. |
| Tool | `tools/xiao_sim_replay.py` (new) | All 47 LBW tune drives and the synthetic drive, both builds. |

Mute: the console's mute stays the platform's job, as in firmware 3.x (`alerts_set_muted`, `ble_gatt_set_muted`). So the engine still reports the sound, and the link stops its ALERT with reason "muted". Shadow mode (`alerts.shadow_mode`) is the engine's `muted` input, as the 3.x engine silenced its own output in shadow mode.

## The end-to-end simulation

A drive becomes the vision board's byte stream:

- a HELLO;
- one FRAME per recorded frame;
- a HEALTH every second.

Slots with no observation send nothing. The XIAO receives each FRAME 80 ms plus 0-20 ms of jitter after capture, on a clock 1.5 s ahead of the vision board's. So the link's clock filter, not the stream, gives the engine its times. The phone has a stored pairing and opens a sealed session. It sends its STATE every second (no speed for 20 s, then 62 km/h; the synthetic drive uses 58-64 km/h), acknowledges every routed ALERT at once, and opens every sealed TX frame.

`--trace` prints every engine call, with its inputs and outputs. The test runs dms4 on exactly those calls (same mapped times, same context, the FRAME fields as decoded from the bytes), then checks:

- every engine output field and every event;
- EVENT records, byte for byte, as `Event.ble_record`, with no sequence gap;
- ALERT frames (sound, tier, level, mode) and ALERT_STOP reasons, from dms4's sound, critical level and chime through the `app_sound_set` and `ble_link_on_sound` rules;
- no ALERT_FALLBACK;
- the STATUS state, calibrated bit and LIVE bit against the platform state rule (0 before the hello, 6 after a RESETN pulse with no hello or after 1 s without a FRAME, else the engine's state), with LIVE recomputed from eyes_closed;
- one `events.jsonl` line per event.

The synthetic drive reaches every alert path: CALIBRATED, LONG_GLANCE (the glance warning on the phone), MICROSLEEP and SLEEP (a critical, stepping up), FACE_LOST with the phone-only no-face sound, a button short press (NUISANCE_TAG) and a long press (CALIBRATION_RESET, then CALIBRATED again). No `PLAY cont` line appears: the buzzer never played an alert that the phone had acknowledged.

Results, measured with `.venv/bin/python tools/xiao_sim_replay.py` (output in `build_review/T8b/xiao_sim_replay.json`):

| Build | Drives | FRAMEs | Engine calls | Calls different from dms4 | Events (all equal) | ALERTs (all equal) | STATUS frames checked / wrong | Fallbacks |
|---|---|---|---|---|---|---|---|---|
| `xiao_sim` (parity) | 48 (5.96 h) | 80,911 | 102,323 | 0 | 270 | 63 | 12,802 / 0 | 0 |
| `xiao_sim_fast` (device arithmetic) | 48 | 80,911 | 102,323 | 0 (event times and values not compared) | 270 (id, tier, audible, detail equal) | 63 | 12,802 / 0 | 0 |

Event ids received: CALIBRATED 49, GLANCE 137, LONG_GLANCE 52, VATS 15, UNRESPONSIVE 7, RECENTRED 2, CAMERA_BUMP 1, MONITORING_LIMITED 1, MONITORING_RESTORED 1, MICROSLEEP 1, SLEEP 1, FACE_LOST 1, NUISANCE_TAG 1, CALIBRATION_RESET 1. The LBW streams have about 3.8 observed frames per second, so the engine is ticked in most gaps, and gaps over 1 s show STATUS 6. No frame was dropped by the time rule.

One fault found by the simulation and fixed in it: the board's link task publishes its state snapshot after it receives a FRAME and runs its timers, so the engine never sees a stall that the same FRAME ended. The first version of the simulation read the link state live, and reported STATUS 6 for one frame after each gap. The simulation now follows the board's order.

## Build and size (measured)

ESP-IDF, in `firmware/xiao_esp32s3_sense`: `. ~/esp/esp-idf/export.sh`, then `idf.py -B build_t8b -D SDKCONFIG=build_t8b/sdkconfig set-target esp32s3 build`. Result: exit 0, 0 warnings (`build_review/T8b/idf_build.log`; incremental rebuild after the last edit `idf_build2.log`, also 0 warnings; after the review fixes `build_review/T8b/fix1/idf_build.log`, also 0 warnings). `dependencies.lock` did not change. The figures below are after the review fixes.

| Figure | Value | Compared with T8a |
|---|---|---|
| Application image | 0xcc450 = 836,688 bytes; 47 % of the 1.5 MB partition free | +89 KB (T8a 747,280) |
| Flash code / data | 573,360 / 155,256 bytes (data includes the 3 KB event carry queue placed in PSRAM) | |
| `libdms_engine.a` | 67,574 bytes of code, 1,956 bytes of rodata, no static RAM | |
| Internal RAM (DIRAM) | 144,459 of 341,760 bytes (42.3 %); 197,301 free | +12.4 KB (T8a 132,043), mostly the 8 KB more engine stack |
| Engine state (heap, PSRAM) | 1,494,880 bytes (`sizeof` on the host; ESP32-S3 layout the same within padding, T7) of 8 MB | new |

Commands: `idf.py -B build_t8b -D SDKCONFIG=build_t8b/sdkconfig size` and `size-components` (`build_review/T8b/idf_size*.txt`; after the review fixes `build_review/T8b/fix1/idf_size.txt`).

## Tests (measured)

All with `/home/lurpd/dev/dashpal/.venv/bin/python -m pytest -p no:cacheprovider`, under memcap.sh:

- `tests/test_fw_*.py tests/test_ble_*.py tests/test_dp_link.py tests/test_xiao_link.py tests/test_face_pick.py tests/test_xiao_sim.py` (the glob includes the new `test_fw_engine_glue.py`): 498 passed, 1536 subtests passed, 0 failed, in 68 s (`build_review/T8b/tests_fw_ble.log`). After the review fixes: 503 passed, 1536 subtests passed, 0 failed, in 69 s (`build_review/T8b/fix1/tests_fw_ble.log`).
- `tests/test_engine4_*.py`: 267 passed, 24 skipped (the T7 component-only tests), 248 subtests passed, 0 failed, in 7 min 47 s (`build_review/T8b/tests_engine4.log`). After the review fixes: the same counts, in 7 min 49 s (`build_review/T8b/fix1/tests_engine4.log`).
- `firmware/host/build_ble.sh --force`: exit 0, BUILT. `ble_sim` starts and answers `BOOT 9e3779b9`, `WINDOW 1`, `ADV 00f0` (`build_review/T8b/ble_sim_boot.txt`; again after the review fixes, `build_review/T8b/fix1/`).
- `tests/test_xiao_sim.py` (4 tests): LBW drives 1, 3 and 41 and the synthetic drive, on both builds.
- `tests/test_fw_engine_glue.py` (7 tests, 12 after the review fixes): only the bridge includes `dms_engine.h`; the event ids, sound codes and quality codes are the same numbers in both headers; the stack is at least 12 KB; the state is allocated once in PSRAM; shadow mode, not the console mute, mutes the engine; overflows and lost events are reported; the summary is written before sleep.

The full suite `tests/` was not run: the other test files belong to the WE2 and model tracks, and this track did not touch their code.

## Open issues

1. The architect's decisions from T4, T7 and T8a still stand. They include the head-only hand-over and its use of MONITORING_LIMITED, the bounded closure suspension, the PERCLOS limit, the reset-pulse rules, the mismatch rule, the orientation reset at aim start, and mirrored as OR.
2. `features.csv` is not written, and since the review it is not opened either (before, every trip folder got a header-only file). Its columns are the old engine's inputs, and `device.log_features` has no effect. `summary.json` now has the event counts, audible counts, nuisance tags, trip time, time to calibrate and longest glance. It shows -1 for the shares and the attention score, and 0 s for every zone, under the old zone names. A new summary format is for the cleanup track.
3. config.json engine keys still load into the old `dms_core` config. `dms_engine` runs `dms_config_default` (from `dms4/config_default.json`). Only `alerts.shadow_mode`, `alerts.warning_beeps_s`, `alerts.calib_done_beep`, `aim.*` and `vehicle.camera_mirrored` still act (the glue and the aiming score). Every other engine key, and the 3.x camera keys under `device`, is accepted but has no effect: since the review the boot logs each one, and trip.json counts them as `config_ignored` instead of in `config_keys`. Settings for the new engine need a loader.
4. The engine's worst step is estimated at 41 ms of arithmetic and 110 ms with the PSRAM term (T7, not measured). It runs in the engine task (priority 4, core 1). The link task (priority 6, same core) preempts it and keeps draining the UART, and the 8-deep frame queue holds about 530 ms at 15 fps. This needs measuring on the board.
5. Ticks use XIAO time while frames use mapped capture time, so a FRAME can arrive after a tick with a later time than its own. It is not dropped: neither `dms_engine_tick` nor dms4's `Engine.tick` sets the time of the last accepted input (`t_last_in`), so the time rule only compares FRAMEs with FRAMEs. The real effect is smaller. A tick that is neither stalled nor paused only repeats the last output (no state changes). A stalled tick (1 s or more without a FRAME) moves the engine's step clock (`t_prev`) to the tick's time; the next FRAME then gets dt = 0 (the negative step is clipped) and moves `t_prev` back to its own time, once. Events of that tick can carry a time up to one link latency (about 0.1 s) later than the next FRAME's. A review probe found 0 dropped FRAMEs with up to 100 ms of jitter on LBW drive 1 and on synthetic 5 and 7.5 fps drives (`build_review/T8b/rv/p1.txt`). This still needs a look with the real vision board's latency.
6. Not covered by the simulation: the aiming stream (VIEW relay, AIM records, the recalibration at its end), overheat pauses and the WE2 reset and reboot paths. Those are tested by `tests/test_xiao_link.py` and the source tests. The simulation has no NimBLE timing and no FreeRTOS scheduling.
7. `local_min` from the phone is not an engine input: `dms_ctx_t` has no local time.
8. PROD_SPEC.md still describes firmware 3.6. As in T4, T7 and T8a, the rewrite of the spec, its copy to `G:/My Drive/...` and the wiki ingest are left to the final cleanup. They are outside this track's write area.
9. The LBW streams have about 3.8 observed frames per second, not 15. The 15 fps paths are covered by the synthetic drive only. No recorded 15 fps drive exists in the repository.

## Review fixes

The review raised 13 points. Several were the same point from two reviewers, so they come down to 9. Each was checked against the code. Eight were real and are fixed. One (the open issue 5 text) was wrong in the report, not in the code, and the report is corrected. Logs of the rerun are in `build_review/T8b/fix1/`.

1. Open issue 5 was wrong (raised twice). Confirmed by reading the code: `dms_engine_tick` (`dms_engine.c`) and dms4's `Engine.tick` never set `t_last_in`; only `step` and `no_data` do. So a FRAME that arrives after a tick is never dropped because of the tick. Open issue 5 now describes the real, smaller effect: after a stalled tick, the next FRAME's step is clipped to dt = 0 and the step clock moves back once. No code change.
2. The `muted` field of `app_engine_ctx_t` was set by `main.cpp` but never read (raised twice). Confirmed. The field is removed, and the header now says why: shadow mode is the engine's mute and is read once at boot; the console mute stays the platform's, as in firmware 3.x. Behaviour is unchanged. New test: the context has no mute field.
3. Events past 16 in one output were lost (raised twice). Confirmed: the engine can give 24 events (`DMS_CAP_EVENTS`), `dms_output_t` holds 16 (`DMS_MAX_EVENTS`), and the rest were only counted. Now `app_engine.c` keeps the rest in a carry queue (48 events, in PSRAM) and sends them first in the next output (FRAME, tick or trip end), in order and with their own times. So the phone, `events.jsonl` and the summary get each event once. Only a full queue or a new trip loses events, and those are counted. New test: `firmware/host/xiao_sim/engine_carry_test.c` runs the real `app_engine.c` against a stand-in bridge. It checks 24 events (16 now, 8 next), two full outputs in a row, the trip end, the summary counts, and a new trip. `tests/test_fw_engine_glue.py` builds and runs it.
4. A dropped FRAME was finished at XIAO now (raised twice). Confirmed. `main.cpp` now passes the engine's held time (`s_eo.out.t`, the last accepted FRAME's time). The LIVE bit and the tracked-face clock see the same time again, not a later one. New source test.
5. features.csv was opened with only its header in every trip. Confirmed (`log_features` defaults to 1, and `trip_log_frame` is never called). `main.cpp` now opens the trip log with features off. Open issue 2 says so. New source test.
6. Engine keys in config.json looked applied but had no effect (raised twice). Confirmed. `app_settings.c` now marks each accepted key that has no effect in firmware 4.0 and logs it at boot. These are every old engine key except `alerts.shadow_mode`, `alerts.warning_beeps_s`, `alerts.calib_done_beep`, `aim.*` and `vehicle.camera_mirrored`, plus the 3.x camera keys under `device` (`gaze_every_n`, `redetect_every_n`, `clips`, `clip_*`, `log_features`, `serial_frames`, `behavior`, `behavior_margin_q`). The trip.json boot line now shows `config_keys` (keys that act) and `config_ignored`. Such keys are still accepted, so an old config.json loads and the console can still set them. The loader for the new engine is still open issue 3. New check in `tests/test_fw_console.py`: of 5 keys set, 4 are counted as ignored.
7. The simulation's dms4 reference took its inputs from the simulation's own trace (raised once). Confirmed: a fault in time mapping or context would have been copied into the reference. `tests/xiao_sim_harness.py` has a new check, `input_mismatches`, that does not use the trace. It checks each FRAME's engine time: capture time + 1.5 s clock offset + 80 ms latency, plus 0 to 20 ms of jitter, and never after its receive time. It checks that speed and phone_live follow the STATEs the phone sent, that hello starts at the vision board's HELLO, and that paused stays 0. `tests/test_xiao_sim.py` and `tools/xiao_sim_replay.py` assert it. On all 48 drives and both builds: 0 mismatches. FRAME times were 0 to 14.8 ms above the base on the synthetic drive and 0 to 10.8 ms on LBW drive 1.
8. If the engine state could not be allocated, the boot halted before Bluetooth with a message blaming config.json (raised once). Confirmed. Now the internal-RAM fallback for the 1.5 MB state is gone, because it could never succeed (197,301 bytes of DIRAM free). `app_engine_init` returns `APP_ENGINE_ERR_NOMEM` or `APP_ENGINE_ERR_CONFIG`, each with its own message, and neither blames config.json (the engine does not read it). The boot goes on through the trip log and Bluetooth. It sets STATUS 6 (camera error, with the kept re-aim flag), then halts, so the app sees a fault instead of nothing. New source test. This path has not been run: no host build fakes a PSRAM failure.

Results after the fixes (measured):

- ESP-IDF build: exit 0, 0 warnings. Image 0xcc450 = 836,688 bytes, up 1,008 bytes. DIRAM 144,459 bytes, up 8 bytes: the carry queue is in PSRAM (`EXT_RAM_BSS_ATTR`). Before that move, DIRAM grew by 3 KB.
- `tests/test_fw_*.py tests/test_ble_*.py tests/test_dp_link.py tests/test_xiao_link.py tests/test_face_pick.py tests/test_xiao_sim.py`: 503 passed (5 new), 1536 subtests passed, 0 failed.
- `tests/test_engine4_*.py`: 267 passed, 24 skipped, 248 subtests passed, 0 failed.
- `firmware/host/build_ble.sh --force` and `firmware/host/xiao_sim/build.sh --force`: exit 0, BUILT, no compiler warnings. `ble_sim` boots as before.
- `tools/xiao_sim_replay.py` (`build_review/T8b/fix1/xiao_sim_replay.json`), on 48 drives and both builds: 80,911 FRAMEs, 102,323 engine calls, 0 different from dms4, 270 events and 63 ALERTs all equal, 12,802 STATUS frames with 0 wrong, 0 input mismatches, 0 fallbacks, 0 dropped. These are the same figures as before the fixes. No output had more than 16 events, so the carry never ran in the replay.
