# Eye-centred calibration and re-aim reminders: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The engine learns "straight ahead" from gaze frequency plus pupils centred in the head. The dashcam flags a badly placed camera, and the RoadWise app shows it and lets a paired phone re-aim with the live picture.

**Architecture:** The Python reference engine (`dms/`) and its C twin (`firmware/components/dms_core`) change together and stay event-for-event identical. The board glue (`firmware/xiao_esp32s3_sense/main`) persists the flag, reports it in STATUS bit 7, and opens the aiming stream to paired phones. The app (`RoadWise-V2/src/dashcam`) mirrors the flag and adds the re-aim sheet.

**Tech Stack:** Python 3 + numpy (pytest in WSL `.venv`), C99 (ESP-IDF 5.5 in WSL, host gcc for parity), TypeScript / React Native / Expo (jest), NimBLE.

**Spec:** `docs/superpowers/specs/2026-10-27-reaim-and-eye-centred-calibration-design.md`

## Global Constraints

- Firmware 3.6, engine "dms-core 3.6", INFO `fw_minor` 6. Link version stays 3. Release images (3.3) are untouched.
- New input fields are appended after `scene_luma`, in this order: `iris_x, iris_y, aim_place, aim_limit`. A CSV without them reads them as NaN.
- With `eyes_weight` 1 or no iris data, the calibration is bit-identical to today.
- Event id 32 = `CAMERA_AIM` (appended to `EventType`, the C enum, BLE_PROTOCOL and the app's `EVENT_NAMES`).
- Defaults: `eyes_weight` 2.0, `eyes_centred_x` 0.06, `eyes_centred_y` 0.05, `eyes_min_samples` 10, `eyes_min_share` 0.25, `eyes_agree_deg` 4.0 (subject to Task 5's evidence bar); `aim.watch_bad_score` 0.50, `aim.watch_ok_score` 0.60, `aim.watch_head_deg` 15, `aim.watch_raise_s` 120, `aim.watch_clear_s` 120.
- STATUS `flags` bit 7 = camera needs adjusting.
- A re-aim stream start plays the "camera view" sound, even when muted or in shadow mode.
- Any aiming stream that was on: when it stops, the firmware recalibrates (`CMD_CALIB`) and clears the flag.
- Commits: explicit paths only (`git commit -- <paths>`), no attribution trailers. `PROD_SPEC.md`, the app's `PRODUCT.md` and `DESIGN.md` are never committed.
- Tests: `wsl -e bash -lc "cd /mnt/c/Users/lurpd/Documents/dev/dashpal && .venv/bin/python -m pytest -q <files>"`. App: `npm test`, `npm run typecheck`, `npm run lint`, and e2e with `DASHPAL_FW_REPO=/mnt/c/Users/lurpd/Documents/dev/dashpal DASHPAL_E2E_REQUIRED=1 npm run e2e:dashpal`.

## Review Focus

1. A recorded CSV or HIL stream without the new columns must replay with today's events exactly. Pinned in Task 1 (row round trip) and Task 4 (NaN iris gives an identical calibration).
2. A face that is lost, unreadable or another face must never feed the aim watch: no bad seconds, unless it is the armed no-face state at speed. Pinned in Task 6.
3. A re-aim stream must stop the moment a setup hold starts or a drive or motion is reported, and must never outlive its link. Pinned in Task 7 (test_ble_view / test_ble_link).
4. A phone disconnecting mid re-aim must leave the dashcam recalibrated, the flag cleared, and the buffers wiped. Pinned in Task 7.
5. The app opening the sheet on firmware older than 3.6, or with no link, must still recalibrate (COMMAND 2) and never hang. Pinned in Task 10.

---

### Task 1: Front-end features (Python): pupil offsets and placement

**Files:** Modify `dms/features.py`, `dms/aim.py`, `dms/gaze_inputs.py` (helper). Test `tests/test_features.py`, `tests/test_aim.py`.

**Interfaces:**
- Produces:
  - `gaze_inputs.iris_in_head(cloud, rotation, vis_r, vis_l, min_vis=0.5) -> tuple[float, float]`
  - `aim.aim_placement(inp: AimInput, cfg: AimConfig) -> tuple[float, int]`: `(place, limit)`, where `place` = the min of the frame, size, angle and roll parts, and `limit` 0..3 (earliest wins ties). It gives `(nan, -1)` exactly when `aim_score` returns HINT_NO_FACE.
  - `FrameInput.iris_x / iris_y / aim_place / aim_limit` (NaN default).
  - `features.extract(..., aim_cfg: AimConfig | None = None)`: defaults used when None.

- [ ] Write tests:
  - A synthetic cloud built from the head template with the iris at the corner midpoint gives `(0, 0)` at head yaw 0 and at head yaw 25° (rotation removed).
  - The iris moved 0.1 eye widths toward image right gives `iris_x ≈ +0.1`.
  - No readable eye gives NaN.
  - `aim_placement` equals `min(s_frame, s_size, s_angle, s_roll)` from `aim_score` on the AIM_LIMITS fixtures, and `limit` names the part.
  - `to_row` / `from_row` round-trip the new fields; a row without them gives NaN.
- [ ] Implement as the spec, Part A "How iris_x, iris_y are computed", and Part B "Placement score per frame".
- [ ] Run `tests/test_features.py tests/test_aim.py tests/test_gaze_inputs.py`: PASS.
- [ ] Commit.

### Task 2: Front-end features (C twin), logs and HIL

**Files:**
- Modify:
  - `firmware/components/dms_core/include/dms_core.h` (append 4 doubles to `dms_input_t`)
  - `dms_frontend.c`, `dms_geometry.c` / `.h` (iris_in_head), `dms_aim.c` / `.h` (`dms_aim_placement`)
  - `firmware/xiao_esp32s3_sense/main/trip_log.c` (FIELDS and format)
  - `firmware/host/hil_host.c`, if it builds inputs field by field
- Test:
  - `tests/test_c_frontend_parity.py` (new fields compared)
  - `tests/test_c_core_parity.py` (`INPUT_TAIL` += the 4 names)
  - `tests/test_aim.py` (C `dms_aim_placement` parity)

**Interfaces:** Produces `void dms_aim_placement(const dms_aim_input_t*, const dms_config_t*, double *place, int *limit)` and `dms_input_t.iris_x, iris_y, aim_place, aim_limit` (`aim_limit` as a double; NaN with no face).

- [ ] Extend the parity tests first and run them: FAIL (missing fields).
- [ ] Implement in C, operation for operation like Task 1.
- [ ] Run the front-end, core and aim parity tests: PASS.
- [ ] Commit.

### Task 3: Settings

**Files:** Modify `dms/config.py` (`CalibrationConfig.eyes_*`, `AimConfig.watch_*`, with validation), and regenerate `firmware/components/dms_core/include/dms_config_gen.h` and `src/dms_config_gen.c` via `tools/gen_config_header.py`. Test the existing config and parity tests.

- [ ] Add the fields with the Global Constraints defaults. `validate()` checks:
  - `eyes_weight >= 1`
  - `0 < eyes_centred_* < 0.5`
  - `eyes_min_share` in [0, 1]
  - `0 <= watch_bad_score <= watch_ok_score <= 1`
  - `watch_raise_s`, `watch_clear_s` > 0
- [ ] Regenerate the C config. Run `tests/test_c_core_parity.py -k config` and `tests/test_engine.py`: PASS.
- [ ] Commit.

### Task 4: Eye-centred road mode (Python + C)

**Files:**
- Modify:
  - `dms/calibration.py`: `CalibFrame.iris_x / iris_y`; samples and win tuples gain 2 values; `histogram_mode(..., weights=None)`; `road_mode`; wiring in `_check`, `_stable`, `_confirm`, `_recheck`
  - `dms/engine.py`: CalibFrame assembly
  - `firmware/components/dms_core/src/dms_core_calibration.c`, `dms_core_internal.h` (`[cap][8]`), `dms_core_engine.c`
- Test:
  - `tests/test_engine.py` (new calibration cases)
  - `tests/parity_streams.py` (streams with iris inputs)
  - `tests/test_c_core_parity.py`

**Interfaces:** Produces `road_mode(samples, cfg) -> tuple[ModeResult | None, bool]` (the mode, and `eyes_override`). The C twin is `static int road_mode(...)` with the same arithmetic order.

- [ ] Tests:
  - (a) Iris NaN on every sample: the same events and centre as `eyes_weight` 1, and as before the change (a recorded stream).
  - (b) A 40 % gaze cluster at a dash screen with off-centre pupils and a 60 % road cluster with centred pupils: the centre lands on the road.
  - (c) The same clusters at 55 % screen (centred pupils at the road): `eyes_override`, no early pass at 20 s, a pass at the road by 60 s or the deadline.
  - (d) The phone guard picks the upper cluster exactly as before when every pupil is centred.
- [ ] Implement Python, then C.
- [ ] Add parity streams covering (b) and (c), noisy iris inputs, and iris NaN gaps.
- [ ] Run the engine and C-core parity tests: PASS.
- [ ] Commit.

### Task 5: Evidence on Look Both Ways, and the default

**Files:**
- Create `tools/eyes_centred_eval.py`: pupil-offset spread on road-labelled frames, swing on off-road glances, and a before/after replay through `tools/lbw_replay_eval.py`'s machinery with `eyes_weight` 1 vs the tuned values.
- Modify `dms/config.py` defaults if tuning moves them.
- Output: `artifacts/eyes_centred_eval.json`.

- [ ] Run the offset statistics.
- [ ] Run before/after on the 75 sessions at 50 and 30 km/h. Record time to ready, centre error, tracking error and nuisance alerts.
- [ ] Tune `eyes_centred_x/y`, `eyes_weight`, `eyes_min_share` and `eyes_agree_deg` on the data, with no change to the evaluation metric definitions.
- [ ] Decide: keep `eyes_weight` > 1 only if no metric is worse; otherwise set it to 1. Regenerate the C config if any default changed. Rerun the parity tests.
- [ ] Commit (tool + config + regen). The numbers go in `docs/DESIGN.md` (Task 11) and the commit message.

### Task 6: Aim watch and CAMERA_AIM (Python + C)

**Files:**
- Create `dms/aim_watch.py`.
- Modify:
  - `dms/alerts.py` (`CAMERA_AIM` appended, Tier.ADVISORY, MESSAGE)
  - `dms/alert_manager.py` (PRE_READY_AUDIBLE, WARMUP_AUDIBLE, out-of-view exemption)
  - `dms/engine.py` (watch step between the no-face block and alerts; resets on trip, driver change and `force_recalibration`; `EngineOutput.aim_state`)
  - The C twin in `firmware/components/dms_core/src/dms_core_aimwatch.c` (new), plus `dms_core_internal.h`, `dms_core_engine.c`, `dms_core_alerts.c` and the generated enum
  - `dms_core.h` (`dms_output_t.aim_state`)
  - `firmware/components/dms_core/CMakeLists.txt` and the host build lists
- Test: `tests/test_engine.py` (watch cases), `tests/parity_streams.py` (watch streams), `tests/test_c_core_parity.py`.

**Interfaces:**
- Produces:
  - `AimWatch(cfg).reset()`
  - `AimWatch.step(t, dt, observed: bool, place: float, limit: int, no_face_moving: bool) -> Event | None`, plus fields `bad_s`, `good_s`, `state` (0/1/2)
  - `EngineOutput.aim_state: int`
  - C: `dms_output_t.aim_state`
- Observed frame = `quality != LOST and not other_face and (ctx.calib_ok or not ctx.speed_known)`, plus the head within `watch_head_deg` of (`cs.head_yaw`, `cs.head_pitch`) when finite.
- `no_face_moving` = `no_face and nf_sound`.

- [ ] Tests:
  - 120 s of `aim_place` 0.3 at speed gives one CAMERA_AIM (tier 1, audible, chime), state 2, detail `frame` when `limit` is 0.
  - 0.55 (neutral) never raises; it drains `bad_s`.
  - 120 s at ≥ 0.60 gives state 1.
  - LOST, HEAD-away and other-face frames change nothing.
  - No face at 30 km/h, armed, for 130 s raises it, with detail `no_face`, audible while the face is out of view.
  - Before ready and in the warm-up it still chimes.
  - Mute / shadow mode: `audible` set, the firmware stays silent (existing path).
  - A second raise within 10 min is silent (the advisory repeat limit).
  - `force_recalibration` resets the watch.
- [ ] Implement Python, then C.
- [ ] Add parity streams: raise, clear, no-face raise, reset by recalibration.
- [ ] Run the engine, parity and alert tests: PASS.
- [ ] Commit.

### Task 7: Board glue: flag, STATUS bit, re-aim streams, sound, version

**Files:**
- Modify in `firmware/xiao_esp32s3_sense/main/`:
  - `ble_view.h` / `.c`: stream kind; gates with `paired` (`ble_view_gates_t.paired`); `left_s` with no hold; `BLE_VIEW_KIND_SETUP` / `REAIM`
  - `ble_link.h` / `.c`:
    - `view_gates` sets `paired` = authorized and not the hold's link
    - BLE_DO_VIEW arg 2 = a re-aim stream started (arg 1 = setup started, 0 = stopped)
    - STATUS flag bit 7 from `ble_link_set_aim_needed(L, int)`
  - `ble_gatt.c`:
    - on BLE_DO_VIEW stop after on: `serial_io_inject(CMD_CALIB)` + `aim_flag_clear()`
    - on re-aim start: `alerts_play_system(SOUND_VIEW)`
    - BLE_FW_MINOR 6
  - A new `aim_flag.c` / `.h`: an NVS u8 (namespace "dmsaim", key "need"); `aim_flag_init()`, `aim_flag_get()`, `aim_flag_set(int)` (writes only on change, from the engine task)
  - The engine task (where `dms_core_step` output is consumed): an edge of `out.aim_state` sets or clears the flag
  - The console `status` line: aim_needed, aim_state, bad_s, good_s
  - `buzzer_pattern.c` / `buzzer_tones.c` / `alert_sounds.h`: `SOUND_VIEW`, two 80 ms pips 120 ms apart (active); two short G7 pips (passive); plays when muted
  - Every "3.5" version string
- Also modify `firmware/host/ble_sim.c` (STATE bit 7, the aim flag setter) and `firmware/host` build lists.
- Test:
  - `tests/test_ble_view.py`:
    - a paired link starts with no hold
    - a provisional link gets not_allowed
    - a hold starting stops a re-aim stream with not_allowed
    - `left_s` = the budget
    - gate order unchanged for setup
  - `tests/test_ble_link.py`: STATUS bit 7; BLE_DO_VIEW args; a disconnect stops a re-aim stream silently
  - `tests/test_ble_sim.py`: bit 7 via STATE
  - `tests/test_fw_sound_order.py` / `test_fw_pure.py` if SOUND enums are pinned

- [ ] Write the failing tests above. Run them: FAIL.
- [ ] Implement.
- [ ] Rebuild the simulator. Run the BLE / fw tests: PASS. Run the full pytest suite: PASS (740+ tests).
- [ ] Commit.

### Task 8: Build, flash, live test on the board (COM3)

- [ ] `wsl -e bash -lc ". ~/esp/esp-idf/export.sh && cd .../firmware/xiao_esp32s3_sense && idf.py -B build build"`: it builds, with app size under 1.5 MB.
- [ ] Flash (usbipd attach to WSL, or esptool from Windows) with `app-flash`. The boot log shows "dms-core 3.6".
- [ ] Live checks with the user:
  - the `status` line and features over USB show `iris_x/y` steady when looking ahead and swinging on eye-only glances
  - calibration gets ready
  - fps compared with before (`stream`-off windows)
  - with `aim.watch_raise_s` set to 10 via the settings, moving the face to an edge raises the flag
  - the flag survives a reboot
  - set back to 120
- [ ] Record the results in `docs/HARDWARE_VALIDATION.md` (Task 11).

### Task 9: App protocol, link, transport, runtime (RoadWise-V2)

**Files:**
- Modify in `src/dashcam/`:
  - `protocol.ts`: `STATUS_FLAG.REAIM = 1 << 7`; `EVENT_NAMES[32] = 'CAMERA_AIM'`
  - `transport.ts`: the paired VIEW subscription; `subscribePairedView(fn)` / `unsubscribePairedView()`; opened with the paired sealer's `openView`
  - `link.ts`: `onAimFrames(fn)`, routing AIM and VIEW_STATE frames from the paired link
  - `runtime.ts`: `DashcamState.reaim`, mirrored and persisted (settings key `dashpal.reaim.<dashcamId>`, cleared on forget / new pairing); `startReaim()` / `stopReaim()` passthroughs as needed by Task 10
  - `__fixtures__/fakeRuntime.ts`, `__fixtures__/fakeDashcam.ts`: COMMAND 10 from a paired connection with no hold
- Test: `src/dashcam/__tests__/{protocol,link,transport,runtime}.test.ts`.

- [ ] Write the failing tests: bit 7 decoded; event 32 named; the paired VIEW record reaches the listener only while subscribed; AIM / VIEW_STATE reach `onAimFrames`; `reaim` persists across a runtime restart and clears on forget.
- [ ] Implement. Run `npm test -- src/dashcam`, then `npm run typecheck`: PASS.
- [ ] Commit (explicit paths).

### Task 10: App UI: HUD dot, Home card, Settings row, re-aim sheet

**Files:**
- Create `src/dashcam/reaim.ts` (flow), `src/dashcam/ui/ReaimSheet.tsx`, `src/dashcam/ui/ReaimCard.tsx`.
- Modify:
  - `ui/HomeDashpal.tsx`, `ui/HudDashpal.tsx` (yellow `palette.minor` when `reaim` and the dot is ok or warn), `ui/status.ts` if needed, `copy.ts`
  - `src/features/settings/DashcamScreen.tsx`, `app/(app)/settings/dashcam.tsx` (`aim` param)
  - `src/features/drive/__tests__/HudScreen.test.tsx` (yellow allowed for this case)
  - `src/ui/drive/hudTokens.ts` (comment)
- Test: new `reaim.test.ts`, `reaimSheet.test.tsx`; `screens.test.tsx`; `hudDashpal.test.tsx`; `aimPrivacy.test.ts` (PICTURE list + reaim.ts checks); e2e `src/dashcam/__e2e__/reaim.e2e.ts`.

**Interfaces:** `createReaimFlow(deps) -> { start(): void; stop(): void; onViewFrame(fn); onAim(fn); status(): ReaimStatus; reason(): ViewReason | null; streamed(): boolean }`. `ReaimStatus = 'idle'|'starting'|'live'|'stalled'|'refused'|'unsupported'|'offline'`.

- [ ] Write the failing tests:
  - The flow sends COMMAND 10 arg 1 and starts; it stalls and retries at 4 s / 3 s and gives up at 15 s.
  - Done sends arg 0 and unsubscribes; Done with no stream sends COMMAND 2.
  - Firmware < 3.6 gives `unsupported`: the button sends COMMAND 2 only.
  - Refusal copy per reason.
  - The HUD dot is yellow with reaim (green and grey cases), red still wins.
  - The Home card shows only when paired and reaim, and its tap pushes `/settings/dashcam?aim=1`.
  - The Settings row shows the dot and caption; `aim=1` opens the sheet.
- [ ] Implement with copy from the spec, Part D.
- [ ] Run `npm test`, `npm run typecheck`, `npm run lint`, then e2e (rebuilt `ble_sim`): PASS.
- [ ] Commit (explicit paths). Ping the audit session.

### Task 11: Docs and specs

- [ ] Firmware repo: `docs/BLE_PROTOCOL.md` (§1 privacy, STATUS bit 7, COMMAND 10 for paired phones, §3.5 gates per kind, event 32, "camera view" sound, Not covered), `docs/DESIGN.md` (road_mode, aim watch, LBW numbers), `docs/AIM_LIMITS.md` (the watch), the board README (console, version, sound), `docs/HARDWARE_VALIDATION.md` (Task 8 results). Commit.
- [ ] `PROD_SPEC.md` (local): sections 1, 3, 4, 5, 7, 8, 11, 13, 14, 15 to the new behaviour. Copy it to `G:/My Drive/greenlight-initiative/brain/raw/dashpal/features.md`; ingest per the brain CLAUDE.md.
- [ ] App: `src/dashcam/PROTOCOL.md` (commit), `PRODUCT.md` and `DESIGN.md` (local, small in-place edits). Copy PRODUCT.md to `brain/raw/app/product-spec.md`; ingest.
