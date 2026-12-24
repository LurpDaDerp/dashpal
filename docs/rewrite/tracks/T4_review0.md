# Review of track T4 (Python reference engine dms4), correctness lens

Verdict: fail. I found one blocking issue: `Engine.tick()` hands back the previous frame's output, including its events and chime. There are also five major issues and several minor ones. Every number in the T4 report that I re-ran came out the same. Everything ran on the host. Nothing ran on hardware.

## What was checked

- I read ARCHITECTURE.md in full (sections 6, 7 and 11 in detail). I also read note A (sections 2 and 3.3), note C (sections 4 and 5) and the drowsiness and zone parts of note E.
- I read every file in `dms4/`, `tools/engine_replay.py`, `tools/engine_streams*.py`, the four test files and `docs/ENGINE.md`.
- I compared the code with gaze-deploy's `dms/decision.py`, `dms/drowsy.py`, `dms/alerts.py`, `dms/validity.py` and `configs/dms_default.json`, read-only. I also compared it with dashpal's old `dms/alert_manager.py`, `dms/aim_watch.py`, `dms/aim.py`, `dms/context.py` and `dms/engine.py`.
- All of my scripts and outputs are in `/home/lurpd/dev/dashpal/build_review/T4/`. I did not change any track file and did not write into `build_engine/`.

## Reproduced results

- `.venv/bin/python -m pytest -p no:cacheprovider tests/test_engine4_*.py -q`: 67 passed, 48 subtests passed, 118 s.
- Full equivalence (`build_review/T4/rerun.py equiv`, which calls `engine_replay.equivalence`): 216 streams, 501,677 frames, 0 mismatched streams, largest deviation difference 0.0. This matches the report.
- Product replay (`rerun.py product`) matches the report: LBW 50 warnings and 1 without a real glance (0.23/h); recall 0.61 at 3 s and 0.91 at 3.5 s; 0 advisories; 0 microsleep or sleep. On 100-Driver held-out Drive_Safe: 26.1/h microsleep plus sleep. Sleep recall 0.584; Look_Down closure share 0.194.
- Reference-mode replay (`rerun.py reference`) also matches: 67 warnings, 2 false, recall 0.86 at 3 s, 1 LBW microsleep, Drive_Safe 30.5/h, Sleep recall 0.729, Look_Down 0.745.
- Stricter false-warning check (`strict_false.py`): for each LONG_GLANCE, the share of labelled slots off the road in the 3.5 s before it. Product: 0 warnings under 25 % and 2 under 50 %. The LBW distraction result therefore does not depend on the window rule being lenient.
- Suspension ablation (`variants.py`, `lbw_nosusp.py`), product config:
  - All three suspensions off: Sleep recall rises to 0.675 and Look_Down closure share to 0.685.
  - Drive_Safe stays at 26.1/h and LBW stays at 0 microsleep or sleep.
  - Look-down suspension alone costs 0.066 Sleep recall; non-frontal suspension alone costs 0.018.
  - Microsleep at 1.0 s with the suspensions on: Sleep recall 0.657, Drive_Safe 30.5/h.

## Blocking

1. `dms4/engine.py:131-133`: `tick()` returns the previous `EngineOut` object itself while the camera is not yet stalled (`check_tick.py`). A tick 0.4 s after the step that produced CALIBRATED returned the same object again: same events, same chime, same `t`. The XIAO calls `tick()` at least every 0.5 s whenever no FRAME arrives. A glue layer that forwards each call's events would send events twice and play chimes twice. MICROSLEEP, SLEEP and UNRESPONSIVE events are scored by the app, so this matters. The fix is to return a fresh output with no events and no chime.

## Major

2. STATUS while paused (`engine.py:131-138`, `engine.py:281-287`). A PAUSE (overheat) stops FRAMEs, so the XIAO only calls `tick()`. After 1 s that reports state 6 camera_error with `camera_ok` 0, instead of state 5 paused. Before 1 s it reports the old state (`check_pause.py`: calibrating at 0.5 s, camera_error at 1.0 s and 3.0 s). The 5 s RESETN rule would then reset the WE2 during a pause. No test covers this: `test_booting_and_paused` only passes `paused` together with a frame.
3. The engine stops with `ValueError: timestamps must increase` on a repeated or earlier frame time (`runtime.py:197`; `check_backstep.py` crashes for steps of 0, -2 ms and -50 ms). On the device, the smallest-delay clock filter of section 6 can move times backwards. A WE2 reset also restarts `t_cap_us`, so for up to 10 s mapped times fall far into the past. Neither the engine nor its notes say what happens then: drop the frame, or restart. A crash is not acceptable on the device.
4. A look-down suspension lasts for the whole closure episode with no time limit. It also holds off the 6 s eyes-closed UNRESPONSIVE (`drowsy.py:163-169`). `check_lookdown_sleep.py`: gaze down for 1 s with the head forward, then eyes closed for 20 s, gives no event and no sound. The ladder sees the lids as closed and drops to head level, the head is forward, so the decision layer reports the driver as on the road. The contract wording allows this reading, but T4 did not list it as an open issue. It needs an architect decision, for example a time limit on the suspension, keeping the 6 s escalation live, or a long look-down counting as a glance. The ablation shows the trade: the suspensions remove about half of the Look_Down closure alerts (0.685 to 0.194) and cost 0.091 Sleep recall.
5. PERCLOS is not P80 (`config_default.json`, drowsy.perclos_z 0.45). The contract asks for P80. T4 uses relative closure of 0.45 or more, which is documented as open issue 2. However, the sources block marks the 15 % limit as "C [S: VTTI 15 %, Dziuda]". Those published limits are for P80, not for this measure, so the citation does not apply. The advisory also cannot run on 100-Driver at all: it needs 30 s of usable data in a 60 s window, while the held-out clips have a median of 3.9 s and short prefixes. The report's "100-Driver advisories 0" is therefore no measurement at all, not a pass.
6. The cause of the budget miss is not shown. In 167 of 169 100-Driver units the prefix has less than 30 s of face. In 4 of the 5 units with a false microsleep or sleep, the driver's open-eye level comes from only 3.6 to 5.3 s of face, while the level needs just 10 samples (2 s). The device learns that level over 120 s. The report puts the events down to real deep closures or infrared landmark failures and does not mention the immature open level. The candidates it tested (microsleep 2 s, a deeper closure threshold, no infrared) were all measured on this same confounded set. The miss is still a correct result, and it is honestly reported.

## Minor

7. The VATS defect wording in T4.md and ENGINE.md does not match the data. With `vats_clear_margin_s` 0, drive 10 gives 14 VATS between 226.5 and 233.3 s, not "9 in 2 s". gaze-deploy's own recorded run of drive 10 has 0 VATS. The flaw is in its code, but with its 1 s clear it does not show on this drive (`check_vats.py`).
8. `engine.py:202, 218, 223, 236`: events take `audible` from `self.adapter.alert_ok` before `adapter.context()` updates it in `adapter.step` (line 266). Each change of the speed gate therefore reaches the events one frame late. The old engine updated the context first.
9. `alerts.py:68-75`: `on_since` is not reset when a distraction starts or ends. A VATS that starts on an on-road frame inherits an old `on_since` and counts as returned at once, skipping the 0.3 s rule.
10. `streams.py:87`: `frame_at` hard-codes 640x480, but the records are 800x800 (LBW) and 1920x1080 (100-Driver), and `iod_px` and `lm_box` are measured in the record's pixels. The aim placement in the replays is therefore wrong in size and aspect. CAMERA_AIM 0 in the replays tells us nothing.
11. `calibration.py:398-408`: the still gate also stops `face_s` from growing. "Provisional after 30 s of face time" therefore becomes 30 s of still-head sample time. Also, the gap check (`calibration.py:359`) compares the fresh histogram's centroid `mode()` with the median-refined centre, which mixes two estimators.
12. `advisory.py:72-73`: yawn length is measured up to the first frame below the limit. It overstates by up to one frame interval (0.13 s at 7.5 fps) and does not follow the half-interval rule used elsewhere.
13. The equivalence check compares no PERCLOS, `glance_s` or `vats_s` values (the streams do not record the reference's PERCLOS), so the input to the product advisory has no parity check.
14. `decision.py:281-284`: while the gate is closed, `glance_I` is set to 0 but `glance_on` is kept. After the gate opens, the LONG_GLANCE onset and value describe a longer glance than the timer counted.
