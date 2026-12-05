# Track T4 review 1 (adversarial): Python reference engine dms4

Date: 2026-11-29. Reviewer of track T4. Nothing ran on hardware. I did not change any T4 file. My scratch scripts and results are in `build_review/T4/` (my own files: `fuzz.py`, `nan_t.py`, `headonly.py`, `halfgaze.py`, `lookdown_sleep.py`, `lap_perclos.py`, `susp_probe.py`, `susp_probe2.py`, `cand_nf.py`, `equiv_lbw.py`, `no_nf.json`, `no_susp.json`, `r1/`). Another reviewer shares that folder; `equiv.log` and `pytest.log` there may be theirs.

Verdict: fail. One blocking issue (closure alerts can be switched off for as long as a closure lasts), four major issues, several minor ones.

## What I checked and confirmed

Tests: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_engine4_*.py` gave 67 passed, 48 subtests passed in 165.9 s (my run, under memcap.sh).

Rules: no `gaze-deploy`, `DevelopmentWSL2` or `sys.path` hit in `dms4/` code (docstrings only name gaze-deploy as the source). The `sys.path` lines in the tests and in `tools/engine_replay.py` point at dashpal itself. Only `tools/engine_streams.py` holds the gaze-deploy location, as a read-only default. No AI or agent attribution in any T4 file. The stream builder sends bytecode, matplotlib and cache writes into `build_engine/`.

Equivalence (reference mode, core outputs only, not the adapter): re-run on `lbw_tune.npz` with `build_review/T4/equiv_lbw.py`; the result is in the last section.

## Blocking

B1. Closure timers can be suspended for the whole of a closure, however long it lasts, so SLEEP and the 6 s UNRESPONSIVE never fire. `dms4/drowsy.py:476` sets `ep_lookdown` once at onset and `:481` then counts every later frame as suspended. `dms4/engine.py:330` takes "non-frontal" from the eye-readable flags. Those flags also drop when the lids cross during a real closure. In the 100-Driver Sleep clips, 655 closed frames were "non-frontal", and 70 % of them had a head yaw under 15 degrees (`build_review/T4/susp_probe2.py`). Synthetic drivers at 80 km/h with a live phone (`build_review/T4/lookdown_sleep.py`): looking down 2 s and then closing the eyes for 30 s gives no event and no sound. One eye unreadable with the eyes closed for 30 s also gives nothing. Lap glances with dropped lids (`lap_perclos.py`) give no closure alert and no LONG_GLANCE, because the gaze is unreadable and the head stays on the road. Replay with all three suspensions off (`build_review/T4/cand_nf.py no_susp ...`): the held-out Drive_Safe false microsleep/sleep count is unchanged (6 events, 26.1/h), and Sleep recall goes from 0.584 to 0.675. On this tune data the suspension costs 9 points of recall and buys nothing against the missed budget. The contract says "suspended while the driver is looking down" and "while the face is not frontal enough". The code goes further than "while". Fix: cap the look-down suspension (for example, sleep and unresponsive always count, or suspension ends after the single-glance limit), treat a suspended look-down closure as an off-road glance down for the distraction timers, and take non-frontality from head yaw rather than from `eye_ok`. Then re-measure.

## Major

M1. The gaze model running every second frame (architecture 3.5 and 4.5) is not handled. `F_GAZE_RAN` (bit 10) is never read in `dms4/`. If the vision board clears bit 1 on frames where the model did not run, a 5 s eyes-only glance at 40 degrees gives no LONG_GLANCE, and MONITORING_LIMITED fires (463 of 855 frames at level "head"; `build_review/T4/halfgaze.py`). There is no test, and no contract reading is recorded.

M2. Time that does not keep increasing is not handled safely. `dms4/runtime.py:196` raises ValueError on an equal or earlier timestamp. By then `engine.t_prev` and the guard have already moved (`engine.py:153-168`), so the state is left half-updated. The contract's own clock filter (minimum over 10 s) can map time backwards, and so can its 5 s WE2 reset path. One NaN timestamp passes the check and stops calibration for the rest of the trip: STATUS stays "calibrating" and no distraction alert can fire (`build_review/T4/nan_t.py`; `fuzz.py` "time backwards 2 s"). There is no test.

M3. Drivers whose eyes cannot be read are never monitored for distraction. With no readable eye for a whole trip (sunglasses, IR glare), the centre never becomes provisional: STATUS stays 2 and an 8 s head turn of 60 degrees gives no warning (`build_review/T4/headonly.py`). The contract says STATUS 3 includes head-only driving. This comes from the reference, but it is not reported.

M4. The report leaves out costs. The table shows "Look_Down clips with a closure alert 0.19 vs 0.75" as a gain. It does not say that Look_Down clips with no alert at all rose from 0.073 (reference) to 0.309 (product), or 0.158 with the suspensions off. It does not show the suspension's own cost to Sleep recall. The "0" advisories on 100-Driver Drive_Safe could not have come out any other way: the clips are about 5 to 6 s long, and PERCLOS needs 30 s of data. That figure is presented as a measured result.

## Minor

m1. `Engine.tick()` (`engine.py:132`) returns the previous `EngineOut` object, events included, when it is called within 1 s of the last frame. Any caller that forwards events then sends them twice (`fuzz.py`: 2 events from steps, 2 more from ticks).

m2. `Event.ble_record` (`dms4/events.py:69`) does not match the frozen C `ble_link_make_event` (`ble_link.c:1520`). On NaN or infinite values or times, Python raises ValueError or OverflowError where C writes 0. A negative time wraps to 4294966296 where C writes 0. Python rounds halves to even where C rounds them up (value 0.25 gives 2 in Python, 3 in C).

m3. PERCLOS counts closure time that the timers suspend as look-down. An alert driver who glances at the lap for 10 s a minute gets an audible FATIGUE_DROWSY (`lap_perclos.py`: peak PERCLOS 0.21).

m4. Inputs are not checked: `r_drowsy` of 0 or less starts a closure; `head_R` is not checked for being a rotation (all zeros gives a head yaw of 180 degrees and warnings); a frame with every flag set and every field NaN reports `eyes_closed = 0`, meaning open, on the LIVE bit (`fuzz.py`).

m5. The C twin's memory needs are not estimated: 600 s of centre samples (about 3,000) with a weighted median every second, plus up to three 121 x 121 histograms.

m6. Smaller point: `audible` for LONG_GLANCE, VATS, MICROSLEEP and FATIGUE_DROWSY uses the speed gate from the previous frame, because the events are built before `adapter.context()` runs (`engine.py:216-226`).

## Equivalence re-run

`.venv/bin/python build_review/T4/equiv_lbw.py lbw_tune.npz` (under memcap.sh): 47 streams, 317,545 frames, 0 mismatched streams (`build_review/T4/r1/equiv_r1.log`). This confirms the builder's claim for LBW. I did not re-run the 100-Driver files. The equivalence covers the core outputs only, not the adapter's BLE semantics.
