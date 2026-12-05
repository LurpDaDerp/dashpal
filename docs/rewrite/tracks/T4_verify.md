# T4 final check

Result: pass. Both blocking issues and all nine major issues are fixed, or written up as open issues for the architect. Everything ran on the host only. Nothing ran on hardware, because the device is not assembled.

## Issues checked

1. Blocking: tick() returned the previous output with its events. Fixed. `build_review/T4/check_tick.py` now prints "tick +0.4 s events [] same object False" with the tick's own time. `fuzz.py` "tick duplicates events" passes: 2 events from step, 0 from tick.
2. Major: STATUS 5 was never reported during a pause. Fixed. `check_pause.py` gives "paused, camera_ok True" at +0.5, +1 and +3 s. The stall clock restarts when the pause ends.
3. Major (two findings): times that did not increase, and NaN times. Fixed at the engine boundary. Such a frame is dropped before it changes any state, and its output has `dropped` set. `check_backstep.py` gives "ok, calibrated True" for steps of 0, -2 ms and -50 ms. `nan_t.py` gives the same events with or without a NaN at frame 300 or 700. `fuzz.py` "time backwards 2 s" and "NaN time" pass.
4. Blocking and major: the closure-timer suspension had no limit. Fixed in a bounded form that the architect must confirm (T4 open issue 8). The 6 s eyes-closed UNRESPONSIVE is never suspended. Non-frontal now comes from head yaw over 45 deg, not from the eye-readable flags. A closure that starts right after a downward look is an off-road "down" glance. Results: `check_lookdown_sleep.py` "gaze down 1 s then eyes closed 20 s" gives LONG_GLANCE down, UNRESPONSIVE eyes_closed and no_return, max sound 3. `lookdown_sleep.py` gives critical level 3 in all three cases. With one eye unreadable it gives MICROSLEEP, SLEEP and UNRESPONSIVE. `lap_perclos.py` gives LONG_GLANCE and UNRESPONSIVE on each lap look. MICROSLEEP and SLEEP are still held off for a whole look-down closure, but UNRESPONSIVE and the distraction warning now cover that case. That is one of the remedies the reviewer offered.
5. Major: the PERCLOS limit was cited as a published P80 value. Fixed. The config source now says that the measure is a design choice and that the 15 % limit on it needs approval. T4.md now marks the 100-Driver advisory rate as not measurable, because PERCLOS was defined in only 3 % of the clips.
6. Major: the start-up confound behind the missed budget was not stated. T4.md now states it: 167 of 169 units have less than 30 s of prefix face, and the open-eye level was learned from 3.6 to 5.3 s of face in 4 of the 5 offending clips. My replay confirms that only 2 units, 17.5 s in total, have at least 30 s of prefix face. A re-score on that subset would mean nothing.
7. Major: FRAME bit 10 was ignored. Fixed. When bit 10 and bit 1 are both clear, the engine reuses the last gaze for up to 0.25 s. `halfgaze.py`, with gaze cleared on every second frame, now gives LONG_GLANCE at 83.9 s, the same as with gaze on every frame. There is a test at 15 fps with gaze at 7.5 fps.
8. Major: drivers whose eyes are never readable never calibrate. This is not fixed. It is reported as T4 open issue 9, with a head-pose fallback proposed for the architect. That is what the reviewer asked for. `headonly.py` still gives "calibrated False, status 2".
9. Major: the report left out costs. Fixed. T4.md now has the share of clips with no alert, the suspension ablation, the per-cue ablation, and the advisory figure marked as not measurable.

## Commands and results

- `.venv/bin/python -m pytest -p no:cacheprovider tests/test_engine4_*.py -q`: 99 passed, 77 subtests passed (89 s).
- `.venv/bin/python -m pytest -p no:cacheprovider tests/test_engine.py tests/test_aim.py -q`: 187 passed, 49 subtests passed (108 s).
- `tools/engine_replay.py --equivalence` (under memcap.sh): 216 streams, 501,677 frames, 0 mismatched streams, maximum deviation and timer difference 0.0.
- `dms4/alerts.py` changed at 05:06, after the fixer's replays (04:55 to 05:03). So I ran the replays again under new names (`build_engine/replay/verify_{product,reference,no_susp}.json`, logs in `build_review/T4/verify/`). Every figure matches the T4.md table. Product: LBW 1 warning without a real glance (0.23/h), long-glance recall at 3 s 0.61, 0 microsleep or sleep. 100-Driver Drive_Safe: microsleep and sleep 26.1/h. Sleep closure recall 0.608. Look_Down closure 0.321, no alert 0.206. Reference mode: 0.729, 0.745 and 0.073. No suspension: 0.675, 0.685 and 0.158.
- `build_review/T4/fuzz.py`: all cases OK. `check_vats.py`: 1 VATS on drive 10 (14 with the margin set to 0).
- A grep of `dms4/` for `DevelopmentWSL2` and `sys.path` finds nothing. `gaze-deploy` appears only as a source name in docstrings (T4 open issue 7). A grep for attribution finds nothing.

## Small defect fixed during this check

None. I changed no track file. I only added probe files under `build_review/T4/verify/` and the replay results named above.

## Open notes (not blocking)

- Minor: a face frame with bit 10 and bit 1 both clear never starts MONITORING_LIMITED, even after the 0.25 s gaze hold runs out. If the WE2 ever skips the gaze model on every frame, for example when no eye is readable, MONITORING_LIMITED never fires. The synthetic test driver never sets bit 10, so in the synthetic tests every face frame without gaze counts as "skipped". `build_review/T4/verify/headonly_bit10.py`: a calibrated driver whose eyes become unreadable gets MONITORING_LIMITED at 62.1 s with bit 10 set, and never with bit 10 clear. Suggested fix: block the start only while the hold is still fresh, and set bit 10 in `tests/engine4_synth.py`.
- Minor, for the architect and the glue track: the engine drops frames whose time goes backwards. After a WE2 reset, the section 6 clock filter (minimum over 10 s) holds the old offset for up to 10 s. That is longer than the 5 s RESETN rule. Unless the glue resets its filter on a new HELLO, every reset could trigger the next one, in a loop. ENGINE.md says the glue "should" do this. It needs to be a "must" in section 6 of the architecture.
- These decisions are still open for the architect (T4 open issues 2, 8 and 9 and the budget section): the bounded suspension, which still holds off MICROSLEEP and SLEEP for a whole look-down closure; the 15 % limit on the non-P80 PERCLOS; the head-only centre fallback; and arming the closure timers only after enough open-eye data. The 100-Driver microsleep and sleep budget is still missed (26.1/h), and the start-up confound is stated next to that figure.
