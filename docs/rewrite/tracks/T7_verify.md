# Track T7: final check of the review fixes

Date: 2026-11-29. Everything below was rebuilt and re-run from the current sources on the host. The device is not assembled, so no figure here comes from the device itself. Logs are in `build_review/T7/verify/`.

## Verdict

All five review issues passed to this check are fixed. Two small documentation defects were found and fixed (listed at the end). No code change was needed.

## Issues

1. Stack overflow in `rt_reset` (blocking, raised twice): fixed. `rt_reset` now zeroes the runtime fields around the two calibrators with `memset` and resets the calibrators in place with `calib_reset`, which keeps their pool slots and settings as before. In `runtime_t`, `cal` comes before `hcal`, so the three `memset` ranges are valid and cover every other field. An independent `-fstack-usage` build with `xtensa-esp32s3-elf-gcc -O2 -DDMS_ENGINE_FAST_GEOMETRY=1` gives `rt_reset` 32 bytes (was 250,768), `calib_reset` 48, `dms_engine_init` 48, `dms_engine_reset` 32 and `dms_engine_recalibrate` 80. The largest frame is still `motion_at_loss` at 3,440 bytes, and no frame is dynamic. The ESP-IDF build passes `-Wstack-usage=8192` on all 9 engine sources and builds with no warnings. `tests/test_engine4_c_stack.py` passes with both compilers.

2. One readable-eye sample blocked the head fallback (major, raised twice): fixed. `dms4/runtime.py` `_eyes_ready` and the C twin `rt_eyes_ready` now need, with the head fallback on, 30 s of readable-eye face time in the gaze calibrator before the normal calibration; otherwise the head fallback calibrates. Reference mode is unchanged. The reviewers' probes, re-run on the current code: `review1/hf_probe2.py` gives CALIBRATED head_only at 30.07 s and 0 of 3,984 off-road frames, with or without the readable burst. `review1/hf_probe3.py` gives sound 0 and critical level 0 on all 4,133 frames after 30 s. `review0/probe_fb.py` gives head_only calibration and no LONG_GLANCE for the stray-frame (0 and 25 degrees), no-stray and flicker cases. Its hand-over case hands over at 76.9 s, and the later head_yaw of -22 degrees is the driver's real head turn in that script. The three new tests in `tests/test_engine4_headfallback.py` pass on dms4 and on the C engine.

3. No test of the shipped arithmetic (major): fixed. `RecordedStreamsDeviceArithmetic` runs the fast and plain builds with written bounds and both pass (130 s). A full re-run of `tools/engine_c_parity.py --variant fast --runs product` gives exactly the fixer's figures: 216 streams, 501,677 frames, 3,545 events, 0 overflows, off-road different on 10 frames, zone and category on 11, vats_s on 44 (at most 0.8 s), glance_s on 8 (at most 1.67 s), and 2 event times. T7.md and ENGINE.md now list the glance_s differences. One limit remains and is now written in T7.md: these host builds use the host C library's maths functions, not newlib's, so the device may differ by slightly more.

## Other checks

- Host libraries rebuilt from scratch (`make -B` into `build_review/T7/verify/hostbuild`): no warnings with `-Wall -Wextra -Wstack-usage=8192`.
- ESP-IDF build of `idf_check` into `build_review/T7/verify/idfbuild`: success, no warnings.
- `tests/test_engine4_*.py`: 267 passed, 24 skipped, 248 subtests, 8 min 5 s. The skips are component tests that have no C counterpart, by design.
- Side-by-side fuzzing of dms4 and the C engine (reviewers' scripts, new seeds): `dual_fuzz_hf.py` seeds 21, 22 and 23, and `dual_fuzz.py` seeds 24 and 25. 0 mismatches in 79,511 calls.

## Small defects fixed in this check

- `docs/rewrite/tracks/T7.md` items 3 and 7 pointed to an "item 9" that does not exist. They now point to the "Results after the fixes" list.
- `docs/rewrite/tracks/T7.md` item 3 now says that the device-arithmetic test uses the host maths library, not newlib.

## Still open (not defects of this fix)

- The stricter readable-eye rule changes the product replay a little (T7.md, "Results after the fixes"). It needs the architect's approval, together with T7 open issue 1 (head-only mode reuses MONITORING_LIMITED and MONITORING_RESTORED).
- The engine task needs at least 12 KB of stack. The glue track must give it that, and must log `dms_engine_overflows()` and `dms_engine_events_lost()`.
