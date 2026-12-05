# T2 final check

Result: pass. Both major issues (input saturation on oblique in-car frames and at extreme head poses) are fixed. Everything ran on the host only. Every hardware figure in T2.md is still an estimate (Vela or arithmetic).

## Issues checked

Major 1, saturation on in-car oblique frames: fixed. The shipped graphs now take token inputs over |feature| <= 8 (input scale 2.4415e-4 = 8 / 32767 in gaze_A_head.tflite, gaze_B_eye.tflite and both Vela files, and in gaze_manifest.json). Rule b in cside.py (`FEATURE_LIMIT = 8.0`, `inputs_in_range`) and in the manifest's validity list marks any frame with a feature above 8, or not finite, as gaze-invalid (FRAME bit 1 off), so the engine falls back to head-only. The reviewer's own script on the calibration rows (build_review/T2/night2.py, re-pointed to results/graphs and the new limit) now gives: 100-Driver Day_Cam4 worst row 1.07 deg (was 17.50), Night_Cam4 worst row 1.83 deg (was 14.92), and no row beyond the range on either camera. Day_Cam2 has one row with |feature| 14.2 (error 6.08 deg); rule b marks it gaze-invalid. The other 599 Day_Cam2 rows are within 0.66 deg.

Major 2, clipping at off-axis mounts and extreme poses: fixed. Held-out 100-Driver tune rows, drawn the reviewer's way (seed 999, calibration and diff rows removed, 6,240 frames, build_review/T2_verify/heldout_v.py): the old 2.83 limit would have clipped 3.00 % of Day_Cam4 and 4.06 % of Night_Cam4, as the reviewer found. Under the new 8.0 limit only 3 frames are out of range (Day_Cam4 2, Night_Cam4 1), and all 3 are gaze-invalid. On the 6,237 valid frames the error to float is median 0.120, p99 0.525 and max 1.77 deg (Day_Cam2). Per camera, the largest valid-frame errors are 0.71 to 1.77 deg by day and 0.82 to 1.11 deg at night. The reviewer's pose sweep (build_review/T2/extreme_poses.py, 1,215 poses, which reads the limit from the manifest) shows no clipping up to yaw 60, pitch 40 and roll 30. The error is at most 2.74 deg at |yaw| 45 and 4.75 deg at |yaw| 60 (was 5.92 and 13.69). Graph outputs stay below 0.65 of their range. The reviewer's deviation check (build_review/T2/extreme_dev.py) gives at most 0.41 deg of deviation error at a fixed head pose, with yaw gain 0.97 to 1.02 and no clipped feature group.

The fixer also measured on their own held-out part "chk". That part gives a valid-frame maximum of 1.44 deg, against 1.77 deg on the reviewer's draw. The two draws use different rows, so this is not a contradiction. T2.md states its figure for part chk.

## Commands and results

- `.venv/bin/python -m pytest tests/test_models_gaze.py -q`: 16 passed. `.venv-models/bin/python -m pytest tests/test_models_gaze.py -q`: 15 passed and 1 skipped (the rot6d test needs PyTorch).
- `.venv/bin/python -m pytest tests/test_we2_build.py tests/test_we2_control.py tests/test_gaze_inputs.py tests/test_gazec_parity.py tests/test_mpgraph_gazedeploy.py -q`: 31 passed, 1 skipped.
- `.venv/bin/python tools/we2/gen_models_info.py --check`: rc 0.
- The SHA-256 hashes of the shipped graphs equal those of build_models/gaze/quant/gaze_*_mg_r8v3.tflite (the files that were scored) and the hashes in the manifest.
- Gate 1, run fresh on all 2,000 diff rows with the shipped graphs (build_review/T2_verify/gate1_v.py): the outputs equal the saved predictions in results/preds/diff2000_mg_r8v3.npz. With the gate's own angle formula (float64 arctan2), median 0.1419, p99 0.6596 and max 1.5323 deg against 0.4642 / 1.8912. PASS, the same as T2.md. My first printout gave a median of 0.1399; that came from a float32 arccos in my script, not from the model. The largest |a6| is 4.24 and the largest |e3| is 3.45, well inside the new output ranges (6.36 and 5.19). One of the 2,000 rows is gaze-invalid under rule b; the gate still counts it.
- Gate 2 is recomputed from the cards by the test suite (`test_gate2_scorecard_reproduced`, `test_compare_cells_fails_on_lost_mdd`). It passes: largest increase +0.69 deg on a reported-only cell, +0.05 deg on the 36 primary cells, and no cell lost.

## Small defects fixed during this check

None in the track's files. My scratch scripts are in build_review/T2_verify/ (heldout_v.py, gate1_v.py, night2_v.py, plus their logs).

## Open notes (not blocking)

- Rule b exists as a specification (manifest, cside.py, tests). The firmware gaze stage is still the stub (gaze_runner_stub.c). The integration pass must build rule b into the C code, together with rules a, c and d. gaze_runner.h already points to the manifest and cside.py.
- Absolute error at extreme synthetic poses is still up to 4.75 deg at yaw 60 without any clipping. It is mostly a constant offset (deviation error at most 1.02 deg in the fixer's sweep and 0.41 deg in the reviewer's), so deviation detection holds. The share of out-of-range frames on the real dashpal mount is unknown until frames from that camera exist (T2.md open issue 4).
- The persistent TFLM memory for the CPU BATCH_MATMULs (52.5 KiB) probably exceeds DPV_PERSIST_GAZE_BYTES (T2.md open issue 10). This is for the integration pass.
