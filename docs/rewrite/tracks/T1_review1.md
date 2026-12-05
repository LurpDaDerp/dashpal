# Review of track T1 (landmark model and detector), adversarial lens

Verdict: pass, with six major issues and four minor ones. I found no blocking issue in T1's own deliverables. T1 reports its two failures honestly: the detector ROI gate, and the 7 fps estimate against the 15 fps target. But the shipped models do worse than the report suggests once they leave the exact crops T1 tested on. Everything below ran on the host. Nothing ran on hardware. Every time and SRAM figure is a Vela 5.2 estimate. I changed no track file. My scripts and outputs are in `/home/lurpd/dev/dashpal/build_review/T1/` (`adv_landmarks.py`, `adv_landmarks2.py`, `adv_e2e.py`, `adv_attr.py`, `vela_size/`).

## What I ran

- `.venv/bin/python -m pytest -q tests/test_models_rewrite.py tests/test_models_manifest.py`: 14 passed in 5.3 s.
- `memcap.sh .venv-models/bin/python build_review/T1/adv_landmarks.py` and `adv_landmarks2.py`: I ran the shipped pre-Vela landmark model against the float original on 120 held-out crops. The crops were perturbed (shift, zoom, roll, exposure, noise, grey) or replaced with garbage images.
- `memcap.sh .venv-models/bin/python build_review/T1/adv_e2e.py` and `adv_attr.py`: the full detector + landmark pipeline on 200 held-out frames, quantised against float. Also the detector on 400 unfiltered held-out 100-Driver frames and on frames rotated by 90, 180 and 270 degrees.
- Vela 5.2 with `--optimise Size` on `face_landmarks_v2_dp_a16w8.tflite` (Himax ini, u55-64): 1536.23 KiB, 0 CPU ops. 1536 KiB is the floor.

## Major issues

1. The quantised detector reports faces where float finds none, and the report's "same faces on all 552 frames" claim is a selection effect. The classifier output has scale 0.141 logit. Any background logit within ±0.07 rounds to exactly 0, which is score 0.5. MediaPipe and the firmware keep score >= 0.5 (`firmware/we2/mpgraph/src/mpg_detect.c:48`). On 400 held-out 100-Driver frames that `build_crops.py` did not keep, the quantised detector found a face on 5 frames where float found none. All 5 had score exactly 0.500, and float-mesh presence on 4 of them was 0.0 to 0.012. On a 6th frame it found 2 faces where float found 1. The 552 frames were chosen because the float pipeline found a face with presence >= 0.5 (`build_crops.py` lines 92-99), so they cannot show extra faces. Fix: re-quantise the classifier outputs to a ±100 logit range (also suggested in review 0) so that 0 is never hit by rounding, then re-test on unfiltered frames.
2. The real device pipeline was never measured end to end. T1 tested the quantised landmark model on float-detector crops, and the quantised detector with the float landmark model. Both quantised together, against float/float, per-axis iris-in-eye p95 (the gate's measure) is 1.89 % on LBW, 2.97 % on 100-Driver day and 3.66 % at night (200 frames). Day and night are above the 2.7 % eye-detail budget.
3. The landmark gate passes only on the exact crop. Night iris-in-eye p95 goes over 2.7 % under small, realistic changes: shift of 25 px 3.6 to 3.8 %, zoom 0.8 (about the tracking-ROI scale) 4.5 %, zoom 1.15 4.6 %, roll of 15 degrees 3.3 %, 1.6x overexposure (IR glare, slow auto exposure) 4.5 %, gamma 0.5 3.0 %. Unperturbed, the same crops give 2.0 %. A 25 px shift is within the shipped detector's measured ROI change (max 17.2 % of face size, about 29 px). Bigger changes break the eye + iris gate too: roll of 30 to 40 degrees 1.07 to 1.21 px, 2.5x overexposure at night 2.54 px. The held-out set leaves out hard frames because the float pipeline filtered it (night: 240 kept of 509 tried).
4. Lid fidelity was never measured, though drowsiness runs on EAR (`drowsy_no_blend`). Relative EAR change p95 against float/float: float detector + quantised mesh 3.0 % (LBW), 7.6 % (day), 10.0 % (night); quantised detector + quantised mesh 6.6 %, 11.9 % and 15.6 %, max 44 %. The effect on microsleep and PERCLOS false alarms is unknown. gaze-deploy must re-check it on drives.
5. Review 0's major findings are still in the report. T1.md section 5 still says the calibration and held-out sets hold different people, but 85 LBW calibration crops are of held-out subjects 21-28. The third landmark gate (gaze deviation gain and spread on drives) is still not listed as open.
6. Product goal, reported honestly but not met: about 139 ms per frame, about 7 fps (estimate), against 15 fps. The 1536 KiB arena does not fit next to a separate frame buffer. Track T6 now puts the camera frame inside the arena (`firmware/we2/app/dashpal_vision/dpv_config.h` lines 50-60). That means capture cannot overlap landmark inference, so the real rate may be lower again. T1.md open issue 1 is out of date on this.

## Minor issues

1. The landmark output clips at 239.5 px (int16 scale 0.00731). No held-out crop reaches it (max 238.7 px), but a 25 px shift pushes points past it on 8 of 120 crops, 40 px on 68 of 120, and zoom 1.15 on 2 of 120. Clipped contour points distort the landmark box (tracking ROI) and the head-pose fit. A ±512 px range costs only 0.016 px of resolution.
2. `models_manifest.json` gives the landmark flash offset as 0x230000. The firmware uses 0x280000 (`common_config.h`, T6.md). ARCHITECTURE section 2 names the manifest as the place for flash addresses, so the two should agree.
3. `test_integer_io_and_npu_only` checks the manifest's own `cpu_ops` field, not the operators in the Vela files. I checked the files directly: both hold only one `CUSTOM ethos-u` op, so the claim holds today, but the test would not catch a stale manifest.
4. Outside T1's scope, for the architect: the float detector finds a face on 91, 84 and 72 of 120 frames rotated by 90, 180 and 270 degrees, and the quantised detector agrees on all but 1 to 3 of them. So "a face found at quarter-turn k" (ARCHITECTURE 3.3) does not identify the mount orientation. The ROI rotation from the eye keypoints may already handle it.

## Checked and correct

- Garbage inputs (all zeros, all white, mid grey, uniform noise, stripes, checkerboard, an upside-down face): presence logit stays at or below -1.3 for both float and quantised, with no NaN. No false face comes from the landmark model. Grey input (Y copied to R, G, B) keeps fidelity (iris-in-eye p95 1.82 %).
- The Vela files hold only the `ethos-u` custom op. Their hashes and I/O match the manifest (the tests pass).
- The all-NPU PReLU decision holds. A bit-exact int16 requantising Helium kernel probably needs about 4 to 5 cycles per element, not 1.5 to 4 (estimate: 8 to 10 dual-beat vector instructions per 4 lanes). That is above the 3.6 break-even, so the CPU route would be slower.
- Rule compliance: the scripts write only to `build_models_probe/t1/` and `firmware/we2/models/`. They read datasets and the gaze-deploy 100-Driver index without changing them. `sys.path` entries point only at `tools/models/`. No AI attribution in T1 files. No git use seen.

## Open items for the builder

Re-quantise the detector classifier and re-test on unfiltered frames. Measure the quantised detector and landmark model together, and EAR, on held-out day and night frames. Widen the landmark output range. Fix the review 0 points in T1.md. Align the manifest flash offsets with `common_config.h`.
