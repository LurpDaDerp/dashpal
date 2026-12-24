# Track T9 review 0 (correctness)

Date: 2026-11-29. Reviewer scratch: `build_review/T9/`. The device is not assembled; nothing here ran on hardware. No track file was changed. All my runs used the CPU; the GPU was not used.

## Verdict

Pass. The headline result (qat8 fails T1's landmark gates; keep a16w8 and the int16 detector) reproduces exactly. I found no held-out leakage, no wrong quantisation semantics and no wrong memory accounting. There are six minor issues, listed below. None of them changes a number that matters or the recommendation.

## What I re-ran and what reproduced

Tests: `.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_models_qat.py tests/test_models_manifest.py tests/test_models_rewrite.py tests/test_we2_build.py tests/test_we2_control.py tests/test_we2_pipeline.py` gives 63 passed, with nothing skipped (torch is present in `.venv`, so the twin tests really ran). `tools/we2/gen_models_info.py --check` returns 0.

Held-out gates (`build_review/T9/repro_eval.py`, 552 crops, against the original float model): qat8 is 1.5774 px for all 478 points, 1.3498 px eye + iris and 6.791 % iris-in-eye p95; day 1.3246 px / 6.356 %, night 1.3825 px / 6.985 %; 3 presence flips. a16w8 is 0.2738 px / 1.784 %, day 0.2414 px / 1.539 %, night 0.3159 px / 2.021 %; 4 flips. Every value matches `models_manifest.json` `landmark_variants` to the last printed digit.

Vela 5.2 on `face_landmarks_v2_dp_qat8.tflite` with the Himax settings: 768.56 KiB SRAM, 1231.64 KiB flash, 0 CPU ops. The compiled file is byte-identical to the delivered `_vela.tflite` (sha256 18e28423...). The pre-Vela qat8 file equals `build_models/qat/runs/qat8_a/qat8.tflite` (sha256 cc538433...).

Leakage (`build_review/T9/leak.py`): train (1,236), validation (96) and held-out (552) share no crop by pixel hash and no person. Train people are P001-P070 and LBW Subject01-20; held-out people are P071-P100 and Subject21-28. Run B was launched at 08:04:27, before the held-out evaluation of run A finished (08:05:57), so not even the design of run B saw held-out numbers. The candidate is run A's best validation step, chosen on validation only.

Export fidelity (`build_review/T9/perop_qat8.py`): I loaded run A's `best.pt` into the fake-quant twin and fed each op the delivered qat8 file's own TFLite int8 inputs. All 354 comparable ops match. Every learnable activation scale in the file equals the twin's scale (0 mismatches). Every int8 output is within 1 LSB: ADD, MAXIMUM, MINIMUM, MAX_POOL_2D and PAD match exactly, and CONV and DEPTHWISE differ by 1 LSB on a few elements. The int16 head outputs are within 8 LSB. So the writer transferred the trained weights, scales and ranges exactly.

Noise-floor claim (`build_review/T9/refk.py`): TFLite's own optimised kernels and its reference kernels, run on the same qat8 file, differ by 1.17 px eye + iris on the validation slice (max 15.2 px), and by 1.41 px on a held-out subset. That is the same size as the reported 1.13 px gap between TFLite and fake-quant. On a16w8 the same comparison gives 0.012 px. Both TFLite kernel sets are about 1.31 px from float, and the reference kernels also fail (iris-in-eye p95 6.23 %). This supports the track's reading: the qat8 output error behaves like amplified rounding noise, and it is not an export bug. The 1-LSB conv differences come from TFLite's two-step fixed-point rounding, which explains why up to about 2 % of elements differ.

Detector and front end: `det_int8.json`, the `e2e_*.json` files and the manifest's `detector_int8_comparison` agree with the T9 tables (int16 551 same faces, 3.51 % ROI p95, 16.41 ms, 769 KiB; clean int8 547, 11.13 %, 12.0 ms, 385 KiB; old int8 542, 11.42 %, 11.44 ms with 12 CPU ops). Front-end iris-in-eye p95 is 5.93 % (clean int8 + a16w8) against 3.27 % (int16 + a16w8), with 16 and 6 face-count differences on 400 unfiltered frames.

Memory plan: with `DPV_LMK_VARIANT=qat8`, `gen_models_info.collect()` finds the qat8 entry inside `landmark_variants` (787,005 B arena, 1,293,472 B file, inside the 1,572,864 B slot) and `check()` reports no error. The qat8 plan's 848 KiB arena is set by the int16 detector (787,487 B), not by the landmark model, as `dpv_config.h` states. The claim that qat8 would allow a separate frame buffer is consistent with T6 and T10.

The scripts did not write into gaze-deploy's venv: no file there is newer than `spec.json`.

## Issues (all minor)

1. Test count. T9.md section 2 and the summary say `tests/test_models_qat.py` has 9 tests. It has 8 (`grep -c "^def test_"` gives 8; pytest gives 8 passed). The total of 63 is right.
2. The 1e-4 twin bound. The report correctly says the float twin misses 1e-4 in raw pixels (3.5e-4 px, `check_twin.json` `pass: false`). But `test_float_twin_equals_tflite_float` asserts `dl / 256 <= 1e-4 and dl <= 1e-3`, which encodes the looser reading as a pass. Section 4 also says "no float implementation can match it within 1e-4 px". That is too strong: an implementation that sums in TFLite's order could match. Fix: rename or re-document the test as a normalised-unit check that states that the raw-pixel bound fails, and soften the sentence.
3. The per-op test covers only the PTQ starting point. `test_fake_quant_twin_matches_tflite_per_op` checks `ptq_int8.tflite`, not the delivered qat8 file, so a writer regression on trained parameters would go unnoticed. I ran the same check on the qat8 file and it passes (see above). Fix: add a qat8 case, with `best.pt` loaded. A small related point: the report says the int16 heads agree "within 6 LSB", the test allows 16, and qat8 shows 8.
4. GPU budget. Run B's first launch went over the 8 GB limit (9.65 GB). The report discloses this. By file times (`runs/qat8_b_overbudget_stopped`: created 08:04:27, last log write 08:09:56) it lasted about 6 minutes, not "about 10".
5. Stale-copy risk. `build_final.py` now copies `landmark_variants` from the old manifest unchanged. If T1 ever rebuilds a16w8, the `landmarks_a16w8` variant keeps the old gate results. The manifest test would catch the old sha256, but not the old gate numbers. Fix: have `build_final.py` drop or flag the a16w8 variant when its sha256 no longer matches `models[]`.
6. The sentence "The NPU's own rounding will give a third answer of the same size" (section 6) is a prediction. Nothing on the host or the board measured it. It should be marked as an expectation. The kernel comparison above is host evidence that supports it, and it could be cited.
