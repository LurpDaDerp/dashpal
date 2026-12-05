# T1 final check

Result: pass. There was no blocking issue. Of the ten major issues, six are fixed: the held-out people in calibration, the missing third-gate entry, the classifier range, the rounding artefact at score 0.5, the missing end-to-end measurement and the missing EAR measurement. The other four are measured and written up as open results or decisions, as the reviewers asked: the SRAM floor, the detector gate failure, the off-crop robustness and the frame rate. Everything ran on the host. Nothing ran on hardware, because the device is not assembled. Every time and SRAM figure is a Vela estimate.

## Issues checked

1. Held-out LBW people in calibration. Fixed. `tools/models/calib_set.py` prints `overlap []` (38 held-out people, 83 calibration people). `artifacts/calib_crops.npz` holds 320 rows: 235 rows of subjects 01-20 are kept, and the 85 rows of subjects 21-28 are dropped. `lmc_clean.json` and `fd_eval_clean.json` record the same counts. The equalised float graph (`lm_f32_dwmax_minmax_cle50c.tflite`, 05:27) and the statistics and GPTQ cache (05:29) were made after the fix. The shipped files are byte-identical to the clean builds: `lmc_clean.tflite` (sha256 34520d92...) and `fdc_q_int16_pctl99.99_gptq_cls100.tflite` (661e1882...).
2. Third landmark gate not evaluated. Fixed in the report. T1.md sections 1 and 5.3 and open issue 2 list it as open. They also say that the single-crop check measures the gain only.
3. Landmark arena larger than the SRAM left next to a VGA frame. Confirmed. This is a user decision, written up in open issue 1. My Vela re-run of the shipped file gives 1536.53 KiB, 93.27 ms and 0 CPU ops. The compiled file is byte-identical to the shipped `_vela.tflite`.
4. Detector classifier range. Fixed. The shipped `classificators`, `classificator_8` and `classificator_16` have scale 0.0030519, which is ±100 logits. `fd_eval_clean.json` gives an ROI change of max 17.5 %, p95 3.51 % and mean 1.39 %. The gate still fails, and the report says so.
5. Extra faces at score exactly 0.5. The rounding artefact is fixed, and "same faces" is now reported as failing. My re-run of `e2e_check.py` on unfiltered frames finds 6 of 400 100-Driver frames different: 2 extra, 3 missed and 1 with one face fewer, all near a score of 0.5. It finds 0 of 200 on LBW. One extra face still has a quantised score of 0.500. With the new step size, this is the network's own error of a few hundredths of a logit, not output rounding. The float landmark model rejects it (presence 0.0004).
6. No end-to-end measurement. Fixed. My re-run of `e2e_check.py` matches `e2e_final.json` on all 168 numbers. Iris-in-eye p95 (pooled) for the device pipeline: LBW 1.65 %, 100-Driver day 3.55 %, night 3.70 %. This is reported as above the eye-detail budget.
7. The gate passes only on the exact crop. Measured and reported as open (T1.md section 5.2, open issue 4). I spot-checked `perturb_heldout.json`: for a shift of +0.1 side in y, the night iris-in-eye p95 is 6.84 %, as the table says.
8. EAR not measured. Fixed. My re-run of `eval_landmarks.py` gives relative EAR change p95 of 2.29, 10.20 and 11.38 % (LBW, day, night). The e2e re-run gives 4.81, 20.93 and 18.70 %. Both match the report.
9. Review 0's findings still in the report. Fixed by items 1 and 2.
10. Frame-rate and SRAM plan out of date. Fixed. Open issue 1 now describes T6's shared arena and gives the decision between about 7 fps or less and QAT. The arena figures in `dpv_config.h` (1573407 and 787487 B) match the manifest. `gen_models_info.py --check` passes. Both models fit `DPV_ARENA_BYTES` (1700 KiB), and the detector also fits below the frame and staging buffers (1083392 B available).

## Commands and results

- `.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_models_rewrite.py tests/test_models_manifest.py tests/test_we2_build.py tests/test_we2_pipeline.py`: 36 passed.
- `.venv/bin/python -m pytest -q -p no:cacheprovider tests` (under memcap.sh): 1201 passed, 38 skipped, 1822 subtests passed, in 19 min. The fixer reported 1060 passed and 14 skipped. The count is higher because other tracks have added tests since then.
- `eval_landmarks.py firmware/we2/models/face_landmarks_v2_dp_a16w8.tflite` (output to scratch): eye + iris 0.274 px, iris-in-eye p95 1.78 %. LBW 0.169 px / 0.80 %, 100-Driver day 0.310 px / 2.17 %, night 0.316 px / 2.02 %. Largest gain change 3.1 %. All match T1.md.
- `e2e_check.py --det ... --mesh ...` (output to scratch): identical to `build_models_probe/t1/e2e_final.json`, including the rotated-frame counts (float 91/84/72, quantised 88/82/72).
- Vela 5.2.0 (Himax ini, `ethos-u55-64`, Performance) on both shipped models: detector 16.41 ms, 769.03 KiB; landmarks 93.27 ms, 1536.53 KiB; 0 CPU ops for both. Both compiled files are byte-identical to the shipped ones.
- `py_compile` passes on every file in `tools/models/`. A grep finds no `DevelopmentWSL2` path and no extra `sys.path` entry. `gaze-deploy` appears only as a source name in docstrings. A grep for attribution finds nothing.

## Small defect fixed during this check

None. I changed no track file. All re-run outputs went to the session scratchpad.

## Open notes (not blocking)

- The user must choose between about 7 fps or less and QAT for int8 landmark activations (T1 open issue 1).
- The detector gate fails. Detector QAT is allowed under ARCHITECTURE section 5 but was not done. The orchestrator must decide (open issue 3).
- gaze-deploy must run the drive-level gaze scorecard (third landmark gate) and the drowsiness false-alarm re-check with the quantised front end (open issues 2 and 4).
- On frame `Night/Cam4/C4_Talk_Left/P082_V3_S1_040040230.jpg` the quantised detector keeps one of the two float detections, and the float landmark presence on its ROI is 0.0003. The landmark stage rejects it, so it does not change any result. It is noted here only for completeness.
