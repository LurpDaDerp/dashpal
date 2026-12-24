# T5 review 0 (correctness)

## Verdict

Pass. No blocking issue. The library does what the brief and ARCHITECTURE.md section 3 ask, and every headline number in `T5.md` reproduces. The issues below are minor: robustness, test gaps and documentation.

## What was checked

- Read ARCHITECTURE.md, note F (including Appendix A), the T5 report, the README, every file in `firmware/we2/mpgraph/src/`, the tests and the tools. Compared the code with note F's description of the pinned MediaPipe sources and with gaze-deploy's `dms/system.py` `inputs()`, `dms/validity.py`, `dms/head.py`, `dms/drowsy.py` and `dms/lens.py` (read-only).
- Anchors, decode, weighted NMS, projection, the detection ROI (no squaring), the tracking ROI (478 points, 33 to 263, square long side, x1.5, the FLT_MIN quirk), landmark decode and z scale, the geometry pipeline (compactness test, frustum, depth offset, the two scale passes, Procrustes), the BT.601 matrices, the chroma siting maths, the integer YUV path (no int32 overflow), the quarter-turn maps and the lens virtual transform all match their references.
- The SDK layout claim is correct: every `cisdp_cfg.h` under `firmware/we2/third_party/.../cis_sensor/` says "YUV420: Y= W*H byte, U = ((W*H)>>2) byte, V = ((W*H)>>2) byte".

## Re-run results (2026-11-29)

- `.venv/bin/python -B -m pytest -q -p no:cacheprovider -s tests/test_mpgraph_{build,stages,mediapipe,gazedeploy,orient,extras}.py`: 55 passed in 14.4 s. Log: `build_review/T5/pytest_full.log`.
- Reproduced: IMAGE mode max 0.0034 px, matrix R 2.48e-5; VIDEO-mode track max 0.093 px; tokens 2.38e-7; head_R 1.78e-7; ray 8.1e-8; resid 1.3e-6 relative; R_fit 2.1e-4; quarter-turns 0.0; head angle slopes 0.679, 0.827, 1.013.
- `make -C firmware/we2/mpgraph OUT=build_review/T5/build all`: M55 text 33,606 B, data 0, bss 0. `-fstack-usage`: mpg_mesh_fit 2,800 B, mpg_warp 1,664 B, mpg_face_geometry 1,304 B.
- `gen_tables.py` regenerated into `build_review/T5/mpg_tables.c` is byte-identical to `src/mpg_tables.c`.
- Extra: host `gcc -std=c99 -pedantic -Wconversion -Werror` is clean. An ASan/UBSan fuzz (`build_review/T5/fuzz/`) of 4,000 warps (all formats, borders, orientations, ROIs up to 1e5 px) and 2,000 random landmark sets through geometry and measure is clean, except for a NaN ROI (issue 1).
- No file in gaze-deploy or in gaze-2's venv changed during the test run (`find -mmin -25`).

## Issues

1. Minor. `mpg_warp` does not reject a non-finite ROI. With a NaN rotation, `llround(NaN)` feeds the Q32.32 stepping and UBSan reports a signed overflow at `src/mpg_warp.c:231`. Reads stay in bounds, but the output is garbage and the behaviour is undefined. Fix: return `MPG_ERR_ARG` when any ROI field is not finite.
2. Minor. With the detector's int8 input (scale 1/127.5, zero point 0), every pixel level lands on an exact .5 tie: all 256 of 256 levels, measured in `build_review/T5`. The result depends on float32 error (mean bias +0.43 level), and `test_int8_output` allows a difference of 1 instead of fixing the rule. Fix: tell the models track; choose and test one rounding rule that matches the quantiser used for calibration.
3. Minor. Test (c) only uses gaze-deploy's Kannala-Brandt lens. The product lens in the contract (sections 3.6 and 6) is pinhole with k1 and k2, and that path is tested only against the track's own numpy model. Open issue 5 also frames this the wrong way round: the contract chose pinhole on purpose for the OV5647, and gaze-deploy's 140-degree default describes another camera. Fix: run (c) again with a pinhole lens with distortion through `inputs(camera=...)`.
4. Minor. When there is no face matrix, gaze-deploy's `inputs()` (head_source "auto", the default in `configs/dms_default.json:231`) uses `R_fit` as head_R. `mpg_measure` leaves head_R as NaN, and the README per-frame flow does not tell the app to fall back to `R_fit`. If the app sets `compute_resid = 0` as the README suggests, no fallback exists at all. The effect is small, because the matrix is almost always present. Fix: document the fallback or do it in `mpg_measure`.
5. Minor. The default M55 build contains hardware double-precision instructions (`vcvt.f64.f32`, and `cos`, `sin` and `llround` on doubles in `mpg_warp`), but note D says the HX6538 FPU is half and single precision only. If the datasheet is right, the first warp hard-faults. Because `MPG_NO_DOUBLE=1` passes the same gate, it is the safer default until bring-up.
6. Minor. MAR changed from the old dashpal 3-D definition (`dms/features.py:147-150`, which includes z) to 2-D pixels, without a note. On the 200 LBW rows, new/old has a median of 0.97, p95 1.05 and max 1.66 (`build_review/T5/mar_cmp.py`). The yawn threshold of 0.6 came from the old definition.
7. Nit. `mpg_luma_mean` maps the exclusive end of the box with `(W-1) - x`, so for k not 0 the sampled box moves by one pixel. The test hides this with a tolerance of 1.0.
8. Nit. The header says `mpg_nms_weighted` "sorts dets in place", but it sorts only `idx_work`. `mpg_track_opts_t.min_det_score` and `.nms_iou` are never read by the library. `mpg_roi_iou` has no test. `mpg_detector_decode` stops in anchor order when `max_out` is reached, so a small `max_out` drops later, higher-scoring anchors. The README should say to use `max_out >= 896`.
9. Nit. The T5 summary says every other measurement is "within float32 rounding". R_fit (2.1e-4) comes from where the LM fit converges, not from rounding. The table states it correctly.

Open issues 1 (crop CPU cost), 3 (tracked against detector ROI) and 4 (AIM angle scale) are real findings for other tracks, not T5 defects. The cost estimate's arithmetic checks out (7.4 M operations x 1.5 to 3 cycles / 400 MHz = 28 to 55 ms), and it is clearly marked as an estimate.
