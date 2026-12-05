# Review of track T2 (gaze model for the Ethos-U55), correctness lens

Verdict: pass. Nothing blocks the track. Every number in T2.md was reproduced, and both gates pass as ARCHITECTURE section 5 defines them. One major issue remains: input saturation on in-car oblique frames, which the report understates. Five minor issues follow. Everything ran on the host. Nothing ran on hardware, and every WE2 time, memory and CPU figure is an estimate.

## What was checked

- ARCHITECTURE.md in full, note C sections 3, 6 and 9, note G section 6, and the gaze parts of notes D and H.
- The graph rewrite (gz_graphs.py) against gaze-deploy `gaze2/model.py`, read-only:
  - head and eye token gathers;
  - CLS, cond and token order;
  - pre-norm layers with LayerNorm eps 1e-5;
  - per-head split of the 128 channels;
  - the 1/sqrt(32) scale folded into q weight and bias;
  - CLS-only last layer;
  - constant CLS LayerNorm;
  - R fed in row-major, as `R.reshape(n, 9)`.
  All of these are correct.
- cside.py and the manifest C spec against `gaze2/landmarks.py`, `gaze2/model.py` rot6d, `gaze2/geometry.py` ray_rotation and `dms/system.py` / `dms/head.py`. Token indices, the feature formula, rot6d with R columns b1 b2 b3, the normalisations and `g_cam = Rn^T g_ray` all match. The runtime's face ray goes through the pixel midpoint of landmarks 33 and 263 (`dms/head.py:193`), as the manifest says.
- The SDK at the pinned commit d3265e2. TFLM tag 2412 has a CMSIS-NN batch_matmul with an int16 path (`kernels/cmsis_nn/batch_matmul.cc:401-465`, `arm_batch_matmul_s16`) and needs zero points of 0, which the 16x8 tensors have. TFLM has no GELU kernel. Both points agree with the report.
- gaze-deploy was not modified: no file is newer than ARCHITECTURE.md. Greps of the copies for gaze-deploy paths, sys.path and attribution are clean, apart from the read-only source paths in paths.py and env.sh.

## Reproduced results (scratch scripts in build_review/T2/)

- `.venv/bin/python -m pytest tests/test_models_gaze.py -q`: 11 passed (1.6 s). It also passes under `.venv-models`.
- Rows: my own onnxruntime run of control_s0_int8dyn.onnx against control_s0.onnx on the 2,000 rows gives 0.4641 / 1.8913 / 3.4980. These are gaze-deploy's rows (`gate1_indep.py`).
- Float rewrite against the ONNX: max |dg| 2.88e-6 on the 2,000 rows, and 6e-7 on 16 synthetic poses up to 70 deg yaw (`float_chk.py`).
- Gate 1 from the shipped firmware files, with my own gather, quantisation and rot6d from the manifest: median 0.1136, p99 0.5519, max 0.9925 (`gate1_indep.py`). pipeline.py reproduces the saved predictions bit for bit (`repro.py`).
- Gate 2:
  - The firmware and build mg_t99 files have the same hash.
  - 500 rows each of Gaze4HRI, LBW and SJTUgaze, recomputed from the shipped files with my own ray_to_cam, agree with the saved g_cam within 0.018 deg (`score_subset.py`).
  - The float and quant cards have the same 90 cell ids and the same 43 cells with an MDD, so no cell was dropped.
  - Worst cell: lbw/lbw/up +0.426. Worst cell that is not reported-only: +0.030.
  - Pred rows total 644,196.
- Vela 5.2 rerun on the shipped tflite files: byte-identical *_vela.tflite. A: 6.277 ms, 92.2 KiB SRAM, 455.4 KiB flash, 4 BATCH_MATMUL on the CPU. B: 7.999 ms, 129.25 KiB SRAM, 500 KiB flash, 4 BATCH_MATMUL on the CPU. we2.ini is Himax's ini with only the SRAM-only mode added.
- Every diff_*.json and compare_*.json value matches the T2.md lists.
- CPU MAC count checked by hand: 440,832 + 1,064,960 = 1,505,792.

## Issues

1. Major: input saturation on in-car oblique frames causes large errors, and open issue 4 understates it.
   - The int16 input range is ±2.83. On 100-Driver Day Cam4, 11 of 600 rows clip; the worst row is 17.5 deg off float, and every unclipped row is within 0.88 deg. On Night Cam4, 21 of 600 rows clip; the worst row is 14.9 deg off, and unclipped rows are within 1.07 deg. On Day Cam2, the worst clipped row is 3.4 deg off (`night.py`, `night2.py`).
   - The error sits in the eye stream (e moves about 15 deg, R about 0.2 deg). The saturating tokens are iris and brow eye-local features of the foreshortened far eye.
   - On the synthetic canonical face, clipping starts at about 60 deg yaw to the camera, with errors of 1 to 3.5 deg at 65 to 70 deg (`clip_pose.py`, `clip_effect.py`).
   - Neither gate contains oblique in-car frames: no 100-Driver set is in the scorecard, and the diff rows have only Day Cam1. The report says the clipping is "mostly Gaze4HRI brow points" and that both gates include those rows.
   - Fix: add a C-side rule that clears the gaze-valid flag when any token is outside the input range, so the engine falls back to head-only. Alternatively, feed the eye-local features as a separate input tensor with its own scale; this is the same maths. Measure fidelity on the 100-Driver Cam2 to Cam4 tune rows and report it.
2. Minor: graph A's output range is at its limit. The a6 output range is ±4.2415, and float a6[4] reaches 4.27. About 0.1 % of IVGaze, MPIIFaceGaze and RGBDGaze rows saturate (`a6_check.py`). The effect is small because b2 is renormalised, but the scale is set by trimmed calibration at the typical value.
3. Minor: one wrong statement in the report. T2.md open issue 1 and the summary say the all-NPU mag_t99 graph is "0.001 deg short" of gate 1. Its p99 is 1.954 against 1.891, so it misses by 0.063 deg as well (results/diff_mag_t99.json).
4. Minor: test gaps.
   - test_gate1 finds its predictions by matching the manifest median, which is circular. No test runs the shipped tflite files on even a few gate rows and compares them with the saved predictions.
   - test_cside_rot6d checks only orthonormality and det = 1, which a transposed R would also pass. The R layout is covered only indirectly, by the float-against-ONNX test.
   - `gz_scorecard.compare_cells` (gz_scorecard.py:101-104) silently skips cells where the quantised MDD becomes None, and cells missing from the quantised card. A cell that became unmeasurable should fail the gate. No such cell occurs today.
5. Minor: some calibration rows are scored rows. The calibration frames from MPIIFaceGaze, Gaze4HRI and RGBDGaze open rows are also gate-2 scorecard rows (gz_extract.py CALIB against the score_* files). The report only says the calibration sets avoid the diff rows. Together with the trim chosen on gate rows (disclosed), gate 2 is partly in-sample.
6. Minor: two manifest entries mislead.
   - `vela.results.A_sram.sram_kib` = 71.75 does not include the 455 KiB of weights that the SRAM-only mode puts in SRAM.
   - `gates.float_rewrite.graph_a` and `graph_b` point to git-ignored build_models paths rather than results/graphs.
