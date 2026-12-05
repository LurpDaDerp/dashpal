# Track T2 review 1 (adversarial): the gaze model on the Ethos-U55

Date: 2026-11-29. Reviewer of track T2. I changed none of the track's files. My scratch scripts and logs are in build_review/T2/. Nothing ran on hardware. Every WE2 time and memory figure below is a Vela estimate.

## Verdict

PASS, with no blocking issues. Both gates reproduce. The rules were followed. One major issue: clipping at off-axis camera mounts and extreme head poses is much more common than the report says. Eight minor issues follow it.

## What I checked, with commands

- Tests: `/home/lurpd/dev/dashpal/.venv/bin/python -m pytest tests/test_models_gaze.py -q` gave 11 passed. The same command under .venv-models also gave 11 passed.
- Gate 1, rerun from the shipped .tflite files rather than from saved predictions: `.venv-models/bin/python build_review/T2/regate1.py` gave median 0.1136, p99 0.5519 and max 0.9925 degrees. The report and manifest give 0.114 / 0.552 / 0.993. Reproduced.
- Vela 5.2, rerun with `tools/models/gaze/vela/run_vela.sh` into build_review/T2/vela_*: SRAM was 92.23 and 129.25 KiB, flash 455.36 and 500.00 KiB, and 4 CPU ops per graph, all of them BATCH_MATMUL. The compiled files are byte-identical to firmware/we2/models/*_vela.tflite.
- Op census of the shipped graphs (`gz_inspect.py`): every op is int16 except GELU (int8 islands). There is no DIV, SQRT or GATHER. That matches the report.
- SDK support: TFLM tflmtag2412 has no GELU kernel (grep found no GELU or Gelu in tensorflow/lite/micro). Its cmsis_nn/batch_matmul.cc calls arm_batch_matmul_s16 for kTfLiteInt16 (lines 461 and 509), and that kernel is in the SDK makefile (tflmtag2412_u55tag2411.mk line 210). The builder's CPU-route claim holds.
- Attention MAC count: A = 440,832 and B = 1,064,960. Recounted from the token counts (41 and 64 rows, 4 heads, 32 dims, CLS-only last layer). Correct.
- Rules: no file under gaze-deploy or /mnt/c/gaze-datasets/deploy changed after T2 started. The only file in gaze-deploy dated today is runs/scratch/dashpal_port/vela_supported_ops.md, written at 02:44 by the note C research and disclosed in note C. The only gaze-deploy paths in the code are the read-only sources in paths.py and the interpreter and lock paths in env.sh, which the brief allows. No AI or agent attribution in any T2 file. Every estimate is labelled as one.

## Major issue

M1. At off-axis mounts and extreme head poses, inputs clip far more often than the 0.25 % the report gives. The gates contain no off-axis mount rows.
- Evidence, real frames: `build_review/T2/heldout_100driver.py` ran 800 held-out 100-Driver tune rows per camera, none of them calibration or diff rows. Clipping was 3.0 % on Day Cam4 and 4.06 % on Night Cam4, against 0.0 to 0.9 % on Cam1 to Cam3. Night Cam4 has p99 1.39 degrees and max 6.6. Day Cam4 has max 7.8 and Day Cam2 has max 4.4. Over all 6,240 rows: median 0.103, p99 0.565, max 7.8 degrees. Per-camera p99 stays under the dynamic-int8 p99 of 1.89, so no gate number is broken. Gate 2 cannot be measured on these cameras because they have no gaze labels.
- Evidence, synthetic: `build_review/T2/extreme_poses.py` posed the canonical face at yaw ±60, pitch ±40, roll ±30 with iris shifts, 1,215 frames. Clipping was 13 % of frames at |yaw| = 45 and 47 % at |yaw| = 60. Error against float reached 5.9 degrees at yaw 45 and 13.7 at yaw 60 (with pitch -40 and roll -30). Near-frontal frames (|yaw| <= 30, |pitch| <= 20) have max 0.48 degrees.
- What softens it: `build_review/T2/extreme_dev.py` held the head pose fixed and moved the iris. The error then varies by at most 0.41 degrees even at yaw 60, and the quantised/float yaw gain is 0.95 to 1.01. So at a fixed pose the error is mostly a constant offset, and deviation detection holds. Clipping comes from the far-side brow and rigid-point features (eye-local columns 2 and 3).
- Fix: an exact rewrite. Have C divide the token features by a constant (for example 2) and multiply the h_embed and e_embed weights by the same constant. The float result is unchanged, the input range doubles, and the step size is still about 1.7e-4. Add held-out 100-Driver Cam2 to Cam4 day and night rows, plus a synthetic extreme-pose sweep, to the fidelity checks. Report clipping per camera, not only pooled.

## Minor issues

m1. The output tensors have no headroom. Graph A's output range is ±4.2415 and the float a6 maximum on the diff rows is 4.2358. Graph B's range is ±3.4603 and the float e3 maximum is 3.4510. On the 2,000 diff rows, 2 rows saturate a6. Off-axis inputs (M1) would saturate more. Cause: output scales calibrated on the trimmed set. Fix: widen the output scales (a scale step there costs nothing measurable) or calibrate them untrimmed.

m2. The C-side spec has validity holes. The manifest's features.invalid rule uses s < 1e-6 px, which never triggers on a real face, so a tiny or broken face gives clipped tokens and a "valid" gaze. There is no rule for a degenerate rot6d or |g| near 0. cside.rot6d([0]*6) gives R = 0, then g = 0, and ray_to_cam returns NaN (checked with a one-line probe). cside.py does not implement the invalid rule and no test exercises it. Fix: add explicit thresholds (s in pixels against a minimum face size, |u| and |g| below 1e-6 means gaze invalid) to the manifest and cside.py, plus a test.

m3. The SRAM figures leave out the CPU-side BATCH_MATMUL buffers. TFLM's cmsis_nn batch_matmul allocates a persistent transposed copy of v for each p·v op (adj_y = false, lines 72-77 and 258-260). That is about 16 KiB per op in graph B and about 10 KiB in graph A, so roughly 50 KiB on top of Vela's 92 + 129 KiB. The manifest also does not say whether A and B share one arena. Fix: state it in the manifest so the SRAM budget (note G section 7) counts it.

m4. The manifest's gates.float_rewrite.graph_a and graph_b point at build_models/gaze/graphs/, which is git-ignored. The same files are in tools/models/gaze/results/graphs/. Point the manifest there.

m5. The calibration rows overlap the gate 2 rows. Calibration draws 600 open rows each from MPIIFaceGaze, Gaze4HRI and RGBDGaze, and those sets are scorecard sets (gz_extract.py CALIB against score_*). That is 1,800 of 644,196 rows, so the effect is negligible, but the report does not disclose it. Its "sets the diff rows do not use" is true only for gate 1. The calibration trim chosen after the gate 2 failure is disclosed (open issue 9).

m6. The golden vectors are weak for a firmware host test. They are only 4 near-frontal synthetic frames (|yaw| <= 20), so no input clips and nothing exercises saturation or an extreme pose. test_cside_rot6d_matches_reference checks only orthonormality, not equality with gaze-deploy's rot6d; the float-versus-ONNX test covers that indirectly. Fix: add a clipping frame, a yaw-45 frame and an output-saturation frame to gaze_golden.json.

m7. The features spec says "full W x H frame" but says nothing about the mount quarter-turn (ARCHITECTURE section 3.3: landmarks in the virtual upright camera, with W and H swapped) or the mirrored-image flag. A firmware writer could use unswapped W and H, which would distort the feature aspect. Fix: one line in the manifest.

m8. A few rare large errors appear on scorecard rows (`build_review/T2/tail_rows.py`). The 57 rows with max |feature| above 5 have median 2.1, p99 18.6 and max 22.9 degrees. Eight rows of 644,196 are off by more than 5 degrees. They are most likely bad landmark frames. The gates include them and still pass.

## What serves the product and what does not

- 15 fps plan: about 17 ms for gaze (14.3 ms NPU plus about 2.8 ms CPU, estimated) against 29.5 ms in note G. This helps the 66.7 ms budget. The estimate is plausible and labelled. The CPU attention competes with crop and engine work on the M55, which ARCHITECTURE section 4 expects to overlap with NPU work. That overlap is not covered.
- Eye detail: the int16 activations keep fidelity, with median 0.11 and p99 0.55 degrees on the gate rows. Per-direction MDD changes by at most 0.03 degrees on the cells that are not reported-only.
- False alarms: in a normal mount the attentive posture is near frontal, where the error stays under 0.5 degrees. At off-axis mounts (M1) the error is mostly a constant offset at a fixed pose, which the attentive-centre calibration absorbs. That is not proven on real off-axis gaze labels.
- App compatibility: not affected. T2 changes nothing on the BLE or app side.

## Files written by this review

build_review/T2/extreme_poses.py, extreme_dev.py, tail_rows.py, heldout_100driver.py, regate1.py, regate1.log, heldout.log, review.rc, vela_A_head/, vela_B_eye/, and this file.
