# T5 review 1 (adversarial): the mpgraph C library

## Verdict

Pass, with two major issues and seven minor ones. No issue blocks the track. The library builds, the 55 tests pass, the parity claims hold on inputs the builder did not try, and the track followed the rules. The main finding is that the AIM head angles use the wrong reference frame. That causes the 0.68x and 0.83x scale gap the builder reported as open issue 4, and a one-line change fixes it. The second major issue is the CPU budget: the builder reported it honestly, but it puts the 15 fps plan at risk.

## What I checked, with commands (run from /home/lurpd/dev/dashpal)

- The track's test suite: `.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_mpgraph_{build,stages,mediapipe,gazedeploy,orient,extras}.py -rs` gave 55 passed in 49 s with no skips (log: `build_review/T5/r1/pytest.log`). The float-only build (`MPG_LIB=sp`) gave 49 passed and 1 skipped; the skipped test is the float-only check itself.
- Builds: `make -C firmware/we2/mpgraph OUT=build_review/T5/build all` gave no warnings on the host or the M55. M55 text is 33,606 B with no data or bss, matching the report.
- Tables: `tools/mpgraph/gen_tables.py ... --out build_review/T5/r1/mpg_tables.c` reproduces `src/mpg_tables.c` byte for byte.
- SDK frame layout: confirmed in `third_party/.../tflm_fd_fm/cis_sensor/cis_ov5647/cisdp_cfg.h:10`, which says "YUV420: Y= W*H byte, U = ((W*H)>>2) byte, V = ((W*H)>>2) byte".
- Garbage inputs under ASan and UBSan (`build_review/T5/r1/adv.c`): NaN, infinite, huge, negative and zero ROIs; huge rotations; odd frame sizes (641 x 481) at every k with the fast and exact YUV paths; a 1 x 1 frame; NaN and saturated int8 detector tensors; NaN, 1e30, all-zero and random landmarks; NaN presence; a tracker clock that wraps past 2^32 ms; lens pixels past the valid radius. There were no out-of-bounds reads or writes. The undefined behaviour I found is listed under minor issue 2. The real bench inputs (`tools/mpgraph/bench_host.c`) run clean under the sanitizers.
- Extreme poses against gaze-deploy (`build_review/T5/r1/extreme.py`, gaze-deploy run read-only through `tools/mpgraph/gd_inputs.py`, output in `build_review/T5/r1/`): 315 synthetic rows covering yaw ±85, pitch ±50, roll 0/90/180, tiny faces in a corner, faces 2.2x larger, faces at the bottom-right corner and faces partly off the left edge. eye_ok and vis matched on every row. head_R was within 2.8e-7, ray 1.7e-7, lid 1.5e-7 relative, resid 2.4e-5 relative and head_pitch 3.7e-5 degrees. Tokens exceeded the 1e-6 bar on 24 rows (minor issue 1).
- Against MediaPipe on stills the builder did not try (`build_review/T5/r1/rotstill.py`, `rotdet.py`):
  - Rolls of 30 and 40 degrees: landmarks within 0.0013 px.
  - Overexposed frame, face at the left edge, two faces: within 0.012 px.
  - Rolls of 100 and 150 degrees: 0.039 and 0.053 px, with the detector exact (score and keypoints differ by 0). The crop there holds a face rolled far outside the model's training range, so the gap comes from the two TFLite runtimes on that input, not from the C graph. Product frames stay within ±45 degrees once the mount orientation is locked.
  - A dark, noisy gray "IR-like" frame: neither C nor MediaPipe found a face.
- Rules:
  - Nothing in gaze-deploy or gaze-2 changed after the track started (`find ... -newer` shows only gaze-deploy's own reports from 2026-11-28, before T5).
  - No `.pyc` files in either venv.
  - The only gaze-deploy mentions in copied code are source citations, plus the test's subprocess path, which the brief requires.
  - No attribution. git shows the new folders as untracked only.

## Major issues

1. The AIM head angles use the camera frame, but AIM expects the line-of-sight frame. `mpg_measure.c:458` takes the Euler angles of `head_R`, the rotation in the camera frame. The old dashpal estimator (`dms/features.py` head_rotation on the weak-perspective cloud) measures the face's turn relative to the line from the camera to the face, which is what "is the face frontal to the camera" means. On the 200 LBW rows (`build_review/T5/r1/aimframe.py`):
   - T5 as built: new = 0.679 x old for yaw (correlation 0.968) and 0.827 x old for pitch (0.960).
   - Euler angles of the line-of-sight rotation `Rn(ray) · head_R`: 1.098 x old for yaw (0.979) and 0.970 x old for pitch (0.974); roll is unchanged.
   - Effect as built: a face turned 50 degrees by the old measure (AIM "bad") reads about 34 degrees, so `s_yaw` is 0.8 instead of 0. The aim score, the CAMERA_AIM event and the left/right hint all become too lenient.
   - The fix the builder proposed (re-derive the AIM limits) is not needed. ARCHITECTURE section 8 keeps `dms_aim` byte-identical; `head_ypr_deg` should come from the line-of-sight rotation instead.
2. The CPU budget does not support the 15 fps plan yet. The builder estimates 28 to 55 ms of scalar M55 time for the 256 x 256 YUV crop alone, and 35 to 69 ms on frames where the detector also runs (`tools/mpgraph/cost_model.py`). The 15 fps frame is 66 ms, and ARCHITECTURE section 4 also puts the PReLU work on the same core. My rough check from host timings agrees with that range. The builder reported this honestly (open issue 1), but no Helium kernel and no smaller-source option exists yet. This is a product risk, not a defect in the library.

## Minor issues

1. Gaze tokens exceed the brief's 1e-6 bar at extreme yaw. On 24 of 315 synthetic rows the largest difference is 1.9e-6. On these rows one eye is nearly edge-on, and the token values reach 13 to 23, so the difference is one float32 step (relative error 8e-8 to 1.5e-7). It does not matter for the product, but the report's "within 2.4e-7" holds only on the tested rows. The tolerance should be stated as a relative error.
2. Undefined behaviour and unchecked non-finite values (memory stays safe because every read is clamped):
   - `mpg_warp` converts NaN or huge coordinates to int (`mpg_warp.c:240`), calls `llround` on NaN, and overflows the 64-bit fixed-point steps (`mpg_warp.c:207`, lines 231-232).
   - `mpg_luma_mean` converts ±1e30 to int (`mpg_warp.c:464`). The host returns NaN where the M55, which saturates, would return a value.
   - The tracker accepts non-finite landmarks when presence is high and builds a NaN ROI (`mpg_track.c:56`).
   - `mpg_face_geometry` returns MPG_OK with a NaN matrix when a landmark is NaN, against what the header says. `mpg_measure` does catch the NaN matrix.
   - Int8 models cannot produce NaN, so the risk is low. Still, the ROI should be checked for finite values and a sane size, and NaN should be rejected in the geometry.
3. `mpg_track_opts_t.min_det_score` and `nms_iou` are stored but never used (`mpg_track.c:9-10`). `mpg_track_detections` does not apply the score floor, so the caller must remember to pass both values itself.
4. `mpg_detector_decode` stops in anchor order once `max_out` is full (`mpg_detect.c:53`). With a small `max_out`, chosen to save SRAM, the stride-16 anchors (512 to 895) that carry large, close faces are the ones dropped. The decoder should keep the highest scores instead. The worst-case NMS with 896 separate candidates takes 0.39 ms on the host (`build_review/T5/r1/nmsworst.c`), about a third of a crop. This case is not in the cost model.
5. MAR is a 2-D pixel ratio (`mpg_measure.c:496`), while the old dashpal MAR was 3-D (`dms/features.py:146-150`). In 2-D the ratio grows by 1/cos(yaw) when the head turns, so a turn of 60 degrees doubles it, and talking with the head turned can log YAWN. The old `mouth_w` input is not provided. This is minor because yawns are only logged and only support the advisory.
6. There is no explicit "detector on every frame" mode, which is what gaze-deploy validated (H_hyb). `det_refresh_ms = 1` works only while timestamps strictly increase. The README presents 0 as the only special value.
7. The IR flag (ARCHITECTURE 3.4, FRAME bit 9) is not computed, and the track does not say it is left to the app.

## Confirmed as reported

The (a) to (d) parity numbers, the build and size figures, the YUV layout, the float-only build and the tables reproduce. Open issues 2, 3, 5, 6, 7, 8 and 10 in T5.md are accurate. Open issue 4 is accurate about the symptom, but its cause and fix are as given in major issue 1 above. Every M55 time is correctly marked as an estimate.
