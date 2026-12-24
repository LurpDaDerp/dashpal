# T5 final verification

Verdict: pass. Neither of the two major review issues is still open. The Helium crop timing is still an estimate, because the device is not assembled, and T5.md says so (open issue 1).

## What was checked

1. AIM head angles in the wrong frame (major): fixed. `mpg_measure.c` now computes `head_ypr_deg = euler(Rn(ray) head_R)`, and `dms_aim` is untouched. I re-ran the reviewer's `build_review/T5/r1/aimframe.py` against the rebuilt library. On the 200 LBW rows, compared with old dashpal: yaw slope 1.098 (corr 0.979), pitch 0.970 (0.974), roll 1.001 (0.917). The library's angles now match the ray-frame angles exactly. Before the fix the slopes were 0.679 and 0.827. `test_head_angles_follow_old_aim_convention` requires a slope from 0.85 to 1.2. The gaze-deploy test compares against `euler(ray_rotation(ray) @ head_R)` and requires a gap of at most 1e-3 deg.

2. Scalar YUV crop too slow for 15 fps (major): fixed in code. The timing is still an estimate. `mve_yuv_group4` and `mve_yuv_row` in `mpg_warp.c` are a real Helium path. The M55 object built with `-mcpu=cortex-m55` contains Q-register code (`vrshr.s32`, `vmul.i32`, `vmax.s32` and others), and the `m55scalar` build has none. I ran my own mutation check, `build_mpgraph/verify/mutcheck.py`: I shifted the chroma x fraction by one step in a scratch copy of the source, and 264 of 384 warps changed (7.2 million values). The unchanged MVE build matched the scalar build on all 384. So the tests do exercise the vector path. `cost_model.py` gives 226 instructions per 4-pixel step, 12.0 to 22.4 ms for the 256 x 256 crop, 12.1 to 22.7 ms for a tracked frame and 15.1 to 28.4 ms for a frame with the detector. All of these are estimates. Their low ends assume 1 cycle per vector instruction, which needs good beat overlap on the M55. Bring-up must time the crop on the board.

## Commands and results

- Build: `make -C firmware/we2/mpgraph all` builds every target (host, hostdp, hostmve, hostcheck, m55, m55sp, m55dp, m55scalar) with `-Werror` and no warnings.
- Tests, all 7 files (`tests/test_mpgraph_{build,stages,mediapipe,gazedeploy,orient,extras,mve}.py`, run with `.venv/bin/python -B -m pytest -q -p no:cacheprovider`): default 71 passed; `MPG_LIB=dp` 70 passed and 1 skipped; `MPG_LIB=mve` 71 passed. Logs: `build_mpgraph/verify/pytest_{default,dp,mve}.log`.
- Sanitizers: I rebuilt the reviewer's `adv.c`, `fuzz.c` and `fuzz_nonan.c` against the current sources, in both the scalar and the MVE-shim builds, plus `nmsworst.c` in the scalar build only. Flags: `-fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all`. All exited 0 with no runtime errors. The NaN, huge and far-away ROIs now return `MPG_ERR_ARG`. Logs: `build_mpgraph/verify/san/`.
- Cost model: `.venv/bin/python -B tools/mpgraph/cost_model.py` (figures above).

## Remaining minor points (not blocking)

- `quant_i8` treats any fractional part from 0.499 up to 0.5 as a tie. With the two models' parameters every level is an exact integer or an exact .5 tie, so this is exact for the device paths. For arbitrary float input through `store()` it can differ from TFLite by one level in a narrow band. T5.md describes the 1e-3 window correctly. The fixer's summary called it "decided exactly", which overstates it.
- T5.md says the Helium `mpg_warp.o` has 24 gathers and scatters, but the cost model counts 18 per step. Both numbers are right: the object also holds the float-output branch.
- `mpg_ray_rotation(0, 0, -1)` gives NaN. A real camera never produces this ray.

## Files changed by the verifier

I changed none of the track's files. New files: this report, `build_mpgraph/verify/` (test logs, `mutcheck.py`, the mutant scratch build in `mut/`, and sanitizer builds and logs in `san/`).
