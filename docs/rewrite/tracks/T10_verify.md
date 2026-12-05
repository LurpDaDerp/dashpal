# T10 final verification: deviation gains

Date: 2026-11-29. The device is not assembled. Everything below is a host run or a reading of files. Nothing ran on hardware.

## Verdict

Pass. The one open issue (the per-direction deviation gains against FLOAT used a one-sided least-squares slope that is biased low) is fixed. No remaining defect needed a change.

## What I checked (commands run from /home/lurpd/dev/dashpal)

- `tools/we2/e2e_host.py`: `slopes()` now gives least squares, the inverted reverse fit, their geometric mean and total least squares. `deviation_stats()` adds least squares with the frames selected on the quantised side and the 95th or 5th percentile ratio. The old figure is kept under its old name `gain`. A synthetic check (true slope 0.8, noise on both sides, 20,000 points) gave least squares 0.768, reverse 0.831, geometric mean 0.799, total least squares 0.792, so the symmetric estimators behave as intended.
- `tools/we2/results/e2e_host.json` was written after the script change (07:41 against 07:40). For WE2 against FLOAT it holds, right / left / up / down: geometric mean 0.984 / 0.813 / 1.009 / 0.991, total least squares 0.983 / 0.805 / 1.010 / 0.990, percentile ratio 0.925 / 0.819 / 1.026 / 1.126, least squares with selection on the WE2 side 0.961 / 0.786 / 0.984 / 0.954. These equal the reviewer's `build_review/T10/gain_check.json` to three decimals. Compared frames 147; selected frames right 62, left 65, up 49, down 56.
- `docs/rewrite/tracks/T10.md` sections 1, 6, 9 (item 4) and 11 (item 1) give the same numbers and the reworded conclusion: the left yaw deviations shrink by about 18 %, which still points to a gate 3 failure; right, up and down stay within about 2 % by the symmetric slopes. Section 6 shows every estimator for WE2 and REFQ and says why least squares alone is biased low. No document under `docs/rewrite`, `firmware/we2/README.md`, `tools/we2` or `tests` still carries the old "6 to 22 %" claim. Gate 3 is not redefined; it stays open and is reported as a likely failure.
- Face size (73 to 86 px inter-ocular distance, median 78 px, against an arithmetic estimate of 40 to 60 px at a mount) is in the JSON and in T10 sections 1, 6 and 9.
- `.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_we2_e2e.py`: 2 passed (10 s).

## Small notes, no change made

- The percentile ratio uses all 147 frames, not the selected ones. T10 section 6 says that the selection applies to the slopes, so the table is correct as worded.
- The down percentile ratio (1.13) differs from the symmetric slopes (0.99). T10 explains this by the few frames in one tail. It does not change the conclusion.
