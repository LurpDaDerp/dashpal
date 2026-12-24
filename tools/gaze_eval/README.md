# Gaze evaluation (PC)

These tools measure how accurate the dashcam's gaze is. They run the vision board's own C code and models on a PC, on pictures
with known gaze, and score the result. The rules, datasets, and pass limits are in
[`docs/gaze_eval/PROTOCOL.md`](../../docs/gaze_eval/PROTOCOL.md).

| Path | Contents |
|---|---|
| `cli.py` | Command line: caches, baseline scores, and the sealed test |
| `protocol.json` | Machine-readable copy of the protocol |
| `adapters.py`, `geometry.py` | Dataset readers, and the shared camera and angle conventions |
| `devpath.py`, `devseq.py` | Run the vision board's code on single pictures and on picture sequences |
| `score.py` | Gaze error, by subject and dataset |
| `g5_*.py` | Replays of candidate gaze models through the alert engine |
| `a1_*.py`, `a4_*.py`, `f1_track.py`, `f2_head.py` | Checks of landmarks, face size, camera, tracking, and the C gaze head |
| `sealed_*.py` | Scoring of the sealed subjects |
| `arms/` | Training and tests of the candidate gaze models |

## Score a front end

The host library `libdpv_host.so` holds the vision board's code. Run these steps from the repository root:

1. Build the library into a new folder:

   ```bash
   make -C firmware/we2/app/dashpal_vision/host lib OUT=<new folder>
   ```

2. Copy the library to a name of its own. Record its SHA-256 and the commit that you built it from.
3. Write the device-path caches to `build_models/gaze/devpath/shipped_<tag>/`:

   ```bash
   PYTHONPATH=$PWD .venv-models/bin/python -B -m tools.gaze_eval.cli devpath --tag <tag> --lib <copy>
   ```

4. Score them. The result is `tools/models/gaze/results/m1/baseline_dev_<tag>.json`:

   ```bash
   PYTHONPATH=$PWD .venv-models/bin/python -B -m tools.gaze_eval.cli baseline --tag <tag>
   ```

The result includes the track-drop share: pictures where the code found a face at first, but not on the last pass.
`g5_ref.py --tag <tag>` runs the reference gaze model on the same caches.

## Host libraries

A job loads its library once in each worker process. If you rebuild the library while the job runs, later workers load the new
code, and the results mix two versions.

- Never rebuild or overwrite a library that a job uses. Give each new build a new name.
- Don't use `build_we2app/libdpv_host.so` for a long job. The tests rebuild it (`tests/we2app_lib.py`).
