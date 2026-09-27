# dms_core — the portable C99 core

The deployed firmware and live Python camera frontend supply only gaze and landmark-derived
features (including image quality). Legacy speed/yaw-rate/local-time fields remain in the
portable ABI for replay, but are NaN on the device. Default unknown-context handling selects the
existing 3-s budget, enables calibration/alerts and omits turn/night adjustments. The sound
severities drive the board's KY-012 active buzzer (one rhythm per tier), mirrored on the built-in
LED and USB/log events. See the [hardware/flash guide](../../xiao_esp32s3_sense/README.md).

Built as an ESP-IDF component (the dashcam) and as a host shared library (`firmware/host`, for
the parity tests).  No platform headers, no dynamic allocation: every state lives in caller-owned
structs.

| header | what | Python twin |
|---|---|---|
| `dms_core.h` | dms-core: one `dms_input_t` (features + vehicle context) in, one `dms_output_t` (state, events, sounds) out; one calibration per drive (nothing persists), trip summary | `dms/engine.py` and its modules |
| `dms_config_gen.h` | GENERATED: `dms_config_t`, defaults, the dotted-key table (`dms_config_set` / `dms_config_set_str`), the event vocabulary, the face-geometry constants, ring capacities | `dms/config.py`, `dms/alerts.py`, `dms/face_geometry.py` |
| `dms_frontend.h` | 478 landmarks → `dms_input_t` (the gaze network call, the subject statistic, head pose, eyes, mouth, signature) | `dms/features.py`, `dms/monitor.py` |
| `dms_geometry.h` | head pose (Horn + Jacobi), signature, angle helpers | `dms/face_geometry.py`, `dms/util.py` |
| `gazenet.h` | the gaze network forward pass (float16 weights, bf16 keys / values, bit-exact optimisations) | `models/gaze_direct.onnx` |
| `gaze_inputs.h`, `mp_topology.h`, `dms_math.h` | weak3d cloud, camera context, validity, eye statistics; landmark indices; numeric helpers | `dms/gaze_inputs.py` |

Regenerate the generated files after any change to `dms/config.py`, `dms/alerts.py` or
`dms/face_geometry.py`: `python tools/gen_config_header.py` (`--check` fails when they are stale).
Parity: `tests/test_c_core_parity.py` (engine), `tests/test_c_frontend_parity.py` (front end),
`tests/test_c_parity.py` (gaze network vs ONNX).
