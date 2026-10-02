# MediaPipe face models on the ESP32-S3 — pipeline reference, quantization, validation

> **Firmware 3.0 no longer runs the Face Mesh V2 model or the full gaze network on the board**:
> compact face, eye and gaze networks replace them (5 fps measured, against 0.07–0.1 fps), see
> [`COMPACT_PIPELINE.md`](COMPACT_PIPELINE.md).  The int8 BlazeFace detector below still ships
> (it acquires the face).  This document is kept as the reference for the 2.x pipeline, which
> `tools/student_eval.py --mcu` still evaluates for comparison.

Deployment 2.4 uses only the XIAO ESP32S3 Sense camera for behavior inference. The model
assets, preprocessing and gaze/landmark pipeline described here are unchanged. Alerts sound on a
KY-012 active buzzer and show on the built-in LED, USB and flash logs; no external sensor is
required. Follow the [installation guide](../firmware/xiao_esp32s3_sense/README.md) to flash the merged image.

Everything the XIAO ESP32S3 Sense firmware needs to run the MediaPipe FaceLandmarker
(BlazeFace short-range detector + the 478-point attention mesh, "Face Mesh V2") with
TensorFlow Lite Micro + ESP-NN, and the measurements behind the choices.  Produced 2026-09-12
on the Look Both Ways (LBW) driver frames (800 x 800 px, 75 sessions, 28 drivers).

Files (`firmware/xiao_esp32s3_sense/models/`):

| file | role | bytes | ops |
|---|---|---|---|
| `face_detector.tflite` | original bundle model (float16 weights) — reference only, TFLM cannot load it | 229,746 | float16 DEQUANTIZE + float32 |
| `face_landmarks_detector.tflite` | original bundle model (float16) — reference only | 2,553,590 | float16 DEQUANTIZE + float32 |
| `face_detector_int8.tflite` | **ships**: int8 backbone (ESP-NN), float32 regression heads, dangling tensors pruned | 217,360 | CONV/DWCONV/ADD/PAD/MAXPOOL int8 + 4 float convs |
| `face_landmarks_detector_int8.tflite` | **ships**: equalized + QAT int8 backbone (QAT-B), float32 regression heads, dangling tensors pruned | 3,675,336 | 103 int8 layers + 3 float convs |
| `mcu_models_manifest.json` | sizes, sha256, op mix, MACs, input/output tensors with scale / zero point, validation numbers | | |
| `*.quant.json` | the exact quantizer invocation and statistics of each shipped model | | |

`tools/prepare_tflite_models.py` extracts the bundle and writes the bit-exact float32
rewrites (`*_f32.tflite`, used as the quantizer input; not shipped).

## 1. Pipeline reference (`dms/mcu_pipeline.py`)

The numpy file is the specification the firmware C code ports line by line; every constant
carries its MediaPipe origin.  Summary:

| stage | what | MediaPipe source |
|---|---|---|
| detector input | frame letterboxed to 128 x 128 keeping aspect (zero padding), float range [-1, 1]; on the MCU the int8 tensor is `pixel - 128` | ImagePreprocessingGraph (keep_aspect_ratio, BORDER_ZERO), metadata normalization 127.5 / 127.5 |
| resampling | output pixel (u, v) samples the rotated rectangle at `corner_top_left + u/W * width_vec + v/H * height_vec` (no half-pixel offset), source coordinates rounded to 1/32 px, bilinear with OpenCV's fixed-point coefficient table, rounded to uint8 | image_to_tensor_converter_opencv.cc: cv::getPerspectiveTransform on the RotatedRect corners + cv::warpPerspective(INTER_LINEAR) |
| anchors | 896 SSD anchors: stride-8 layer 16 x 16 cells x 2, stride-16 layers merged 8 x 8 cells x 6; fixed size 1; centre offset 0.5 | SsdAnchorsCalculator (num_layers 4, strides 8/16/16/16, min_scale 0.1484375, max_scale 0.75) |
| decode | reverse_output_order (x, y, w, h), all scaled by 128; 6 keypoints at offset 4; sigmoid score clipped to +-100; min score 0.5 | TensorsToDetectionsCalculator |
| NMS | weighted: gather everything with IoU > 0.3 against the best box, score-weighted mean of boxes and keypoints | NonMaxSuppressionCalculator (WEIGHTED, IoU) |
| detection -> ROI | centre and size of the box; rotation = `-atan2(-(y1 - y0), x1 - x0)` from keypoint 0 (right eye) to 1 (left eye); square on the longest side in pixels; x 1.5 | DetectionsToRectsCalculator + RectTransformationCalculator (scale 1.5, square_long) |
| mesh input | the rotated square resampled to 256 x 256 (same resampler), float range [0, 1]; MCU int8 = `pixel - 128` (scale 1/255, zero point -128: exact) | face_landmarks_detector_graph |
| mesh output | 1434 = 478 x (x, y, z) in crop pixels, presence logit (sigmoid > 0.5 = face), tongue score; `/256`, rotated about the ROI centre, scaled by the ROI size, z scaled by the ROI width -> MediaPipe normalized (x/W, y/H, z/W) | TensorsToLandmarksCalculator + LandmarkProjectionCalculator |
| tracking | next frame's ROI from the previous landmarks: bounding box of the 478 points, rotation from landmark 33 -> 263, square_long, x 1.5; the detector runs only when there is no previous face or the presence score falls below 0.5 | face_landmark_landmarks_to_roi / FaceLandmarkerGraph |

**Parity (IMAGE mode, 200 LBW frames spread over the 28 drivers, float16 models in
LiteRT without XNNPACK) against the release landmarks — which are bit-identical to
`mediapipe.tasks` FaceLandmarker 0.10.35 IMAGE mode on the same PNGs (max diff 0.0):**

| points | mean px | p95 px | max px |
|---|---|---|---|
| all 478 | 0.0125 | 0.037 | 0.199 |
| iris 468–477 | 0.0115 | 0.035 | 0.097 |
| z (x800) | 0.0108 | | |

No frame missed; border mode (zero vs replicate) makes no difference on these frames
(the face never touches the border).  The residual is float summation order (XNNPACK fp16
path inside MediaPipe vs LiteRT reference kernels).

**VIDEO mode.** `mediapipe.tasks` VIDEO mode is NOT the tracking ROI alone: on a static
frame repeated six times its output keeps moving (0 -> 1.02 -> 2.37 -> 2.63 -> 2.70 -> 2.72
px), the best fit of frame k is a 0.7–0.9 blend of the mesh output with frame k-1, and the
result depends on the timestamp spacing (200 ms vs 33 ms: 1.6 px) — a temporal landmark
filter runs on top of the tracking ROI.  Our tracked iterate converges to the same fixed
point (0.31 px at iteration 5).  The gaze network was trained and validated on unfiltered
IMAGE-mode landmarks, so the MCU pipeline keeps the plain tracking ROI without a filter.
Tracking changes the landmarks by ~2.1 px mean against per-frame detection (the mesh is
ROI-sensitive) — and changes the gaze error by nothing (§3).

## 2. Quantization (`tools/quantize_tflite.py`, `tools/qat_distill.py`)

TFLM facts that fix the design (managed component espressif/esp-tflite-micro, checked in
the fetched sources): DEQUANTIZE accepts int8/int16/uint8 only (every MediaPipe face model
is float16 -> unloadable as shipped); ESP-NN accelerates int8 CONV_2D, DEPTHWISE_CONV_2D,
FULLY_CONNECTED, POOL, ADD, MUL, SOFTMAX; int16 (16x8) convolutions fall back to the
reference kernels (~40 x slower on person_detection per Espressif's numbers) — so a 16x8
mesh (~113 M MACs) is not a real-time option and int8 must work.

**Recipe (int8 = the standard TFLite integer scheme TFLM executes)**: per-tensor asymmetric
int8 activations, per-output-channel symmetric int8 filters (+-127) with int32 biases at
`input_scale x filter_scale`, PRELU alpha per-tensor int8, PAD / MAX_POOL_2D / RESHAPE share
their input's parameters, ADD calibrated, standalone RELU fused into the producing op
(detector), int8 model input (`pixel - 128`; no QUANTIZE op), DEQUANTIZE only in front of the
float tail.  The float32 originals of rewritten buffers are garbage-collected and the
metadata dropped.  Calibration: 320 LBW frames (`tools/calibration_set.py`, seed 1),
activation ranges by the MSE-optimal asymmetric clip (`--range-mode mse`; min/max and
mean-of-extremes were worse).

**Detector**: backbone int8, the four 1 x 1 regression / classification heads float32
(14 k weights, 1.4 M of 30.8 M MACs) so box and keypoint regressors keep sub-pixel precision.
No equalization (measured worse: 8 misses / 300 vs 1).

**Mesh — what plain post-training quantization does and why it fails.**  Naive PTQ
(min/max) gives 16.7 crop-px mean landmark error and loses the face-presence sign on
37 / 64 held-out crops.  Cause, measured layer by layer: the 16-channel residual stream at
128 x 128 has a 25–29 x spread of per-channel ranges (13 of 16 channels below a tenth of the
tensor maximum) and the head input has 75 of 128 such channels, so a per-tensor int8 grid
gives those channels 3–4 effective bits and the SNR collapses to ~8 dB within the first
residual block.

| mesh variant (float head, 64 held-out crops) | mean crop px | p95 | iris | presence agreement |
|---|---|---|---|---|
| PTQ min/max | 16.75 | 39.0 | 17.98 | 27 / 64 |
| PTQ mean-of-extremes | 8.53 | 21.0 | 9.11 | 49 / 64 |
| PTQ MSE clip | 8.86 | 26.2 | 9.63 | 55 / 64 |
| + cross-layer equalization (power 1, MSE) | **2.45** | 5.3 | 2.09 | 63 / 64 |
| + equalization, power 0.5 | 2.87 | 6.5 | 3.20 | 62 / 64 |
| + equalization, min/max | 4.03 | 8.9 | 3.28 | 58 / 64 |
| + equalization, mean | 2.78 | 6.7 | 2.36 | 60 / 64 |
| + one-shot bias correction | 25.4 | | | 0 / 64 (cascaded over-correction; option kept off) |
| + QAT distillation A (lr 3e-5, 4000 steps, 320 crops) | 1.63 | 3.3 | 1.67 | 64 / 64 |
| + QAT distillation B (lr 1e-5, 6000 steps, 320 crops) | 1.39 | 2.5 | 1.16 | 64 / 64 |

*Cross-layer equalization* (`--equalize`): per-channel scales propagated through the float
graph so the network function is unchanged (verified: 1.8e-5 relative on the outputs) —
CONV_2D absorbs its input's scales into the filter columns and its output's into rows + bias,
depthwise per channel, PReLU / MAX_POOL / PAD / RESHAPE pass through, ADD ties both inputs and
its output, so each residual-stream stage shares one scale per channel (union-find over
(tensor, channel)); every class is scaled to its channel maximum over the calibration set.

*Quantization-aware distillation* (`tools/qat_distill.py`): the equalized float graph is
re-executed in PyTorch with fake quantization exactly where the int8 model quantizes
(activation grids fixed to the exporter's ranges, per-channel int8 filters with
straight-through rounding, the 16x8 head filters included) and fine-tuned with Adam to match
the float teacher on photometrically / geometrically augmented LBW crops (MSE on the 1434
outputs with the iris x 8 and eyelid contour x 3, presence logit x 0.1).  The fake-quant
error transfers to the real int8 model within ~0.1 px (LiteRT integer kernels).  The float
teacher runs in the same executor (max 0.05 px from LiteRT over 220 layers).

*Regression heads*: the 1434-output head holds 734 k of the 1.2 M weights (2.9 MB in
float32).  A 16x8 version (int8 filters, int16 activations, int64 bias; `--int16-ops`) was
built and measured: without fake-quantizing the head filters in training the iris error
jumps to 4.7 crop px (gaze 14°); WITH head fake-quantization (QAT C / E) the model trains to
1.3–1.4 crop px but the gaze error still lands 0.4–0.6° above the float-head model, and even
the float-head export of such a run is worse (E: 6.95° vs B 6.59°) — the int8 filter
resolution of a 0..256-px regression is ~1 px per output.  The shipped model therefore keeps
the three head convolutions in float32 (the DEQUANTIZE + 3 float CONV_2D + LOGISTIC at the
end of the graph; 0.7 % of the MACs): 2.9 MB of the 3.7 MB file is the float head.

## 3. End-to-end validation (`tools/mcu_pipeline_validate.py gaze`)

Landmarks -> `dms.gaze_inputs` (focal 1.1614, per-session median statistic) -> the promoted
gaze network (`models/gaze_direct.onnx`, single pass) against the LBW labels.  2000 frames
spread over all sessions (image mode) and 25 runs of 80 consecutive frames (tracking mode).

| pipeline | mode | gaze MAE | landmark vs release (mean / iris px) | missed |
|---|---|---|---|---|
| release landmarks (MediaPipe IMAGE) | image | 6.651° | 0 | 0 |
| float detector + float mesh (this reference) | image | 6.650° | 0.013 / 0.011 | 0 |
| int8 detector + float mesh | image | 6.562° | 0.85 / 0.74 | 8 |
| release landmarks | tracking frames | 6.930° | | |
| float detector + float mesh | tracking | 6.945° | 2.09 / 1.56 | 0 |
| int8 detector + float mesh | tracking | 6.945° | 2.09 / 1.56 | 0 |
| int8 detector + int8 mesh (shipped: QAT-B, float head) | image | 6.821° | 2.10 / 1.84 | 7 |
| int8 detector + int8 mesh (shipped) | tracking (re-detect every 5) | 7.429° | 2.78 / 2.39 | 0 |
| int8 detector + int8 mesh (shipped) | tracking (never re-detect, MediaPipe policy) | 7.456° | 3.07 / 2.55 | 0 |

300-frame development table (seed 3, training-mean statistic; float reference 6.449°):

| mesh | gaze MAE | landmark / iris px vs release |
|---|---|---|
| equalized PTQ int8 (float head) | 7.93° | 3.10 / 2.73 (8 missed) |
| QAT A int8 (float head) | 7.18° | 2.28 / 2.18 |
| QAT A int8 + 16x8 head without head QAT | 13.97° | 2.56 / 4.73 |
| QAT B int8 (float head) — **shipped** | 6.589° | 2.07 / 1.73 |
| QAT C int8 + 16x8 head, head fake-quantized in training (1200 crops, iris x 8 / lid x 3, lr 3e-5) | 7.160° | 1.92 / 1.91 |
| QAT C int8, float head | 7.365° | 2.04 / 2.88 |
| QAT E = B recipe + head fake-quantized, 16x8 head | 7.068° | 2.13 / 2.33 |
| QAT E, float head | 6.946° | 2.19 / 2.60 |
| QAT D (1200 crops, eye-weighted, head fake-quantized, lr 1e-5, 10000 steps), float head | 7.159° | 2.00 / 2.64 |
| QAT E, float head, 2000-frame validation | 7.117° image / 7.655° tracking | 2.17 / 2.69 image |
| QAT D, float head, 2000-frame validation | 7.166° image / 7.485° tracking | 2.05 / 2.69 image |
| QAT F (1200 crops, half from tracking ROIs, head fake-quantized, lr 1e-5, 8000 steps), float head, 2000-frame validation | 7.173° image / 7.679° tracking | 2.06 / 2.76 image |

## 4. Decision

**Ship `face_detector_int8.tflite` (int8 backbone, float heads, MSE calibration, no
equalization) and `face_landmarks_detector_int8.tflite` = QAT-B (equalized int8 backbone,
float32 regression heads).**  Reasons, all measured on the 2000-frame LBW validation:

* The int8 detector is free: 6.562° vs 6.650° float in image mode (the 0.09° "gain" is
  sampling noise on 8 fewer frames), identical in tracking mode, 222 KB, every backbone op on
  ESP-NN.
* The int8 mesh costs +0.17° in image mode (6.821° vs 6.650°) and +0.51° in tracking mode
  (7.456° vs 6.945°; 7.429° with re-detection every 5 frames).  Against the float mesh on
  TFLM this buys the ESP-NN int8 kernels for 103 of 106 convolution layers (112 of 113 M
  MACs) — the difference between a reference float32 graph (Espressif's person_detection
  ratio: ~40x) and a real-time-capable one — and 3.6 MB less flash than the 7.3 MB float32
  rewrite.
* The 16x8-head variants (1.5 MB) were rejected: +0.4–0.6° over the float-head model at the
  same backbone (§2).  The float head is 2.9 MB of the 3.7 MB file; the MCU models partition
  must hold 3.71 MB (mesh) + 0.22 MB (detector) = 3.93 MB plus the gaze-network blob.
* Tracking mode is the deployment path on the MCU.  The tracked degradation is not a
  re-detection cascade (re-detecting every 2 / 5 / never: 7.43 / 7.43 / 7.46°); it is the
  int8 mesh's sensitivity to the landmark-derived ROI framing, which the calibration and QAT
  crops (detector ROIs) did not cover.  QAT-F (half of its crops from tracking ROIs) targeted
  exactly this and did NOT help (7.679° tracked vs QAT-B's 7.456°; the head fake-quantization
  it shares with D / E costs iris precision): QAT-B stays shipped.  Every other export
  (D 7.485°, E 7.655° tracked) is behind it on both validations (§3 table).
* Re-detection every 5 frames stays on (`REDETECT_EVERY`): neutral on accuracy, bounds the
  damage of a lost track at the MCU's low frame rate.

Acceptance: the int8 pipeline is within 0.2° (image) / 0.5° (tracking) of the float
pipeline on the promoted gaze network, against a float pipeline that reproduces MediaPipe to
0.013 px.

## 5. Reproduce

```
PY=../gaze-pretrain/.venv/bin/python
$PY tools/prepare_tflite_models.py --dequantize                        # extract + float32 rewrites
$PY tools/calibration_set.py --frames 320 --seed 1 --out artifacts/calib_crops.npz
$PY tools/calibration_set.py --frames 1200 --seed 2 --tracking-fraction 0.5 --out artifacts/calib_crops_mixed.npz   # QAT-F set (optional)
M=firmware/xiao_esp32s3_sense/models
$PY tools/quantize_tflite.py --model $M/face_detector_f32.tflite --calib artifacts/calib_crops.npz --calib-key detector_u8 \
    --float-range -1 1 --float-ops 80,81,82,83 --scheme int8 --range-mode mse --out $M/face_detector_int8.tflite
$PY tools/quantize_tflite.py --model $M/face_landmarks_detector_f32.tflite --calib artifacts/calib_crops.npz --calib-key mesh_u8 \
    --float-range 0 1 --float-ops 215,216,217 --scheme int8 --range-mode mse --equalize --out work/mesh_eq.tflite   # writes mesh_eq_eq_f32.tflite + mesh_eq.ranges.json
$PY tools/mcu_pipeline_validate.py mesh --models face_landmarks_detector.tflite   # writes artifacts/heldout_crops.npz (64 crops, seed 11)
$PY tools/qat_distill.py --model work/mesh_eq_eq_f32.tflite --ranges work/mesh_eq.ranges.json --calib artifacts/calib_crops.npz \
    --heldout artifacts/heldout_crops.npz --float-ops 215,216,217 --steps 6000 --batch 8 --lr 1e-5 --seed 0 --out work/mesh_qat_f32.tflite   # QAT-B, ~15 min on an RTX 5070
$PY tools/quantize_tflite.py --model work/mesh_qat_f32.tflite --ranges-json work/mesh_eq.ranges.json --calib artifacts/calib_crops.npz \
    --calib-key mesh_u8 --float-range 0 1 --float-ops 215,216,217 --scheme int8 --out $M/face_landmarks_detector_int8.tflite
$PY tools/mcu_pipeline_validate.py image --frames 200 --out artifacts/mcu_image_parity.json
$PY tools/mcu_pipeline_validate.py gaze --frames 2000 --seed 5 --session-stat --variant f32 --variant int8 --out artifacts/mcu_gaze_validation.json
$PY tools/mcu_pipeline_validate.py manifest
$PY -m unittest tests.test_mcu_pipeline
```

## Pruning (2026-09-12, after the optimization review)

`tools/quantize_tflite.py` rewrites weights in place and garbage-collects the old float buffers,
but the TENSOR entries of the pre-quantization float activations (and the original float16 head
weight) stayed in the subgraph; TensorFlow Lite Micro's planner gives a tensor that no operator
uses a whole-graph lifetime, so they inflated the arenas 4–5×.  `tools/prune_tflite.py` keeps only
the tensors referenced by an operator or the subgraph I/O: detector 252 → 161 tensors, mesh 728 →
477; outputs bit-identical in LiteRT (320 / 120 calibration crops) and in host TFLM; arenas
2,474,608 → **475,488 B** (detector) and 2,509,024 → **890,768 B** (mesh); files 222,840 → 217,360 B
and 3,712,840 → 3,675,336 B (the 2.9 MB float32 regression head is real weight and stays).
