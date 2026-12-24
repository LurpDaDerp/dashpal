# G: Vela / Ethos-U55 feasibility for the full MediaPipe 478 mesh and the gaze model on the Grove Vision AI V2

Date of the measurement: 2026-11-29. All numbers below are Vela compiler estimates on a PC. Nothing ran on hardware (the device is not assembled yet). Every number must be re-measured on the board once it exists.

## 1. Bottom line

15 fps (66.7 ms per frame) is not reachable with the full MediaPipe 478-landmark model plus the gaze-deploy model as they are today. Vela 5.2.0 estimates 141.5 ms for the landmark model and 29.5 ms for the gaze model per tracked frame on the WE2 settings Himax publishes. That is 171 ms, about 5.8 fps, before any CPU work (camera, crop, resize, CPU-fallback ops, the alert engine). Even with every weight in SRAM (which does not fit) the estimate is 118 ms, about 8.5 fps. The older Vela 4.5.0 cost model is far more pessimistic for the landmark model (297 ms). Himax's own face-mesh demo (older 468-point mesh at 192 px plus the iris model) is listed at 7 fps on WE2 silicon, which agrees with this order of magnitude (https://himaxwiseeyeplus.github.io/).

The single biggest cost is PReLU. MediaPipe's mesh has 69 PReLU layers with per-channel slopes. The U55 has no native PReLU, so Vela lowers each one into 3 to 5 element-wise NPU passes over the full feature map. PReLU is 74 % of the landmark model's estimated cycles (42.0 M of 56.6 M cycles, about 105 ms at 400 MHz). Without that cost the landmark model would be about 14.6 M cycles, about 36.5 ms. Then landmark plus gaze would be about 66 ms, which is 15 fps with no headroom at all.

The int8 landmark model in the repo (`face_landmarks_detector_int8.tflite`) has the full 478-point architecture, but its weights were re-trained by quantisation-aware training against the float model (`tools/qat_distill.py`, manifest source `mesh_qatB_f32.tflite`). Plain post-training int8 of the original MediaPipe weights is not usable: 12.2 px mean landmark error on 256 px crops. Int16x8 of the original weights is accurate (1.1 px) but needs 2048 KiB of SRAM for feature maps, which does not fit next to everything else. So the user must decide whether the QAT-B weights count as "no further distillation or compression".

Post-training quantisation of the gaze model is not accurate enough as it stands: int8 gives 4.7 degrees mean and 14.6 degrees p95 angular difference from the float model, int16x8 gives 2.0 degrees mean and 7.9 degrees p95, on 64 held-out frames. It needs quantisation-aware training or careful mixed precision before it can go on the NPU.

## 2. Hardware facts used (with sources)

HX6538 (WiseEye2): Cortex-M55 big core up to 400 MHz, Cortex-M55 little core up to 150 MHz, Ethos-U55 r2p0 up to 400 MHz with 64 MACs per cycle, up to 2432 KB configurable system SRAM, external QSPI flash 1 to 16 MB up to 100 MHz with execute-in-place. Source: Himax HX6538-A preliminary datasheet v01, https://files.seeedstudio.com/wiki/grove-vision-ai-v2/HX6538_datasheet.pdf. So the correct accelerator config is `ethos-u55-64`. The `-128` runs below are for reference only.

Seeed's product page lists "Input Voltage 5V" for the Grove Vision AI V2 (https://www.seeedstudio.com/Grove-Vision-AI-Module-V2-p-5851.html). The brief says "12V car adapter into the Vision AI V2". Check that the adapter puts 5 V on the board's USB-C.

Himax's Vela settings for WE2 (file `himax_vela.ini`, identical in https://github.com/HimaxWiseEyePlus/ML_FVP_EVALUATION and https://github.com/HimaxWiseEyePlus/YOLOv8_on_WE2, copied to `build_models_probe/himax_vela.ini`): system config `My_Sys_Cfg` with core_clock 400e6, AXI0 = SRAM, AXI1 = off-chip flash, flash clock scale 0.015625 (Vela reports 0.05 GB/s peak flash bandwidth). Memory mode `My_Mem_Mode_Parent` puts weights in flash and the tensor arena in SRAM. This is the same layout as Arm's `Shared_Sram` mode. Himax's README command: `vela --accelerator-config ethos-u55-64 --config himax_vela.ini --system-config My_Sys_Cfg --memory-mode My_Mem_Mode_Parent`. Seeed's SDK notes say the board uses `ethos-u55-64` and that Vela output should show "CPU operators = 0" (https://github.com/Seeed-Studio/sscma-example-we2/blob/1.0.x/CLAUDE.md).

`Dedicated_Sram` does not apply. Vela refuses it for this setup ("Invalid configuration of arena_mem_area=OffChipFlash (must be Sram or Dram)"). The U55 here has only SRAM and flash.

Himax's face-mesh demo app (`tflm_fd_fm`, https://github.com/HimaxWiseEyePlus/Seeed_Grove_Vision_AI_Module_V2/tree/main/EPII_CM55M_APP_S/app/scenario_app/tflm_fd_fm) runs a 160x160 grey face detector, the older MediaPipe 468-point mesh at 192x192x3 (output 1404 values) and the MediaPipe iris model at 64x64x3, all int8 and Vela-compiled. The weights run from flash (`tflite::GetModel` on a flash address). It reserves a 460 KiB tensor arena. Its linker script gives the app SRAM region as 2 MiB minus 0x1F000 bytes (`tflm_fd_fm.ld`). The app is built with the 400 MHz PLL option (`-Daudvidpre_ret_pll400_timer1`) and Himax's TFLM library tag `tflmtag2412_u55tag2411`. The downloaded models and sources are kept read-only in `build_models_probe/himax_fd_fm_download/` and `build_models_probe/himax_src_download/`.

## 3. Which model files are the full MediaPipe ones

Full 478-point MediaPipe FaceLandmarker mesh (256x256x3 in, 1434 = 478x3 out, plus face score and tongue outputs): `models/face_landmarks_detector.tflite` (original fp16 weights, same SHA-256 as the copy in `firmware/xiao_esp32s3_sense/models/`), `firmware/xiao_esp32s3_sense/models/face_landmarks_detector_f32.tflite` (the same weights as float32, max abs diff 0 per `tflite_manifest.json`) and `face_landmarks_detector_int8.tflite` (QAT-B re-trained weights, int8, the three output heads left in float32). Full BlazeFace short-range detector (128x128x3, 896 anchors): `face_detector.tflite`, `face_detector_f32.tflite`, `face_detector_int8.tflite` (heads in float32). The `*_compact*` files are the old distilled models (24x24x48 and 32x32x48 space-to-depth inputs) and were not used.

Op mix of the full mesh: 72 CONV_2D, 69 PRELU, 34 DEPTHWISE_CONV_2D, 34 ADD, 6 MAX_POOL_2D, 3 PAD, 1 LOGISTIC, 1 RESHAPE; 115 M MACs (Vela count). Feature maps start at 128x128x16. The PReLU slopes are per channel (alpha shapes [1,1,C] with C = 8 to 128). PReLU touches 3.64 M elements per inference.

## 4. Results: landmark and detector models (Vela 5.2.0, `--optimise Performance`)

| Model | Config | Est. time | Est. fps | SRAM | Flash | NPU ops | CPU ops |
|---|---|---|---|---|---|---|---|
| face_landmarks_detector_int8 (QAT-B) | Himax, u55-64 | 141.5 ms | 7.1 | 1024 KiB | 579 KiB | 396 (98.5 %) | 6 |
| same | Himax, u55-128 (reference) | 101.2 ms | 9.9 | 1024 KiB | 579 KiB | 396 | 6 |
| same | Himax clock, all in SRAM, u55-64 | 97.6 ms | 10.2 | 1024 KiB + weights | 0 | 396 | 6 |
| same | Arm Ethos_U55_High_End_Embedded, Shared_Sram, u55-64 (500 MHz) | 96.7 ms | 10.3 | 1024 KiB | 579 KiB | 396 | 6 |
| same, Vela 4.5.0 (legacy core) | Himax, u55-64 | 297.2 ms | 3.4 | 1024 KiB | 691 KiB | 399 | 6 |
| mesh478 PTQ int8 (original weights, not accurate) | Himax, u55-64 | 147.4 ms | 6.8 | 1024 KiB | 1151 KiB | 397 | 6 |
| mesh478 PTQ int16x8 (original weights) | Himax, u55-64, Vela 5.2 `--debug-force-legacy-core` | 312.9 ms | 3.2 | 2048 KiB | 1389 KiB | 402 | 6 |
| face_detector_int8 | Himax, u55-64 | 11.4 ms | 87 | 385 KiB | 137 KiB | 88 (88 %) | 12 |
| same | Himax, u55-128 (reference) | 6.9 ms | 145 | 385 KiB | 137 KiB | 88 | 12 |

Where the landmark time goes (Himax config, u55-64, cycles from `--verbose-performance`): PReLU 42.0 M (74.2 %), ADD (residual) 6.7 M (11.9 %), CONV_2D 5.3 M (9.4 %), DEPTHWISE_CONV_2D 1.8 M (3.1 %), PAD 0.5 M, MAX_POOL 0.25 M. Of the 56.6 M total cycles, 39.2 M are NPU compute and 27.1 M are flash access (they overlap). MAC utilisation is very low because the element-wise passes dominate. The SRAM figure is exactly 1024 KiB because the largest step holds four 128x128x16 int8 tensors (4 x 256 KiB) while a PReLU is lowered.

CPU-fallback ops in the landmark model: the 3 float32 output heads (CONV_2D 2x2x128 to 1434 = 734 k float MACs; two 2x2x128 to 1 score heads), the DEQUANTIZE in front of them, the LOGISTIC and the RESHAPE. Reason: "Feature-map dataTypes must be one of INT16, INT32, INT64, INT8, UINT8". In my PTQ variant the 1434 head is int8 and runs on the NPU; only the two tiny score heads stay float.

CPU-fallback ops in the detector: its 4 float32 head convolutions (on 16x16x88 and 8x8x96 maps, about 1.4 M float MACs together), 4 RESHAPE, 2 CONCATENATION, 2 DEQUANTIZE. Quantising the heads to int8 would put them on the NPU too. The CPU time of these float heads was not measured.

Vela 5.2.0 crashed on the int16x8 mesh in its default (regor) backend: "Non-passthrough operation (Mul) could not run on NPU". It compiled with `--debug-force-legacy-core`.

## 5. Accuracy check of the landmark quantisations (host TFLite, not hardware)

Data: 64 held-out face crops (`artifacts/heldout_crops.npz`, 256x256 RGB, built by the repo's `tools/mcu_pipeline_validate.py` from Look Both Ways frames). Reference: the float32 original. This measures quantisation fidelity only, not landmark accuracy against ground truth.

| Model | Mean error, all 478 | Eye contours (32) | Iris (10) | Iris p95 | Iris centre relative to its eye, mean / p95 (% of eye width) |
|---|---|---|---|---|---|
| QAT-B int8 (shipped) | 1.40 px | 1.06 px | 1.17 px | 2.76 px | 1.79 % / 4.79 % |
| PTQ int16x8, repo quantiser, original weights | 1.11 px | 0.78 px | 1.17 px | 2.34 px | 0.99 % / 2.67 % |
| PTQ int8, repo quantiser, original weights | 12.17 px | 11.94 px | 14.49 px | 52.41 px | 15.51 % / 57.19 % |
| ai-edge-quantizer int16 (PReLU left float) | 1.34 px | 1.10 px | 1.40 px | 2.90 px | 1.07 % / 2.31 % |
| ai-edge-quantizer int8 (PReLU left float) | 7.30 px | 6.55 px | 6.94 px | 14.74 px | 4.28 % / 12.35 % |

ai-edge-quantizer 0.10.1 (and its successor litert-quantizer 0.11.0, checked in the wheel) has no PReLU support. It leaves all 69 PReLUs in float32 with QUANTIZE/DEQUANTIZE around each one, which would put 69 float islands on the CPU. Its output is useful only as an accuracy reference. The repo's own `tools/quantize_tflite.py` handles PReLU in int8 and 16x8 and was used for the PTQ rows.

Calibration for all landmark quantisations: the first 128 crops of `artifacts/calib_crops.npz` (key `mesh_u8`; 320 crops of Look Both Ways frames spread over drivers, made by `tools/calibration_set.py --frames 320 --seed 1`), scaled to [0, 1].

## 6. Gaze model (gaze-deploy `runs/onnx/control_s0.onnx`, read-only)

This is the default in gaze-deploy `dms/system.py` (`MODELS = {"control": ROOT / "runs" / "onnx" / "control_s0.onnx", ...}`). ONNX opset 17, exported from PyTorch 2.14.1. Input `features` (batch, 98, 4): 98 of the 478 landmarks (2 x 16 eye contour, 2 x 5 iris, 2 x 10 brow, 36 rigid points), each with face-normalised and eye-normalised x, y (`gaze2/landmarks.py landmarks_to_features`; MediaPipe z is not used). Output `gaze` (batch, 3) unit vector. 810,377 parameters. About 34 M MACs in matmuls and fully connected layers (my count from the float TFLite).

Ops after fixing batch = 1 and simplifying (238 nodes): 37 Reshape, 32 Transpose, 28 Add, 23 MatMul, 20 Mul, 17 Gather, 12 Slice, 10 LayerNormalization, 9 Unsqueeze, 8 Concat, 8 Div, 7 Gemm, 4 Squeeze, 4 Softmax, 4 Erf (exact GELU), 4 ReduceL2, 4 Clip, 4 Expand, 2 Sub, 1 ReduceSum.

Conversion path that worked: onnxsim (batch 1) then onnx2tf 2.6.9 default `flatbuffer_direct` backend for a float32 TFLite. That backend turns Erf-GELU into the native TFLite GELU op and LayerNorm into MEAN/SUB/MUL/SQRT/DIV. Its own int8 export failed ("Unsupported op for strict full integer quantization: SQRT"). The `tf_converter` backend left a Flex Erf op that TFLite micro cannot run. I then rewrote the float graph exactly (max abs output difference 0.0): 14 BATCH_MATMUL with constant weights became FULLY_CONNECTED, 10 LayerNorm "1 / SQRT" pairs became RSQRT, 16 GATHERs with contiguous indices became SLICE. Then ai-edge-quantizer did static int8 and int16x8 (int8 weights), calibrated on 160 feature sets made by running the float mesh on the last 160 crops of `calib_crops.npz`.

Why the rewrite matters for Vela: before it, Vela put the 14 constant-weight BATCH_MATMULs on the CPU ("Operation does not support per-axis quantization"), and those hold most of the weights. After it, the int8 gaze model has 424 NPU ops (97.9 %) and 9 CPU ops.

| Gaze model | Est. time (Himax, u55-64) | All in SRAM | SRAM | Flash | CPU ops and reason | Angular diff vs float, mean / p95 / max |
|---|---|---|---|---|---|---|
| int8 (rewritten) | 29.5 ms | 20.7 ms | 146 KiB | 923 KiB | 4 SQRT, 4 DIV (unsupported op type; the L2 normalisations), 1 GATHER (non-contiguous token pick) | 4.71 / 14.65 / 33.4 deg |
| int16x8 (rewritten) | 23.2 ms NPU part only | 11.6 ms NPU part only | 214 KiB | 960 KiB | the above plus 9 attention BATCH_MATMUL ("Matmul with unsupported IFM type": int8 only on U55) and 4 GELU ("Unsupported IFM type: Int16") | 2.05 / 7.93 / 16.1 deg |
| int16x8, LayerNorm and norm arithmetic left float | 23.2 ms NPU part only | 11.6 ms | 214 KiB | 940 KiB | 80 (adds 23 DEQUANTIZE, 20 QUANTIZE, 10 RSQRT, 5 SUM) | 2.08 / 8.07 / 17.4 deg |

Where the int8 gaze time goes: attention BATCH_MATMUL 4.9 M cycles (41 %, only 3.0 M MACs), FULLY_CONNECTED 3.1 M cycles (26 %, 41.3 M MACs), ADD 1.3 M, SOFTMAX 1.3 M, MUL 0.5 M. Reading about 0.9 MB of weights from QSPI flash per inference adds about 9 ms. Keeping the gaze weights in SRAM saves that, but SRAM is short (section 7).

Ethos-U55 op support relevant to the gaze model, from Vela's own report (`build_models_probe/SUPPORTED_OPS.md`, made with `vela --supported-ops-report`): BATCH_MATMUL and FULLY_CONNECTED with activation inputs need int8 input; GELU needs int8 or uint8; SOFTMAX, MEAN (int16 up to 65536 reduced elements), RSQRT (int8/int16), TRANSPOSE, SUM, SQUARED_DIFFERENCE, SLICE, STRIDED_SLICE, SPLIT and PRELU are supported with constraints; DIV, SQRT and GATHER are not in the U55 list (they are only listed for U85). So LayerNorm must be expressed with RSQRT, and an L2 normalisation x / max(|x|, eps) stays on the CPU unless rewritten the same way.

Layer-by-layer comparison (`scripts/layerwise_diff.py`) shows the int16x8 error is spread over the LayerNorm pieces (MEAN of near-zero means, squared terms, RSQRT) and grows through the layers. Keeping RSQRT in float barely helped. This needs quantisation-aware training of the gaze model (gaze-deploy work, not done here) or a per-layer precision search before the NPU path is usable.

Vela 4.5.0 crashed on the int8 gaze model (`TypeError` in its SPLIT axis handling). Vela 5.2.0 compiled it.

## 7. SRAM budget

Estimated tensor-arena needs: landmark int8 1024 KiB, landmark int16x8 2048 KiB, detector int8 385 KiB, gaze int8 146 KiB (int16x8 214 KiB). WE2 offers 2 MB system SRAM plus 512 KB TCM (Himax workshop slide, https://www.himax.com.tw/wiseeye-workshop/1-Himax-WiseEye-AI-Sensing-Kurihara-20241126.pdf). Himax's app region is 2 MiB minus 124 KiB (section 2). A VGA camera frame also lives in SRAM. With weights in flash: landmark int8 + gaze int8 + detector, each with its own arena, is about 1555 KiB before frame buffers and firmware data. That is tight but may fit; sharing one arena between the detector and the mesh (they never run in the same step) would help. The int16x8 landmark model does not fit. Putting the weights in SRAM as well (landmark 411 KiB, gaze about 900 KiB encoded) does not fit.

## 8. Frame budget (tracked frame: detector skipped)

| Case | Landmark | Gaze | Sum | fps |
|---|---|---|---|---|
| Shipped QAT-B int8 mesh + int8 gaze, Himax settings, Vela 5.2 | 141.5 ms | 29.5 ms | 171.0 ms | 5.8 |
| Same, all weights in SRAM (does not fit; lower bound) | 97.6 ms | 20.7 ms | 118.3 ms | 8.5 |
| Same as row 1 but PReLU cost removed (what-if) | 36.5 ms | 29.5 ms | 66.0 ms | 15.2 |
| Shipped mesh, Vela 4.5 cost model | 297.2 ms | (Vela 4.5 failed on gaze) | over 297 ms | under 3.4 |

Add 11.4 ms on frames where the detector runs (tracking lost). None of these rows includes CPU work: camera capture, crop and resize to 256x256, the float heads and other CPU-fallback ops, landmark-to-feature maths, and the alert engine. The 15 fps target therefore needs at least the PReLU cost removed and probably some gaze-side savings too.

## 9. Options that keep the full MediaPipe models (for the architect and the user)

1. Run PReLU on the Cortex-M55 instead of the NPU. Upstream CMSIS-NN has no PReLU kernel (none in `Include/arm_nnfunctions.h`, https://github.com/ARM-software/CMSIS-NN) and TFLM's optimised `cmsis_nn` kernel folder has no `prelu.cc` (https://github.com/tensorflow/tflite-micro/tree/main/tensorflow/lite/micro/kernels/cmsis_nn), so this means writing a Helium int8 PReLU kernel. A fork by Ambiq (https://ambiqai.github.io/ns-cmsis-nn/reference/api/activation/) lists `arm_prelu_s8`, which could be a reference. The speed and the cost of 69 NPU-to-CPU hand-overs are unknown and must be measured on the board.
2. Exact re-parameterisation. PReLU(y) = ReLU(y) - alpha * ReLU(-y). For the PReLU between a 1x1 conv and the depthwise conv in each block, the conv can output [y, -y] with its fused ReLU (free on the NPU), the depthwise conv runs on both halves, and the next 1x1 conv absorbs [W, -alpha * W]. This is exact in float, adds MACs (cheap on the NPU) and removes the element-wise passes for those layers. The PReLU after each residual add is harder. Quantisation accuracy must be re-checked. Not tried here.
3. Accept a lower rate (about 6 to 8 fps estimated). Whether blink and PERCLOS detection still work at that rate is a product decision.
4. Run the gaze model less often than the mesh (for example every second frame), keeping landmark-based drowsiness every frame.
5. Himax's own pipeline (468 mesh at 192 px plus the iris model) is a different landmark source from the 478 model the gaze model was trained on, and Himax lists it at 7 fps anyway. Not recommended without re-validating the gaze model.

Also open: whether the QAT-B mesh weights are acceptable under "no further distillation or compression" (user decision), and a quantisation route for the gaze model that keeps its accuracy (QAT in gaze-deploy, or mixed precision).

## 10. Toolchain risks

Himax's README installs the latest `ethos-u-vela`. Himax's YOLOv8 helper script pins Vela 3.9.0 (`vela_version = "3.9.0"` in https://github.com/HimaxWiseEyePlus/YOLOv8_on_WE2/blob/main/set_up_default_resources.py). An Edge Impulse forum report (September 2026, unresolved) describes a Grove Vision AI V2 runtime failing with a command-stream version mismatch on models compiled with Vela 5.1.0 (https://forum.edgeimpulse.com/t/grove-vision-ai-v2-npu-config-mismatch-cmd-stream-version-2-vs-0-with-official-studio-build/18714). Before building on Vela 5.2 output, check on the board that the SDK's Ethos-U driver (Himax library tag `u55tag2411`) accepts it. Vela 5.2 and 4.5 also give very different time estimates for the same model (141.5 ms against 297.2 ms), so only board timing can settle the budget.

ai-edge-quantizer prints a deprecation notice (it is now litert-quantizer). The `face_landmarks_detector_f32.tflite` file carries 251 orphan float16 tensors left over from the fp16-to-fp32 conversion, and 30 depthwise convs share all-zero bias tensors. Both break ai-edge-quantizer and the repo's 16x8 path. `scripts/add_signature.py` cleans a copy without changing the maths (verified: max abs output difference 0.0). The repo's int8 path re-reads already-quantised shared biases as float; this is harmless only because those biases are all zero.

## 11. How to re-run (exact commands)

Setup (done once; onnx2tf pins ai-edge-litert 2.1.2, so restore 2.3.0 for ai-edge-quantizer afterwards):

```
/usr/bin/python3 -m venv /home/lurpd/dev/dashpal/.venv-models
/home/lurpd/dev/dashpal/.venv-models/bin/python -m pip install ethos-u-vela numpy onnx onnxruntime ai-edge-litert ai-edge-quantizer
/home/lurpd/dev/dashpal/.venv-models/bin/python -m pip install onnx2tf tensorflow-cpu onnx-graphsurgeon onnxsim sng4onnx psutil tf-keras
/home/lurpd/dev/dashpal/.venv-models/bin/python -m pip install "ai-edge-litert==2.3.0"
/usr/bin/python3 -m venv /home/lurpd/dev/dashpal/build_models_probe/venv_vela4
/home/lurpd/dev/dashpal/build_models_probe/venv_vela4/bin/python -m pip install "ethos-u-vela<5"
```

Versions used: ethos-u-vela 5.2.0 and 4.5.0, ai-edge-litert 2.3.0, ai-edge-quantizer 0.10.1, onnx 1.23.2, onnxruntime 1.32.0, onnx2tf 2.6.9, onnxsim 0.6.5, tensorflow-cpu 2.21.0.

Vela (all runs go through `scripts/run_vela.sh <model> <tag> <accel> <ini> <sysconf> <memmode> [extra]`, which adds `--optimise Performance --show-cpu-operations` and writes to `vela_out/<tag>/`):

```
cd /home/lurpd/dev/dashpal/build_models_probe
M=/home/lurpd/dev/dashpal/firmware/xiao_esp32s3_sense/models
scripts/run_vela.sh $M/face_landmarks_detector_int8.tflite lm_int8_himax64_verbose ethos-u55-64 we2_probe.ini My_Sys_Cfg My_Mem_Mode_Parent --verbose-performance
scripts/run_vela.sh $M/face_landmarks_detector_int8.tflite face_landmarks_detector_int8__himax_u55-128 ethos-u55-128 we2_probe.ini My_Sys_Cfg My_Mem_Mode_Parent
scripts/run_vela.sh $M/face_landmarks_detector_int8.tflite face_landmarks_detector_int8__himax_sramonly_u55-64 ethos-u55-64 we2_probe.ini My_Sys_Cfg WE2_Sram_Only
scripts/run_vela.sh $M/face_detector_int8.tflite fd_int8_himax64_verbose ethos-u55-64 we2_probe.ini My_Sys_Cfg My_Mem_Mode_Parent --verbose-performance
scripts/run_vela.sh quant/mesh478_repoptq_16x8.tflite mesh478_repoptq_16x8__himax_u55-64_legacy ethos-u55-64 we2_probe.ini My_Sys_Cfg My_Mem_Mode_Parent --verbose-performance --debug-force-legacy-core
scripts/run_vela.sh gaze/gaze_npu_a8.tflite gaze_npu_a8__himax_u55-64 ethos-u55-64 we2_probe.ini My_Sys_Cfg My_Mem_Mode_Parent --verbose-performance
/home/lurpd/dev/dashpal/.venv-models/bin/python scripts/agg_perf.py vela_out/lm_int8_himax64_verbose/vela_stdout.txt
```

`we2_probe.ini` is Himax's `himax_vela.ini` unchanged plus one added memory mode, `WE2_Sram_Only` (weights in SRAM too), used only as a lower bound. The Arm-config rows use `--config .venv-models/lib/python3.12/site-packages/ethosu/config_files/Arm/vela.ini --system-config Ethos_U55_High_End_Embedded --memory-mode Shared_Sram`. Each output folder has `*_summary_*.csv` (time, cycles, SRAM, flash) and, with `--verbose-performance`, `*_per-layer.csv`.

Landmark quantisation and check:

```
P=/home/lurpd/dev/dashpal/.venv-models/bin/python
$P scripts/add_signature.py $M/face_landmarks_detector_f32.tflite quant/mesh478_f32_sig.tflite
cd /home/lurpd/dev/dashpal
$P tools/quantize_tflite.py --model build_models_probe/quant/mesh478_f32_sig.tflite --calib artifacts/calib_crops.npz --calib-key mesh_u8 --calib-limit 128 --float-range 0 1 --float-ops 215,216 --scheme 16x8 --range-mode minmax --out build_models_probe/quant/mesh478_repoptq_16x8.tflite
(same with --scheme int8 for mesh478_repoptq_int8.tflite)
cd build_models_probe
$P scripts/quantize_mesh.py a16 128      (ai-edge-quantizer variant; a8 for int8)
$P scripts/eval_mesh_quant.py $M/face_landmarks_detector_f32.tflite quant/mesh478_repoptq_int8.tflite quant/mesh478_repoptq_16x8.tflite $M/face_landmarks_detector_int8.tflite quant/mesh478_ptq_a8.tflite quant/mesh478_ptq_a16.tflite
```

Gaze conversion, quantisation and check:

```
$P scripts/make_gaze_calib.py /home/lurpd/dev/dashpal/artifacts/calib_crops.npz 160 gaze/calib_features_160.npy
$P scripts/make_gaze_calib.py /home/lurpd/dev/dashpal/artifacts/heldout_crops.npz 64 gaze/heldout_features_64.npy
(onnxsim with overwrite_input_shapes={'features':[1,98,4]} -> gaze/control_s0_b1_sim.onnx; reference outputs -> gaze/heldout_gaze_ref.npy)
cd gaze && /home/lurpd/dev/dashpal/.venv-models/bin/onnx2tf -i control_s0_b1_sim.onnx -o tf_out2 -kat features -oiqt -cind features calib_features_160.npy "[[[0.0,0.0,0.0,0.0]]]" "[[[1.0,1.0,1.0,1.0]]]" -n   (the float32 file is written; the int8 step fails on SQRT)
cd .. && $P scripts/rewrite_gaze_for_npu.py gaze/tf_out2/control_s0_b1_sim_float32.tflite gaze/gaze_npu_f32.tflite
$P scripts/add_signature.py gaze/gaze_npu_f32.tflite gaze/gaze_npu_f32c.tflite
$P scripts/quantize_gaze_aeq.py a8 gaze/gaze_npu_f32c.tflite npu      (also a16, a16mix2)
$P scripts/eval_gaze_quant.py gaze/gaze_npu_f32c.tflite gaze/gaze_npu_a8.tflite gaze/gaze_npu_a16.tflite gaze/gaze_npu_a16mix2.tflite
$P scripts/layerwise_diff.py gaze/gaze_npu_f32c.tflite gaze/gaze_npu_a16.tflite gaze/heldout_features_64.npy
```

Heavy steps were run through `/home/lurpd/DevelopmentWSL2/gaze-2/outputs/memcap/memcap.sh` (peak memory about 350 MB). Nothing ran on the GPU.

## 12. Files

Probe folder: `/home/lurpd/dev/dashpal/build_models_probe/`: `himax_vela.ini`, `we2_probe.ini`, `vela_ini/` (downloaded originals), `scripts/` (all scripts above), `vela_out/` and `vela4_out/` (Vela outputs, CSVs, compiled `*_vela.tflite`), `quant/` (landmark quantisations and logs), `gaze/` (ONNX, float and quantised TFLite, features, layer-wise reports), `SUPPORTED_OPS.md`, `himax_fd_fm_download/`, `himax_src_download/`, `cmsis_nn_download/`, `pkg_probe/` (downloaded litert-quantizer wheel, inspected only).
