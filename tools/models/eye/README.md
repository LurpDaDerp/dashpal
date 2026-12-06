# F4a eye-crop network: sizing notes

This folder holds the F4a sizing work (build_orch/ADDENDUM_3.md section 3 F4a, changed by ADDENDUM_3B 1.5). The plan is a
coarse 192 px face mesh, then a slim network on grey eye crops cut from the 640x480 frame at native resolution. Nothing here
is trained: every candidate has random weights and exists only to measure time, arena and size.

Labels: "Vela" means a Vela 5.2 estimate with the firmware's settings (tools/models/gaze/vela/run_vela.sh: ethos-u55-64,
Himax My_Sys_Cfg). "flash" means memory mode My_Mem_Mode_Parent (weights in flash). "SRAM" means WE2_Sram_Only (weights in
SRAM). "estimate" means arithmetic from other numbers. Board times come from dashpal-impl's probe run, not from here.

## Run

    .venv-models/bin/python -B tools/models/eye/size_eye.py --out build_models/eye --parts \
        --stock build_models/iris/dl/iris_landmark.tflite

This writes `build_models/eye/sizing.json` (MACs, parameters, bytes and Vela per candidate and precision). It also writes the
probe's three-part split, `flash_plan_eye.json` and `dpv_l0_cand_eye.h`. TensorFlow runs on the CPU only.

## Candidates

Every candidate has a grey input, 42 outputs (16 eye-contour points and 5 iris points, x and y) and plain operators only:
CONV_2D, DEPTHWISE_CONV_2D, ADD with RELU, RESHAPE. The blocks are depthwise 3x3 then pointwise 1x1 with a residual ADD; a
stride-2 depthwise goes down a level. The head is one conv over the 1/16 map.

Weights are int8 per channel. Activation ranges are min/max over random grey crops (tools/models/quant.py, as for the shipped
models). The precisions are:

- int8: all int8.
- i8h16: int8 backbone, 16x8 head with an int16 output.
- a16w8: every op 16x8.

Vela places all three: 0 CPU operators in every candidate.

| candidate | input | channels | MACs | params | int8 Vela flash / SRAM (ms) | i8h16 Vela flash / SRAM (ms) | a16w8 Vela flash / SRAM (ms) | arena int8 / a16w8 (B) | Vela file int8 (B) |
|---|---|---|---:|---:|---|---|---|---|---:|
| E64s | 64 | 16-24-32-48 | 1.15 M | 41 k | 0.92 / 0.52 | 0.93 / 0.54 | 1.12 / 0.76 | 49,648 / 98,736 | 53,248 |
| E64m | 64 | 24-48-64-96 | 3.94 M | 103 k | 2.08 / 1.14 | 2.09 / 1.18 | 2.53 / 1.62 | 99,232 / 197,536 | 123,712 |
| E64l | 64 | 32-64-128-128 | 10.83 M | 217 k | 4.08 / 2.18 | 4.09 / 2.24 | 4.84 / 3.22 | 99,664 / 197,968 | 248,688 |
| E48m | 48 | 24-48-64-96 | 2.22 M | 75 k | 1.38 / 0.66 | 1.39 / 0.68 | 1.59 / 0.94 | 56,224 / 111,520 | 95,344 |

The 16-bit head costs 0.01-0.06 ms (Vela) over all-int8.

## Stock MediaPipe iris model (one data point only, not a candidate)

- Source: https://storage.googleapis.com/mediapipe-assets/iris_landmark.tflite. This is MediaPipe's asset bucket, the
  file the MediaPipe build downloads. Licence: Apache-2.0, as the MediaPipe repository.
- Local copy: `build_models/iris/dl/iris_landmark.tflite`, 2,640,568 B, sha256
  `d1744d2a09c25f501d39eba4faff47e53ecca8852c5ce19bce8eeac39357521f`.
- Graph: float32, input 1x64x64x3, outputs 213 (71 eye-contour and brow points) and 15 (5 iris points). 169 ops: 55
  CONV_2D, 26 DEPTHWISE_CONV_2D, 53 PRELU, 26 ADD, 6 MAX_POOL_2D, 2 RESHAPE, 1 PAD. 651 k parameters, 53.7 M MACs.
- PReLU rewritten as for the shipped mesh (26 dwmax, 27 minmax), then quantised int8 with 16-bit heads:
  - Vela flash 18.27 ms; Vela SRAM 12.62 ms.
  - Arena 197,312 B; Vela file 776,144 B; flash weight reads 671 KB per run.
  - Two eyes from flash: about 44 ms on the board (estimate, at the mesh students' board/Vela ratio of 1.21). That is too
    much next to R192's 34 ms.
- Himax's iris model in their tflm_fd_fm example (`build_models_probe/himax_fd_fm_download/2_il_0x32A000.tflite`, 788,688 B,
  sha256 `cc358a51e3dd14a3e6523c531a06023cde574d1da289d59f28b9fc76a2172901`, already compiled by Vela) is the same size,
  so it is very likely the same network.

## Board probe (L0 probe with the eye candidates)

The probe times the six int8 and i8h16 candidates of E64s, E64m and E64l, in three parts each, in the placements flash,
sram and allsram, as the probe did for the R192 students.

The image is built from a pristine export of the commit (`git archive HEAD`) against a private copy of the SDK, so the
uncommitted firmware work in the worktree and the shared SDK object folder stay out of it:

    DPV_SDK_DIR=<sdk copy> DPV_L0_CAND=1 DPV_OUT_TAG=_l0eye \
      DPV_L0_CAND_HDR=build_models/eye/dpv_l0_cand_eye.h DPV_L0_CAND_PLAN=build_models/eye/flash_plan_eye.json \
      bash <export>/firmware/we2/tools/build.sh

Build notes:

- The SDK copy has no `.git` folder, so build.sh compares a file listing. It then reports that the image tool's own files
  in the copy got new timestamps, and exits 1 after the image is written. Sizes do not change.
- The parts go at 0x600000-0x79FFFF (`flash_plan_eye.json`, 64 KiB aligned). Nothing is written below 0x600000.

## Board sizing (on-device, from dashpal-impl's probe run, build_orch/hw/grove_l0eye.log)

Per eye, int8, median of 20 runs:

| candidate | weights in SRAM | weights in flash |
|---|---:|---:|
| E64s | 1.00 ms | 2.32 ms |
| E64m | 2.98 ms | 6.37 ms |
| E64l | 6.65 ms | 13.0 ms |

The board runs about 2.6 times the Vela estimate on these small graphs. int8 with a 16-bit head costs the same as all-int8.

## First distillation (E64m, E64s; 60 epochs each)

Data (`build_data.py`):

- Training: 68,480 crops from the train_fit subjects of MPIIFaceGaze (8), Columbia (54), LBW (14) and SJTUgaze (8). That is
  8,560 rows, 2 eyes each, 4 jittered crops per eye.
- Validation: the validation subjects of the same sets, from the shipped device-path cache: 1,308 rows, 2,616 eyes.
- Labels: the float FaceLandmarker on the dataset image.
- Validation face sizes (median outer-corner IOD at protocol scale): Columbia 27.6 px, SJTUgaze 38.5 px, LBW 91.3 px,
  MPIIFaceGaze 122.3 px.

All errors are in true eye widths against the labels, on host LiteRT. "Placed by" says where the crop centre comes from:

- shipped 256: the shipped model's device-path landmarks;
- R192 jitter: the label corners plus the jitter model;
- labels: the label corners, no jitter.

| model | placed by | iris centre median / p95 | iris edge | upper lid | lower lid | corners |
|---|---|---|---|---|---|---|
| **shipped 256, device path (to beat)** | - | **0.0436** / 0.140 | 0.0452 / 0.139 | 0.0405 / 0.132 | 0.0426 / 0.135 | 0.0446 / 0.145 |
| E64m float | shipped 256 | 0.0331 / 0.110 | 0.0354 / 0.113 | 0.0359 / 0.109 | 0.0350 / 0.104 | 0.0402 / 0.116 |
| E64m a16w8 | shipped 256 | **0.0334** / 0.110 | 0.0356 / 0.112 | 0.0360 / 0.109 | 0.0350 / 0.105 | 0.0404 / 0.116 |
| E64m a16w8 | R192 jitter | 0.0365 / 0.111 | 0.0384 / 0.113 | 0.0373 / 0.110 | 0.0366 / 0.106 | 0.0417 / 0.117 |
| E64m a16w8 | labels | 0.0322 / 0.102 | 0.0347 / 0.103 | 0.0338 / 0.097 | 0.0330 / 0.090 | 0.0372 / 0.098 |
| E64m int8 + 16-bit head, min/max | shipped 256 | 0.0518 / 0.134 | 0.0596 / 0.145 | 0.0668 / 0.153 | 0.0584 / 0.147 | 0.0767 / 0.173 |
| E64m int8 + 16-bit head, pctl 99.99 | shipped 256 | 0.0479 / 0.127 | 0.0515 / 0.131 | 0.0500 / 0.130 | 0.0477 / 0.122 | 0.0552 / 0.141 |
| E64s float | shipped 256 | 0.0376 / 0.118 | 0.0392 / 0.121 | 0.0383 / 0.114 | 0.0388 / 0.110 | 0.0423 / 0.117 |
| E64s a16w8 | shipped 256 | 0.0380 / 0.116 | 0.0393 / 0.122 | 0.0387 / 0.115 | 0.0391 / 0.109 | 0.0426 / 0.117 |
| E64s a16w8 | R192 jitter | 0.0411 / 0.119 | 0.0428 / 0.124 | 0.0417 / 0.119 | 0.0428 / 0.113 | 0.0461 / 0.123 |
| E64s int8 + 16-bit head, pctl 99.99 | shipped 256 | 0.0399 / 0.120 | 0.0428 / 0.126 | 0.0405 / 0.118 | 0.0415 / 0.114 | 0.0443 / 0.120 |

Iris-centre median per set (shipped 256 against E64m a16w8 placed by shipped 256):

| set | shipped 256 | E64m a16w8 |
|---|---:|---:|
| Columbia | 0.070 | 0.029 |
| SJTUgaze | 0.078 | 0.047 |
| LBW | 0.040 | 0.036 |
| MPIIFaceGaze | 0.023 | 0.026 |

- The student gains most on small faces. It is slightly worse on the large MPIIFaceGaze faces, which are above the
  product's IOD range.
- a16w8 loses almost nothing against float. Post-training int8 activations lose 0.015-0.025 eye widths on E64m and about
  0.002 on E64s.
- Open/closed agreement with the labels (EAR < 0.2; 303 of 2,616 label eyes are below 0.2, mostly narrow or downward eyes,
  not real closures):

  | model | agreement | eyes predicted closed |
  |---|---:|---:|
  | shipped 256 | 0.932 | 466 |
  | E64m a16w8 | 0.932 | 408 |
  | E64s a16w8 | 0.933 | 409 |

- Vela, weights in SRAM:

  | model | time | arena |
  |---|---:|---:|
  | E64m a16w8 | 1.62 ms | 196,608 B |
  | E64m int8 | 1.18 ms | 98,304 B |
  | E64s a16w8 | 0.76 ms | 98,304 B |
  | E64s int8 | 0.54 ms | 49,152 B |

  Board estimate for E64m a16w8: about 4.2 ms per eye (the on-device int8 time scaled by the Vela ratio).
- Second probe for the trained models: `build_models/eye/probe2/flash_plan_eye.json` (0x600000-0x6BFFFF) and image
  `output_l0eye2`, built as above with `DPV_OUT_TAG=_l0eye2`.

Not yet done:

- R192's own device-path eye positions. The jitter model stands in for them.
- Gaze4HRI eye-state truth.
- The end-to-end F4 gate.
