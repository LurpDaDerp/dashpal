# Eye model (vision board)

The eye model finds the eyelids and the iris on a small gray picture of each eye. It runs after the 192 px face mesh
([`../student/README.md`](../student/README.md)), and its points replace the mesh's own eye points. The vision board runs the
E64m network in 16-bit form (a16w8).

| Path | Contents |
|---|---|
| `size_eye.py` | Builds the candidate networks with random weights and estimates their time and size |
| `build_data.py` | Cuts the training and validation eye crops |
| `train_eye.py` | Trains a network, then quantises and scores it |
| `quant_eye.py` | Compares ways to quantise a trained network |
| `iris_fit.py`, `iris_prec.py` | Fit the iris edge on high-resolution pictures, and use the fit to check the training labels |
| `results/` | Results of the iris checks |

The model that the board uses is `build_models/f4/flash/E64m_a16w8_vela.tflite`. The firmware code is
`firmware/we2/app/dashpal_vision/dpv_f4.h`.

## Train the model

Run the commands from the repository root:

1. Cut the crops:

   ```bash
   .venv-models/bin/python -B tools/models/eye/build_data.py train --out build_models/eye/data/train.npz
   .venv-models/bin/python -B tools/models/eye/build_data.py val --out build_models/eye/data/val.npz
   ```

2. Train and score the network. The docstring of `train_eye.py` has the full command with the GPU settings.

   ```bash
   .venv-models/bin/python -B tools/models/eye/train_eye.py --name E64m --epochs 60 --out <folder>
   ```

3. Compare the quantised forms:

   ```bash
   .venv-models/bin/python -B tools/models/eye/quant_eye.py --name E64m
   ```

## Candidates

Each network takes a gray crop and gives 42 numbers: x and y of 16 eyelid points and 5 iris points. The networks use only
CONV_2D, DEPTHWISE_CONV_2D, ADD with RELU, and RESHAPE, so the NPU runs every operator. Weights are 8-bit. The precisions are:

- **int8**: 8-bit throughout.
- **i8h16**: 8-bit, with a 16-bit output layer.
- **a16w8**: 16-bit activations throughout.

The times in this table are Vela estimates, with the weights in flash and in SRAM. `size_eye.py` writes them.

| candidate | input | channels | MACs | params | int8 Vela flash / SRAM (ms) | i8h16 Vela flash / SRAM (ms) | a16w8 Vela flash / SRAM (ms) | arena int8 / a16w8 (B) | Vela file int8 (B) |
|---|---|---|---:|---:|---|---|---|---|---:|
| E64s | 64 | 16-24-32-48 | 1.15 M | 41 k | 0.92 / 0.52 | 0.93 / 0.54 | 1.12 / 0.76 | 49,648 / 98,736 | 53,248 |
| E64m | 64 | 24-48-64-96 | 3.94 M | 103 k | 2.08 / 1.14 | 2.09 / 1.18 | 2.53 / 1.62 | 99,232 / 197,536 | 123,712 |
| E64l | 64 | 32-64-128-128 | 10.83 M | 217 k | 4.08 / 2.18 | 4.09 / 2.24 | 4.84 / 3.22 | 99,664 / 197,968 | 248,688 |
| E48m | 48 | 24-48-64-96 | 2.22 M | 75 k | 1.38 / 0.66 | 1.39 / 0.68 | 1.59 / 0.94 | 56,224 / 111,520 | 95,344 |

### Time on the board

Measured on the vision board, per eye, int8, median of 20 runs:

| candidate | weights in SRAM | weights in flash |
|---|---:|---:|
| E64s | 1.00 ms | 2.32 ms |
| E64m | 2.98 ms | 6.37 ms |
| E64l | 6.65 ms | 13.0 ms |

The board takes about 2.6 times the Vela estimate on these small networks. E64m in a16w8 form is estimated at 4.2 ms per eye with
the weights in SRAM.

## Accuracy

The training set has 68,480 crops from MPIIFaceGaze (8 subjects), Columbia (54), LBW (14), and SJTUgaze (8). The validation set has
2,616 eyes from other subjects of the same datasets. The labels come from the MediaPipe FaceLandmarker on the original pictures.

Errors are in eye widths against the labels, as median / 95th percentile, computed on a PC. "Placed by" is the source of the crop
position: the 256 px full-face model, the labels with the error of the 192 px mesh added (R192 jitter), or the labels alone.

| model | placed by | iris centre median / p95 | iris edge | upper lid | lower lid | corners |
|---|---|---|---|---|---|---|
| full-face model (256 px) | - | 0.0436 / 0.140 | 0.0452 / 0.139 | 0.0405 / 0.132 | 0.0426 / 0.135 | 0.0446 / 0.145 |
| E64m float | full-face model | 0.0331 / 0.110 | 0.0354 / 0.113 | 0.0359 / 0.109 | 0.0350 / 0.104 | 0.0402 / 0.116 |
| E64m a16w8 | full-face model | 0.0334 / 0.110 | 0.0356 / 0.112 | 0.0360 / 0.109 | 0.0350 / 0.105 | 0.0404 / 0.116 |
| E64m a16w8 | R192 jitter | 0.0365 / 0.111 | 0.0384 / 0.113 | 0.0373 / 0.110 | 0.0366 / 0.106 | 0.0417 / 0.117 |
| E64m a16w8 | labels | 0.0322 / 0.102 | 0.0347 / 0.103 | 0.0338 / 0.097 | 0.0330 / 0.090 | 0.0372 / 0.098 |
| E64m int8 + 16-bit head, min/max | full-face model | 0.0518 / 0.134 | 0.0596 / 0.145 | 0.0668 / 0.153 | 0.0584 / 0.147 | 0.0767 / 0.173 |
| E64m int8 + 16-bit head, pctl 99.99 | full-face model | 0.0479 / 0.127 | 0.0515 / 0.131 | 0.0500 / 0.130 | 0.0477 / 0.122 | 0.0552 / 0.141 |
| E64s float | full-face model | 0.0376 / 0.118 | 0.0392 / 0.121 | 0.0383 / 0.114 | 0.0388 / 0.110 | 0.0423 / 0.117 |
| E64s a16w8 | full-face model | 0.0380 / 0.116 | 0.0393 / 0.122 | 0.0387 / 0.115 | 0.0391 / 0.109 | 0.0426 / 0.117 |
| E64s a16w8 | R192 jitter | 0.0411 / 0.119 | 0.0428 / 0.124 | 0.0417 / 0.119 | 0.0428 / 0.113 | 0.0461 / 0.123 |
| E64s int8 + 16-bit head, pctl 99.99 | full-face model | 0.0399 / 0.120 | 0.0428 / 0.126 | 0.0405 / 0.118 | 0.0415 / 0.114 | 0.0443 / 0.120 |

Median iris-centre error by dataset:

| set | full-face model | E64m a16w8 |
|---|---:|---:|
| Columbia | 0.070 | 0.029 |
| SJTUgaze | 0.078 | 0.047 |
| LBW | 0.040 | 0.036 |
| MPIIFaceGaze | 0.023 | 0.026 |

- E64m gains most on small faces. On the large MPIIFaceGaze faces it is slightly worse than the full-face model.
- a16w8 is almost as accurate as the float network. With 8-bit activations, E64m loses 0.015-0.025 eye widths.
- E64m agrees with the labels on open or closed for 93.2% of the eyes, the same as the full-face model. Most of the "closed" eyes
  in this set are narrow or look down, so this isn't a test of real eye closure.

Vela estimates for the trained networks, with the weights in SRAM:

| model | time | arena |
|---|---:|---:|
| E64m a16w8 | 1.62 ms | 196,608 B |
| E64m int8 | 1.18 ms | 98,304 B |
| E64s a16w8 | 0.76 ms | 98,304 B |
| E64s int8 | 0.54 ms | 49,152 B |

## MediaPipe iris model

The stock iris model was measured as a reference. It isn't in the dashcam.

- Source: <https://storage.googleapis.com/mediapipe-assets/iris_landmark.tflite>, Apache-2.0, 2,640,568 bytes, SHA-256
  `d1744d2a09c25f501d39eba4faff47e53ecca8852c5ce19bce8eeac39357521f`.
- Size: 651,000 parameters and 53.7 million multiply-accumulates, for a 64 x 64 color input.
- Vela estimate in 8-bit form with 16-bit outputs: 18.27 ms per eye from flash, 12.62 ms from SRAM, with a 197,312-byte arena.

Two eyes from flash would take about 44 ms on the board (estimate). The whole 192 px face mesh takes 34 ms.
