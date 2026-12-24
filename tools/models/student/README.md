# Face mesh model (vision board)

The vision board finds 478 face landmarks with R192, a smaller copy of the MediaPipe FaceLandmarker model that takes a 192 px
picture of the face. These tools train R192 to match the original model, export it for the board, and score it. The eye model
([`../eye/README.md`](../eye/README.md)) then replaces the eyelid and iris points.

| Path | Contents |
|---|---|
| `sources.py` | Pictures for training and scoring, by dataset and subject |
| `frontend.py` | The board's face detector and face crop, on a PC |
| `build_cache.py` | Writes the training crops and the original model's answers |
| `graph.py` | The network in PyTorch |
| `train.py` | Trains a student |
| `export.py` | Quantises a student, compiles it with Vela, and splits it into three parts |
| `gates.py`, `gate_eval.py` | The accuracy limits, and the program that checks them |
| `l192.py` | Sizes of variants with leaky activations |

The board uses the three `R192_a16w8_*_vela.tflite` files in `build_models/f4/flash/`. The firmware code is
`firmware/we2/app/dashpal_vision/dpv_f4.h`. Each script's docstring has its command line.

The accuracy limits G1 to G4 and G6 are in section 13.2 of
[`docs/gaze_eval/PROTOCOL.md`](../../../docs/gaze_eval/PROTOCOL.md). G1 is the iris centre, G2 the eyelid gap, G3 open or closed
eyes, G4 the head angle, and G6 the share of lost faces.

## Candidates

| Name | Activations |
|---|---|
| R192 | ReLU in every layer |
| K192 | One leaky slope, 0.25, in every layer |
| M192, t12 | The original model's PReLU on maps of 12 x 12 and smaller, leaky 0.25 above |
| M192, t24 | The same, on maps of 24 x 24 and smaller |

Time for one face in a16w8 form, split into three parts with the weights in SRAM. The board times are measured, median of 20 runs:

| Candidate | Vela estimate (ms) | Board (ms) |
|---|---:|---:|
| R192 | 27.49 | 34.36 |
| K192 | 33.39 | 40.43 |
| M192, t12 | 35.10 | 42.44 |
| M192, t24 | 37.09 | 44.45 |

The board takes about 1.21 times the Vela estimate.

## Limit of a 192 px input

This test gives the original model the 192 px crop, enlarged to 256 px. It shows the error that the smaller input causes before
any error of a student:

| Pictures | G1 median / 95th percentile | G2 | G3 | G4 median / 95th percentile | G6 |
|---|---|---|---|---|---:|
| Color | 0.0106 / 0.030 | 0.0040 | 98.7% | 0.20 / 0.80 degrees | 1.17% |
| Gray | 0.0105 / 0.033 | 0.0042 | 98.6% | 0.22 / 0.92 degrees | 1.85% |

Every limit is met. G1 is the tightest: the input size alone uses 0.0106 of the 0.0128 allowed.

## Limit of ReLU

R192 reaches a median G1 of about 0.045, against 0.0078 for the 256 px model. The main cause is the activation. In blocks 14 to
19, 85-98% of the original model's activation energy is negative, and a ReLU can't output negative values. The input size adds only
0.005-0.09 to the loss in those blocks. K192 and M192 keep negative values, but take 6 to 10 ms longer on the board.

The dashcam runs R192 and takes the iris and eyelid points from the eye model.
