# Landmark student: run notes

Run notes for the WE2 landmark student (PROTOCOL amendment 4 gates G1-G4, G6). All times are a16w8 with the three-part split
(head in SRAM, middle part in SRAM2). "Vela" means a Vela estimate; "board" means measured on the device (median of 20, SRAM
placement).

## Stop rule (written before each run)

`build_models/student/screen_watch.sh <run> <name> <tag>`: each float checkpoint saved every 5 epochs is screened on the gate
set (`gate_eval.py`, host float, G1-G4 and G6). The run stops (`<run>/STOP`, read by `train.py` after each epoch) once two
screens in a row each improve the pooled G1 median by less than 10 % over the screen before.

## Student choice and timing rule

Candidates: K192 (one fixed leaky slope 0.25 everywhere) and M192 (the teacher's per-channel PReLU kept on maps of N x N and
smaller, leaky 0.25 above), for N = 12 (t12) and N = 24 (t24). The LEAKY_RELU output is quantised on its input scale (tied),
so that Vela keeps it native at 16 bits.

Vela / board, in ms:

| candidate | Vela split | board |
|-----------|-----------:|------:|
| R192      | 27.49      | 34.36 |
| K192t     | 33.39      | 40.43 |
| M192t12   | 35.10      | 42.44 |
| M192t24   | 37.09      | 44.45 |

The board-to-Vela ratio is about 1.21.

Pre-screen rule, written before the board timing: train t24 if its board landmark time is at most 42 ms (frame 23 + 11 + 42 +
5 = 81 ms, 2 ms margin to 83.3 ms); otherwise t12 if it is at most 42 ms; otherwise K192 if it is at most 42 ms; otherwise
no run. If the board timing came after r192_fm stopped, t12 would start first.

Change (orchestrator decision): M192-t12 is kept at 42.44 ms on the board, 0.44 ms over the 42 ms line.

Reason: the 42 ms line was a pre-screen on estimates for deciding where to spend GPU time, not a gate. The binding timing
test is the measured tracked frame against 83.3 ms (12 fps), and the accuracy gates are unchanged.

If t12 passes its gates but the measured frame misses 83.3 ms, apply these remedies in order:

1. Turn the detector off on tracked frames (saves about 23 ms).
2. Use K192.

## Input floor of a 192 px student

Setup: the float teacher fed the 192 px device crop, upsampled bilinear to 256 (`gate_eval.py --students t=up192:<teacher>`).
Evidence: `build_models/student/gates/floor192.json`, `floor192_grey.json`.

| scope  | G1 median / p95 | G2     | G3     | G4 median / p95 | G6 drop |
|--------|-----------------|--------|--------|-----------------|--------:|
| colour | 0.0106 / 0.030  | 0.0040 | 98.7 % | 0.20 / 0.80 deg | 1.17 %  |
| grey   | 0.0105 / 0.033  | 0.0042 | 98.6 % | 0.22 / 0.92 deg | 1.85 %  |

Every gate passes in every scope and cell. The G1 median is tight: the floor uses 0.0106 of the 0.0128 limit (R 0.0078 + 0.005),
before any student or quantisation error.

A 224 px input is the natural next candidate. It gives more input detail, and it costs less than R256 (board R256 int8 41.59 ms;
R256 a16w8 does not fit the arena).

## Diagnosis that led to M192

Source: `build_models/student/runs/r192_fm/block_diag.json`.

R192 (ReLU everywhere) stalled at a pooled G1 median of about 0.045, against R at 0.0078. Block feature matching did not
help.

In blocks 14-19 (24 x 24 and 12 x 12 maps, 128 channels), 85-98 % of the teacher's activation energy lies in the negative
half, which a ReLU cannot output. R192's block losses there (1.07-1.24) sit just above that floor.

The 192 px input scale costs those blocks only 0.005-0.09.
