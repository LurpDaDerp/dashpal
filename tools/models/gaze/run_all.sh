#!/usr/bin/env bash
# Rebuilds the WE2 gaze model end to end (track T2). Long steps: gz_extract.py score (about 10 min) and each gz_scorecard.py predict
# (6 min for the ONNX float model, about 35 min for a quantised pair on 14 worker processes). Run detached:
#   nohup bash tools/models/gaze/run_all.sh > build_models/gaze/jobs/run_all.log 2>&1; echo $? > build_models/gaze/jobs/run_all.rc
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
B=$GZ_BUILD
$MEMCAP $PY_TF gz_extract.py diff                    # gaze-deploy's 2,000 diff rows
$MEMCAP $PY_TF gz_extract.py calib                   # 6,000 calibration frames (day and night, sets the diff rows do not use)
$MEMCAP $PY_TF gz_extract.py score                   # every open/tune row of the gaze sets, for the deviation scorecard
$MEMCAP $PY_TF gz_extract.py stress                  # held-out 100-Driver Cam1-4 day/night rows and the extreme-pose sweep (fidelity, not a gate)
$PY_TF gz_check_rows.py                              # the diff rows reproduce gaze-deploy's dynamic-int8 numbers
$PY_TORCH gz_torch_ref.py export                     # weights of runs/train/control_s0/model.pt
$PY_TORCH gz_torch_ref.py ref --features $B/rows/diff2000.npz --out $B/ref/diff2000_torch.npz
$PY_TF gz_graphs.py                                  # float graphs A and B
$PY_TF gz_float_check.py                             # float rewrite vs ONNX (<= 1e-5)
mkdir -p results/graphs && cp $B/graphs/gaze_*_control_s0_f32.tflite results/graphs/
$MEMCAP $PY_TF gz_quant.py --mode tfc8 --tag ptq_tfc8        # all int8 (reference point; fails)
$MEMCAP $PY_TF gz_quant.py --mode tfc8 --tag ptq_tfc8_t99 --calib-trim 0.99   # all int8, trimmed calibration (fails)
$MEMCAP $PY_TF gz_quant.py --mode tfc16 --tag ptq_tfc16      # 16x8 everywhere (attention and GELU would run on the CPU)
$PY_TF gz_mixed.py --island gelu --tag mix_gelu              # GELU int8 on the NPU, attention int16 on the CPU (untrimmed calibration)
$PY_TF gz_mixed.py --island attn,gelu --tag mix_attn_gelu    # everything on the NPU (fails gate 1)
$MEMCAP $PY_TF gz_quant.py --mode tfc16 --tag p16_t99 --calib-trim 0.99   # calibration without the 1 % most extreme frames
$MEMCAP $PY_TF gz_quant.py --mode tfc16 --tag p16_t95 --calib-trim 0.95
$PY_TF gz_mixed.py --src-tag p16_t99 --island gelu --tag mg_t99         # first shipped choice (inputs clip at |feature| 2.83)
$PY_TF gz_mixed.py --src-tag p16_t95 --island gelu --tag mg_t95
$PY_TF gz_mixed.py --src-tag p16_t99 --island attn,gelu --tag mag_t99   # everything on the NPU, trimmed calibration (fails gate 1)
$MEMCAP $PY_TF gz_quant.py --mode tfc16 --tag p16_r8v3 --calib-trim 0.99 --range-rule r8v3   # trimmed calibration + range rule (review fix)
$PY_TF gz_mixed.py --src-tag p16_r8v3 --island gelu --tag mg_r8v3       # CHOSEN
# also tried (no gain): hi + lo split int8 weights, gz_quant.py --mode tfc16 --split embed,cond[,q,k,v,out,lin1,lin2,head] --tag p16_s_ec / p16_s_all, then gz_mixed.py --src-tag p16_s_ec --island gelu --tag mg_s_ec (needs gz_graphs.py --split ... --tag splitall for the float check)
for t in ptq_tfc8 ptq_tfc8_t99 ptq_tfc16 mix_gelu mix_attn_gelu mg_t99 mg_t95 mag_t99 mg_r8v3; do
  $PY_TF gz_diff.py --tag $t --a $B/quant/gaze_A_$t.tflite --b $B/quant/gaze_B_$t.tflite
done
for t in mg_t99 mg_r8v3; do
  $PY_TF gz_stress.py --tag $t --a $B/quant/gaze_A_$t.tflite --b $B/quant/gaze_B_$t.tflite
done
$MEMCAP $PY_TF gz_scorecard.py predict --tag float --onnx
$MEMCAP $PY_TF gz_scorecard.py card --tag float                # calibration rows left out (gate 2)
$MEMCAP $PY_TF gz_scorecard.py card --tag float --all-rows     # every row, for the check against gaze-deploy's card
$PY_TF gz_scorecard.py check-float
for t in mix_gelu mix_attn_gelu mg_t99 mg_r8v3; do
  $MEMCAP $PY_TF gz_scorecard.py predict --tag $t --a $B/quant/gaze_A_$t.tflite --b $B/quant/gaze_B_$t.tflite --workers 14
  $MEMCAP $PY_TF gz_scorecard.py card --tag $t
  $PY_TF gz_scorecard.py compare --tag $t
done
$PY_TF gz_manifest.py --tag mg_r8v3                # firmware/we2/models: tflite, Vela tflite, golden vectors, gaze_manifest.json
/home/lurpd/dev/dashpal/.venv/bin/python -B ../../we2/gen_models_info.py   # WE2 app header with the new model hashes and sizes
