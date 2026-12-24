#!/usr/bin/env python3
"""Held-out evaluation of the QAT landmark candidate against T1's gates (track T9). Runs with .venv-models.

  1. T1's eval_landmarks on T1's held-out crops (LBW subjects 21-28, 100-Driver P071-P100; never used for training,
     calibration or model selection): all 478, eye + iris mean <= 0.8 px at 256 px, iris-in-eye p95 <= 2.7 %, day and
     night separately, EAR, presence flips, and T1's indicative downstream gaze gain check; the shipped a16w8 model is
     scored in the same run;
  2. Vela 5.2 (Himax settings) for time and arena.

    eval_qat.py --cand build_models/qat/runs/qat8_a/qat8.tflite --out build_models/qat/eval_qat8_a.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402
import eval_landmarks as E  # noqa: E402
import vela_run as V  # noqa: E402

QB = C.ROOT / "build_models" / "qat"
A16W8 = C.OUT / "face_landmarks_v2_dp_a16w8.tflite"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-a16w8", action="store_true")
    a = ap.parse_args()
    models = [a.cand] + ([] if a.no_a16w8 else [A16W8])
    res = E.evaluate(models, C.WORK / "data" / "crops_heldout.npz")
    s = V.vela(a.cand, a.cand.stem, outroot=QB / "vela")
    res["vela_candidate"] = {k: s.get(k) for k in ("rc", "time_ms", "cycles_total", "sram_kib", "flash_kib", "npu_ops", "cpu_ops",
                                                   "cpu_op_list", "ethosu_custom_ops", "cycles_by_op", "compiled_tflite", "command")}
    print("vela", res["vela_candidate"]["time_ms"], "ms", res["vela_candidate"]["sram_kib"], "KiB", "cpu ops", res["vela_candidate"]["cpu_ops"], flush=True)
    C.write_json(a.out, res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
