#!/usr/bin/env python3
"""int8 detector against the shipped int16 detector (track T9). Runs with .venv-models.

Builds the all-NPU int8 BlazeFace variant with T1's own recipe and clean calibration (tools/models/detector.py
'clean': calibration people only, GPTQ weights, pctl 99.99 ranges, classifier head at MediaPipe's +-100 logits), but
with int8 activations in the body and 16x8 heads (int16 outputs), and scores it on T1's held-out detector inputs with
detector.compare. The repo's older int8 detector (float heads on the CPU; note G's 11.4 ms) is scored too. The variant
is fixed before scoring (T1's settings); nothing is chosen on the held-out frames.

    det_int8.py --out build_models/qat/det_int8.json
Writes build_models/qat/fdc_q_int8_h16_pctl99.99_gptq_cls100.tflite and runs Vela on it.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402
import detector as D  # noqa: E402
import quant as Q  # noqa: E402
import vela_run as V  # noqa: E402

QB = C.ROOT / "build_models" / "qat"
INT8_DET = QB / "fdc_q_int8_h16_pctl99.99_gptq_cls100.tflite"
OLD_INT8 = C.ROOT / "firmware" / "xiao_esp32s3_sense" / "models" / "face_detector_int8.tflite"
SHIPPED = C.OUT / "face_detector_dp_a16w8.tflite"


def build() -> Path:
    fp = C.WORK / "fd_f32o.tflite"
    st, hess = pickle.loads((C.WORK / "cache_fdo_clean.pkl").read_bytes())
    Q.quantize(fp, INT8_DET, st, mode="pctl:99.99", int16_ops=set(), head_ops=Q.head_ops_of(fp), input_range=(-128 / 127.5, 127 / 127.5),
               hess=hess, range_overrides=D.CLS100)
    return INT8_DET


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=QB / "det_int8.json")
    a = ap.parse_args()
    build()
    H = np.load(C.WORK / "data" / "crops_heldout.npz")["det_u8"]
    ref = D.run_det(C.WORK / "fd_src.tflite", H)
    res = {"heldout_frames": int(len(H))}
    for key, p in (("int16_shipped", SHIPPED), ("int8_h16_clean", INT8_DET), ("int8_old_repo_float_heads", OLD_INT8)):
        r = D.compare(ref, D.run_det(p, H))
        res[key] = {"file": str(p), "sha256": C.sha256(p), **{k: v for k, v in r.items() if k != "mismatches"}, "mismatches": r["mismatches"]}
        print(key, r["n_mismatch"], round(r["roi_change_pct_face_max"], 2), round(r["roi_change_pct_face_p95"], 2), round(r["roi_change_pct_face_mean"], 2), flush=True)
    for key, p in (("int8_h16_clean", INT8_DET), ("int8_old_repo_float_heads", OLD_INT8), ("int16_shipped", SHIPPED)):
        s = V.vela(p, "det_" + key, outroot=QB / "vela")
        res[key]["vela"] = {k: s.get(k) for k in ("rc", "time_ms", "sram_kib", "flash_kib", "cpu_ops", "cpu_op_list", "ethosu_custom_ops")}
        print(key, res[key]["vela"], flush=True)
    C.write_json(a.out, res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
