#!/usr/bin/env python3
"""Proof that the PyTorch twin equals TFLite (track T9), on T1's validation crops (calibration people).

  1. float twin (float32 on CPU and on the GPU with TF32 off, float64 on CPU) against TFLite float of the same graph
     (T1's rewrite + CLE): max |difference| of the 478 x 3 landmarks (px at 256) and of the presence logit; tolerance 1e-4;
  2. float twin against the original MediaPipe model (TFLite float), for information (CLE rounding, T1: 1.7e-4 px);
  3. fake-quant twin at its starting point against TFLite running the int8 PTQ model it was initialised from: TFLite's
     integer kernels round inside ADD and requantisation, so this is close, not exact.

    check_twin.py --out build_models/qat/check_twin.json        (PyTorch interpreter, see env.sh)
Needs the TFLite reference outputs written by spec.py ref (ref_val_float_cle.npz, ref_val_float_orig.npz, ref_val_ptq.npz).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import twin as TW  # noqa: E402

ROOT = HERE.parents[2]
QB = ROOT / "build_models" / "qat"
TOL = 1e-4


def run(model, X: np.ndarray, device: str, dtype=torch.float32, bs: int = 16) -> tuple[np.ndarray, np.ndarray]:
    lm, pr = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.tensor(X[i:i + bs], device=device).to(dtype) / 255.0
            l, p = TW.output_split(model(x))
            lm.append(l.double().cpu().numpy())
            pr.append(p.double().cpu().numpy())
    return np.concatenate(lm), np.concatenate(pr)


def diff(a, b) -> dict:
    return {"landmarks_max_abs_px": float(np.abs(a[0] - b["lm"]).max()), "presence_max_abs": float(np.abs(a[1] - b["presence"]).max())}


def fid(lm, ref) -> dict:
    d = np.linalg.norm(lm[..., :2] - ref[..., :2], axis=-1)
    eye = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173,
           263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398] + list(range(468, 478))
    return {"all478_mean_px": float(d.mean()), "eye_iris_mean_px": float(d[:, eye].mean()), "max_px": float(d.max())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=QB / "check_twin.json")
    ap.add_argument("--spec", default=str(QB / "spec"))
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    X = np.load(QB / "data" / "val.npz")["mesh_u8"]
    ref_cle = np.load(QB / "ref_val_float_cle.npz")
    ref_orig = np.load(QB / "ref_val_float_orig.npz")
    ref_ptq = np.load(QB / "ref_val_ptq.npz")
    res = {"n": int(len(X)), "tolerance": TOL}
    m = TW.Twin(a.spec, fake_quant=False).eval()
    r32 = run(m, X, "cpu")
    res["float32_cpu_vs_tflite_float"] = diff(r32, ref_cle)
    m64 = TW.Twin(a.spec, fake_quant=False).double().eval()
    r64 = run(m64, X, "cpu", torch.float64)
    res["float64_cpu_vs_tflite_float"] = diff(r64, ref_cle)
    if torch.cuda.is_available():
        mg = TW.Twin(a.spec, fake_quant=False).cuda().eval()
        rg = run(mg, X, "cuda")
        res["float32_gpu_vs_tflite_float"] = diff(rg, ref_cle)
        res["float32_gpu_vs_float64_cpu"] = {"landmarks_max_abs_px": float(np.abs(rg[0] - r64[0]).max()), "presence_max_abs": float(np.abs(rg[1] - r64[1]).max())}
        del mg
    res["tflite_float32_vs_float64_twin"] = res["float64_cpu_vs_tflite_float"]
    res["float32_cpu_vs_original_mediapipe"] = diff(r32, ref_orig)
    for k in ("float32_cpu_vs_tflite_float", "float64_cpu_vs_tflite_float") + (("float32_gpu_vs_tflite_float",) if torch.cuda.is_available() else ()):
        res[k]["pass"] = bool(res[k]["landmarks_max_abs_px"] <= TOL and res[k]["presence_max_abs"] <= TOL)
    # fake-quant twin at the PTQ starting point vs TFLite int8 PTQ
    mq = TW.Twin(a.spec, fake_quant=True, init="ptq").eval()
    rq = run(mq, X, "cpu")
    res["fakequant_init_vs_tflite_ptq"] = {**diff(rq, ref_ptq), "fq_vs_float": fid(rq[0], ref_orig["lm"]), "tflite_ptq_vs_float": fid(ref_ptq["lm"], ref_orig["lm"]),
                                           "fq_vs_tflite_ptq": fid(rq[0], ref_ptq["lm"])}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
