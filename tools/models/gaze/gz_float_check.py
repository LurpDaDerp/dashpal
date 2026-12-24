"""Float rewrite check: the two float TFLite graphs plus the C-side steps (cside.py) against gaze-deploy's control_s0.onnx (and the
PyTorch parts) on the 2,000 diff rows. Pass: max |g_tflite - g_onnx| <= 1e-5 per component.

Usage: $PY_TF tools/models/gaze/gz_float_check.py [--a A.tflite --b B.tflite] [--out results/float_check.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import onnxruntime as ort

import pipeline
from paths import BUILD, GD_ONNX, RESULTS, out_path

TOL = 1e-5


def onnx_g(x):
    s = ort.InferenceSession(str(GD_ONNX), providers=["CPUExecutionProvider"])
    i, o = s.get_inputs()[0].name, s.get_outputs()[0].name
    return np.concatenate([s.run([o], {i: x[j:j + 512]})[0] for j in range(0, len(x), 512)]).astype(np.float64)


def ang(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=str(BUILD / "graphs" / "gaze_A_control_s0_f32.tflite"))
    ap.add_argument("--b", default=str(BUILD / "graphs" / "gaze_B_control_s0_f32.tflite"))
    ap.add_argument("--out", default=str(RESULTS / "float_check.json"))
    ap.add_argument("--save-pred", default=str(RESULTS / "preds" / "diff2000_float.npz"))
    a = ap.parse_args()
    x = np.load(BUILD / "rows" / "diff2000.npz")["features"]
    go = onnx_g(x)
    p = pipeline.run_many(a.a, a.b, x, workers=8, chunk=250)
    ref = np.load(BUILD / "ref" / "diff2000_torch.npz")
    d = np.abs(p["g"].astype(np.float64) - go)
    res = dict(rows="gaze-deploy m3_compute diff rows (2000)", onnx=str(GD_ONNX), graph_a=a.a, graph_b=a.b,
               max_abs_g_vs_onnx=float(d.max()), mean_abs_g_vs_onnx=float(d.mean()), max_angle_deg_vs_onnx=float(ang(p["g"].astype(np.float64), go).max()),
               max_abs_a6_vs_torch=float(np.abs(p["a6"] - ref["a6"]).max()), max_abs_e3_vs_torch=float(np.abs(p["e3"] - ref["e3"]).max()),
               max_abs_g_torch_vs_onnx=float(np.abs(ref["g"] - go).max()), tolerance=TOL, passed=bool(d.max() <= TOL))
    out_path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    np.savez_compressed(out_path(a.save_pred), g=p["g"].astype(np.float32), g_onnx=go.astype(np.float32), a6=p["a6"], e3=p["e3"])
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
