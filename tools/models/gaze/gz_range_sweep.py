"""Design sweep behind the range rule r8v3 (review fix for input saturation). Each variant edits the trimmed calibration's ranges
(gz_quant.edit_ranges, output ranges unchanged here), quantises 16x8, adds the GELU islands and is scored on:
  - gate-1 rows (diff2000): median / p99 / max angle to float
  - held-out 100-Driver Cam1-4 day and night rows, part "sel" only (rows/stress_100driver.npz; part "chk" is never used here),
    binned by the frame's largest |feature|
  - the extreme-pose sweep (rows/stress_poses.npz) by |yaw|
Variants: base (trimmed ranges), in8 (token inputs [-8, 8] only), v<k> (inputs [-8, 8], tensors before each LayerNorm
normalisation widened to the untrimmed range, variance-type tensors at most k x trimmed; k = inf is the full untrimmed range).

Usage: $MEMCAP $PY_TF tools/models/gaze/gz_range_sweep.py   -> results/range_sweep.json (about 30 minutes)
"""
from __future__ import annotations

import json

import numpy as np

import gz_mixed
import gz_quant
import pipeline
from gz_diff import ang
from paths import BUILD, RESULTS, out_path

G_F = (RESULTS / "graphs" / "gaze_A_control_s0_f32.tflite", RESULTS / "graphs" / "gaze_B_control_s0_f32.tflite")
VARIANTS = {"base": None, "in8": dict(input_range=8.0, var_factor=1.0, out_headroom=1.0, widen_pre=False)}
VARIANTS.update({f"v{k}": dict(input_range=8.0, var_factor=float(k), out_headroom=1.0) for k in ("1", "1.5", "2", "3", "4", "6", "inf")})


def score(pa, pb, ref):
    out = {}
    z = np.load(BUILD / "rows" / "diff2000.npz")
    gf = np.load(RESULTS / "preds" / "diff2000_float.npz")["g_onnx"].astype(np.float64)
    e = ang(pipeline.run_many(pa, pb, z["features"], workers=8, chunk=250)["g"].astype(np.float64), gf)
    out["diff2000"] = dict(median=float(np.median(e)), p99=float(np.percentile(e, 99)), max=float(e.max()))
    x, gf, mx = ref["sel"]
    e = ang(pipeline.run_many(pa, pb, x, workers=8, chunk=300)["g"].astype(np.float64), gf)
    out["sel_all"] = dict(n=len(e), median=float(np.median(e)), p99=float(np.percentile(e, 99)), max=float(e.max()))
    for lo, hi in ((0, 2.83), (2.83, 4), (4, 8), (8, np.inf)):
        s = (mx >= lo) & (mx < hi)
        out[f"sel_maxfeat_{lo}_{hi}"] = dict(n=int(s.sum()), median=float(np.median(e[s])), max=float(e[s].max()))
    x, gf, pose = ref["poses"]
    e = ang(pipeline.run_many(pa, pb, x, workers=8, chunk=200)["g"].astype(np.float64), gf)
    for y in (0, 15, 30, 45, 60):
        s = np.abs(pose[:, 0]) == y
        out[f"poses_yaw{y}"] = dict(n=int(s.sum()), p99=float(np.percentile(e[s], 99)), max=float(e[s].max()))
    return out


def main():
    w = str(BUILD / "weights_control_s0.npz")
    fd = dict(tag="control_s0", A=str(BUILD / "graphs" / "gaze_A_control_s0_f32.tflite"), B=str(BUILD / "graphs" / "gaze_B_control_s0_f32.tflite"))
    cal_t = gz_quant.calib_inputs(w, 6000, fd, 0.99)
    cal_u = gz_quant.tfc(w, "tfc16", gz_quant.calib_inputs(w, 6000, fd, 1.0), "sweep_u", calibrate_only=True)
    z = np.load(BUILD / "rows" / "stress_100driver.npz")
    m = z["part"] == 0
    xs = z["features"][m]
    zp = np.load(BUILD / "rows" / "stress_poses.npz")
    ref = dict(sel=(xs, pipeline.run_many(*G_F, xs, workers=8, chunk=300)["g"].astype(np.float64), np.abs(xs).reshape(len(xs), -1).max(1)),
               poses=(zp["features"], pipeline.run_many(*G_F, zp["features"], workers=8, chunk=200)["g"].astype(np.float64), zp["pose"]))
    gz_quant.QDIR = BUILD / "quant" / "sweep"
    res = {}
    for name, rule in VARIANTS.items():
        if rule is None:
            files = gz_quant.tfc(w, "tfc16", cal_t, "p16_" + name)
        else:
            with gz_quant._RangeEdit([cal_u["A"], cal_u["B"]], rule):
                files = gz_quant.tfc(w, "tfc16", cal_t, "p16_" + name)
        mixed = {}
        for g in "AB":
            mixed[g] = gz_quant.QDIR / f"gaze_{g}_{name}.tflite"
            gz_mixed.make_mixed(files[g], out_path(mixed[g]), ["gelu"], gz_mixed.feeds_for(g, 1000), 100.0)
        res[name] = dict(rule=rule, **score(mixed["A"], mixed["B"], ref))
        r = res[name]
        print(name, "diff %.3f/%.3f/%.3f" % (r["diff2000"]["median"], r["diff2000"]["p99"], r["diff2000"]["max"]),
              "sel[4,8) max %.2f" % r["sel_maxfeat_4_8"]["max"], "yaw45 max %.2f yaw60 max %.2f" % (r["poses_yaw45"]["max"], r["poses_yaw60"]["max"]), flush=True)
        out_path(RESULTS / "range_sweep.json").write_text(json.dumps(res, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
