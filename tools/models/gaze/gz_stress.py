"""Fidelity check outside the two gates (review fix): quantised pipeline against the float graphs on

  - held-out 100-Driver Day and Night Cam1-4 tune rows (rows/stress_100driver.npz; never calibration or diff rows). The cameras
    include the oblique mounts (Cam2-4) that no gate row comes from. Part "sel" (400 per camera) may choose a design; part "chk"
    (up to 800 per camera) is only reported.
  - a synthetic extreme-pose sweep of the canonical face (rows/stress_poses.npz; yaw to +-60, pitch to +-40, roll to +-30).

Per camera and pose bin: share of frames with any graph input outside the int16 input range, share of frames the C-side range rule
marks gaze-invalid (cside.inputs_in_range), angle to float (median, p99, max) over all frames and over the frames that stay valid,
and the deviation error at fixed head pose (pose sweep: spread of the quantised-minus-float error over the 15 iris shifts).

Usage: $PY_TF tools/models/gaze/gz_stress.py --tag TAG --a A.tflite --b B.tflite   -> results/stress_<TAG>.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import cside
import pipeline
from gz_diff import ang
from paths import BUILD, RESULTS, out_path

G_F = (RESULTS / "graphs" / "gaze_A_control_s0_f32.tflite", RESULTS / "graphs" / "gaze_B_control_s0_f32.tflite")


def _float(name, x):
    p = BUILD / "ref" / f"{name}_f32.npz"
    if p.exists():
        return np.load(p)["g"]
    g = pipeline.run_many(*G_F, x, workers=8, chunk=500)["g"]
    np.savez(out_path(p), g=g)
    return g


def _input_limits(path_a, path_b):
    from ai_edge_litert.interpreter import Interpreter
    lim = {}
    for name, p in (("A", path_a), ("B", path_b)):
        it = Interpreter(model_path=str(p))
        for d in it.get_input_details():
            s, z = d["quantization"]
            info = np.iinfo(d["dtype"])
            lim[(name, tuple(int(v) for v in d["shape"][-2:]))] = ((info.min - z) * s, (info.max - z) * s)
    return lim


def _stats(e):
    if len(e) == 0:
        return dict(n=0)
    return dict(n=int(len(e)), median=float(np.median(e)), p99=float(np.percentile(e, 99)), max=float(e.max()))


def evaluate(path_a, path_b, workers=8):
    lim = _input_limits(path_a, path_b)
    lo_a, hi_a = lim[("A", (40, 2))]
    lo_b, hi_b = lim[("B", (62, 4))]
    res = {"input_range": dict(A=[lo_a, hi_a], B=[lo_b, hi_b])}

    def clipped(x):
        ht, et = cside.gather(x)
        return ((ht < lo_a) | (ht > hi_a)).any((1, 2)) | ((et < lo_b) | (et > hi_b)).any((1, 2))

    z = np.load(BUILD / "rows" / "stress_100driver.npz")
    x, cam, part, names = z["features"], z["cam"], z["part"], [str(n) for n in z["cam_names"]]
    gf = _float("stress_100driver", x)
    gq = pipeline.run_many(path_a, path_b, x, workers=workers, chunk=300)["g"]
    e = ang(gq.astype(np.float64), gf.astype(np.float64))
    clip = clipped(x)
    valid = cside.inputs_in_range(x)
    out = {}
    for pname, pk in (("sel", 0), ("chk", 1)):
        for k, n in enumerate(names):
            m = (cam == k) & (part == pk)
            out[f"{pname}/{n}"] = dict(n=int(m.sum()), clipped_pct=float(100 * clip[m].mean()), invalid_pct=float(100 * (~valid[m]).mean()),
                                      all=_stats(e[m]), valid=_stats(e[m & valid]))
        m = part == pk
        out[f"{pname}/ALL"] = dict(n=int(m.sum()), clipped_pct=float(100 * clip[m].mean()), invalid_pct=float(100 * (~valid[m]).mean()),
                                   all=_stats(e[m]), valid=_stats(e[m & valid]))
    res["100driver"] = out

    z = np.load(BUILD / "rows" / "stress_poses.npz")
    x, pose = z["features"], z["pose"]
    gf = _float("stress_poses", x)
    gq = pipeline.run_many(path_a, path_b, x, workers=workers, chunk=200)["g"]
    e = ang(gq.astype(np.float64), gf.astype(np.float64))
    clip = clipped(x)
    valid = cside.inputs_in_range(x)
    # deviation error: at each head pose (yaw, pitch, roll) the 15 iris shifts; spread of (g_q - g_f) after removing its mean
    keys = np.unique(pose[:, :3], axis=0)
    dev = np.zeros(len(pose))
    for kk in keys:
        m = (pose[:, :3] == kk).all(1)
        d = gq[m].astype(np.float64) - gf[m].astype(np.float64)
        dev[m] = np.degrees(np.linalg.norm(d - d.mean(0), axis=1)).max()
    ay = np.abs(pose[:, 0])
    po = {}
    for name, m in (("|yaw|<=30", ay <= 30), ("|yaw|=45", ay == 45), ("|yaw|=60", ay == 60), ("|pitch|=40", np.abs(pose[:, 1]) == 40),
                    ("all", np.ones(len(pose), bool))):
        po[name] = dict(n=int(m.sum()), clipped_pct=float(100 * clip[m].mean()), invalid_pct=float(100 * (~valid[m]).mean()),
                        all=_stats(e[m]), valid=_stats(e[m & valid]), deviation_err_max=float(dev[m].max()))
    res["poses"] = po
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    res = evaluate(a.a, a.b, a.workers)
    res.update(tag=a.tag, graph_a=a.a, graph_b=a.b, reference="float graphs results/graphs/*_f32.tflite (equal to the ONNX within 1e-5)")
    out_path(RESULTS / f"stress_{a.tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res["100driver"].items():
        print(f"{k:16s} n={v['n']:4d} clip%={v['clipped_pct']:5.2f} inval%={v['invalid_pct']:5.2f} all med/p99/max={v['all'].get('median', 0):.3f}/"
              f"{v['all'].get('p99', 0):.3f}/{v['all'].get('max', 0):.2f}  valid max={v['valid'].get('max', 0):.2f}")
    for k, v in res["poses"].items():
        print(f"poses {k:10s} n={v['n']:4d} clip%={v['clipped_pct']:5.1f} inval%={v['invalid_pct']:5.1f} all p99/max={v['all']['p99']:.2f}/{v['all']['max']:.2f} "
              f"valid max={v['valid'].get('max', 0):.2f} dev_err_max={v['deviation_err_max']:.2f}")


if __name__ == "__main__":
    main()
