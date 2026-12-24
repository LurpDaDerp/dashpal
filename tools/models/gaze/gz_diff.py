"""Gate 1 (ARCHITECTURE section 5): angle between the float model's unit output and the quantised pipeline's unit output on
gaze-deploy's 2,000 diff rows (the rows of runs/m3_compute/diff.json and sensitivity.json). Reference: gaze-deploy's dynamic int8
(all quantised) gave median 0.4642, p99 1.8912 deg; a candidate passes when median <= 0.4642 and p99 <= 1.8912.

Saves the candidate's predictions to results/preds/diff2000_<tag>.npz (so the test can recompute the numbers) and the numbers to
results/diff_<tag>.json.

Usage: $PY_TF tools/models/gaze/gz_diff.py --tag TAG --a A.tflite --b B.tflite
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import pipeline
from paths import BUILD, GD_SENSITIVITY, RESULTS, out_path

REF = json.loads(GD_SENSITIVITY.read_text())["models"]["control_s0"][0]   # dynamic int8, per-tensor, all quantised
GATE = dict(median=REF["median"], p99=REF["p99"])


def ang(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1)))


def stats(a, set_id=None, names=None):
    r = dict(n=int(len(a)), median=float(np.median(a)), p99=float(np.percentile(a, 99)), max=float(a.max()), mean=float(a.mean()))
    if set_id is not None:
        r["per_set"] = {str(names[k]): dict(median=float(np.median(a[set_id == k])), p99=float(np.percentile(a[set_id == k], 99)))
                        for k in np.unique(set_id)}
    return r


def score_preds(g_q, g_f, set_id=None, names=None):
    a = ang(np.asarray(g_q, np.float64), np.asarray(g_f, np.float64))
    s = stats(a, set_id, names)
    s["gate"] = dict(GATE, passed=bool(s["median"] <= GATE["median"] and s["p99"] <= GATE["p99"]),
                     rule="median <= dynamic-int8 median and p99 <= dynamic-int8 p99 (gaze-deploy runs/m3_compute/sensitivity.json)")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    z = np.load(BUILD / "rows" / "diff2000.npz")
    x, sid, names = z["features"], z["set_id"], z["set_files"]
    gf = np.load(RESULTS / "preds" / "diff2000_float.npz")["g_onnx"].astype(np.float64)
    p = pipeline.run_many(a.a, a.b, x, workers=a.workers, chunk=250)
    s = score_preds(p["g"], gf, sid, names)
    import hashlib
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
    s.update(tag=a.tag, graph_a=a.a, graph_b=a.b, graph_a_sha256=sha(a.a), graph_b_sha256=sha(a.b),
             reference="float = gaze-deploy control_s0.onnx on the same rows")
    np.savez_compressed(out_path(RESULTS / "preds" / f"diff2000_{a.tag}.npz"), g=p["g"].astype(np.float32), a6=p["a6"], e3=p["e3"],
                        graph_a_sha256=sha(a.a), graph_b_sha256=sha(a.b))
    out_path(RESULTS / f"diff_{a.tag}.json").write_text(json.dumps(s, indent=1) + "\n")
    print(a.tag, "median %.4f p99 %.4f max %.4f" % (s["median"], s["p99"], s["max"]), "PASS" if s["gate"]["passed"] else "FAIL",
          {k: (round(v["median"], 3), round(v["p99"], 3)) for k, v in s["per_set"].items()})


if __name__ == "__main__":
    main()
