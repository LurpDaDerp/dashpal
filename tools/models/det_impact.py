#!/usr/bin/env python3
"""What a quantised detector does to the landmarks: on the held-out frames, the float landmark model
runs on the ROI from the float detector and on the ROI from each quantised detector; the eye contour +
iris landmarks are compared in % of the inter-ocular distance and the iris position in its eye in %
of eye width (the gaze model's input), with the float detector's own sensitivity to +-0.5 pixel-level
input noise as the reference.

    det_impact.py fd_a.tflite [fd_b.tflite ...] --out det_impact.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import mpfront as F  # noqa: E402
from build_crops import load_rgb  # noqa: E402

EYE = C.EYE_R + C.EYE_L + C.IRIS


def faces_lm(rgb, det, mesh):
    faces, _ = F.detect(rgb, det)
    if not faces:
        return None
    f = max(faces, key=lambda f: (f[1][2] - f[1][0]) * (f[1][3] - f[1][1]))
    return F.landmarks(rgb, f[3], mesh)[2]


class NoisyDet(F.TFLiteRunner):
    def __init__(self, p, seed=0):
        super().__init__(p, "det")
        self.rng = np.random.default_rng(seed)

    def __call__(self, x):
        return super().__call__(x + self.rng.uniform(-0.5, 0.5, x.shape).astype(np.float32))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--heldout", type=Path, default=C.WORK / "data" / "crops_heldout.npz")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    z = np.load(a.heldout)
    idx = np.random.default_rng(5).permutation(len(z["path"]))[: a.n]
    dbytes, lbytes = F.task_models()
    mesh = F.TFLiteRunner(lbytes, "mesh")
    dets = {"float_noise_half_level": NoisyDet(dbytes)}
    for p in a.models:
        dets[p.name] = F.TFLiteRunner(p, "det")
    ref_det = F.TFLiteRunner(dbytes, "det")
    acc = {k: {"eye": [], "iris": [], "missed": 0} for k in dets}
    for i in idx:
        rgb = load_rgb(str(z["path"][i]), str(z["src"][i]))
        lr = faces_lm(rgb, ref_det, mesh)
        if lr is None:
            continue
        px = np.array([rgb.shape[1], rgb.shape[0]])
        iod = np.linalg.norm((lr[33, :2] - lr[263, :2]) * px)
        for k, d in dets.items():
            lq = faces_lm(rgb, d, mesh)
            if lq is None:
                acc[k]["missed"] += 1
                continue
            acc[k]["eye"].append(float((np.linalg.norm((lq[EYE, :2] - lr[EYE, :2]) * px, axis=1) / iod * 100).mean()))
            ri = np.abs(C.rel_iris(lq[None, :, :2] * px) - C.rel_iris(lr[None, :, :2] * px)).reshape(-1) * 100
            acc[k]["iris"].append(float(ri.max()))          # largest of the 4 values per frame
            acc[k].setdefault("iris4", []).extend(ri.tolist())   # pooled, as the 2.7 % gate
    out = {"frames": int(len(idx))}
    for k, v in acc.items():
        e, r = np.array(v["eye"]), np.array(v["iris"])
        out[k] = {"compared": int(len(e)), "missed": v["missed"], "eye_mean_pct_iod": float(e.mean()), "eye_p95_pct_iod": float(np.percentile(e, 95)),
                  "iris_rel_mean_pct": float(r.mean()), "iris_rel_p95_pct": float(np.percentile(r, 95)),
                  "iris_rel_p95_pct_pooled": float(np.percentile(v.get("iris4", [np.nan]), 95)),
                  "note": "iris_rel_* = largest of 4 values per frame; *_pooled = all eye/axis values pooled (the gate's measure)"}
        print(k, {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in out[k].items()}, flush=True)
    C.write_json(a.out, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
