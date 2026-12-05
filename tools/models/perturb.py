#!/usr/bin/env python3
"""Off-crop robustness cases for the landmark model: the crop the device makes is not always the exact
float-detector crop. Each case re-crops the source frame (as the WE2 would) with a changed ROI or a
changed exposure, then compares the quantised model with the float original on the SAME perturbed crop.

Cases (fractions of the ROI side; 0.1 of a 256-px crop is about 25 px):
  shift_x-0.1, shift_x+0.1, shift_y+0.1   ROI centre moved (the quantised detector's measured ROI change
                                         reaches 17 % of face size, about 0.11 of the ROI side)
  roi_x1.25, roi_x0.87                   ROI side scaled (about the tracking-ROI scale, and tighter)
  roll+15, roll-15                       ROI rotated by 15 degrees
  gain1.6, gain2.5                       frame multiplied and clipped (IR glare, slow auto exposure)
  gamma0.5                               frame brightened by gamma 0.5

    perturb.py model.tflite [more.tflite] --set heldout|val --n 120 --out out.json
The validation slice (``--set val``, calibration people) is what choices may look at; the held-out set
is for the report only.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

CASES = {
    "none": dict(),
    "shift_x-0.1": dict(dx=-0.1), "shift_x+0.1": dict(dx=0.1), "shift_y+0.1": dict(dy=0.1),
    "roi_x1.25": dict(s=1.25), "roi_x0.87": dict(s=0.87),
    "roll+15": dict(rot=15), "roll-15": dict(rot=-15),
    "gain1.6": dict(gain=1.6), "gain2.5": dict(gain=2.5), "gamma0.5": dict(gamma=0.5),
}


def crops_for(z, idx, case: dict, frames: dict) -> np.ndarray:
    import mpfront as F
    from build_crops import load_rgb
    out = []
    for i in idx:
        if i not in frames:
            frames[i] = load_rgb(str(z["path"][i]), str(z["src"][i])).astype(np.float32)
        rgb = frames[i]
        cx, cy, w, h, rot = [float(v) for v in z["roi"][i]]
        c, s = math.cos(rot), math.sin(rot)
        dx, dy = case.get("dx", 0.0) * w, case.get("dy", 0.0) * h      # in the ROI's own axes
        roi = (cx + c * dx - s * dy, cy + s * dx + c * dy, w * case.get("s", 1.0), h * case.get("s", 1.0),
               rot + math.radians(case.get("rot", 0.0)))
        im = rgb
        if "gain" in case:
            im = np.clip(im * case["gain"], 0, 255)
        if "gamma" in case:
            im = 255.0 * (im / 255.0) ** case["gamma"]
        out.append(np.clip(np.round(F.crop(im, roi)), 0, 255).astype(np.uint8))
    return np.array(out)


def evaluate(models: list, which: str = "heldout", n: int = 120, seed: int = 0, cases: dict | None = None) -> dict:
    import calib_set
    cases = cases or CASES
    if which == "heldout":
        z = np.load(calib_set.HELDOUT)
        idx = np.random.default_rng(seed).permutation(len(z["path"]))[:n]
    else:
        z = np.load(calib_set.CALIB)
        idx = calib_set.val_split(len(z["path"]))[0][:n]
    night = z["tod"][idx] == "night"
    frames = {}
    res = {"set": which, "n": int(len(idx)), "night": int(night.sum()), "cases": {}}
    for name, case in cases.items():
        X = crops_for(z, idx, case, frames)
        ref = C.run_mesh(C.LANDMARK_SRC, X)
        row = {"float_presence_pos": int((ref["presence"] > 0).sum())}
        for p in models:
            q = C.run_mesh(p, X)
            lim = float(np.abs(q["lm"][..., :2]).max())
            r = {"all": C.fidelity(q["lm"], ref["lm"]), "day": C.fidelity(q["lm"][~night], ref["lm"][~night]),
                 "night": C.fidelity(q["lm"][night], ref["lm"][night]),
                 "float_max_abs_xy_px": float(np.abs(ref["lm"][..., :2]).max()), "quant_max_abs_xy_px": lim,
                 "presence_flips": int(np.sum((q["presence"] > 0) != (ref["presence"] > 0)))}
            row[Path(p).name] = r
            print(which, name, Path(p).name, "eye+iris %.3f px, iris-in-eye p95 all %.2f%% day %.2f%% night %.2f%%, EAR rel p95 %.1f%%" % (
                r["all"]["eye_iris_mean_px"], r["all"]["iris_rel_eye_p95_pct"], r["day"]["iris_rel_eye_p95_pct"],
                r["night"]["iris_rel_eye_p95_pct"], r["all"]["ear_rel_p95_pct"]), flush=True)
        res["cases"][name] = row
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--set", default="heldout", choices=["heldout", "val"])
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    C.write_json(a.out, evaluate(a.models, a.set, a.n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
