#!/usr/bin/env python3
"""Landmark-model fidelity against the float original on the held-out crops (never used for
calibration, GPTQ or the precision search), overall and per subset (LBW day, 100-Driver day,
100-Driver night near-infrared), plus the shipped QAT-B int8 for comparison.

Gates (ARCHITECTURE.md section 5): eye contour + iris mean <= 0.8 px at 256 px; iris centre
relative to its eye p95 <= 2.7 % of eye width (per axis, as note G measured it).

    eval_landmarks.py model1.tflite [model2 ...] --out eval.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


# gaze-deploy gaze2/landmarks.py landmarks_to_features constants (copied, via build_models_probe/scripts/make_gaze_calib.py)
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
RIGHT_IRIS = [468, 469, 470, 471, 472]
LEFT_IRIS = [473, 474, 475, 476, 477]
RIGHT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
LEFT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
RIGID = [1, 4, 5, 6, 9, 10, 151, 152, 168, 197, 195, 2, 98, 327, 234, 454, 132, 361, 58, 288,
         93, 323, 127, 356, 162, 389, 21, 251, 54, 284, 103, 332, 67, 297, 109, 338]
MODEL_LANDMARKS = RIGHT_EYE + RIGHT_IRIS + RIGHT_BROW + LEFT_EYE + LEFT_IRIS + LEFT_BROW + RIGID
TOKEN_SIDE = np.array([0] * 31 + [1] * 31 + [-1] * len(RIGID))
GAZE_ONNX = C.ROOT / "build_models_probe" / "gaze" / "control_s0_b1_sim.onnx"   # copy of gaze-deploy runs/onnx/control_s0.onnx (batch 1)


def gaze_features(px: np.ndarray) -> np.ndarray:
    centre = 0.5 * (px[:, 33] + px[:, 263])
    iod = np.linalg.norm(px[:, 33] - px[:, 263], axis=-1)
    sel = px[:, MODEL_LANDMARKS]
    face = (sel - centre[:, None]) / iod[:, None, None]
    local = face.copy()
    for sid, (a, b) in enumerate(((33, 133), (263, 362))):
        c = 0.5 * (px[:, a] + px[:, b])
        w = np.linalg.norm(px[:, a] - px[:, b], axis=-1)
        idx = TOKEN_SIDE == sid
        local[:, idx] = (sel[:, idx] - c[:, None]) / w[:, None, None]
    return np.concatenate([face, local], -1).astype(np.float32)


def gaze(lm: np.ndarray) -> np.ndarray:
    import onnxruntime as ort
    s = ort.InferenceSession(str(GAZE_ONNX), providers=["CPUExecutionProvider"])
    f = gaze_features(lm[..., :2].astype(np.float64))
    return np.array([s.run(None, {"features": x[None]})[0][0] for x in f])


def gaze_change(gq: np.ndarray, gf: np.ndarray) -> dict:
    """Indicative downstream check on single crops (not drives): gaze from float-model landmarks vs
    gaze from quantised-model landmarks, same gaze model. Deviation = yaw / pitch (deg) minus the median
    of the float gaze. Per direction (right, left, up, down), over crops whose float deviation is more
    than 5 deg that way: gain = least-squares slope of quantised on float deviation, and the residual
    spread (deg). A pipeline that keeps deviation detection has gain near 1 and a small spread."""
    def ang(g):
        return np.degrees(np.c_[np.arctan2(g[:, 0], -g[:, 2]), np.arctan2(-g[:, 1], np.hypot(g[:, 0], g[:, 2]))])   # z points away from the camera
    af, aq = ang(gf), ang(gq)
    med = np.median(af, 0)
    df, dq = af - med, aq - med
    cosang = np.clip((gf * gq).sum(1) / np.linalg.norm(gf, axis=1) / np.linalg.norm(gq, axis=1), -1, 1)
    d = np.degrees(np.arccos(cosang))
    out = {"angle_diff_mean_deg": float(d.mean()), "angle_diff_p95_deg": float(np.percentile(d, 95))}
    for name, ax, sgn in (("right", 0, 1), ("left", 0, -1), ("up", 1, 1), ("down", 1, -1)):
        sel = sgn * df[:, ax] > 5.0
        x, y = df[sel, ax], dq[sel, ax]
        gain = float((x * y).sum() / (x * x).sum()) if sel.any() else float("nan")
        out[name] = {"n": int(sel.sum()), "gain": gain, "gain_change_pct": abs(gain - 1) * 100,
                     "residual_spread_deg": float(np.std(y - gain * x)) if sel.any() else float("nan")}
    out["max_gain_change_pct"] = max(out[k]["gain_change_pct"] for k in ("right", "left", "up", "down"))
    return out


def gates(f: dict) -> dict:
    return {"eye_iris_mean_le_0.8px": f["eye_iris_mean_px"] <= 0.8, "iris_rel_p95_le_2.7pct": f["iris_rel_eye_p95_pct"] <= 2.7}


def evaluate(models: list[Path], heldout: Path) -> dict:
    z = np.load(heldout)
    X = z["mesh_u8"]
    sub = np.array([s + "_" + t for s, t in zip(z["src"], z["tod"])])
    ref = C.run_mesh(C.LANDMARK_SRC, X)
    gref = gaze(ref["lm"])
    out = {"heldout": str(heldout), "n": int(len(X)), "subsets": {k: int((sub == k).sum()) for k in sorted(set(sub))},
           "reference": str(C.LANDMARK_SRC), "models": {}}
    for p in models:
        r = C.run_mesh(p, X)
        res = {"all": C.fidelity(r["lm"], ref["lm"])}
        for k in sorted(set(sub)):
            res[k] = C.fidelity(r["lm"][sub == k], ref["lm"][sub == k])
        night = sub == "d100_night"
        res["day_all"] = C.fidelity(r["lm"][~night], ref["lm"][~night])
        res["presence_logit_abs_diff_max"] = float(np.nanmax(np.abs(r["presence"] - ref["presence"])))
        res["presence_decision_flips"] = int(np.sum((r["presence"] > 0) != (ref["presence"] > 0)))
        res["gates_all"] = gates(res["all"])
        res["gates_day"] = gates(res["day_all"])
        res["gates_night"] = gates(res["d100_night"])
        res["sha256"] = C.sha256(p)
        res["gaze_deviation"] = gaze_change(gaze(r["lm"]), gref)
        out["models"][str(p)] = res
        f = res["all"]
        print(Path(p).name, "all478 %.3f eye+iris %.3f iris-rel p95 %.2f%% | day %.3f / %.2f%% | night %.3f / %.2f%%" % (
            f["all478_mean_px"], f["eye_iris_mean_px"], f["iris_rel_eye_p95_pct"], res["day_all"]["eye_iris_mean_px"],
            res["day_all"]["iris_rel_eye_p95_pct"], res["d100_night"]["eye_iris_mean_px"], res["d100_night"]["iris_rel_eye_p95_pct"]),
            "| gaze diff %.2f deg, max gain change %.1f%%" % (res["gaze_deviation"]["angle_diff_mean_deg"], res["gaze_deviation"]["max_gain_change_pct"]), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--heldout", type=Path, default=C.WORK / "data" / "crops_heldout.npz")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    C.write_json(a.out, evaluate(a.models, a.heldout))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
